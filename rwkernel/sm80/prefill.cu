#include <cuda.h>
#include <new>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>

// The cache has the same row-major shape as the original MXFP8 weight.
// Match rwkernel.common.float8.decode, including denormals and zero scales.
__global__ void unpack_mxfp8(const uint8_t* w, const uint8_t* scales,
                            __nv_bfloat16* dst, int columns) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int code = w[i], mag = code & 127;
    float v = __int_as_float((mag + 960) << 20);
    if (mag < 8) v = v * 2.f - 0.015625f;
    int exp = scales[(i / columns / 32) * (columns / 32) + i % columns / 32];
    dst[i] = __float2bfloat16((code & 128 ? -v : v) * __int_as_float(max(exp << 23, 4194304)));
}

extern "C" int expand_mxfp8(const uint8_t* w, const uint8_t* scales,
                            __nv_bfloat16* dst, int rows, int columns) {
    unpack_mxfp8<<<rows * columns / 256, 256>>>(w, scales, dst, columns);
    cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? cudaStreamSynchronize(nullptr) : status;
}

__global__ void bf16_input(const float* input, __nv_bfloat16* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __float2bfloat16(input[i]);
}

__global__ void bf16_output(const __nv_bfloat16* y, float* output, int rows, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    output[(i / rows) * stride + i % rows] = __bfloat162float(y[i]);
}

struct Projection {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    ~Projection() {
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" int open_projection(Projection** handle) {
    auto p = new (std::nothrow) Projection;
    if (!p) return cudaErrorMemoryAllocation;
    if (cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&p->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(p->blas, p->stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(p->blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != CUBLAS_STATUS_SUCCESS) {
        delete p;
        return cudaErrorInitializationError;
    }
    *handle = p;
    return 0;
}

extern "C" void close_projection(Projection* p) { delete p; }

// A single stream normally captures a chain of ordinary CUDA kernels.
// Copy those nodes directly so repeated graph destruction on older CUDA
// drivers does not have to tear down thousands of child graphs.
static cudaError_t append_projection_nodes(cudaGraph_t parent, cudaGraphNode_t* last,
                                            cudaGraph_t child) {
    cudaGraphNode_t dep = *last;
    auto fallback = [&]() {
        return cudaGraphAddChildGraphNode(last, parent, dep ? &dep : nullptr, dep ? 1 : 0, child);
    };
    size_t count = 0;
    if (cudaGraphGetNodes(child, nullptr, &count) != cudaSuccess || count == 0 || count > 12)
        return fallback();
    cudaGraphNode_t node;
    size_t roots = 1;
    if (cudaGraphGetRootNodes(child, &node, &roots) != cudaSuccess || roots != 1)
        return fallback();
    CUDA_KERNEL_NODE_PARAMS params[12]{};
    for (size_t i = 0; i < count; ++i) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess || type != cudaGraphNodeTypeKernel ||
            cuGraphKernelNodeGetParams(node, &params[i]) != CUDA_SUCCESS) return fallback();
        size_t edges = 0;
        if (cudaGraphNodeGetDependentNodes(node, nullptr, &edges) != cudaSuccess ||
            edges != size_t(i+1 < count)) return fallback();
        if (edges && cudaGraphNodeGetDependentNodes(node, &node, &edges) != cudaSuccess)
            return fallback();
    }
    for (size_t i = 0; i < count; ++i) {
        auto status = cuGraphAddKernelNode(last, parent, dep ? &dep : nullptr, dep ? 1 : 0, &params[i]);
        if (status != CUDA_SUCCESS) return cudaErrorInvalidValue;
        dep = *last;
    }
    return cudaSuccess;
}

extern "C" int append_bf16(Projection* p, cudaGraph_t parent, cudaGraphNode_t* last,
                           const __nv_bfloat16* weight, const float* input, float* output,
                           int rows, int columns, int batch, int partitions, __nv_bfloat16* scratch, int packed_input, int packed_output) {
    // Every branch has private inputs, outputs and cuBLAS workspace.
    auto x = packed_input ? reinterpret_cast<const __nv_bfloat16*>(input) : scratch;
    auto staging = scratch + (packed_input ? 0 : batch * columns);
    // The caller already offsets output to this rank's first column.
    // cuBLAS stores one token per column, so ldc skips the other ranks.
    auto y = packed_output ? reinterpret_cast<__nv_bfloat16*>(output) : staging;
    const int ldc = packed_output ? rows * partitions : rows;
    auto workspace = staging + (packed_output ? 0 : batch * rows);
    if (cublasSetWorkspace(p->blas, workspace, 4 << 20) != CUBLAS_STATUS_SUCCESS)
        return cudaErrorInvalidValue;
    auto status = cudaStreamBeginCapture(p->stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    if (!packed_input) bf16_input<<<batch * columns / 256, 256, 0, p->stream>>>(input, scratch);
    const float one = 1.f, zero = 0.f;
    auto gemm = cublasGemmEx(p->blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, batch, columns,
                             &one, weight, CUDA_R_16BF, columns, x, CUDA_R_16BF, columns,
                             &zero, y, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (!packed_output)
        bf16_output<<<batch * rows / 256, 256, 0, p->stream>>>(y, output, rows, rows * partitions);
    cudaGraph_t graph = nullptr;
    status = cudaStreamEndCapture(p->stream, &graph);
    if (status != cudaSuccess) return status;
    status = gemm == CUBLAS_STATUS_SUCCESS
        ? append_projection_nodes(parent, last, graph)
        : cudaErrorInvalidValue;
    cudaGraphDestroy(graph);
    return status;
}

// Mirror quantized_value, including ties-to-even and the E4M3 scale floor.
// Each group of eight lanes owns one aligned block of 32 activations.
__device__ __forceinline__ uint2 quantize_four(float (&values)[4]) {
    float maximum = 0.0001f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = __bfloat162float(__float2bfloat16(values[i]));
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    #pragma unroll
    for (int s = 1; s <= 4; s *= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
    int bits = __float_as_int(maximum * (1.f / 448.f));
    float scale = __int_as_float((bits + 8388607) & 0x7f800000);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = fminf(448.f, fmaxf(-448.f, values[i] / scale));
        int exp = __float_as_int(x) & 0x7f800000;
        float step = __int_as_float(max(exp - 25165824, 989855744));
        values[i] = nearbyintf(x / step) * step * scale;
    }
    uint2 packed = make_uint2(
        __bfloat16_as_ushort(__float2bfloat16(values[0])) |
            (unsigned(__bfloat16_as_ushort(__float2bfloat16(values[1]))) << 16),
        __bfloat16_as_ushort(__float2bfloat16(values[2])) |
            (unsigned(__bfloat16_as_ushort(__float2bfloat16(values[3]))) << 16));
    return packed;
}

// Pack once for both local Q/KV or both shared expert projections.
// Apply the original gate in FP32 before BF16 rounding and block quantization.
template<bool gated>
__global__ void pack_activations(const void* x, const __nv_bfloat16* up, uint2* result) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float values[4];
    if constexpr (gated) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int at = i * 4 + j;
            float g = fminf(10.f, __bfloat162float(static_cast<const __nv_bfloat16*>(x)[at]));
            float u = __bfloat162float(up[at]);
            values[j] = (g / (1.f + expf(-g))) * fminf(10.f, fmaxf(-10.f, u));
        }
    } else {
        float4 v = static_cast<const float4*>(x)[i];
        values[0] = v.x; values[1] = v.y; values[2] = v.z; values[3] = v.w;
    }
    result[i] = quantize_four(values);
}

extern "C" int append_pack_activations(cudaGraph_t graph, cudaGraphNode_t* last,
                                        const void* x, const __nv_bfloat16* up, uint2* result, int count) {
    if (count <= 0 || count % 1024) return cudaErrorInvalidValue;
    void* args[] = {&x, &up, &result};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(up ? pack_activations<true> : pack_activations<false>);
    params.gridDim = dim3(count / 1024);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// Eight peers receive disjoint stripes of the quantized wo_a output.
// All dequantized E4M3 values are already exactly representable in BF16.
struct Peers { __nv_bfloat16* dst[8]; };
template<bool packed_source>
__global__ void gather_bf16(const float4* data, Peers peers, int rank, int local_rows) {
    const int lane = threadIdx.x;
    const int index = blockIdx.x * 256 + lane;
    float values[4];
    if constexpr (packed_source) {
        const auto q = reinterpret_cast<const __nv_bfloat162*>(data) + 2 * index;
        float2 a = __bfloat1622float2(q[0]), b = __bfloat1622float2(q[1]);
        values[0] = a.x; values[1] = a.y; values[2] = b.x; values[3] = b.y;
    } else {
        const float4 q = data[index];
        values[0] = q.x; values[1] = q.y; values[2] = q.z; values[3] = q.w;
    }
    uint2 packed = quantize_four(values);
    if (local_rows) {
        int owner = blockIdx.x / local_rows;
        int row = blockIdx.x % local_rows;
        reinterpret_cast<uint2*>(peers.dst[owner])[(row * 8 + rank) * 256 + lane] = packed;
        return;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        reinterpret_cast<uint2*>(peers.dst[i])[(blockIdx.x * 8 + rank) * 256 + lane] = packed;
}

extern "C" int append_packed_gather(cudaGraph_t graph, cudaGraphNode_t* last,
                                     const float* data, const uint64_t* addresses,
                                     int batch, int rank, int packed, int local_rows) {
    Peers peers;
    for (int i = 0; i < 8; ++i)
        peers.dst[i] = reinterpret_cast<__nv_bfloat16*>(addresses[i]);
    void* args[] = {&data, &peers, &rank, &local_rows};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(packed ? gather_bf16<true> : gather_bf16<false>);
    params.gridDim = dim3(batch);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// Send the row from the device that already has it for router scoring.
// Non-primary ranks quantize their own local input in place.
template<bool packed_shared, bool A16>
__global__ void router_scatter(const float4* input, float4* shared_rows,
                               const uint64_t* endpoints) {
    int row = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    int index = row * 1280 + col;
    float4 x = input[index];
    float values[4] = {x.x, x.y, x.z, x.w};
    // Only the shared expert retains the checkpoint's dynamic FP8 rounding.
    uint2 packed;
    if (shared_rows || !A16) packed = quantize_four(values);
    if (shared_rows) {
        if constexpr (packed_shared) reinterpret_cast<uint2*>(shared_rows)[index] = packed;
        else shared_rows[index] = make_float4(values[0], values[1], values[2], values[3]);
    }
    if constexpr (A16) {
        packed.x = __bfloat16_as_ushort(__float2bfloat16(x.x)) |
                   (unsigned(__bfloat16_as_ushort(__float2bfloat16(x.y))) << 16);
        packed.y = __bfloat16_as_ushort(__float2bfloat16(x.z)) |
                   (unsigned(__bfloat16_as_ushort(__float2bfloat16(x.w))) << 16);
    }
    #pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
        auto dst = reinterpret_cast<uint2*>(endpoints[row * 16 + peer * 2]);
        if (dst) dst[col] = packed;
    }
}

extern "C" int append_router_scatter(cudaGraph_t graph, cudaGraphNode_t* last,
                                      const float* input, float* shared_rows,
                                      const uint64_t* endpoints, int rows, int packed, int a16) {
    void* args[] = {&input, &shared_rows, &endpoints};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(a16
        ? (packed ? router_scatter<true, true> : router_scatter<false, true>)
        : (packed ? router_scatter<true, false> : router_scatter<false, false>));
    params.gridDim = dim3(5, rows);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// All wq_b GEMMs consume BF16. Only the unsharded path and indexer
// require a full-width latent on the primary device.
template<bool packed_primary>
__global__ void broadcast_latent(const float4* x, Peers peers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = x[i];
    if (!packed_primary && peers.dst[0]) reinterpret_cast<float4*>(peers.dst[0])[i] = v;
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 pair = make_uint2(*reinterpret_cast<unsigned*>(&a), *reinterpret_cast<unsigned*>(&b));
    #pragma unroll
    for (int rank = packed_primary ? 0 : 1; rank < 8; ++rank)
        reinterpret_cast<uint2*>(peers.dst[rank])[i] = pair;
}

extern "C" int append_latent(cudaGraph_t graph, cudaGraphNode_t* last,
                             const float* input, const uint64_t* dest, int rows, int primary_bytes) {
    Peers peers;
    for (int i = 0; i < 8; ++i)
        peers.dst[i] = reinterpret_cast<__nv_bfloat16*>(dest[i]);
    if (primary_bytes != 0 && primary_bytes != 2 && primary_bytes != 4) return cudaErrorInvalidValue;
    if (!primary_bytes) peers.dst[0] = nullptr;
    void* args[] = {&input, &peers};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(primary_bytes == 2 ? broadcast_latent<true> : broadcast_latent<false>);
    params.gridDim = dim3(rows * 320 / 256);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// Four adjacent lanes cooperate on one row. Every lane adds products
// in the original left-to-right order, including the FP32 product rounding.
template<bool Packed>
__global__ void ordered_rms(const void* data, float* sums) {
    constexpr int Width = 20480;
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int row = thread / 4;
    int lane = thread & 3;
    int start = row * (Width/4);
    float total = 0.f;
    #pragma unroll 8
    for (int j = 0; j < Width/4; j += 4) {
        int at = start + j + lane;
        float4 v;
        if constexpr (Packed) {
            auto pair = static_cast<const uint2*>(data)[at];
            auto a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pair.x));
            auto b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pair.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        } else {
            v = static_cast<const float4*>(data)[at];
        }
        float x = __fmul_rn(v.x,v.x), y = __fmul_rn(v.y,v.y);
        float z = __fmul_rn(v.z,v.z), w = __fmul_rn(v.w,v.w);
        #pragma unroll
        for (int src = 0; src < 4; src++) {
            total = __fadd_rn(total, __shfl_sync(0xffffffff, x, src, 4));
            total = __fadd_rn(total, __shfl_sync(0xffffffff, y, src, 4));
            total = __fadd_rn(total, __shfl_sync(0xffffffff, z, src, 4));
            total = __fadd_rn(total, __shfl_sync(0xffffffff, w, src, 4));
        }
    }
    if (!lane) sums[row] = total;
}

extern "C" int append_ordered_rms(cudaGraph_t graph, cudaGraphNode_t* last,
                                  const float* input, float* sums, int rows) {
    void* args[] = {&input, &sums};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(ordered_rms<false>);
    params.gridDim = dim3(rows / 8);
    params.blockDim = dim3(32);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

extern "C" int append_unpack_rows(cudaGraph_t graph, cudaGraphNode_t* last,
                                  const __nv_bfloat16* input, float* output, int rows) {
    int width = 5120;
    void* args[] = {&input, &output, &width, &width};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(bf16_output);
    params.gridDim = dim3(rows * 20);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// Engram has a separate exponent per 32 elements. Keep codes and scales
// compact across PCIe and apply the same BF16 rounding as gather_into.
template<bool Packed>
__global__ void quantize_mapped_engram(const uchar4* input, const uint8_t* exponents, void* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uchar4 packed = input[i];
    int code[4] = {packed.x, packed.y, packed.z, packed.w};
    unsigned e = exponents[i / 8];
    float factor = e == 255 ? __int_as_float(0x7fc00000) : __uint_as_float(max(e << 23, 4194304u));
    float values[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int mag = code[j] & 127;
        float v = __int_as_float((mag + 960) << 20);
        if (mag < 8) v = mag * (1.f/512.f);
        if (mag == 127) v = __int_as_float(0x7fc00000);
        values[j] = ((code[j] & 128) ? -v : v) * factor;
    }
    auto result = quantize_four(values);
    if constexpr (Packed) static_cast<uint2*>(output)[i] = result;
    else static_cast<float4*>(output)[i] = make_float4(values[0],values[1],values[2],values[3]);
}

extern "C" int append_mapped_engram(cudaGraph_t graph, cudaGraphNode_t* last,
                                    const uint8_t* src, void* output, int elements, int scale_offset, int packed) {
    auto exponents = src + scale_offset;
    void* args[] = {&src, &exponents, &output};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(packed ? quantize_mapped_engram<true> : quantize_mapped_engram<false>);
    params.gridDim = dim3(elements / 1024);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// One table per rank. A sparse selection stays valid until the next index
// layer, except for the transition to the replay window at layer 21.
__global__ void local_history(const uint64_t* records, const int* selected,
                              uint64_t* history, int rank, int layer, int ratio, int source) {
    const int token = blockIdx.y;
    const int i = blockIdx.x * 128 + threadIdx.x;
    const uint64_t position = records[2*token+1];
    const int length = int(position) + 1;
    const int limit = int(position >> 32);
    const int floor = layer <= 20 ? 0 : (limit & (1 << 30)) ?
        min(length - 1, max(0, ((limit & 0x3fffffff) ^ 0x20000000) - 0x20000000
                                  + (layer - 21) * 127)) : limit;
    const int window = min(128,length-floor);
    const int visible = source < 0 ? 0 : length/ratio;
    const int count = window + min(512,visible);
    const auto base = reinterpret_cast<const uint64_t*>(records[2*token]);
    const auto table = base + (base[rank*384] ? rank*384 : 0);
    auto out = history + token*641;
    if (i == 0) out[0] = count;
    if (i < window) {
        int row = length-window+i;
        out[1+i] = table[(row/128)%128] + (layer*128 + row%128)*1024;
    } else if (i < count && gridDim.x == 5) {
        int slot = i-window;
        int row = visible > 512 ? selected[token*512+slot] : slot;
        out[1+i] = table[128+source*32+row/32768] + (row%32768)*1024;
    }
}

extern "C" int append_local_history(cudaGraph_t graph, cudaGraphNode_t* last,
                                     const uint64_t* records, const int* selected, uint64_t* out,
                                     int rank, int layer, int ratio, int source, int rows, int refresh) {
    void* args[] = {&records, &selected, &out, &rank, &layer, &ratio, &source};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(local_history);
    params.gridDim = dim3(refresh ? 5 : 1, rows);
    params.blockDim = dim3(128);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// Reduce the six expert assignments for each token on the primary GPU.
// Only one block per layer writes the 384 counters. The host turns the
// collector off after calibration without invalidating captured graphs.
__global__ void route_counts(const float2* routes, int* totals, int* report, int n) {
    if (!totals[384]) return;
    __shared__ unsigned counts[384];
    int t = threadIdx.x;
    counts[t] = 0;
    __syncthreads();
    for (int i = t; i < n; i += 384) {
        unsigned expert = unsigned(routes[i].x);
        if (expert < 384) atomicAdd(&counts[expert], 1);
    }
    __syncthreads();
    int updated = totals[t] + counts[t];
    totals[t] = updated;
    report[t] = updated;
}

extern "C" int append_route_counts(cudaGraph_t graph, cudaGraphNode_t* last,
                                  const float2* routes, int* totals, int* report, int n) {
    void* args[] = {&routes, &totals, &report, &n};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(route_counts);
    params.gridDim = dim3(1);
    params.blockDim = dim3(384);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

#include "packed_mla.cuh"

// At 64 concurrent requests each 8192-row step contains only 128 rows
// per request. A 256-row group would leave half the queries on peer memory.
template <int Rows, int Pages>
__global__ void stage_index(const ulonglong2* records, ulonglong2* local,
                            unsigned* segments, int source, int ratio) {
    int t = threadIdx.x;
    int group = blockIdx.y;
    int i = group * Rows;
    auto tail = records[i + Rows - 1];
    // Use the last group covering this prefix. Its own search necessarily
    // stops there, so there is exactly one writer for each local table.
    int owner = group;
    for (int g = gridDim.y - 1; g > group; --g) {
        auto end = records[(g + 1) * Rows - 1];
        if (tail.x == end.x && int(tail.y) <= int(end.y)) {
            owner = g;
            break;
        }
    }
    if (owner != group && blockIdx.x) return;
    int visible = (int(tail.y) + 1) / ratio;
    auto table = reinterpret_cast<const uint64_t*>(tail.x);
    auto slot = 256 + source * 32;
    auto address = reinterpret_cast<uint64_t*>(local + gridDim.y * Rows) + owner * 384;
    auto keys = segments + owner * Pages * 32768 * 17;
    if (!blockIdx.x && t < Rows) {
        auto row = records[i + t];
        if (group == owner && t < Pages && t * 32768 < visible)
            address[slot + t] = reinterpret_cast<uint64_t>(keys + t * 32768 * 17);
        if (row.x == tail.x && int(row.y) <= int(tail.y) && visible > 512)
            row.x = reinterpret_cast<uint64_t>(address);
        local[i + t] = row;
    }
    if (group != owner || visible <= 512) return;
    for (int page = 0; page * 32768 < visible; page++) {
        auto original = reinterpret_cast<const unsigned*>(table[slot + page]);
        int count = min(32768, visible - page * 32768);
        for (int j = blockIdx.x * 256 + t; j < count * 17; j += gridDim.x * 256)
            keys[page * 32768 * 17 + j] = original[j];
    }
}

extern "C" int append_stage_index(cudaGraph_t graph, cudaGraphNode_t* last, const uint64_t* records,
                                  uint64_t* local, unsigned* keys, int source, int ratio, int rows, int extent) {
    void* args[] = {&records, &local, &keys, &source, &ratio};
    cudaKernelNodeParams params{};
    if (rows != 1024 || extent <= 0 || extent > 4 * 32768)
        return cudaErrorInvalidValue;
    if (extent <= 32768) {
        params.func = reinterpret_cast<void*>(stage_index<128, 1>);
        params.gridDim = dim3(64, rows / 128);
    } else {
        params.func = reinterpret_cast<void*>(stage_index<256, 4>);
        params.gridDim = dim3(128, rows / 256);
    }
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}


// The output graph only needs the rows selected for scoring. Read those
// rows in place on their owners, preserving collapse_streams' FP32 order.
struct ResidualSources {
    const float* hidden[8];
    const float* coefficients[8];
};

__global__ void collapse_selected(ResidualSources sources, const int* indices,
                                  float* output, int rows) {
    int sample = indices[blockIdx.y];
    int rank = sample / rows;
    int row = sample % rows;
    int col = blockIdx.x * 256 + threadIdx.x;
    const float* h = sources.hidden[rank] + row * 4 * 5120 + col;
    const float* c = sources.coefficients[rank] + row * 24;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        sum = __fadd_rn(sum, __fmul_rn(h[i * 5120], c[i]));
    output[blockIdx.y * 5120 + col] = __bfloat162float(__float2bfloat16(sum));
}

extern "C" int append_selected_residuals(cudaGraph_t graph, cudaGraphNode_t* last,
                                         const float* const* hidden, const float* const* coefficients,
                                         const int* indices, float* output, int rows, int scored) {
    ResidualSources sources;
    for (int rank = 0; rank < 8; ++rank) {
        sources.hidden[rank] = hidden[rank];
        sources.coefficients[rank] = coefficients[rank];
    }
    void* args[] = {&sources, &indices, &output, &rows};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(collapse_selected);
    params.gridDim = dim3(20, scored);
    params.blockDim = dim3(256);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

#include "sharded_dispatch.cuh"

#include "residual.cuh"
