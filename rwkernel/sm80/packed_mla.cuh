// SM80 sparse attention. A CTA owns eight heads of one token. Stage
// 64 BF16 keys at a time and reuse their transpose for the value product.
// Preserve the original 16-wide MMA order and per-head softmax reduction.
namespace packed_mla {
using bf = __nv_bfloat16;

__device__ __forceinline__ int swizzle(int row, int vec) { return row * 64 + (vec ^ (row & 7)); }
__device__ __forceinline__ float2 rotate(float x, float y, float2 r, float dir) {
    return {__fmul_rn(x, r.y) - __fmul_rn(y, r.x * dir), __fmul_rn(y, r.y) + __fmul_rn(x, r.x * dir)};
}
__device__ __forceinline__ void mma(float4 &f, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(f.x), "+f"(f.y), "+f"(f.z), "+f"(f.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
template <bool Trans> __device__ __forceinline__ uint4 load4(unsigned at) {
    uint4 p;
    if constexpr (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
                     : "r"(at));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
                     : "r"(at));
    return p;
}
__device__ __forceinline__ uint2 load2(unsigned at) {
    uint2 p;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(p.x), "=r"(p.y)
                 : "r"(at));
    return p;
}
template <bool Max> __device__ __forceinline__ float reduce(float x) {
#pragma unroll
    for (int i = 16; i; i /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}
constexpr unsigned bytes = 65536 + 8192 + 2048 + 1024 + 32;
constexpr int W = 8;
__global__ void __launch_bounds__(W * 32, 2)
    attention(const bf *query, const uint64_t *history, const float *sink, const float2 *rope,
              const uint64_t *pos, bf *result) {
    extern __shared__ __align__(128) uint4 shared[];
    auto keys = shared;
    auto q = shared + 4096;
    auto scores = reinterpret_cast<float *>(q + 512);
    auto prob = reinterpret_cast<bf *>(scores + 512);
    auto factor = reinterpret_cast<float *>(prob + 512);
    unsigned base = __cvta_generic_to_shared(keys);
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int seq = blockIdx.x;
    history += seq * 641;
    query += seq * 4096;
    result += seq * 4096;
    int n = int(history[0]);
    if (n == 0) {
        for (int i = tid; i < 512; i += W * 32)
            reinterpret_cast<uint4 *>(result)[i] = uint4{};
        return;
    }
    rope += int(pos[seq * 2 + 1]) * 32;
    constexpr int T = W * 32;
    constexpr int V = 4096 / T;
    int first = tid / 64 * V;
    uint64_t ptr = history[min(1 + first + lane, n)];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        auto src = reinterpret_cast<const uint4 *>(__shfl_sync(0xffffffff, ptr, i));
        int r = first + i, col = tid % 64;
        unsigned at = base + swizzle(r, col) * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(at), "l"(src + col),
                     "r"(r < n ? 16 : 0));
        if (i % 8 == 7) asm volatile("cp.async.commit_group;");
    }
#pragma unroll
    for (int i = tid; i < 512; i += T) {
        uint4 x = reinterpret_cast<const uint4 *>(query)[i];
        if (i % 64 >= 56) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto z = reinterpret_cast<__nv_bfloat162 *>(&x) + j;
                float2 a = __bfloat1622float2(*z);
                float2 b = rotate(a.x, a.y, rope[(i % 8) * 4 + j], 1.f);
                *z = __floats2bfloat162_rn(b.x, b.y);
            }
        }
        q[swizzle(i / 64, i % 64)] = x;
    }
    constexpr int D = 32 / W;
    float4 accum[D] = {};
    float peak[8 / W], denom[8 / W] = {};
#pragma unroll
    for (int j = 0; j < 8 / W; j++)
        peak[j] = -1e30f;
    int head = (lane % 4) * 2;
    for (int start = 0; start < n; start += 64) {
        bool next = start + 64 < n;
        uint64_t lo = 0, hi = 0;
        if (next) {
            lo = history[min(start + 65 + lane, n)];
            hi = history[min(start + 97 + lane, n)];
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Each of four warps computes 16 scores for all eight heads.
        if (warp < 4) {
            float4 prod = {};
            int row = 16 * warp + lane % 16;
#pragma unroll
            for (int k = 0; k < 32; k++) {
                uint4 a = load4<false>(base + 16 * swizzle(row, 2 * k + lane / 16));
                uint2 b = load2(base + 65536 + 16 * swizzle(lane % 8, 2 * k + (lane / 8) % 2));
                mma(prod, a, b);
            }
            int r = warp * 16 + lane / 4;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int m = r + (i / 2) * 8;
                scores[(head + i % 2) * 64 + m] =
                    start + m < n ? reinterpret_cast<float *>(&prod)[i] * 0.04419417382415922f
                                  : -__int_as_float(0x7f800000);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8 / W; j++) {
            int h = j * W + warp;
            float a = scores[64 * h + lane], b = scores[64 * h + lane + 32];
            float m = fmaxf(peak[j], reduce<true>(fmaxf(a, b)));
            float scale = expf(peak[j] - m);
            float p = expf(a - m), r = expf(b - m);
            denom[j] = denom[j] * scale + reduce<false>(p + r);
            peak[j] = m;
            if (lane == 0) factor[h] = scale;
            prob[64 * h + (lane ^ (h * 8))] = __float2bfloat16(p);
            prob[64 * h + ((lane + 32) ^ (h * 8))] = __float2bfloat16(r);
        }
        __syncthreads();
        // All eight warps accumulate disjoint 64-column output slices.
        float u = factor[head], v = factor[head + 1];
#pragma unroll
        for (int i = 0; i < D; i++) {
            auto &f = accum[i];
            f.x *= u;
            f.y *= v;
            f.z *= u;
            f.w *= v;
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = k * 16 + lane % 8 + (lane / 16) * 8;
            uint2 b = load2(base + 65536 + 8192 + 2048 +
                            16 * (8 * (lane % 8) + ((2 * k + (lane / 8) % 2) ^ (lane % 8))));
#pragma unroll
            for (int i = 0; i < D; i++) {
                int col = 2 * (warp * D + i) + (lane / 8) % 2;
                mma(accum[i], load4<true>(base + 16 * swizzle(r, col)), b);
            }
            // QK is complete for every warp. Only this warp reads these
            // 64 columns in PV. Begin fetching the next tile as each
            // 16-row slice is consumed, reusing its shared storage.
            if (next) {
                __syncwarp();
                int col = warp * 8 + (lane & 7);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int row = 16 * k + 4 * j + lane / 8;
                    auto src = reinterpret_cast<const uint4 *>(
                        __shfl_sync(0xffffffff, k < 2 ? lo : hi, row & 31));
                    unsigned at = base + 16 * swizzle(row, col);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(at),
                                 "l"(src + col), "r"(start + 64 + row < n ? 16 : 0));
                }
                if (k & 1) asm volatile("cp.async.commit_group;");
            }
        }
    }
    // All warps must finish reading the last tile scale before factor is reused.
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8 / W; i++) {
        int h = i * W + warp;
        if (lane == 0) factor[h] = denom[i] + expf(sink[h] - peak[i]);
    }
    __syncthreads();
    auto out = reinterpret_cast<bf *>(q);
#pragma unroll
    for (int i = 0; i < D; i++) {
        int col = 16 * (warp * D + i) + lane / 4;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int h = head + j % 2;
            out[h * 512 + col + 8 * (j / 2)] =
                __float2bfloat16(reinterpret_cast<float *>(&accum[i])[j] / factor[h]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < 1024; i += T) {
        float values[4];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 a = __bfloat1622float2(reinterpret_cast<__nv_bfloat162 *>(out)[2 * i + j]);
            if (i % 128 >= 112) a = rotate(a.x, a.y, rope[2 * (i % 16) + j], -1.f);
            values[2 * j] = a.x;
            values[2 * j + 1] = a.y;
        }
        reinterpret_cast<uint2 *>(result)[i] = quantize_four(values);
    }
}
} // namespace packed_mla

extern "C" int append_sparse_mla(cudaGraph_t graph, cudaGraphNode_t *last, const __nv_bfloat16 *query,
                                 const uint64_t *history, const float *sink, const float2 *rope,
                                 const uint64_t *pos, __nv_bfloat16 *result, int batch) {
    auto kernel = packed_mla::attention;
    auto status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, packed_mla::bytes);
    if (status != cudaSuccess) return status;
    if (!graph) {
        packed_mla::attention<<<batch, 256, packed_mla::bytes>>>(query, history, sink, rope, pos,
                                                                 result);
        return cudaGetLastError();
    }
    void *args[] = {&query, &history, &sink, &rope, &pos, &result};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void *>(kernel);
    params.gridDim = dim3(batch);
    params.blockDim = dim3(256);
    params.sharedMemBytes = packed_mla::bytes;
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

// Compute a window key once, then transfer its BF16 form to all replicas.
// The second CTA is only needed on compressed source layers.
namespace packed_mla {
__global__ void cache_keys(const uint64_t *records, const float4 *keys, const float4 *gain,
                           const float2 *rope, const float4 *compressed, int layer, int ratio,
                           int source) {
    int row = blockIdx.y, t = threadIdx.x;
    int position = int(records[row * 2 + 1]);
    auto base = reinterpret_cast<const uint64_t *>(records[2 * row]);
    bool compress = blockIdx.x != 0;
    if (compress && (position + 1) % ratio != 0) return;
    float4 v = (compress ? compressed : keys)[row * 128 + t];
    float *values = reinterpret_cast<float *>(&v);
    if (!compress) {
        __shared__ float squares[512];
#pragma unroll
        for (int j = 0; j < 4; j++)
            squares[4 * t + j] = __fmul_rn(values[j], values[j]);
        __syncthreads();
        if (t == 0) {
            float sum = 0;
#pragma unroll 32
            for (int j = 0; j < 512; j++)
                sum = __fadd_rn(sum, squares[j]);
            squares[0] = __fdiv_rn(1.f, __fsqrt_rn(sum * (1.f / 512.f) + 1.e-20f));
        }
        __syncthreads();
        float4 g = gain[t];
#pragma unroll
        for (int j = 0; j < 4; j++)
            values[j] = __bfloat162float(
                __float2bfloat16(values[j] * squares[0] * reinterpret_cast<float *>(&g)[j]));
    }
    if (t >= 112) {
        int offset = (position + (compress ? 1 - ratio : 0)) * 32 + (t - 112) * 2;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            auto z = rotate(values[2 * j], values[2 * j + 1], rope[offset + j], 1.f);
            values[2 * j] = z.x;
            values[2 * j + 1] = z.y;
        }
    }
    uint2 packed;
    if (!compress) {
        packed = quantize_four(*reinterpret_cast<float (*)[4]>(&v));
    } else {
        float peak = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (t >= 112) values[j] = __bfloat162float(__float2bfloat16(values[j]));
            peak = fmaxf(peak, fabsf(values[j]));
        }
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
        float raw = fminf(448.f, fmaxf(1.f / 512.f, __fdiv_rn(peak, 6.f)));
        float step = fmaxf(1.f / 512.f, __int_as_float((__float_as_int(raw) & 0x7f800000) - 25165824));
        float scale = nearbyintf(raw / step) * step;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float x = fminf(6.f, fmaxf(-6.f, values[j] / scale));
            float spacing = fabsf(x) < 2.f ? 0.5f : fabsf(x) < 4.f ? 1.f : 2.f;
            reinterpret_cast<bf *>(&packed)[j] =
                __float2bfloat16(nearbyintf(x / spacing) * spacing * scale);
        }
    }
    int segment = position / ratio;
    int slot = compress ? 128 + source * 32 + segment / 32768 : (position / 128) % 128;
    int offset = compress ? segment % 32768 : layer * 128 + position % 128;
#pragma unroll
    for (int r = 0; r < 8; r++) {
        auto table = base + r * 384;
        if (table[0]) reinterpret_cast<uint2 *>(table[slot])[offset * 128 + t] = packed;
    }
}
} // namespace packed_mla
extern "C" int append_cache_keys(cudaGraph_t graph, cudaGraphNode_t *last, const uint64_t *records,
                                 const float *keys, const float *gain, const float *rope,
                                 const float *compressed, int batch, int layer, int ratio, int source,
                                 int write) {
    void *args[] = {&records, &keys, &gain, &rope, &compressed, &layer, &ratio, &source};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void *>(packed_mla::cache_keys);
    params.gridDim = dim3(1 + write, batch);
    params.blockDim = dim3(128);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}
