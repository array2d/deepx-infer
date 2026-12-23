// Sharded residuals are BF16 between fused stages. The first stage,
// Engram and scoring retain their native FP32 layouts.
namespace residual {
using bf = __nv_bfloat16;
constexpr int Width = 5120, Streams = 4, Channels = Width * Streams;

// Eight rows by six channels. As in TileLang, one lane accumulates every
// 32nd product before the five XOR reduction steps.
__global__ void __launch_bounds__(32, 1) project(const float* __restrict__ weights, const bf* __restrict__ hidden, float* __restrict__ coefficients) {
    int lane = threadIdx.x;
    int first = blockIdx.y * 8, out = blockIdx.x * 6;
    float sums[8][6] = {};
    #pragma unroll 4
    for (int group = 0; group < Channels/32; ++group) {
        int k = group * 32 + lane;
        float w[6];
        #pragma unroll
        for (int c = 0; c < 6; ++c) w[c] = weights[(out + c) * Channels + k];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = __bfloat162float(hidden[(first + i) * Channels + k]);
            #pragma unroll
            for (int c = 0; c < 6; ++c) sums[i][c] = fmaf(w[c], x, sums[i][c]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            float value = sums[i][c];
            #pragma unroll
            for (int step = 16; step; step >>= 1)
                value += __shfl_xor_sync(0xffffffff, value, step);
            if (!lane) coefficients[(first + i) * 24 + out + c] = value;
        }
    }
}

// Keep the original rounding points. Read all four streams before
// overwriting them when the input and output both use the packed layout.
template<bool FromPacked, bool ToPacked, bool Attention>
__global__ void expand(float* __restrict__ wide, bf* __restrict__ packed, const float* __restrict__ coefficients,
                       const void* __restrict__ update, float* __restrict__ next) {
    int row = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
    int item = row * Width + col;
    coefficients += row * 24;
    int start = row * Channels + col;
    float x[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int at = start + j * Width;
        x[j] = FromPacked ? __bfloat162float(packed[at]) : wide[at];
    }
    float u = Attention ? __bfloat162float(static_cast<const bf*>(update)[item])
                        : __bfloat162float(__float2bfloat16(static_cast<const float*>(update)[item]));
    float result = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum = __fadd_rn(sum, __fmul_rn(coefficients[8 + 4*j + i], x[j]));
        auto v = __float2bfloat16(__fadd_rn(__fmul_rn(coefficients[4+i], u), sum));
        if constexpr (ToPacked) {
            packed[start + i * Width] = v;
            result = __fadd_rn(result, __fmul_rn(__bfloat162float(v), coefficients[i]));
        } else {
            wide[start + i * Width] = __bfloat162float(v);
        }
    }
    if constexpr (ToPacked) next[item] = __bfloat162float(__float2bfloat16(result));
}

static int node(cudaGraph_t graph, cudaGraphNode_t* last, void* fn, void** args,
                dim3 grid, int threads) {
    cudaKernelNodeParams params{};
    params.func = fn;
    params.gridDim = grid;
    params.blockDim = dim3(threads);
    params.kernelParams = args;
    auto prev = *last;
    return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &params);
}

extern "C" int append_residual_mixing(cudaGraph_t graph, cudaGraphNode_t* last,
                                      const float* w, const bf* packed, float* coeff, int rows) {
    if (rows <= 0 || rows % 8) return cudaErrorInvalidValue;
    auto norms = coeff + rows * 24;
    void* rms[] = {&packed, &norms};
    cudaGraphNode_t branches[] = {*last, *last};
    auto rc = node(graph, &branches[0], reinterpret_cast<void*>(ordered_rms<true>),
                   rms, dim3(rows / 8), 32);
    if (rc) return rc;
    void* args[] = {&w, &packed, &coeff};
    rc = node(graph, &branches[1], reinterpret_cast<void*>(project), args, dim3(4, rows / 8), 32);
    if (rc) return rc;
    return cudaGraphAddEmptyNode(last, graph, branches, 2);
}

extern "C" int append_residual_expand(cudaGraph_t graph, cudaGraphNode_t* last,
                                      float* wide, bf* packed, const float* coeff,
                                      const void* update, float* next, int rows,
                                      int from_packed, int attention) {
    if (rows <= 0 || (!attention && !from_packed) || (attention && !next))
        return cudaErrorInvalidValue;
    void* args[] = {&wide, &packed, &coeff, &update, &next};
    auto fn = attention ? (from_packed ? expand<true,true,true> : expand<false,true,true>)
                        : (next ? expand<true,true,false> : expand<true,false,false>);
    return node(graph, last, reinterpret_cast<void*>(fn), args, dim3(20,rows), 256);
}
} // namespace residual
