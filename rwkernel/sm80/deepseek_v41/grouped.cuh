#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace grouped_mxfp4 {

// Decode eight E2M1 nibbles with a shared E8M0 exponent. PRMT looks up the
// two high bytes of each float separately. The third lookup adds sign bits.
__device__ __forceinline__ void decode(unsigned packed, unsigned exponent, float (&values)[8]) {
    // E2M1 magnitudes have at most two significant bits. An E8M0
    // power of two keeps the pair exactly representable in BF16.
    const unsigned scale = max(exponent << 7, 64u) * 0x10001u;
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        unsigned codes = packed >> (4 * k);
        unsigned low = __byte_perm(0xc0800000u, 0xc0804000u, codes);
        unsigned high = __byte_perm(0x3f3f3f00u, 0x40404040u, codes)
                      | __byte_perm(0, 0x80808080u, codes >> 1);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned pair = __byte_perm(low, high, 0x5140u + 0x2222u * j);
            auto product = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&pair),
                                   *reinterpret_cast<const __nv_bfloat162*>(&scale));
            float2 f = __bfloat1622float2(product);
            values[k + 2 * j] = f.x;
            values[k + 2 * j + 1] = f.y;
        }
    }
}

template<bool Down, int Rows>
__device__ __forceinline__ void project_group(const uint64_t* records, const void* input,
                                             float* output, float* up, const int (&items)[4]) {
    constexpr int K = Down ? 2304 : 5120;
    constexpr int N = Down ? 5120 : 2304;
    constexpr int stride = N * K * 17 / 32;
    const int lane = threadIdx.x % 4;
    const int index = blockIdx.x * 32 + threadIdx.x / 4;
    const bool is_up = !Down && index >= N;
    const int row = is_up ? index - N : index;
    const auto* matrix = reinterpret_cast<const uint8_t*>(records[3 * items[0]])
                       + (Down ? stride : (is_up ? 2 * stride : 0));
    const auto* weights = reinterpret_cast<const uint32_t*>(matrix + row * (K / 2));
    const auto* scales = reinterpret_cast<const uint32_t*>(matrix + N * K / 2 + row * (K / 32));
    // Index eight activations at a time. This is one uint4 for BF16 or
    // two float4 loads for the down projection. On SM80 unsigned indexing
    // for the four-row case reduces spills without slowing smaller groups.
    using Offset = std::conditional_t<Rows == 4, unsigned, int>;
    Offset offsets[Rows];
    float sums[Rows][8] = {};
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        int sample = Down ? items[i] - 1 : int(records[3 * items[i] + 1]);
        offsets[i] = sample * (K / 8) + lane;
    }
    // Each thread keeps eight of the original 32 accumulators in registers.
    // Reuse each decoded weight across all assignments in the group.
    #pragma unroll 1
    for (int packet = 0; packet < K / 128; ++packet) {
        unsigned exponents = scales[packet];
        #pragma unroll (Rows == 4 ? 2 : 4)
        for (int j = 0; j < 4; ++j) {
            int group = packet * 4 + j;
            float values[8];
            decode(weights[4 * group + lane], (exponents >> (8 * j)) & 255, values);
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                Offset start = offsets[i] + group * 4;
                if constexpr (Down) {
                    #pragma unroll
                    for (int k = 0; k < 8; k += 4) {
                        float4 v = reinterpret_cast<const float4*>(input)[2 * start + k / 4];
                        sums[i][k]     += values[k]     * v.x;
                        sums[i][k + 1] += values[k + 1] * v.y;
                        sums[i][k + 2] += values[k + 2] * v.z;
                        sums[i][k + 3] += values[k + 3] * v.w;
                    }
                } else {
                    uint4 v = reinterpret_cast<const uint4*>(input)[start];
                    unsigned pairs[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sums[i][2 * k]     += values[2 * k]     * __uint_as_float(pairs[k] << 16);
                        sums[i][2 * k + 1] += values[2 * k + 1] * __uint_as_float(pairs[k] & 0xffff0000u);
                    }
                }
            }
        }
    }
    // Preserve the scalar warp XOR reduction order (16, 8, 4, 2, 1).
    // The first two steps cross threads, the last three stay in registers.
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        #pragma unroll
        for (int mask = 2; mask; mask >>= 1) {
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sums[i][k] += __shfl_xor_sync(0xffffffff, sums[i][k], mask);
        }
        #pragma unroll
        for (int mask = 4; mask; mask >>= 1) {
            #pragma unroll
            for (int k = 0; k < mask; ++k) sums[i][k] += sums[i][k + mask];
        }
        if (lane == 0)
            (is_up ? up : output)[(items[i] - 1) * N + row] = __bfloat162float(__float2bfloat16(sums[i][0]));
    }
}

template<bool Down>
__global__ void __launch_bounds__(128, 8) project(const uint64_t* records, const void* input,
                                              float* output, float* up) {
    // Dispatch records are one-based. Word 2 links the pair (self for a
    // follower), and word 1 holds a token index and the next pair link.
    int count = int(records[0]);
    for (int item = 1 + blockIdx.y; item <= count; item += gridDim.y) {
        int second = records[3 * item + 2] >> 32;
        if (second == item) continue;
        int items[4] = {item, second, int(records[3 * item + 1] >> 32), 0};
        if (!second) project_group<Down, 1>(records, input, output, up, items);
        else if (!items[2]) project_group<Down, 2>(records, input, output, up, items);
        else {
            items[3] = records[3 * second + 1] >> 32;
            if (!items[3]) project_group<Down, 3>(records, input, output, up, items);
            else project_group<Down, 4>(records, input, output, up, items);
        }
    }
}

}  // namespace grouped_mxfp4
