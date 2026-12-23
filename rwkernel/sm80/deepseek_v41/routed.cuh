#include <cuda_bf16.h>

// Select the K pairs for a lane of m16n8k16. The checkpoint is kept in
// original order, so the same packed weights still work for small batches.
__device__ __forceinline__ uint2 decode_mma_pair(uint2 block, unsigned exponent, int lane) {
    unsigned n = __byte_perm(block.x, block.y, 0x40 + (lane & 3) * 0x11);
    unsigned low = __byte_perm(0xc0800000, 0xc0804000, n);
    unsigned high = __byte_perm(0x3f3f3f00, 0x40404040, n);
    high |= __byte_perm(0, 0x80808080, n >> 1);
    unsigned a = __byte_perm(low, high, 0x5140);
    unsigned b = __byte_perm(low, high, 0x7362);
    unsigned scale = max(exponent << 7, 64u) * 0x10001u;
    auto multiply = [scale](unsigned value) {
        auto pair = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&value),
                            *reinterpret_cast<const __nv_bfloat162*>(&scale));
        return *reinterpret_cast<unsigned*>(&pair);
    };
    return {multiply(a),multiply(b)};
}

__device__ __forceinline__ void prefetch_tile(unsigned base, const uint4* weights,
                                               const uint4* x[4], int k, int stride) {
    int t = threadIdx.x;
    unsigned w = base + 8192 + t * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
        "r"(w+2048), "l"(weights + ((t >> 1)+64) * stride + k * 2 + (t & 1)));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
        "r"(w), "l"(weights + (t >> 1) * stride + k * 2 + (t & 1)));
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned a = base + (t ^ ((t >> 3) & 7)) * 16 + j * 2048;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(a), "l"(x[j] + k * 8));
    }
    asm volatile("cp.async.commit_group;");
}

// Each tile has a count followed by up to 64 one-based record indices.
// A pair must be full and use the same physical expert, including replicas.
__device__ __forceinline__ bool paired_tiles(const uint64_t* records, const int* entries) {
    return entries[0] == 64 && entries[65] == 64
        && records[3 * entries[1]] == records[3 * entries[66]];
}

// Four warps compute a 128-channel by 64-token tile. Pipeline the next
// 64 columns while dequantizing the current tile in MMA registers.
template<bool Down, bool Packed = false>
__global__ void __launch_bounds__(128) expert_mma64(
        void* dst, const uint64_t* records, const int* tiles,
        const uint4* vec, int offset, int pair_full) {
    constexpr int K = Down ? 2304 : 5120;
    constexpr int N = Down ? 5120 : 2304;
    extern __shared__ __align__(16) unsigned char expert_smem[];
    unsigned base = __cvta_generic_to_shared(expert_smem);
    int t = threadIdx.x, lane = t & 31;
    int local_row = (t >> 5) * 16 + (lane >> 2);
    for (int g = blockIdx.y; g < int(records[1]); g += gridDim.y) {
        // Skip both members of each pair handled by expert_mma128.
        if (pair_full && (g | 1) < int(records[1])
            && paired_tiles(records, tiles + (g & ~1) * 65)) continue;
        auto entries = tiles + g * 65;
        int count = entries[0];
        auto raw = reinterpret_cast<const uint8_t*>(records[3 * entries[1]] + offset);
        auto w = reinterpret_cast<const uint4*>(raw + blockIdx.x * 128 * (K/2));
        auto scales = raw + (K*N/2) + (blockIdx.x * 128 + local_row) * (K/32);
        const uint4* x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int entry = entries[min(1 + (t >> 3) + 16 * i, count)];
            int token = Down ? entry - 1 : int(records[entry * 3 + 1]);
            x[i] = vec + token * (K/8) + (t & 7);
        }
        float sum[2][8][4] = {};
        prefetch_tile(base, w, x, 0, K/32);
        #pragma unroll 1
        for (int k = 0; k < K/64; ++k) {
            unsigned s0 = reinterpret_cast<const uint16_t*>(scales)[k];
            unsigned s1 = reinterpret_cast<const uint16_t*>(scales + 8*(K/32))[k];
            unsigned s2 = reinterpret_cast<const uint16_t*>(scales + 64*(K/32))[k];
            unsigned s3 = reinterpret_cast<const uint16_t*>(scales + 72*(K/32))[k];
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            int page = (k & 1) * 12288;
            if (k+1 < K/64) prefetch_tile(base + 12288 - page, w, x, k+1, K/32);
            auto packed = reinterpret_cast<const uint2*>(expert_smem + page + 8192);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 a = decode_mma_pair(packed[local_row*4+j], (s0 >> (j/2*8)) & 255, lane);
                uint2 b = decode_mma_pair(packed[(local_row+8)*4+j], (s1 >> (j/2*8)) & 255, lane);
                uint2 c = decode_mma_pair(packed[(local_row+64)*4+j], (s2 >> (j/2*8)) & 255, lane);
                uint2 d = decode_mma_pair(packed[(local_row+72)*4+j], (s3 >> (j/2*8)) & 255, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned x0, x1, x2, x3;
                    unsigned ptr = base + page + (i*16 + (lane & 7) + (lane/16)*8)*128
                                   + ((j*2 + ((lane/8)&1)) ^ (lane&7))*16;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(ptr));
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float* v = sum[0][2*i+h];
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                          : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                          : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(h?x2:x0), "r"(h?x3:x1));
                        v = sum[1][2*i+h];
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                          : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                          : "r"(c.x), "r"(d.x), "r"(c.y), "r"(d.y), "r"(h?x2:x0), "r"(h?x3:x1));
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int sample = 8*j + 2*(lane&3) + i;
                if (sample < count) {
                    int pos = (entries[1+sample] - 1)*N + blockIdx.x*128 + local_row;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        #pragma unroll
                        for(int panel=0;panel<2;panel++){
                        int target=pos+64*panel;
                        auto value = __float2bfloat16(sum[panel][j][2*h+i]);
                        if constexpr (Packed)
                            static_cast<__nv_bfloat16*>(dst)[target+8*h+(entries[1+sample]-1)*N] = value;
                        else if (Down) static_cast<float*>(dst)[target+8*h] = __bfloat162float(value);
                        else static_cast<__nv_bfloat16*>(dst)[target+8*h] = value;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void prefetch_paired_tile(unsigned base, const uint4* weights,
                                               const uint4* x[4], int k, int stride) {
    int t = threadIdx.x;
    unsigned w = base + 16384 + (t ^ ((t >> 3) & 1)) * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
        "r"(w), "l"(weights + (t >> 1) * stride + k * 2 + (t & 1)));
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned a = base + (t ^ ((t >> 3) & 7)) * 16 + j * 4096;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(a), "l"(x[j] + k * 8));
    }
    asm volatile("cp.async.commit_group;");
}

// Eight warps each own 16 output channels. Reuse each decoded fragment
// across 128 assignments. The two input lists stay in dispatch order,
// with a count word before each list. No combined list is materialized.
template<bool Down, bool Packed = false>
__global__ void __launch_bounds__(256, 2) expert_mma128(
        void* dst, const uint64_t* records, const int* tiles,
        const uint4* vec, int offset) {
    constexpr int K = Down ? 2304 : 5120;
    constexpr int N = Down ? 5120 : 2304;
    extern __shared__ __align__(16) unsigned char expert_smem[];
    unsigned base = __cvta_generic_to_shared(expert_smem);
    int t = threadIdx.x, lane = t & 31;
    int local_row = (t >> 5) * 16 + (lane >> 2);
    for (int g = 2 * blockIdx.y; g + 1 < int(records[1]); g += 2 * gridDim.y) {
        auto entries = tiles + g * 65;
        if (!paired_tiles(records, entries)) continue;
        auto raw = reinterpret_cast<const uint8_t*>(records[3 * entries[1]] + offset);
        auto w = reinterpret_cast<const uint4*>(raw + blockIdx.x * 128 * (K/2));
        auto scales = raw + (K*N/2) + (blockIdx.x * 128 + local_row) * (K/32);
        const uint4* x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int entry = entries[1 + (t >> 3) + 32 * i + i / 2];
            int token = Down ? entry - 1 : int(records[entry * 3 + 1]);
            x[i] = vec + token * (K/8) + (t & 7);
        }
        float sum[16][4] = {};
        prefetch_paired_tile(base, w, x, 0, K/32);
        #pragma unroll 1
        for (int k = 0; k < K/64; ++k) {
            unsigned s0 = reinterpret_cast<const uint16_t*>(scales)[k];
            unsigned s1 = reinterpret_cast<const uint16_t*>(scales + 8*(K/32))[k];
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            int page = (k & 1) * 20480;
            if (k+1 < K/64) prefetch_paired_tile(base + 20480 - page, w, x, k+1, K/32);
            auto packed = reinterpret_cast<const uint2*>(expert_smem + page + 16384);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Undo the shared-memory swizzle used by prefetch_paired_tile.
                int col = j ^ ((local_row >> 2) & 1) * 2;
                uint2 a = decode_mma_pair(packed[local_row*4+col], (s0 >> (j/2*8)) & 255, lane);
                uint2 b = decode_mma_pair(packed[(local_row+8)*4+col], (s1 >> (j/2*8)) & 255, lane);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned x0, x1, x2, x3;
                    unsigned ptr = base + page + (i*16 + (lane & 7) + (lane/16)*8)*128
                                   + ((j*2 + ((lane/8)&1)) ^ (lane&7))*16;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(ptr));
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float* v = sum[2*i+h];
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                          : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                          : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(h?x2:x0), "r"(h?x3:x1));
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int sample = 8*j + 2*(lane&3) + i;
                int row = entries[1 + sample + sample / 64] - 1;
                int pos = row * (Packed ? 2*N : N) + blockIdx.x*128 + local_row;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    auto value = __float2bfloat16(sum[j][2*h+i]);
                    if constexpr (Down && !Packed)
                        static_cast<float*>(dst)[pos+8*h] = __bfloat162float(value);
                    else
                        static_cast<__nv_bfloat16*>(dst)[pos+8*h] = value;
                }
            }
        }
        __syncthreads();
    }
}

template<bool Down, bool Packed = false>
static int project_mma_tiles(void* dst, const uint64_t* records, const int* tiles,
                             const uint16_t* input, int offset, int assignments) {
    constexpr int blocks = (Down ? 5120 : 2304) / 128;
    // Smaller batches rarely fill adjacent tiles. Avoid a second launch there.
    int pair_full = assignments == 16384 * 6;
    auto vec = reinterpret_cast<const uint4*>(input);
    if (pair_full) {
        int status = submit(expert_mma128<Down, Packed>, dim3(blocks, 128), 256,
                            2 * (16384 + 4096), dst, records, tiles, vec, offset);
        if (status) return status;
    }
    return submit(expert_mma64<Down, Packed>, dim3(blocks, 192), 128,
                  2 * (8192 + 4096), dst, records, tiles, vec, offset, pair_full);
}

// The dispatch metadata reserves a full FP32 row per expert. Only its
// leading half is needed for the BF16 down projection. Accumulate in FP32
// with the original logical-rank boundaries, even for relocated experts.
__global__ void combine_bf16_rows(const uint64_t* outputs, float4* y, int rank) {
    int row = blockIdx.x;
    int col = (rank + blockIdx.y) * 160 + threadIdx.x;
    auto table = outputs + row * 7;
    float4 x = reinterpret_cast<const float4*>(table[0])[col];
    float partial[4] = {x.x,x.y,x.z,x.w};
    float accum[4] = {};
    unsigned previous = 0;
    #pragma unroll
    for (int i = 1; i <= 6; ++i) {
        uint64_t address = table[i];
        unsigned logical = address & 7;
        uint2 packed = reinterpret_cast<const uint2*>(address - logical)[col];
        auto lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&packed.x));
        auto hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&packed.y));
        float p[4] = {lo.x, lo.y, hi.x, hi.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (logical != previous) {
                accum[j] += partial[j];
                partial[j] = 0.f;
            }
            partial[j] += p[j];
        }
        previous = logical;
    }
    y[row * 1280 + col] = make_float4(accum[0]+partial[0],accum[1]+partial[1],
                                       accum[2]+partial[2],accum[3]+partial[3]);
}
