#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

// Unconstrained sampling at temperature 1. Each thread owns a strided
// subset of the vocabulary. All local winners above the largest runner-up
// form an exact prefix of the global order, including the token-id tie break.
// Rows not resolved by that prefix use the ordinary full sort with the same draw.
namespace prefix_sampling {
constexpr int threads = 512;
struct Draws { double values[64]; };
using Key = unsigned long long;
using Sort = cub::BlockRadixSort<Key, threads, 1>;
using Reduce = cub::BlockReduce<Key, threads>;
using Sum = cub::BlockReduce<double, threads>;
using Scan = cub::BlockScan<double, threads>;

__device__ __forceinline__ Key order(float value, unsigned token) {
    unsigned bits = __float_as_uint(value);
    unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    return (Key(ordered) << 32) | ~token;
}

__global__ void draw(const float* logits, int vocabulary, Draws random, unsigned* result) {
    __shared__ union {
        Sort::TempStorage sort;
        Reduce::TempStorage reduce;
        Sum::TempStorage sum;
        Scan::TempStorage scan;
    } storage;
    __shared__ Key excluded;
    __shared__ float peak;
    __shared__ double total;
    int lane = threadIdx.x;
    int row = blockIdx.x;
    logits += row * vocabulary;
    Key first = 0, second = 0;
    bool invalid = false;
    for (int i = lane; i < vocabulary; i += threads) {
        float score = logits[i];
        invalid |= !isfinite(score);
        Key key = order(score, i);
        second = max(second, min(first, key));
        first = max(first, key);
    }
    if (__syncthreads_or(invalid)) {
        if (lane == 0) result[row] = vocabulary;
        return;
    }
    Key cutoff = Reduce(storage.reduce).Reduce(second, cub::Max());
    if (lane == 0) excluded = cutoff;
    __syncthreads();
    Key keys[1] = {first};
    Sort(storage.sort).SortDescending(keys);
    unsigned token = ~unsigned(keys[0]);
    if (lane == 0) peak = logits[token];
    __syncthreads();

    // The denominator includes every logit, even when the prefix is short.
    // Keep the reference sampler's float subtraction and double CDF.
    double partial = 0;
    for (int i = lane; i < vocabulary; i += threads)
        partial += exp(double(logits[i] - peak));
    double mass = Sum(storage.sum).Sum(partial);
    if (lane == 0) total = mass;
    __syncthreads();
    double weight = keys[0] > excluded ? exp(double(logits[token] - peak)) : 0.;
    double lower;
    Scan(storage.scan).ExclusiveSum(weight, lower);
    double target = random.values[row] * total;
    // For <= 2^20 positive summands, 1e-9 of total dominates double
    // summation error in both orders. Defer near-boundary cases to CUB.
    double guard = 1.e-9 * total;
    bool selected = target > lower + guard && target < lower + weight - guard;
    if (!__syncthreads_or(selected)) {
        if (lane == 0) result[row] = vocabulary;
    } else if (selected) {
        result[row] = token;
    }
}
} // namespace prefix_sampling

extern "C" int sample_prefix(const float* logits, int vocabulary, const double* uniforms,
                             int rows, unsigned* result) {
    using namespace prefix_sampling;
    if (rows < 1 || rows > 64 || vocabulary < threads || vocabulary > (1 << 20))
        return cudaErrorInvalidValue;
    void* args[] = {&logits, &vocabulary, const_cast<double*>(uniforms), &result};
    return cudaLaunchKernel(reinterpret_cast<const void*>(draw), dim3(rows), dim3(threads),
                            args, 0, nullptr);
}
