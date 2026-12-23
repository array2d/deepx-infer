// Eight-way, row-sharded prefill. Reuse the idle primary input buffer for
// counters and per-route ordinals. No second set of activations is needed.
namespace sharded_dispatch {
constexpr int Experts = 384, Ranks = 8, Picks = 6;
struct Destinations {
    uint64_t records, indices, endpoints, input, sum, partial;
};
struct Workspace {
    int count[Ranks][Experts], samples[Ranks], invalid;
    int2 start[Ranks][Experts];
};
struct Schedule {
    Destinations dst[Ranks];
    const float2* routes;
    const uint64_t* placement;
    uint64_t* outputs;
    int* statistics;
    Workspace* scratch;
    int rows;
};
__device__ __forceinline__ int* ordinals(Workspace* w) {
    return reinterpret_cast<int*>(w + 1);
}
__device__ __forceinline__ uint64_t physical(const Schedule& s, int expert, int slot) {
    return s.placement[expert * 8 + ((slot / 32) & 7)];
}
__global__ void reset(Schedule s) {
    int rank = blockIdx.x, expert = threadIdx.x;
    s.scratch->count[rank][expert] = 0;
    if (!expert) s.scratch->samples[rank] = 0;
    if (!expert && !rank) s.scratch->invalid = 0;
}
__global__ void count(Schedule s) {
    int row = blockIdx.x * 128 + threadIdx.x;
    int mask = 0;
    auto w = s.scratch;
    #pragma unroll
    for (int p = 0; p < Picks; ++p) {
        int slot = row * Picks + p;
        auto r = s.routes[slot];
        int expert = int(r.x);
        int rank = physical(s, expert, slot) & 7;
        if (!isfinite(r.y)) atomicExch(&w->invalid, 1);
        ordinals(w)[slot] = atomicAdd(&w->count[rank][expert], 1);
        mask |= 1 << rank;
    }
    int rows_per_rank = s.rows / Ranks;
    auto d = s.dst[row / rows_per_rank];
    s.outputs[row * 7] = d.sum + uint64_t(row % rows_per_rank) * 20480;
    // Each token owner scatters a BF16 row exactly once per selected rank.
    // The shared expert reads its own local input, even on rank zero.
    auto endpoints = reinterpret_cast<uint64_t*>(d.endpoints) + row * 16;
    #pragma unroll
    for (int rank = 0; rank < Ranks; ++rank) {
        bool used = mask & (1 << rank);
        unsigned votes = __ballot_sync(0xffffffff, used);
        if ((threadIdx.x & 31) == rank) atomicAdd(&w->samples[rank], __popc(votes));
        endpoints[2 * rank] = used ? s.dst[rank].input + uint64_t(row) * 10240 : 0;
    }
}
__global__ void scan(Schedule s) {
    int rank = blockIdx.x, expert = threadIdx.x;
    int lane = expert & 31, warp = expert / 32;
    auto w = s.scratch;
    int n = w->count[rank][expert], tiles = (n + 63) / 64;
    int rows = n, blocks = tiles;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int a = __shfl_up_sync(0xffffffff, rows, step);
        int b = __shfl_up_sync(0xffffffff, blocks, step);
        if (lane >= step) { rows += a; blocks += b; }
    }
    __shared__ int2 totals[12];
    if (lane == 31) totals[warp] = make_int2(rows, blocks);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        if (i < warp) { rows += totals[i].x; blocks += totals[i].y; }
    }
    w->start[rank][expert] = make_int2(rows - n, blocks - tiles);
    if (expert == Experts - 1) {
        auto rec = reinterpret_cast<uint64_t*>(s.dst[rank].records);
        rec[0] = rows;
        rec[1] = blocks;
        s.statistics[2 * rank] = w->invalid ? -1 : rows;
        s.statistics[2 * rank + 1] = w->samples[rank];
    }
}
__global__ void emit(Schedule s) {
    int slot = blockIdx.x * 256 + threadIdx.x;
    float2 r = s.routes[slot];
    int expert = int(r.x);
    uint64_t address = physical(s, expert, slot);
    int rank = address & 7;
    auto w = s.scratch;
    auto start = w->start[rank][expert];
    int k = ordinals(w)[slot];
    int item = start.x + k;
    auto d = s.dst[rank];
    auto records = reinterpret_cast<uint64_t*>(d.records);
    auto tiles = reinterpret_cast<int*>(records + (s.rows * Picks + 1) * 3);
    auto tile = tiles + (start.y + k / 64) * 65;
    if (k % 64 == 0) tile[0] = min(64, w->count[rank][expert] - k);
    tile[1 + k % 64] = item + 1;
    records[(item + 1) * 3] = address - rank;
    records[(item + 1) * 3 + 1] = slot / Picks;
    records[(item + 1) * 3 + 2] = __float_as_uint(r.y);
    // Atomics choose storage order only. Preserve logical expert order for
    // the FP32 sum, including when a replica serves this stripe.
    s.outputs[slot / Picks * 7 + 1 + slot % Picks] =
        d.partial + uint64_t(item) * 20480 + expert / 48;
}
} // namespace sharded_dispatch

extern "C" int append_sharded_dispatch(cudaGraph_t graph, cudaGraphNode_t* last,
        const float2* routes, const uint64_t* destinations, int* statistics,
        const uint64_t* placement, uint64_t* outputs, void* scratch, int rows) {
    using namespace sharded_dispatch;
    if (rows < 4096 || rows % 128 != 0) return cudaErrorInvalidValue;
    static_assert(sizeof(Workspace) + 4096 * Picks * sizeof(int) <= 4096 * Experts * sizeof(float));
    static_assert(sizeof(Destinations) == 6 * sizeof(uint64_t));
    Schedule s = {{}, routes, placement, outputs, statistics, static_cast<Workspace*>(scratch), rows};
    for (int i = 0; i < Ranks; ++i) {
        auto a = destinations + i * 6;
        s.dst[i] = {a[0],a[1],a[2],a[3],a[4],a[5]};
    }
    void* args[] = {&s};
    auto add = [&](void* fn, int grid, int threads) {
        cudaKernelNodeParams p{};
        p.func = fn;
        p.gridDim = dim3(grid);
        p.blockDim = dim3(threads);
        p.kernelParams = args;
        auto prev = *last;
        return cudaGraphAddKernelNode(last, graph, prev ? &prev : nullptr, prev ? 1 : 0, &p);
    };
    auto rc = add(reinterpret_cast<void*>(reset), Ranks, Experts);
    if (rc == cudaSuccess) rc = add(reinterpret_cast<void*>(count), rows / 128, 128);
    if (rc == cudaSuccess) rc = add(reinterpret_cast<void*>(scan), Ranks, Experts);
    if (rc == cudaSuccess) rc = add(reinterpret_cast<void*>(emit), rows * Picks / 256, 256);
    return rc;
}
