import tilelang.language as language
from quantization import decode_float4_e2m1
from float8 import projection_float8

rows = language.dynamic("rows")
columns = language.dynamic("columns")


@language.macro
def quantized_lane(source: language.float32) -> language.float32:
    value = language.Cast("float32", language.Cast("bfloat16", source))
    maximum = language.max(language.warp_reduce_max(language.abs(value)), 0.0001)
    bits = language.reinterpret("int32", maximum * (1.0 / 448.0))
    scale = language.reinterpret("float32", (bits + 8388607) & 2139095040)
    scaled = language.min(448.0, language.max(-448.0, value / scale))
    exponent = language.reinterpret("int32", language.abs(scaled)) & 2139095040
    step = language.reinterpret("float32", language.max(exponent - 25165824, 989855744))
    return language.round(scaled / step) * step * scale


@language.prim_func
def quantize_activation(
    source: language.Tensor((columns,), "float32"),
    result: language.Tensor((columns,), "float32"),
):
    with language.Kernel(columns // 32, threads=32) as group:
        index = group * 32 + language.get_thread_binding()
        result[index] = quantized_lane(source[index])


assignments = language.dynamic("assignments")
batch = language.dynamic("batch")


def routed_projection(down):
    inputs, outputs = (2304, 5120) if down else (5120, 2304)
    stride = inputs * outputs * 17 // 32

    @language.prim_func
    def routed(
        records: language.Tensor((assignments + 1, 3), "uint64"),
        vector: language.Tensor((assignments if down else batch, inputs), "float32" if down else "bfloat16"),
        result: language.Tensor((assignments, outputs), "float32"),
        part: language.int32,
    ):
        with language.Kernel(outputs // 4, assignments, threads=128) as (block, item):
            thread = language.get_thread_binding()
            row = block * 4 + thread // 32
            lane = thread % 32
            count = language.Cast("int32", records[0, 0])
            if item < count:
                paired = language.Cast("int32", records[item + 1, 2] >> 32)
                if paired != item + 1:
                    address = records[item + 1, 0] + language.Cast("uint64", part) * stride
                    weight = language.make_tensor_from_addr(address, (outputs, inputs // 2), "uint8")
                    scale = language.make_tensor_from_addr(address + inputs * outputs // 2, (outputs, inputs // 32), "uint8")
                    sample = item if down else language.Cast("int32", records[item + 1, 1])
                    peer = paired - 1 if down else language.Cast("int32", records[language.max(1, paired), 1])
                    total = language.alloc_local((2,), "float32")
                    total[0] = 0.0
                    total[1] = 0.0
                    decoded = language.alloc_local((1,), "float32")
                    for group in language.serial(inputs // 32):
                        column = group * 32 + lane
                        decoded[0] = decode_float4_e2m1(weight[row, column // 2], lane, scale[row, group])
                        total[0] += decoded[0] * language.Cast("float32", vector[sample, column])
                        if paired > 0:
                            total[1] += decoded[0] * language.Cast("float32", vector[peer, column])
                    total[0] = language.warp_reduce_sum(total[0])
                    if paired > 0:
                        total[1] = language.warp_reduce_sum(total[1])
                    if lane == 0:
                        result[item, row] = language.Cast("float32", language.Cast("bfloat16", total[0]))
                        if paired > 0:
                            result[paired - 1, row] = language.Cast("float32", language.Cast("bfloat16", total[1]))

    return routed.with_attr("global_symbol", "routed_down" if down else "routed_input")


@language.prim_func
def gated_activation(
    gate: language.Tensor((assignments, 2304), "float32"),
    up: language.Tensor((assignments, 2304), "float32"),
    records: language.Tensor((assignments + 1, 3), "uint64"),
    result: language.Tensor((assignments, 2304), "float32"),
    shared: language.int32,
):
    with language.Kernel(9, assignments, threads=256) as (group, item):
        if shared != 0 or item < language.Cast("int32", records[0, 0]):
            column = group * 256 + language.get_thread_binding()
            coefficient = language.if_then_else(shared != 0, 1.0,
                language.reinterpret("float32", language.Cast("uint32", records[item + 1, 2])))
            value = language.min(gate[item, column], 10.0)
            activation = coefficient * (value / (1.0 + language.exp(-value))) * language.min(10.0, language.max(-10.0, up[item, column]))
            result[item, column] = quantized_lane(activation)


@language.prim_func
def reduce_experts(
    partial: language.Tensor((assignments, 5120), "float32"),
    indices: language.Tensor((batch, 6), "int32"),
    result: language.Tensor((batch, 5120), "float32"),
    shared: language.int32,
):
    with language.Kernel(20, batch, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        total = language.alloc_local((1,), "float32")
        total[0] = language.if_then_else(shared != 0, result[sample, column], 0.0)
        for index in language.unroll(6):
            item = indices[sample, index]
            if item >= 0:
                total[0] += partial[item, column]
        result[sample, column] = total[0]


@language.prim_func
def route_experts(
    logits: language.Tensor((batch, 384), "float32"),
    bias: language.Tensor((384,), "float32"),
    result: language.Tensor((batch, 6, 2), "float32"),
    scale: language.float32,
):
    with language.Kernel(batch, threads=32) as sample:
        lane = language.get_thread_binding()
        scores = language.alloc_local((12,), "float32")
        priorities = language.alloc_local((12,), "float32")
        chosen = language.alloc_local((6,), "int32")
        selected = language.alloc_local((6,), "float32")
        for group in language.unroll(12):
            expert = group * 32 + lane
            value = logits[sample, expert]
            correction = language.call_extern("float32", "log1pf", language.exp(-language.abs(value)))
            scores[group] = language.sqrt(language.max(value, 0.0) + correction)
            priority = scores[group] + bias[expert]
            invalid = language.isnan(priority) or language.isinf(priority) or language.isinf(value)
            if invalid:
                scores[group] = language.infinity("float32")
            priorities[group] = language.if_then_else(invalid, language.infinity("float32"), priority)
        for pick in language.serial(6):
            best = language.alloc_local((1,), "float32")
            best[0] = priorities[0]
            for group in language.unroll(11):
                best[0] = language.max(best[0], priorities[group + 1])
            peak = language.warp_reduce_max(best[0])
            candidate = language.alloc_local((1,), "int32")
            candidate[0] = 384
            for group in language.unroll(12):
                if priorities[group] == peak:
                    candidate[0] = language.min(candidate[0], group * 32 + lane)
            winner = language.warp_reduce_min(candidate[0])
            chosen[pick] = winner
            weight = language.alloc_local((1,), "float32")
            weight[0] = 0.0
            for group in language.unroll(12):
                if group * 32 + lane == winner:
                    weight[0] = scores[group]
                    priorities[group] = -language.infinity("float32")
            selected[pick] = language.warp_reduce_sum(weight[0])
        if lane == 0:
            ordered = language.alloc_local((6,), "float32")
            for pick in language.unroll(6):
                rank = language.alloc_local((1,), "int32")
                rank[0] = 0
                for other in language.unroll(6):
                    rank[0] += language.Cast("int32", chosen[other] < chosen[pick])
                result[sample, rank[0], 0] = language.Cast("float32", chosen[pick])
                ordered[rank[0]] = selected[pick]
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for pick in language.unroll(6):
                total[0] += ordered[pick]
            for pick in language.unroll(6):
                result[sample, pick, 1] = ordered[pick] / (total[0] + 1.0e-20) * scale


partitions = language.dynamic("partitions")


@language.prim_func
def distribute_experts(
    inputs: language.Tensor((batch, 5120), "float32"),
    endpoints: language.Tensor((batch, partitions, 2), "uint64"),
    rank: language.int32,
):
    with language.Kernel(160, batch, threads=32) as (group, sample):
        width = 160 // partitions
        channel = (rank * width + group) * 32 + language.get_thread_binding()
        value = quantized_lane(inputs[sample, channel])
        if rank == 0:
            shared = language.make_tensor_from_addr(endpoints[sample, 0, 1], (5120,), "float32")
            local = language.make_tensor_from_addr(endpoints[sample, 0, 0], (5120,), "bfloat16")
            local[channel] = language.Cast("bfloat16", value)
            shared[channel] = value
        if group < width:
            for target in language.serial(1, partitions):
                address = endpoints[sample, target, 0]
                if address != 0:
                    destination = language.make_tensor_from_addr(address, (5120,), "bfloat16")
                    destination[channel] = language.Cast("bfloat16", value)


@language.prim_func
def combine_experts(
    result: language.Tensor((batch, 5120), "float32"),
    endpoints: language.Tensor((batch, partitions, 2), "uint64"),
    rank: language.int32,
):
    with language.Kernel(160 // partitions, batch, threads=32) as (group, sample):
        channel = (rank * (160 // partitions) + group) * 32 + language.get_thread_binding()
        shared = language.make_tensor_from_addr(endpoints[sample, 0, 1], (5120,), "float32")
        total = language.alloc_local((1,), "float32")
        total[0] = shared[channel]
        for source in language.serial(1, partitions):
            address = endpoints[sample, source, 1]
            if address != 0:
                contribution = language.make_tensor_from_addr(address, (5120,), "float32")
                total[0] += contribution[channel]
        result[sample, channel] = total[0]


@language.prim_func
def dispatch_experts(
    routes: language.Tensor((batch, 6, 2), "float32"),
    addresses: language.Tensor((partitions, 45), "uint64"),
    statistics: language.Tensor((partitions, 2), "int32"),
    layer: language.int32,
    experts: language.int32,
    stride: language.int32,
):
    with language.Kernel(partitions, threads=32) as rank:
        lane = language.get_thread_binding()
        records = language.make_tensor_from_addr(addresses[rank, 40], (batch * 6 + 1, 3), "uint64")
        indices = language.make_tensor_from_addr(addresses[rank, 41], (batch * 6,), "int32")
        endpoints = language.make_tensor_from_addr(addresses[rank, 42], (batch, partitions, 2), "uint64")
        for block in language.serial(language.ceildiv(batch * partitions, 32)):
            index = block * 32 + lane
            if index < batch * partitions:
                sample = index // partitions
                target = index % partitions
                enabled = language.alloc_local((1,), "int32")
                enabled[0] = language.Cast("int32", target == 0)
                for pick in language.unroll(6):
                    if language.Cast("int32", routes[sample, pick, 0]) // experts == target:
                        enabled[0] = 1
                for side in language.unroll(2):
                    address = addresses[target, 43 + side] + language.Cast("uint64", sample) * (10240 * (side + 1))
                    endpoints[sample, target, side] = language.if_then_else(enabled[0] != 0, address, language.uint64(0))
        total = language.alloc_local((1,), "int32")
        invalid = language.alloc_local((1,), "int32")
        samples = language.alloc_local((1,), "int32")
        samples[0] = 0
        total[0] = 0
        invalid[0] = 0
        for group in language.serial(language.ceildiv(batch * 6, 32)):
            slot = group * 32 + lane
            index = language.min(slot, batch * 6 - 1)
            expert = language.Cast("int32", routes[index // 6, index % 6, 0]) - rank * experts
            coefficient = routes[index // 6, index % 6, 1]
            assigned = slot < batch * 6 and expert >= 0 and expert < experts
            previous = language.Cast("int32", routes[index // 6, language.max(0, index % 6 - 1), 0])
            first = assigned and (slot % 6 == 0 or previous < rank * experts)
            samples[0] += language.call_extern("int32", "__popc", language.Cast("uint32", language.ballot_sync(first)))
            active = language.Cast("uint32", language.ballot_sync(assigned))
            prefix = active & ((language.uint32(1) << lane) - language.uint32(1))
            item = total[0] + language.call_extern("int32", "__popc", prefix)
            matches = language.call_extern("uint32", "__match_any_sync", language.uint32(4294967295), expert) & active
            lower = (language.uint32(1) << lane) - language.uint32(1)
            second = language.call_extern("int32", "__popc", matches & lower) % 2
            later = matches & ~(lower | (language.uint32(1) << lane))
            neighbor = language.call_extern("int32", "__ffs", later)
            partner = language.call_extern("int32", "__shfl_sync", language.uint32(4294967295), item + 1, language.max(0, neighbor - 1))
            paired = language.if_then_else(second != 0, item + 1, language.if_then_else(neighbor == 0, 0, partner))
            if slot < batch * 6:
                indices[slot] = language.if_then_else(assigned, item, -1)
            if assigned:
                records[item + 1, 0] = addresses[rank, layer] + language.Cast("uint64", expert) * stride
                records[item + 1, 1] = language.Cast("uint64", slot // 6)
                records[item + 1, 2] = ((language.Cast("uint64", paired) << 32)
                                         | language.Cast("uint64", language.reinterpret("uint32", coefficient)))
            if language.isinf(coefficient) or language.isnan(coefficient):
                invalid[0] = 1
            total[0] += language.call_extern("int32", "__popc", active)
        failed = language.warp_reduce_max(invalid[0])
        if lane == 0:
            records[0, 0] = language.Cast("uint64", total[0])
            statistics[rank, 0] = language.if_then_else(failed == 0, total[0], -1)
            statistics[rank, 1] = samples[0]


expert_functions = [*[projection_float8(tile) for tile in range(1, 9)], routed_projection(False), routed_projection(True), reduce_experts, quantize_activation, gated_activation, route_experts, dispatch_experts, distribute_experts, combine_experts]


expert_launches = """
extern "C" int expert_schedule(cudaGraph_t graph, cudaGraphNode_t* dispatch, const float* logits, const float* bias, float* routes,
                              const uint64_t* addresses, int* statistics, int batch, int partitions,
                              int layer, int experts, int stride, float scale) {
    cudaGraphNode_t selection;
    void* inputs[] = {&bias, &logits, &routes, &batch, &scale};
    cudaKernelNodeParams parameters{};
    parameters.func = reinterpret_cast<void*>(route_experts_kernel);
    parameters.gridDim = dim3(batch);
    parameters.blockDim = dim3(32);
    parameters.kernelParams = inputs;
    auto status = cudaGraphAddKernelNode(&selection, graph, nullptr, 0, &parameters);
    if (status != cudaSuccess) return status;
    void* destinations[] = {&addresses, &routes, &statistics, &batch, &experts, &layer, &partitions, &stride};
    parameters.func = reinterpret_cast<void*>(dispatch_experts_kernel);
    parameters.gridDim = dim3(partitions);
    parameters.kernelParams = destinations;
    return cudaGraphAddKernelNode(dispatch, graph, &selection, 1, &parameters);
}
extern "C" int dispatch_experts(const float* routes, const uint64_t* addresses, int* statistics,
                                 int batch, int partitions, int layer, int experts, int stride) {
    dispatch_experts_kernel<<<partitions, 32>>>(addresses, routes, statistics, batch, experts, layer, partitions, stride);
    return cudaGetLastError();
}
extern "C" int route_experts(const float* logits, const float* bias, float* result, int batch, float scale) {
    route_experts_kernel<<<batch, 32>>>(bias, logits, result, batch, scale);
    return cudaGetLastError();
}
extern "C" int quantize_vector(const float* source, float* result, int columns) {
    quantize_activation_kernel<<<columns / 32, 32>>>(result, source, columns);
    return cudaGetLastError();
}
struct KernelChain {
    cudaGraph_t graph;
    cudaGraphNode_t previous;

    cudaError_t append(const void* function, dim3 grid, int threads, void** arguments, unsigned shared = 0) {
        if (!graph) return cudaLaunchKernel(function, grid, dim3(threads), arguments, shared, nullptr);
        cudaKernelNodeParams parameters{};
        parameters.func = const_cast<void*>(function);
        parameters.gridDim = grid;
        parameters.blockDim = dim3(threads);
        parameters.sharedMemBytes = shared;
        parameters.kernelParams = arguments;
        auto dependency = previous;
        return cudaGraphAddKernelNode(&previous, graph, dependency ? &dependency : nullptr, dependency ? 1 : 0, &parameters);
    }
};
extern "C" int append_quantization(KernelChain* chain, const float* source, float* result, int columns) {
    void* arguments[] = {&result, &source, &columns};
    return chain->append(reinterpret_cast<const void*>(quantize_activation_kernel), dim3(columns / 32), 32, arguments);
}
extern "C" int append_grouped(KernelChain* chain, const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, int groups, int batch, int partitions, int minimum) {
    const int stripes = rows / groups / 4;
    int row_blocks = stripes / 8;
    int column_blocks = columns / 32;
    const void* kernels[] = {""" + ", ".join(f"reinterpret_cast<const void*>(project_grouped_float8_{tile}_kernel)" for tile in range(1, 9)) + """};
    for (int start = 0; start < batch;) {
        int remaining = batch - start;
        int tile = remaining < 8 ? remaining : 8;
        unsigned shared = 0;
        const void* kernel = kernels[tile - 1];
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
        if (minimum && remaining >= minimum) {
            tile = remaining >= 32 ? 32 : remaining >= 16 ? 16 : 8;
            kernel = tile == 32 ? reinterpret_cast<const void*>(project_float8_tensor_core_32_kernel)
                   : tile == 16 ? reinterpret_cast<const void*>(project_float8_tensor_core_16_kernel)
                                : reinterpret_cast<const void*>(project_float8_tensor_core_8_kernel);
            shared = (32 + tile) * 32 * sizeof(bfloat16_t);
        }
#endif
        int blocks = remaining / tile;
        auto* destination = output + start * rows * partitions;
        auto* vector = input + start * columns * groups;
        void* arguments[] = {&destination, &scale, &vector, &weight, &blocks, &column_blocks, &groups, &partitions, &row_blocks};
        auto status = chain->append(kernel, dim3(shared ? row_blocks : stripes, blocks, groups), shared ? 64 : 128, arguments, shared);
        if (status != cudaSuccess) return status;
        start += blocks * tile;
    }
    return cudaSuccess;
}
extern "C" int project_grouped_float8(const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, int groups, int batch, int minimum) {
    KernelChain chain{};
    return append_grouped(&chain, weight, scale, input, output, rows, columns, groups, batch, 1, minimum);
}
extern "C" int project_routed(const uint64_t* records, const void* input, float* output, int part, int assignments, int batch) {
    if (part == 1) routed_down_kernel<<<dim3(1280, assignments), 128>>>(records, output, static_cast<const float*>(input), assignments, part);
    else routed_input_kernel<<<dim3(576, assignments), 128>>>(records, output, static_cast<const bfloat16_t*>(input), assignments, batch, part);
    return cudaGetLastError();
}
extern "C" int gate_expert(const float* gate, const float* up, const uint64_t* records, float* result, int assignments, int shared) {
    gated_activation_kernel<<<dim3(9, assignments), 256>>>(gate, records, result, up, assignments, shared);
    return cudaGetLastError();
}
extern "C" int sum_experts(const float* partial, const int* indices, float* result, int assignments, int batch, int shared) {
    reduce_experts_kernel<<<dim3(20, batch), 256>>>(indices, partial, result, assignments, batch, shared);
    return cudaGetLastError();
}
extern "C" int distribute_channels(cudaGraph_t graph, cudaGraphNode_t dispatch, const float* inputs,
                                   const uint64_t* endpoints, int batch, int partitions, int rank) {
    cudaGraphNode_t node;
    void* arguments[] = {&endpoints, &inputs, &batch, &partitions, &rank};
    cudaKernelNodeParams parameters{};
    parameters.func = reinterpret_cast<void*>(distribute_experts_kernel);
    parameters.gridDim = dim3(rank == 0 ? 160 : 160 / partitions, batch);
    parameters.blockDim = dim3(32);
    parameters.kernelParams = arguments;
    return cudaGraphAddKernelNode(&node, graph, &dispatch, 1, &parameters);
}
extern "C" int combine_channels(cudaGraph_t graph, const uint64_t* endpoints, float* result, int batch, int partitions, int rank) {
    cudaGraphNode_t node;
    void* arguments[] = {&endpoints, &result, &batch, &partitions, &rank};
    cudaKernelNodeParams parameters{};
    parameters.func = reinterpret_cast<void*>(combine_experts_kernel);
    parameters.gridDim = dim3(160 / partitions, batch);
    parameters.blockDim = dim3(32);
    parameters.kernelParams = arguments;
    return cudaGraphAddKernelNode(&node, graph, nullptr, 0, &parameters);
}
"""
