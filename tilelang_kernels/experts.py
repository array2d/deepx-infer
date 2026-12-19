import tilelang.language as language
from quantization import decode_float4_e2m1

rows = language.dynamic("rows")
columns = language.dynamic("columns")


def projection_float8(tile):
    blocks = language.dynamic("blocks")
    groups = language.dynamic("groups")

    @language.prim_func
    def quantized(
        vector: language.Tensor((blocks, tile, groups, columns), "float32"),
        result: language.Tensor((blocks, tile, rows), "float32"),
        weight: language.Tensor((rows, columns), "uint8"),
        scale: language.Tensor((rows // 32, columns // 32), "uint8"),
    ):
        with language.Kernel(rows, blocks, threads=32) as (row, block):
            lane = language.get_thread_binding()
            partition = language.truncdiv(row, language.truncdiv(rows, groups))
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for group in language.unroll(columns // 32, annotations={"pragma_unroll_factor": 8}):
                column = group * 32 + lane
                code = language.Cast("int32", weight[row, column])
                magnitude = code & 127
                value = language.if_then_else(magnitude < 8, language.Cast("float32", magnitude) / 512.0, language.reinterpret("float32", (magnitude + 960) << 20))
                decoded_weight = language.if_then_else(code < 128, value, -value)
                exponent = language.Cast("int32", scale[row // 32, group])
                factor = language.reinterpret("float32", language.max(exponent << 23, 4194304))
                for index in language.unroll(tile):
                    total[index] += decoded_weight * factor * vector[block, index, partition, column]
            for index in language.unroll(tile):
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0:
                    result[block, index, row] = language.Cast("float32", language.Cast("bfloat16", total[index]))

    return quantized.with_attr("global_symbol", f"project_grouped_float8_{tile}")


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


@language.prim_func
def quantize_peer(
    source: language.Tensor((batch, 5120), "float32"),
    indices: language.Tensor((batch, 6), "int32"),
    result: language.Tensor((batch, 5120), "float32"),
):
    with language.Kernel(160, batch, threads=32) as (group, sample):
        active = language.alloc_local((1,), "int32")
        active[0] = -1
        for pick in language.unroll(6):
            active[0] = language.max(active[0], indices[sample, pick])
        if active[0] >= 0:
            channel = group * 32 + language.get_thread_binding()
            result[sample, channel] = quantized_lane(source[sample, channel])


def routed_projection(down):
    inputs, outputs = (2304, 5120) if down else (5120, 2304)
    stride = inputs * outputs * 17 // 32

    @language.prim_func
    def routed(
        records: language.Tensor((assignments + 1, 3), "uint64"),
        vector: language.Tensor((batch, inputs), "float32"),
        result: language.Tensor((assignments, outputs), "float32"),
        part: language.int32,
    ):
        with language.Kernel(outputs, threads=32) as row:
            lane = language.get_thread_binding()
            for item in language.serial(language.Cast("int32", records[0, 0])):
                address = records[item + 1, 0] + language.Cast("uint64", part) * stride
                weight = language.make_tensor_from_addr(address, (outputs, inputs // 2), "uint8")
                scale = language.make_tensor_from_addr(address + inputs * outputs // 2, (outputs, inputs // 32), "uint8")
                sample = item if down else language.Cast("int32", records[item + 1, 1])
                total = language.alloc_local((1,), "float32")
                total[0] = 0.0
                for group in language.unroll(inputs // 32, annotations={"pragma_unroll_factor": 8}):
                    column = group * 32 + lane
                    value = decode_float4_e2m1(weight[row, column // 2], lane, scale[row, group])
                    total[0] += value * vector[sample, column]
                total[0] = language.warp_reduce_sum(total[0])
                if lane == 0:
                    result[item, row] = language.Cast("float32", language.Cast("bfloat16", total[0]))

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
def accumulate(
    partial: language.Tensor((batch, 5120), "float32"),
    result: language.Tensor((batch, 5120), "float32"),
    routes: language.Tensor((batch, 6, 2), "float32"),
    first: language.int32,
    limit: language.int32,
):
    with language.Kernel(20, batch, threads=256) as (group, sample):
        active = language.alloc_local((1,), "int32")
        active[0] = 0
        for pick in language.unroll(6):
            expert = language.Cast("int32", routes[sample, pick, 0])
            if expert >= first and expert < limit:
                active[0] = 1
        if active[0] != 0:
            column = group * 256 + language.get_thread_binding()
            result[sample, column] += partial[sample, column]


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
def dispatch_experts(
    routes: language.Tensor((batch, 6, 2), "float32"),
    addresses: language.Tensor((partitions, 42), "uint64"),
    statistics: language.Tensor((partitions, 2), "int32"),
    layer: language.int32,
    experts: language.int32,
    stride: language.int32,
):
    with language.Kernel(partitions, threads=32) as rank:
        lane = language.get_thread_binding()
        records = language.make_tensor_from_addr(addresses[rank, 40], (batch * 6 + 1, 3), "uint64")
        indices = language.make_tensor_from_addr(addresses[rank, 41], (batch * 6,), "int32")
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
            if slot < batch * 6:
                indices[slot] = language.if_then_else(assigned, item, -1)
            if assigned:
                records[item + 1, 0] = addresses[rank, layer] + language.Cast("uint64", expert) * stride
                records[item + 1, 1] = language.Cast("uint64", slot // 6)
                records[item + 1, 2] = language.Cast("uint64", language.reinterpret("uint32", coefficient))
            if language.isinf(coefficient) or language.isnan(coefficient):
                invalid[0] = 1
            total[0] += language.call_extern("int32", "__popc", active)
        failed = language.warp_reduce_max(invalid[0])
        if lane == 0:
            records[0, 0] = language.Cast("uint64", total[0])
            statistics[rank, 0] = language.if_then_else(failed == 0, total[0], -1)
            statistics[rank, 1] = samples[0]


expert_functions = [*[projection_float8(tile) for tile in (1, 2, 4)], routed_projection(False), routed_projection(True), reduce_experts, quantize_activation, quantize_peer, gated_activation, accumulate, route_experts, dispatch_experts]


expert_launches = """
extern "C" int expert_schedule(cudaGraph_t graph, const float* logits, const float* bias, float* routes,
                              const uint64_t* addresses, int* statistics, int batch, int partitions,
                              int layer, int experts, int stride, float scale) {
    cudaGraphNode_t selection, dispatch;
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
    return cudaGraphAddKernelNode(&dispatch, graph, &selection, 1, &parameters);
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
extern "C" int project_grouped(const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, int groups, int batch) {
    if (batch >= 4) project_grouped_float8_4_kernel<<<dim3(rows, batch / 4), 32>>>(output, scale, input, weight, batch / 4, columns, groups, rows);
    int first = batch / 4 * 4;
    if (batch & 2) project_grouped_float8_2_kernel<<<rows, 32>>>(output + first * rows, scale, input + first * columns * groups, weight, 1, columns, groups, rows);
    if (batch & 1) project_grouped_float8_1_kernel<<<rows, 32>>>(output + (batch - 1) * rows, scale, input + (batch - 1) * columns * groups, weight, 1, columns, groups, rows);
    return cudaGetLastError();
}
extern "C" int project_routed(const uint64_t* records, const float* input, float* output, int part, int assignments, int batch) {
    if (part == 1) routed_down_kernel<<<5120, 32>>>(records, output, input, assignments, batch, part);
    else routed_input_kernel<<<2304, 32>>>(records, output, input, assignments, batch, part);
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
extern "C" int quantize_peer_input(const float* source, const int* indices, float* result, int batch) {
    quantize_peer_kernel<<<dim3(160, batch), 32>>>(indices, result, source, batch);
    return cudaGetLastError();
}
extern "C" int add_vector(const float* partial, float* result, const float* routes, int batch, int first, int limit) {
    accumulate_kernel<<<dim3(20, batch), 256>>>(partial, result, routes, batch, first, limit);
    return cudaGetLastError();
}
"""
