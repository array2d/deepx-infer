import tilelang.language as language
from rwkernel.common.quantization import decode_float4_e2m1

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


routed_blocks = 32
down_channels = 2
assignments = language.dynamic("assignments")
batch = language.dynamic("batch")


def routed_projection(down):
    inputs, outputs = (2304, 5120) if down else (5120, 2304)
    stride = inputs * outputs * 17 // 32
    scale_offset = inputs * outputs // 2
    channels = down_channels if down else 1
    second_offset = 0 if down else 2 * stride

    @language.macro
    def accumulate(weight, scales, other_weight, other_scales, vector, row, other_row, lane, sample, peer, third, fourth, count, total):
        for packet in language.unroll(inputs // 256, annotations={"pragma_unroll_factor": 1}):
            first_exponents = scales[row, packet]
            second_exponents = other_scales[other_row, packet]
            for position in language.unroll(8, annotations={"pragma_unroll_factor": 4} if count == 4 else None):
                column = (packet * 8 + position) * 32 + lane
                first_exponent = language.Cast("uint8", first_exponents >> (position * 8))
                second_exponent = language.Cast("uint8", second_exponents >> (position * 8))
                first_value = decode_float4_e2m1(weight[row, column // 2], lane, first_exponent)
                second_value = decode_float4_e2m1(other_weight[other_row, column // 2], lane, second_exponent)
                value = language.Cast("float32", vector[sample, column])
                total[0, 0] += first_value * value
                total[1, 0] += second_value * value
                if count >= 2:
                    other = language.Cast("float32", vector[peer, column])
                    total[0, 1] += first_value * other
                    total[1, 1] += second_value * other
                if count == 4:
                    left = language.Cast("float32", vector[third, column])
                    right = language.Cast("float32", vector[fourth, column])
                    total[0, 2] += first_value * left
                    total[1, 2] += second_value * left
                    total[0, 3] += first_value * right
                    total[1, 3] += second_value * right

    @language.macro
    def project(records, vector, first_output, second_output, block, first):
        thread = language.get_thread_binding()
        row = (block * 4 + thread // 32) * channels
        other_row = row + channels - 1
        lane = thread % 32
        count = language.Cast("int32", records[0, 0])
        for item in language.serial(first, count, routed_blocks):
            language.assume(item < assignments)
            paired = language.Cast("int32", records[item + 1, 2] >> 32)
            language.assume(paired <= assignments)
            if paired != item + 1:
                address = records[item + 1, 0] + language.uint64(stride if down else 0)
                second_address = address + language.uint64(second_offset)
                weight = language.make_tensor_from_addr(address, (outputs, inputs // 2), "uint8")
                scales = language.make_tensor_from_addr(address + scale_offset, (outputs, inputs // 256), "uint64")
                other_weight = language.make_tensor_from_addr(second_address, (outputs, inputs // 2), "uint8")
                other_scales = language.make_tensor_from_addr(second_address + scale_offset, (outputs, inputs // 256), "uint64")
                partner = language.max(1, paired)
                sample = item if down else language.Cast("int32", records[item + 1, 1])
                peer = paired - 1 if down else language.Cast("int32", records[partner, 1])
                if not down:
                    language.assume(0 <= sample and sample < batch)
                    language.assume(0 <= peer and peer < batch)
                total = language.alloc_local((2, 4), "float32")
                language.clear(total)
                if records[item + 1, 1] >> 32 != 0:
                    left = language.Cast("int32", records[item + 1, 1] >> 32) - 1
                    right = language.Cast("int32", records[partner, 1] >> 32) - 1
                    language.assume(0 <= left and left < assignments)
                    language.assume(0 <= right and right < assignments)
                    third = left if down else language.Cast("int32", records[left + 1, 1])
                    fourth = right if down else language.Cast("int32", records[right + 1, 1])
                    if not down:
                        language.assume(0 <= third and third < batch)
                        language.assume(0 <= fourth and fourth < batch)
                    accumulate(weight, scales, other_weight, other_scales, vector, row, other_row, lane, sample, peer, third, fourth, 4, total)
                    for index in language.unroll(2):
                        total[index, 2] = language.warp_reduce_sum(total[index, 2])
                        total[index, 3] = language.warp_reduce_sum(total[index, 3])
                    if lane == 0:
                        first_output[left, row] = language.Cast("float32", language.Cast("bfloat16", total[0, 2]))
                        second_output[left, other_row] = language.Cast("float32", language.Cast("bfloat16", total[1, 2]))
                        first_output[right, row] = language.Cast("float32", language.Cast("bfloat16", total[0, 3]))
                        second_output[right, other_row] = language.Cast("float32", language.Cast("bfloat16", total[1, 3]))
                elif paired > 0:
                    accumulate(weight, scales, other_weight, other_scales, vector, row, other_row, lane, sample, peer, 0, 0, 2, total)
                else:
                    accumulate(weight, scales, other_weight, other_scales, vector, row, other_row, lane, sample, peer, 0, 0, 1, total)
                for index in language.unroll(2):
                    total[index, 0] = language.warp_reduce_sum(total[index, 0])
                    if paired > 0:
                        total[index, 1] = language.warp_reduce_sum(total[index, 1])
                if lane == 0:
                    first_output[item, row] = language.Cast("float32", language.Cast("bfloat16", total[0, 0]))
                    second_output[item, other_row] = language.Cast("float32", language.Cast("bfloat16", total[1, 0]))
                    if paired > 0:
                        first_output[paired - 1, row] = language.Cast("float32", language.Cast("bfloat16", total[0, 1]))
                        second_output[paired - 1, other_row] = language.Cast("float32", language.Cast("bfloat16", total[1, 1]))

    if down:
        @language.prim_func
        def routed_down(
            records: language.Tensor((assignments + 1, 3), "uint64"),
            vector: language.Tensor((assignments, inputs), "float32"),
            result: language.Tensor((assignments, outputs), "float32"),
        ):
            with language.Kernel(outputs // (4 * channels), language.min(assignments, routed_blocks), threads=128) as (block, first):
                project(records, vector, result, result, block, first)
        return routed_down

    @language.prim_func
    def routed_gate_up(
        records: language.Tensor((assignments + 1, 3), "uint64"),
        vector: language.Tensor((batch, inputs), "bfloat16"),
        gate: language.Tensor((assignments, outputs), "float32"),
        up: language.Tensor((assignments, outputs), "float32"),
    ):
        with language.Kernel(outputs // 4, language.min(assignments, routed_blocks), threads=128) as (block, first):
            project(records, vector, gate, up, block, first)
    return routed_gate_up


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


def routing(count_experts, active_experts, symbol):
    groups = count_experts // 32

    @language.prim_func
    def route_experts(
        logits: language.Tensor((batch, count_experts), "float32"),
        bias: language.Tensor((count_experts,), "float32"),
        result: language.Tensor((batch, active_experts, 2), "float32"),
        scale: language.float32,
    ):
        with language.Kernel(batch, threads=count_experts) as sample:
            expert = language.get_thread_binding()
            scores = language.alloc_shared((count_experts,), "float32")
            biased = language.alloc_shared((count_experts,), "float32")
            ordered = language.alloc_shared((active_experts,), "float32")
            value = logits[sample, expert]
            correction = language.call_extern("float32", "log1pf", language.exp(-language.abs(value)))
            score = language.sqrt(language.max(value, 0.0) + correction)
            priority = score + bias[expert]
            invalid = language.isnan(priority) or language.isinf(priority) or language.isinf(value)
            scores[expert] = language.Select(invalid, language.infinity("float32"), score)
            biased[expert] = language.Select(invalid, language.infinity("float32"), priority)
            language.sync_threads()
            if expert < 32:
                lane = expert
                priorities = language.alloc_local((groups,), "float32")
                chosen = language.alloc_local((1,), "int32")
                chosen[0] = 0
                for group in language.unroll(groups):
                    priorities[group] = biased[group * 32 + lane]
                for pick in language.serial(active_experts):
                    best = language.alloc_local((1,), "float32")
                    best[0] = language.max(priorities[0], priorities[1])
                    for group in language.unroll(groups // 2 - 1):
                        best[0] = language.max(best[0], language.max(priorities[group * 2 + 2], priorities[group * 2 + 3]))
                    peak = language.warp_reduce_max(best[0])
                    candidate = language.alloc_local((1,), "int32")
                    candidate[0] = count_experts
                    for group in language.unroll(groups):
                        if priorities[group] == peak:
                            candidate[0] = language.min(candidate[0], group * 32 + lane)
                    winner = language.warp_reduce_min(candidate[0])
                    for group in language.unroll(groups):
                        if group * 32 + lane == winner:
                            chosen[0] |= 1 << group
                            priorities[group] = -language.infinity("float32")
                count = language.alloc_local((1,), "int32")
                count[0] = 0
                lower = (language.uint32(1) << lane) - language.uint32(1)
                for group in language.unroll(groups):
                    selected = (chosen[0] & (1 << group)) != 0
                    members = language.Cast("uint32", language.ballot_sync(selected))
                    if selected:
                        rank = count[0] + language.call_extern("int32", "__popc", members & lower)
                        result[sample, rank, 0] = language.Cast("float32", group * 32 + lane)
                        ordered[rank] = scores[group * 32 + lane]
                    count[0] += language.call_extern("int32", "__popc", members)
                language.sync_warp()
                if lane < active_experts:
                    total = language.alloc_local((1,), "float32")
                    total[0] = 0.0
                    for pick in language.unroll(active_experts):
                        total[0] += ordered[pick]
                    result[sample, lane, 1] = ordered[lane] / (total[0] + 1.0e-20) * scale

    return route_experts.with_attr("global_symbol", symbol)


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


def dispatch(balanced):
    @language.prim_func
    def dispatch_experts(
        routes: language.Tensor((batch, 6, 2), "float32"),
        addresses: language.Tensor((partitions, 46), "uint64"),
        statistics: language.Tensor((partitions, 2), "int32"),
        placement: language.Tensor((384, 8), "uint64"),
        histogram: language.Tensor((384,), "int32"),
        outputs: language.Tensor((batch, 7), "uint64"),
        shared_rows: language.int32,
        collect: language.int32,
        layer: language.int32,
        experts: language.int32,
        stride: language.int32,
    ):
        with language.Kernel(partitions, 2, threads=32) as (rank, section):
            lane = language.get_thread_binding()
            if section == 0:
                records = language.make_tensor_from_addr(addresses[rank, 40], (batch * 6 + 1, 3), "uint64")
                indices = language.make_tensor_from_addr(addresses[rank, 41], (batch * 6,), "int32")
                partners = language.view(records, (batch * 6 + 1, 6), "uint32")
                pending = language.alloc_shared((3, 384), "int32")
                for index in language.unroll(3):
                    for block in language.unroll(384 // 32):
                        pending[index, block * 32 + lane] = 0
                total = language.alloc_local((1,), "int32")
                invalid = language.alloc_local((1,), "int32")
                total[0] = 0
                invalid[0] = 0
                base = addresses[rank, 45 if balanced else layer]
                for group in language.serial(language.ceildiv(batch * 6, 32)):
                    language.sync_threads()
                    slot = group * 32 + lane
                    index = language.min(slot, batch * 6 - 1)
                    expert = language.Cast("int32", routes[index // 6, index % 6, 0])
                    language.assume(0 <= expert and expert < 384)
                    coefficient = routes[index // 6, index % 6, 1]
                    destination = language.alloc_local((1,), "uint64")
                    device = language.alloc_local((1,), "int32")
                    if balanced:
                        location = placement[expert, group % 8]
                        device[0] = language.Cast("int32", location & 7)
                        destination[0] = location - language.Cast("uint64", device[0])
                    else:
                        device[0] = expert // experts
                        destination[0] = base + language.Cast("uint64", expert % experts) * stride
                    assigned = slot < batch * 6 and device[0] == rank
                    active = language.Cast("uint32", language.ballot_sync(assigned))
                    lower = (language.uint32(1) << lane) - language.uint32(1)
                    item = total[0] + language.call_extern("int32", "__popc", active & lower)
                    matches = language.call_extern("uint32", "__match_any_sync", language.uint32(4294967295), expert) & active
                    if balanced:
                        if assigned:
                            if collect != 0:
                                language.atomic_add(histogram[expert], 1)
                            outputs[slot // 6, slot % 6 + 1] = base + language.Cast("uint64", item) * 20480 + language.Cast("uint64", expert // experts)
                    else:
                        if slot < batch * 6:
                            indices[slot] = language.if_then_else(assigned, item, -1)
                    if assigned:
                        records[item + 1, 0] = destination[0]
                        records[item + 1, 1] = language.Cast("uint64", slot // 6)
                        records[item + 1, 2] = language.Cast("uint64", language.reinterpret("uint32", coefficient))
                    waiting = language.alloc_local((3,), "int32")
                    waiting[0] = pending[0, expert]
                    waiting[1] = pending[1, expert]
                    waiting[2] = pending[2, expert]
                    language.sync_threads()
                    leader = assigned and matches & lower == 0
                    remaining = language.alloc_local((1,), "uint32")
                    remaining[0] = language.if_then_else(leader, matches, language.uint32(0))
                    while remaining[0] != 0:
                        before = (remaining[0] & (language.uint32(0) - remaining[0])) - language.uint32(1)
                        current = total[0] + language.call_extern("int32", "__popc", active & before) + 1
                        first = waiting[0]
                        if first == 0:
                            waiting[0] = current
                        else:
                            partners[current, 5] = language.Cast("uint32", current)
                            previous = waiting[1]
                            if previous == 0:
                                partners[first, 5] = language.Cast("uint32", current)
                                waiting[1] = first
                                waiting[2] = current
                            else:
                                partners[first, 5] = language.Cast("uint32", first)
                                partners[previous, 3] = language.Cast("uint32", first)
                                partners[waiting[2], 3] = language.Cast("uint32", current)
                                waiting[1] = 0
                            waiting[0] = 0
                        remaining[0] &= remaining[0] - language.uint32(1)
                    language.sync_threads()
                    if leader:
                        pending[0, expert] = waiting[0]
                        pending[1, expert] = waiting[1]
                        pending[2, expert] = waiting[2]
                    if language.isinf(coefficient) or language.isnan(coefficient):
                        invalid[0] = 1
                    total[0] += language.call_extern("int32", "__popc", active)
                failed = language.warp_reduce_max(invalid[0])
                if lane == 0:
                    records[0, 0] = language.Cast("uint64", total[0])
                    statistics[rank, 0] = language.if_then_else(failed == 0, total[0], -1)
            else:
                endpoints = language.make_tensor_from_addr(addresses[rank, 42], (batch, partitions, 2), "uint64")
                target = lane % partitions
                input_base = addresses[target, 43]
                sum_base = addresses[target, 44]
                samples = language.alloc_local((1,), "int32")
                samples[0] = 0
                for block in language.serial(language.ceildiv(batch, 32)):
                    sample = block * 32 + lane
                    targets = language.alloc_local((1,), "int32")
                    targets[0] = 0
                    if sample < batch:
                        for pick in language.unroll(6):
                            logical = language.Cast("int32", routes[sample, pick, 0])
                            if balanced:
                                owner = language.Cast("int32", placement[logical, ((sample * 6 + pick) // 32) % 8] & 7)
                                targets[0] |= 1 << owner
                            else:
                                targets[0] |= 1 << (logical // experts)
                        if balanced:
                            shared = addresses[sample // shared_rows, 44] + language.Cast("uint64", sample % shared_rows) * 20480
                            endpoints[sample, 0, 1] = shared
                            if rank == 0:
                                outputs[sample, 0] = shared
                    active = ((targets[0] >> rank) & 1) != 0
                    samples[0] += language.call_extern("int32", "__popc", language.Cast("uint32", language.ballot_sync(active)))
                    for stripe in language.serial(partitions):
                        row = stripe * (32 // partitions) + lane // partitions
                        mask = language.call_extern("int32", "__shfl_sync", language.uint32(4294967295), targets[0], row)
                        request = block * 32 + row
                        if request < batch:
                            active_sample = ((mask | 1) >> target) & 1
                            destination = input_base + language.Cast("uint64", request) * 10240
                            endpoints[request, target, 0] = language.if_then_else(active_sample != 0, destination, language.uint64(0))
                            if not balanced:
                                address = sum_base + language.Cast("uint64", request) * 20480
                                endpoints[request, target, 1] = language.if_then_else(active_sample != 0, address, language.uint64(0))
                if lane == 0:
                    statistics[rank, 1] = samples[0]

    return dispatch_experts.with_attr("global_symbol", "dispatch_balanced" if balanced else "dispatch_experts")


@language.prim_func
def combine_balanced(
    outputs: language.Tensor((batch, 7), "uint64"),
    result: language.Tensor((batch, 5120), "float32"),
    rank: language.int32,
    partitions: language.int32,
):
    with language.Kernel(160 // partitions, batch, threads=32) as (group, sample):
        channel = (rank * (160 // partitions) + group) * 32 + language.get_thread_binding()
        shared = language.make_tensor_from_addr(outputs[sample, 0], (5120,), "float32")
        total = language.alloc_local((1,), "float32")
        partial = language.alloc_local((1,), "float32")
        previous = language.alloc_local((1,), "uint64")
        previous[0] = 0
        total[0] = 0.0
        partial[0] = shared[channel]
        for pick in language.unroll(6):
            packed = outputs[sample, pick + 1]
            logical = packed & language.uint64(7)
            if logical != previous[0]:
                total[0] += partial[0]
                partial[0] = 0.0
            previous[0] = logical
            vector = language.make_tensor_from_addr(packed - logical, (5120,), "float32")
            partial[0] += vector[channel]
        result[sample, channel] = total[0] + partial[0]


expert_functions = [routed_projection(False), routed_projection(True), reduce_experts, quantize_activation, gated_activation, routing(384, 6, "route_experts"), dispatch(False), dispatch(True), distribute_experts, combine_experts, combine_balanced]


expert_launches = """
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

static thread_local KernelChain recording{};
static thread_local int ordered_reduction;
extern "C" void set_reduction_order(int ordered) { ordered_reduction = ordered; }
static unsigned reduction_storage(unsigned width = 5120) { return (ordered_reduction ? width : 4) * sizeof(float); }
extern "C" void record_kernels(cudaGraph_t graph, cudaGraphNode_t previous) {
    recording = {graph, previous};
    if (!graph) ordered_reduction = 0;
}
extern "C" cudaGraphNode_t last_kernel() { return recording.previous; }
template<typename Kernel, typename... Values>
static int submit(Kernel kernel, dim3 grid, int threads, unsigned shared, Values... values) {
    void* arguments[] = {&values...};
    return recording.append(reinterpret_cast<const void*>(kernel), grid, threads, arguments, shared);
}
extern "C" int dispatch_experts(const float* routes, const uint64_t* addresses, int* statistics,
                                 int batch, int partitions, int layer, int experts, int stride) {
    return submit(dispatch_experts_kernel, dim3(partitions, 2), 32, 3 * 384 * sizeof(int), addresses, routes, statistics, batch, experts, layer, partitions, stride);
}
extern "C" int dispatch_balanced(const float* routes, const uint64_t* addresses, int* statistics,
                                 int batch, int partitions, int experts, const uint64_t* placement,
                                 int* histogram, uint64_t* outputs, int shared_rows) {
    return submit(dispatch_balanced_kernel, dim3(partitions, 2), 32, 3 * 384 * sizeof(int), addresses, histogram, outputs, placement, routes, statistics, batch, int(histogram != nullptr), experts, partitions, shared_rows);
}
extern "C" int combine_balanced(const uint64_t* outputs, float* result, int batch, int partitions, int rank) {
    return submit(combine_balanced_kernel, dim3(160 / partitions, batch), 32, 0, outputs, result, batch, partitions, rank);
}
extern "C" int route_experts(const float* logits, const float* bias, float* result, int batch, float scale) {
    return submit(route_experts_kernel, batch, 384, (2 * 384 + 6) * sizeof(float), bias, logits, result, batch, scale);
}
extern "C" int quantize_vector(const float* source, float* result, int columns) {
    return submit(quantize_activation_kernel, columns / 32, 32, 0, result, source, columns);
}
""" + f"""extern "C" int project_grouped_gate_up(const uint64_t* records, const void* input, float* gate, float* up, int assignments) {{
    return submit(routed_gate_up_kernel, dim3(576, min(assignments, {routed_blocks})), 128, 0, gate, records, up, static_cast<const bfloat16_t*>(input), assignments);
}}
extern "C" int project_grouped_down(const uint64_t* records, const float* input, float* output, int assignments) {{
    return submit(routed_down_kernel, dim3({5120 // (4 * down_channels)}, min(assignments, {routed_blocks})), 128, 0, records, output, input, assignments);
}}
""" + """extern "C" int gate_expert(const float* gate, const float* up, const uint64_t* records, float* result, int assignments, int shared) {
    return submit(gated_activation_kernel, dim3(9, assignments), 256, 0, gate, records, result, up, assignments, shared);
}
extern "C" int sum_experts(const float* partial, const int* indices, float* result, int assignments, int batch, int shared) {
    return submit(reduce_experts_kernel, dim3(20, batch), 256, 0, indices, partial, result, assignments, batch, shared);
}
extern "C" int distribute_channels(const float* inputs, const uint64_t* endpoints, int batch, int partitions, int rank) {
    return submit(distribute_experts_kernel, dim3(rank == 0 ? 160 : 160 / partitions, batch), 32, 0, endpoints, inputs, batch, partitions, rank);
}
extern "C" int combine_channels(const uint64_t* endpoints, float* result, int batch, int partitions, int rank) {
    return submit(combine_experts_kernel, dim3(160 / partitions, batch), 32, 0, endpoints, result, batch, partitions, rank);
}
"""
