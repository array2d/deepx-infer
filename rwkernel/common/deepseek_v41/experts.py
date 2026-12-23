import tilelang.language as language
from rwkernel.common.quantization import decode_float4_e2m1, unpack_float4_e2m1_bfloat16

rows = language.dynamic("rows")
columns = language.dynamic("columns")


@language.macro
def quantized_value(value: language.float32, maximum: language.float32) -> language.float32:
    bits = language.reinterpret("int32", maximum * (1.0 / 448.0))
    scale = language.reinterpret("float32", (bits + 8388607) & 2139095040)
    scaled = language.min(448.0, language.max(-448.0, value / scale))
    exponent = language.reinterpret("int32", language.abs(scaled)) & 2139095040
    step = language.reinterpret("float32", language.max(exponent - 25165824, 989855744))
    return language.round(scaled / step) * step * scale


@language.macro
def quantized_lane(source: language.float32) -> language.float32:
    value = language.Cast("float32", language.Cast("bfloat16", source))
    maximum = language.max(language.warp_reduce_max(language.abs(value)), 0.0001)
    return quantized_value(value, maximum)


def quantize_activation(precision):
    @language.prim_func
    def quantize(
        source: language.Tensor((columns,), precision),
        result: language.Tensor((columns,), "float32"),
    ):
        with language.Kernel(language.ceildiv(columns, 128), threads=128) as block:
            index = block * 128 + language.get_thread_binding()
            if index < columns:
                result[index] = quantized_lane(language.Cast("float32", source[index]))

    return quantize.with_attr("global_symbol", "quantize_engram" if precision == "bfloat16" else "quantize_activation")


routed_blocks = 32
routed_activation_rows = 128
wide_projection_assignments = 256 * 6
assignments = language.dynamic("assignments")
batch = language.dynamic("batch")


groups = language.dynamic("groups")


expert_tile_rows = (16, 32, 64)


def expert_matrix(down, tile_rows):
    inputs, outputs = (2304, 5120) if down else (5120, 2304)
    scale_offset = inputs * outputs // 2
    output_type = "float32" if down else "bfloat16"

    @language.prim_func
    def multiply(
        records: language.Tensor((assignments + 1, 3), "uint64"),
        tiles: language.Tensor((groups, tile_rows + 1), "int32"),
        vector: language.Tensor((batch, inputs), "bfloat16"),
        output: language.Tensor((assignments, outputs), output_type),
        offset: language.int32,
    ):
        with language.Kernel(outputs // 64, 64, threads=128) as (row, first):
            thread = language.get_thread_binding()
            coefficients = language.alloc_shared((64, 64), "bfloat16")
            activation = language.alloc_shared((tile_rows, 64), "bfloat16")
            total = language.alloc_fragment((64, tile_rows), "float32")
            packed = language.alloc_local((4,), "uint32")
            decoded = language.alloc_local((8,), "bfloat16")
            for group in language.serial(first, language.Cast("int32", records[0, 1]), 64):
                language.assume(0 <= group and group < groups)
                length = tiles[group, 0]
                root = tiles[group, 1]
                language.assume(0 < root and root <= assignments)
                address = records[root, 0] + language.Cast("uint64", offset)
                weight = language.make_tensor_from_addr(address, (outputs, inputs // 8), "uint32")
                scales = language.make_tensor_from_addr(address + scale_offset, (outputs, inputs // 128), "uint32")
                samples = language.alloc_local((tile_rows // 16,), "int32")
                for part in language.unroll(tile_rows // 16):
                    item = part * 16 + thread // 8
                    entry = tiles[group, language.min(item + 1, length)]
                    language.assume(0 < entry and entry <= assignments)
                    samples[part] = entry - 1 if down else language.Cast("int32", records[entry, 1])
                language.clear(total)
                for pair in language.serial(inputs // 128):
                    exponent = scales[row * 64 + thread // 2, pair]
                    for half in language.unroll(2):
                        column = pair * 2 + half
                        for index in language.vectorized(4):
                            packed[index] = weight[row * 64 + thread // 2, column * 8 + thread % 2 * 4 + index]
                        scale = (exponent >> ((half * 2 + thread % 2) * 8)) & 255
                        for section in language.unroll(4):
                            unpack_float4_e2m1_bfloat16(packed[section], scale, decoded)
                            for lane in language.vectorized(8):
                                coefficients[thread // 2, thread % 2 * 32 + section * 8 + lane] = decoded[lane]
                        for part in language.unroll(tile_rows // 16):
                            sample = samples[part]
                            language.assume(0 <= sample and sample < batch)
                            for lane in language.vectorized(8):
                                position = thread % 8 * 8 + lane
                                activation[part * 16 + thread // 8, position] = vector[sample, column * 64 + position]
                        language.gemm(coefficients, activation, total, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
                for channel, slot in language.Parallel(64, tile_rows):
                    if slot < length:
                        destination = tiles[group, slot + 1] - 1
                        language.assume(0 <= destination and destination < assignments)
                        value = language.Cast("bfloat16", total[channel, slot])
                        output[destination, row * 64 + channel] = language.Cast("float32", value) if down else value
    name = "routed_matrix_down" if down else "routed_matrix_input"
    return multiply.with_attr("global_symbol", f"{name}_{tile_rows}")


def routed_projection(down, width, a16=False):
    precision = "bfloat16" if a16 else "float32"
    output_type = "float32" if down else precision
    suffix = "_a16" if a16 else ""
    inputs, outputs = (2304, 5120) if down else (5120, 2304)
    stride = inputs * outputs * 17 // 32
    scale_offset = inputs * outputs // 2
    channels = width * (2 if down else 1)
    second_offset = 0 if down else 2 * stride
    partial_unroll_threshold = 2 if down else 3

    @language.macro
    def project_group(records, vector, first_output, second_output, row, lane, items, count):
        other_row = row + (width if down else 0)
        root = items[0]
        language.assume(0 < root and root <= assignments)
        address = records[root, 0] + language.uint64(stride if down else 0)
        second_address = address + language.uint64(second_offset)
        weight = language.make_tensor_from_addr(address, (outputs, inputs // 2), "uint8")
        scales = language.make_tensor_from_addr(address + scale_offset, (outputs, inputs // 128), "uint32")
        other_weight = language.make_tensor_from_addr(second_address, (outputs, inputs // 2), "uint8")
        other_scales = language.make_tensor_from_addr(second_address + scale_offset, (outputs, inputs // 128), "uint32")
        samples = language.alloc_local((count,), "int32")
        total = language.alloc_local((2 * width, count), "float32")
        language.clear(total)
        for index in language.unroll(count):
            item = items[index]
            language.assume(0 < item and item <= assignments)
            samples[index] = item - 1 if down else language.Cast("int32", records[item, 1])
        for packet in language.unroll(inputs // 256, annotations={"pragma_unroll_factor": 1}):
            for position in language.unroll(8, annotations={"pragma_unroll_factor": 4} if count >= partial_unroll_threshold else None):
                group = packet * 8 + position
                column = group * 32 + lane
                for channel in language.unroll(width):
                    first_value = decode_float4_e2m1(weight[row + channel, column // 2], lane, scales[row + channel, group // 4], position)
                    second_value = decode_float4_e2m1(other_weight[other_row + channel, column // 2], lane, other_scales[other_row + channel, group // 4], position)
                    for index in language.unroll(count):
                        sample = samples[index]
                        language.assume(0 <= sample and sample < (assignments if down else batch))
                        value = language.Cast("float32", vector[sample, column])
                        total[channel, index] += first_value * value
                        total[channel + width, index] += second_value * value
        for channel in language.unroll(width):
            for index in language.unroll(count):
                first_total = language.warp_reduce_sum(total[channel, index])
                second_total = language.warp_reduce_sum(total[channel + width, index])
                if lane == 0:
                    destination = items[index] - 1
                    language.assume(0 <= destination and destination < assignments)
                    first_output[destination, row + channel] = language.Cast(output_type, language.Cast("bfloat16", first_total))
                    second_output[destination, other_row + channel] = language.Cast(output_type, language.Cast("bfloat16", second_total))

    @language.macro
    def project(records, vector, first_output, second_output, block, first):
        thread = language.get_thread_binding()
        row = (block * 4 + thread // 32) * channels
        lane = thread % 32
        count = language.Cast("int32", records[0, 0])
        for item in language.serial(first, count, routed_blocks):
            language.assume(item < assignments)
            paired = language.Cast("int32", records[item + 1, 2] >> 32)
            language.assume(0 <= paired and paired <= assignments)
            if paired != item + 1:
                items = language.alloc_local((4,), "int32")
                items[0] = item + 1
                items[1] = paired
                items[2] = language.Cast("int32", records[item + 1, 1] >> 32)
                if paired == 0:
                    project_group(records, vector, first_output, second_output, row, lane, items, 1)
                elif items[2] == 0:
                    project_group(records, vector, first_output, second_output, row, lane, items, 2)
                else:
                    items[3] = language.Cast("int32", records[paired, 1] >> 32)
                    if items[3] == 0:
                        project_group(records, vector, first_output, second_output, row, lane, items, 3)
                    else:
                        project_group(records, vector, first_output, second_output, row, lane, items, 4)

    if down:
        @language.prim_func
        def routed_down(
            records: language.Tensor((assignments + 1, 3), "uint64"),
            vector: language.Tensor((assignments, inputs), precision),
            result: language.Tensor((assignments, outputs), "float32"),
        ):
            with language.Kernel(outputs // (4 * channels), language.min(assignments, routed_blocks), threads=128) as (block, first):
                project(records, vector, result, result, block, first)
        return routed_down.with_attr("global_symbol", f"routed_down_{width}{suffix}")

    @language.prim_func
    def routed_gate_up(
        records: language.Tensor((assignments + 1, 3), "uint64"),
        vector: language.Tensor((batch, inputs), "bfloat16"),
        gate: language.Tensor((assignments, outputs), precision),
        up: language.Tensor((assignments, outputs), precision),
    ):
        with language.Kernel(outputs // (4 * channels), language.min(assignments, routed_blocks), threads=128) as (block, first):
            project(records, vector, gate, up, block, first)
    return routed_gate_up.with_attr("global_symbol", f"routed_gate_up_{width}{suffix}")


@language.macro
def gated_activation(gate: language.float32, up: language.float32, coefficient: language.float32) -> language.float32:
    value = language.min(gate, 10.0)
    activation = coefficient * (value / (1.0 + language.exp(-value))) * language.min(10.0, language.max(-10.0, up))
    return activation


@language.prim_func
def shared_activation(
    gate: language.Tensor((assignments, 2304), "float32"),
    up: language.Tensor((assignments, 2304), "float32"),
    result: language.Tensor((assignments, 2304), "float32"),
):
    with language.Kernel(9, assignments, threads=256) as (group, item):
        column = group * 256 + language.get_thread_binding()
        result[item, column] = quantized_lane(gated_activation(gate[item, column], up[item, column], 1.0))


def routed_activation(precision, a16=False):
    @language.prim_func
    def apply(
        gate: language.Tensor((assignments, 2304), precision),
        up: language.Tensor((assignments, 2304), precision),
        records: language.Tensor((assignments + 1, 3), "uint64"),
        result: language.Tensor((assignments, 2304), precision),
    ):
        with language.Kernel(9, language.min(assignments, routed_activation_rows), threads=256) as (group, first):
            column = group * 256 + language.get_thread_binding()
            count = language.Cast("int32", records[0, 0])
            for item in language.serial(first, count, routed_activation_rows):
                language.assume(0 <= item and item < assignments)
                coefficient = language.reinterpret("float32", language.Cast("uint32", records[item + 1, 2]))
                value = gated_activation(language.Cast("float32", gate[item, column]), language.Cast("float32", up[item, column]), coefficient)
                if a16:
                    result[item, column] = language.Cast(precision, value)
                else:
                    result[item, column] = language.Cast(precision, quantized_lane(value))

    return apply.with_attr("global_symbol", "routed_activation_a16" if a16 else f"routed_activation_{precision}")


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


def distribute(a16):
    @language.prim_func
    def distribute_experts(
        inputs: language.Tensor((batch, 5120), "float32"),
        endpoints: language.Tensor((batch, partitions, 2), "uint64"),
        rank: language.int32,
    ):
        with language.Kernel(160, batch, threads=32) as (group, sample):
            width = 160 // partitions
            channel = (rank * width + group) * 32 + language.get_thread_binding()
            source = inputs[sample, channel]
            if a16:
                value = source
            else:
                value = quantized_lane(source)
            if rank == 0:
                shared = language.make_tensor_from_addr(endpoints[sample, 0, 1], (5120,), "float32")
                local = language.make_tensor_from_addr(endpoints[sample, 0, 0], (5120,), "bfloat16")
                local[channel] = language.Cast("bfloat16", value)
                if a16:
                    shared[channel] = quantized_lane(source)
                else:
                    shared[channel] = value
            if group < width:
                for target in language.serial(1, partitions):
                    address = endpoints[sample, target, 0]
                    if address != 0:
                        destination = language.make_tensor_from_addr(address, (5120,), "bfloat16")
                        destination[channel] = language.Cast("bfloat16", value)
    return distribute_experts.with_attr("global_symbol", "distribute_experts_a16" if a16 else "distribute_experts")


def dispatch(balanced, tile_rows):
    tiled = tile_rows != 0
    warps = 12 if tiled else 1
    threads = warps * 32

    @language.macro
    def route_owner(expert, group, experts, placement):
        if balanced:
            return language.Cast("int32", placement[expert, group % 8] & 7)
        else:
            return expert // experts

    @language.macro
    def count_routes(routes, placement, experts, rank, pending, totals, total, tile_count, groups, warp, lane):
        thread = language.get_thread_binding()
        for index in language.unroll(warps):
            pending[index, thread] = 0
        language.sync_threads()
        assigned = language.alloc_local((1,), "int32")
        assigned[0] = 0
        for part in language.serial(groups):
            group = warp * groups + part
            slot = group * 32 + lane
            index = language.min(slot, batch * 6 - 1)
            expert = language.Cast("int32", routes[index // 6, index % 6, 0])
            language.assume(0 <= expert and expert < 384)
            device = route_owner(expert, group, experts, placement)
            if slot < batch * 6 and device == rank:
                language.atomic_add(pending[warp, expert], 1)
                assigned[0] += 1
        subtotal = language.warp_reduce_sum(assigned[0])
        if lane == 0:
            totals[1, warp] = subtotal
        language.sync_threads()
        accumulated = language.alloc_local((1,), "int32")
        accumulated[0] = 0
        for index in language.unroll(warps):
            count = pending[index, thread]
            pending[index, thread] = accumulated[0]
            accumulated[0] += count
        tiles = language.ceildiv(accumulated[0], tile_rows)
        running = language.alloc_local((1,), "int32")
        running[0] = tiles
        for step in language.unroll(5):
            distance = 1 << step
            previous = language.call_extern("int32", "__shfl_up_sync", language.uint32(4294967295), running[0], distance)
            if lane >= distance:
                running[0] += previous
        if lane == 31:
            totals[0, warp] = running[0]
        language.sync_threads()
        start = language.alloc_local((1,), "int32")
        start[0] = running[0] - tiles
        for index in language.unroll(warps):
            start[0] += language.if_then_else(index < warp, totals[0, index], 0)
            total[0] += language.if_then_else(index < warp, totals[1, index], 0)
            tile_count[0] += totals[0, index]
        for index in language.unroll(warps):
            pending[index, thread] += start[0] * tile_rows
        pending[warps, thread] = start[0] * tile_rows + accumulated[0]
        language.sync_threads()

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
        with language.Kernel(partitions, 2, threads=threads) as (rank, section):
            thread = language.get_thread_binding()
            lane = thread % 32
            warp = thread // 32
            pending = language.alloc_shared((warps + 1 if tiled else 3, 384), "int32")
            totals = language.alloc_shared((2, warps), "int32")
            if section == 0:
                records = language.make_tensor_from_addr(addresses[rank, 40], (batch * 6 + 1, 3), "uint64")
                indices = language.make_tensor_from_addr(addresses[rank, 41], (batch * 6,), "int32")
                partners = language.view(records, (batch * 6 + 1, 6), "uint32")
                total = language.alloc_local((1,), "int32")
                invalid = language.alloc_local((1,), "int32")
                tile_count = language.alloc_local((1,), "int32")
                tile_count[0] = 0
                total[0] = 0
                invalid[0] = 0
                base = addresses[rank, 45 if balanced else layer]
                groups = language.ceildiv(batch * 6, threads)
                if tiled:
                    count_routes(routes, placement, experts, rank, pending, totals, total, tile_count, groups, warp, lane)
                else:
                    for index in language.unroll(3):
                        for block in language.unroll(384 // 32):
                            pending[index, block * 32 + lane] = 0
                for part in language.serial(groups):
                    group = warp * groups + part
                    language.sync_threads()
                    slot = group * 32 + lane
                    index = language.min(slot, batch * 6 - 1)
                    expert = language.Cast("int32", routes[index // 6, index % 6, 0])
                    language.assume(0 <= expert and expert < 384)
                    coefficient = routes[index // 6, index % 6, 1]
                    destination = language.alloc_local((1,), "uint64")
                    device = route_owner(expert, group, experts, placement)
                    if balanced:
                        destination[0] = placement[expert, group % 8] - language.Cast("uint64", device)
                    else:
                        destination[0] = base + language.Cast("uint64", expert % experts) * stride
                    assigned = slot < batch * 6 and device == rank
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
                    if tiled:
                        tiles = language.make_tensor_from_addr(addresses[rank, 40] + language.Cast("uint64", (batch * 6 + 1) * 24), (language.min(384, batch * 6) + language.ceildiv(batch * 6, tile_rows), tile_rows + 1), "int32")
                        ordinal = pending[warp, expert] + language.call_extern("int32", "__popc", matches & lower)
                        language.sync_warp()
                        if assigned:
                            tiles[ordinal // tile_rows, ordinal % tile_rows + 1] = item + 1
                            if ordinal % tile_rows == 0:
                                tiles[ordinal // tile_rows, 0] = language.min(tile_rows, pending[warps, expert] - ordinal)
                            if language.Cast("int32", matches >> lane) == 1:
                                pending[warp, expert] = ordinal + 1
                    else:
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
                            ordinal = waiting[2]
                            if ordinal == 0:
                                waiting[0] = current
                            else:
                                partners[current, 5] = language.Cast("uint32", current)
                                if ordinal == 1:
                                    partners[waiting[0], 5] = language.Cast("uint32", current)
                                    waiting[1] = current
                                else:
                                    owner = language.if_then_else(ordinal == 2, waiting[0], waiting[1])
                                    partners[owner, 3] = language.Cast("uint32", current)
                            waiting[2] = (ordinal + 1) % 4
                            remaining[0] &= remaining[0] - language.uint32(1)
                        language.sync_threads()
                        if leader:
                            pending[0, expert] = waiting[0]
                            pending[1, expert] = waiting[1]
                            pending[2, expert] = waiting[2]
                    if language.isinf(coefficient) or language.isnan(coefficient):
                        invalid[0] = 1
                    total[0] += language.call_extern("int32", "__popc", active)
                if tiled:
                    invalid[0] = language.call_extern("int32", "__syncthreads_or", invalid[0])
                else:
                    invalid[0] = language.warp_reduce_max(invalid[0])
                if thread == threads - 32:
                    records[0, 0] = language.Cast("uint64", total[0])
                    if tiled:
                        records[0, 1] = language.Cast("uint64", tile_count[0])
                    statistics[rank, 0] = language.if_then_else(invalid[0] == 0, total[0], -1)
            else:
                endpoints = language.make_tensor_from_addr(addresses[rank, 42], (batch, partitions, 2), "uint64")
                target = lane % partitions
                input_base = addresses[target, 43]
                sum_base = addresses[target, 44]
                samples = language.alloc_local((1,), "int32")
                samples[0] = 0
                for part in language.serial(language.ceildiv(batch, threads)):
                    block = part * warps + warp
                    sample = block * 32 + lane
                    targets = language.alloc_local((1,), "int32")
                    targets[0] = 0
                    if sample < batch:
                        for pick in language.unroll(6):
                            logical = language.Cast("int32", routes[sample, pick, 0])
                            targets[0] |= 1 << route_owner(logical, (sample * 6 + pick) // 32, experts, placement)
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
                if tiled:
                    if lane == 0:
                        totals[0, warp] = samples[0]
                    language.sync_threads()
                if thread == 0:
                    if tiled:
                        for index in language.unroll(1, warps):
                            samples[0] += totals[0, index]
                    statistics[rank, 1] = samples[0]

    name = "dispatch_balanced" if balanced else "dispatch_experts"
    return dispatch_experts.with_attr("global_symbol", f"{name}_tiled_{tile_rows}" if tiled else name)


@language.macro
def read_channels(address, channel, values, width):
    vector = language.make_tensor_from_addr(address, (5120,), "float32")
    for index in language.vectorized(width):
        values[index] = vector[channel + index]


def combine_experts(width, balanced):
    partitions = language.dynamic("partitions")
    stripes = 160 // width

    @language.macro
    def reduce(addresses, result, rank, partitions, group, sample):
        channel = ((rank * (stripes // partitions) + group) * 32 + language.get_thread_binding()) * width
        total = language.alloc_local((width,), "float32")
        values = language.alloc_local((width,), "float32")
        if balanced:
            read_channels(addresses[sample, 0], channel, total, width)
            accumulated = language.alloc_local((width,), "float32")
            language.clear(accumulated)
            previous = language.alloc_local((1,), "uint64")
            previous[0] = 0
            for pick in language.unroll(6):
                packed = addresses[sample, pick + 1]
                logical = packed & language.uint64(7)
                if logical != previous[0]:
                    for index in language.unroll(width):
                        accumulated[index] += total[index]
                        total[index] = 0.0
                previous[0] = logical
                read_channels(packed - logical, channel, values, width)
                for index in language.unroll(width):
                    total[index] += values[index]
            for index in language.unroll(width):
                total[index] = accumulated[index] + total[index]
        else:
            read_channels(addresses[sample, 0, 1], channel, total, width)
            for source in language.serial(1, partitions):
                address = addresses[sample, source, 1]
                if address != 0:
                    read_channels(address, channel, values, width)
                    for index in language.unroll(width):
                        total[index] += values[index]
        for index in language.vectorized(width):
            result[sample, channel + index] = total[index]

    if balanced:
        @language.prim_func
        def combine_balanced(
            outputs: language.Tensor((batch, 7), "uint64"),
            result: language.Tensor((batch, 5120), "float32"),
            rank: language.int32,
            partitions: language.int32,
        ):
            with language.Kernel(stripes // partitions, batch, threads=32) as (group, sample):
                reduce(outputs, result, rank, partitions, group, sample)
        return combine_balanced.with_attr("global_symbol", f"combine_balanced_{width}")

    @language.prim_func
    def combine(
        endpoints: language.Tensor((batch, partitions, 2), "uint64"),
        result: language.Tensor((batch, 5120), "float32"),
        rank: language.int32,
    ):
        with language.Kernel(stripes // partitions, batch, threads=32) as (group, sample):
            reduce(endpoints, result, rank, partitions, group, sample)
    return combine.with_attr("global_symbol", f"combine_experts_{width}")


expert_functions = [*(routed_projection(down, width) for down in (False, True) for width in (1, 2)), reduce_experts, quantize_activation("float32"), quantize_activation("bfloat16"), shared_activation, routed_activation("float32"), routing(384, 6, "route_experts"), *(dispatch(balanced, size) for balanced in (False, True) for size in (0, *expert_tile_rows)), distribute(False), *(combine_experts(width, balanced) for width in (1, 4) for balanced in (False, True))]


def a16_functions():
    return [distribute(True), routed_activation("bfloat16", True),
            *(routed_projection(down, width, True) for down in (False, True) for width in (1, 2))]


def base_launches(grouped=False):
    gate = down = ""
    if grouped:
        gate = "    if (assignments == 64 * 6) return submit(grouped_mxfp4::project<false>, dim3(144, 64), 128, 0, records, input, gate, up);\n"
        down = "    if (assignments == 64 * 6) return submit(grouped_mxfp4::project<true>, dim3(160, 64), 128, 0, records, input, output, static_cast<float*>(nullptr));\n"
    return """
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
static thread_local bool index_matrix, history_matrix;
extern "C" void set_reduction_order(int ordered) { ordered_reduction = ordered; }
static unsigned reduction_storage(unsigned width = 5120) { return (ordered_reduction ? width : 4) * sizeof(float); }
extern "C" void record_kernels(cudaGraph_t graph, cudaGraphNode_t previous) {
    recording = {graph, previous};
    if (!graph) {
        ordered_reduction = 0;
        index_matrix = history_matrix = false;
    }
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
template<typename Kernel>
static int combine_channels_by_batch(Kernel scalar, Kernel vector, const uint64_t* addresses, float* result, int batch, int partitions, int rank) {
    bool wide = batch >= 128;
    return submit(wide ? vector : scalar, dim3((wide ? 40 : 160) / partitions, batch), 32, 0, addresses, result, batch, partitions, rank);
}
extern "C" int combine_balanced(const uint64_t* outputs, float* result, int batch, int partitions, int rank) {
    return combine_channels_by_batch(combine_balanced_1_kernel, combine_balanced_4_kernel, outputs, result, batch, partitions, rank);
}
extern "C" int route_experts(const float* logits, const float* bias, float* result, int batch, float scale) {
    return submit(route_experts_kernel, batch, 384, (2 * 384 + 6) * sizeof(float), bias, logits, result, batch, scale);
}
extern "C" int quantize_engram(const bfloat16_t* source, float* result, int columns) {
    return submit(quantize_engram_kernel, (columns + 127) / 128, 128, 0, result, source, columns);
}
extern "C" int quantize_vector(const float* source, float* result, int columns) {
    return submit(quantize_activation_kernel, (columns + 127) / 128, 128, 0, result, source, columns);
}
""" + f"""extern "C" int project_grouped_gate_up(const uint64_t* records, const void* input, float* gate, float* up, int assignments) {{
{gate}    bool wide = assignments >= {wide_projection_assignments};
    return submit(wide ? routed_gate_up_2_kernel : routed_gate_up_1_kernel, dim3(wide ? 288 : 576, min(assignments, {routed_blocks})), 128, 0, gate, records, up, static_cast<const bfloat16_t*>(input), assignments);
}}
extern "C" int project_grouped_down(const uint64_t* records, const float* input, float* output, int assignments) {{
{down}    bool wide = assignments >= {wide_projection_assignments};
    return submit(wide ? routed_down_2_kernel : routed_down_1_kernel, dim3(wide ? 320 : 640, min(assignments, {routed_blocks})), 128, 0, records, output, input, assignments);
}}
extern "C" int gate_expert(const float* gate, const float* up, const uint64_t* records, float* result, int assignments, int shared) {{
    if (shared) return submit(shared_activation_kernel, dim3(9, assignments), 256, 0, gate, result, up, assignments);
    return submit(routed_activation_float32_kernel, dim3(9, min(assignments, {routed_activation_rows})), 256, 0, gate, records, result, up, assignments);
}}
""" + """extern "C" int sum_experts(const float* partial, const int* indices, float* result, int assignments, int batch, int shared) {
    return submit(reduce_experts_kernel, dim3(20, batch), 256, 0, indices, partial, result, assignments, batch, shared);
}
extern "C" int distribute_channels(const float* inputs, const uint64_t* endpoints, int batch, int partitions, int rank) {
    return submit(distribute_experts_kernel, dim3(rank == 0 ? 160 : 160 / partitions, batch), 32, 0, endpoints, inputs, batch, partitions, rank);
}
extern "C" int combine_channels(const uint64_t* endpoints, float* result, int batch, int partitions, int rank) {
    return combine_channels_by_batch(combine_experts_1_kernel, combine_experts_4_kernel, endpoints, result, batch, partitions, rank);
}
"""


def tile_launches(tile_rows, direct_mma=False):
    if direct_mma:
        assert tile_rows == 64
    dispatch_code = f"""
extern "C" int dispatch_experts_tiled_{tile_rows}(const float* routes, const uint64_t* addresses, int* statistics,
                                 int batch, int partitions, int layer, int experts, int stride) {{
    return submit(dispatch_experts_tiled_{tile_rows}_kernel, dim3(partitions, 2), 384, (13 * 384 + 24) * sizeof(int), addresses, routes, statistics, batch, experts, layer, partitions, stride);
}}
extern "C" int dispatch_balanced_tiled_{tile_rows}(const float* routes, const uint64_t* addresses, int* statistics,
                                 int batch, int partitions, int experts, const uint64_t* placement,
                                 int* histogram, uint64_t* outputs, int shared_rows) {{
    return submit(dispatch_balanced_tiled_{tile_rows}_kernel, dim3(partitions, 2), 384, (13 * 384 + 24) * sizeof(int), addresses, histogram, outputs, placement, routes, statistics, batch, int(histogram != nullptr), experts, partitions, shared_rows);
}}
"""
    def projection(down, packed=False):
        args = "output, records, tiles, activated, stride" if down else "destination, records, tiles, input, offset"
        if direct_mma:
            flags = ("true, true" if packed else "true") if down else "false"
            return f"project_mma_tiles<{flags}>({args}, assignments)"
        stage, channels = ("down", 5120) if down else ("input", 2304)
        kernel = f"routed_matrix_{stage}_{tile_rows}_kernel"
        shared = f"(64 + {tile_rows}) * 64 * sizeof(bfloat16_t)"
        return f"submit({kernel}, dim3({channels} / 64, 64), 128, {shared}, {args})"

    def project(name, a16=False, packed=False):
        activation = "routed_activation_a16_kernel" if a16 else "routed_activation_bfloat16_kernel"
        return f"""
extern "C" int {name}(const uint64_t* records, const uint16_t* input, uint16_t* gate,
                                              uint16_t* up, uint16_t* activated, float* output, int assignments) {{
#if RWKERNEL_BFLOAT16
    constexpr int stride = 5120 * 2304 * 17 / 32;
    const int* tiles = reinterpret_cast<const int*>(records + (assignments + 1) * 3);
    auto project = [&](uint16_t* destination, int offset) {{
        return {projection(False)};
    }};
    int status = project(gate, 0);
    if (status) return status;
    status = project(up, 2 * stride);
    if (status) return status;
    status = submit({activation}, dim3(9, min(assignments, {routed_activation_rows})), 256, 0,
                    gate, records, activated, up, assignments);
    if (status) return status;
    return {projection(True, packed)};
#else
    return cudaErrorNotSupported;
#endif
}}
"""

    code = dispatch_code + project(f"project_tiled_experts_bfloat16_{tile_rows}")
    code += project(f"project_a16_{tile_rows}", a16=True)
    if direct_mma:
        code += project("project_packed_64", packed=True)
        code += project("project_packed_a16_64", a16=True, packed=True)
    return code


a16_launches = f"""
extern "C" int distribute_channels_a16(const float* inputs, const uint64_t* endpoints, int batch, int partitions, int rank) {{
#if RWKERNEL_BFLOAT16
    return submit(distribute_experts_a16_kernel, dim3(rank == 0 ? 160 : 160 / partitions, batch), 32, 0, endpoints, inputs, batch, partitions, rank);
#else
    return cudaErrorNotSupported;
#endif
}}
extern "C" int project_a16_scalar(const uint64_t* records, const uint16_t* input, uint16_t* gate,
                                  uint16_t* up, uint16_t* activated, float* output, int assignments) {{
#if RWKERNEL_BFLOAT16
    bool wide = assignments >= {wide_projection_assignments};
    int blocks = min(assignments, {routed_blocks});
    int status = submit(wide ? routed_gate_up_2_a16_kernel : routed_gate_up_1_a16_kernel,
                        dim3(wide ? 288 : 576, blocks), 128, 0, gate, records, up, input, assignments);
    if (status) return status;
    status = submit(routed_activation_a16_kernel, dim3(9, min(assignments, {routed_activation_rows})), 256, 0,
                    gate, records, activated, up, assignments);
    if (status) return status;
    return submit(wide ? routed_down_2_a16_kernel : routed_down_1_a16_kernel,
                  dim3(wide ? 320 : 640, blocks), 128, 0, records, output, activated, assignments);
#else
    return cudaErrorNotSupported;
#endif
}}
"""


expert_launches = base_launches() + a16_launches + "".join(tile_launches(size) for size in expert_tile_rows) + """
extern "C" int combine_token_rows(const uint64_t*, float*, int) {
    return cudaErrorNotSupported;
}
extern "C" int project_packed_a16_64(const uint64_t*, const uint16_t*, uint16_t*, uint16_t*, uint16_t*, float*, int) {
    return cudaErrorNotSupported;
}
extern "C" int project_packed_64(const uint64_t*, const uint16_t*, uint16_t*, uint16_t*, uint16_t*, float*, int) {
    return cudaErrorNotSupported;
}
extern "C" int combine_packed_64(const uint64_t*, float*, int, int) {
    return cudaErrorNotSupported;
}
"""
