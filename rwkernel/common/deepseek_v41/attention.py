import tilelang.language as language
from rwkernel.common.layout import page_rows
from .mixing import product, rounded, squared_norm
from .experts import quantized_lane
from rwkernel.common.quantization import decode_float4_e2m1

batch = language.dynamic("batch")
heads = language.dynamic("heads")
width = language.dynamic("width")
index_stripes = 512
cache_row_bytes = 512 * 2
rotation_rows = 1048576 + 5


@language.macro
def segment_address(records, sample, base, source, row):
    table = language.make_tensor_from_addr(records[sample, 0], (258,), "uint64")
    return table[base + source * 32 + row // 32768]


@language.prim_func
def score_index_history(
    records: language.Tensor((batch, 2), "uint64"),
    queries: language.Tensor((batch, 32, 128), "float32"),
    weights: language.Tensor((batch, 32), "float32"),
    scores: language.Tensor((batch, 131072), "float32"),
    candidates: language.Tensor((batch, 2048), "int32"),
    ratio: language.int32,
    source: language.int32,
    peaks: language.int32,
    groups: language.int32,
):
    with language.Kernel(language.min(language.ceildiv(groups, 8), index_stripes), batch, threads=128) as (stripe, sample):
        thread = language.get_thread_binding()
        lane = thread % 8
        visible = language.truncdiv(language.Cast("int32", records[sample, 1]) + 1, ratio)
        limit = language.if_then_else(source == 3, 2048, 512)
        restricted = visible > limit * 8
        count = language.min(groups, language.ceildiv(visible, 8))
        if visible > 512 and (peaks == 0 or restricted) and stripe * 8 < count:
            factors = language.alloc_shared((32,), "float32")
            if thread < 32:
                factors[thread] = weights[sample, thread]
            query_tile = language.alloc_shared((32, 4, 8, 4), "float32")
            for head in language.unroll(32):
                query_tile[head, thread // 32, lane, thread % 32 // 8] = queries[sample, head, thread]
            language.sync_threads()
            for block in language.serial(stripe * 4 + thread // 32, language.ceildiv(count, 2), index_stripes * 4):
                keys = language.alloc_local((4, 4, 4), "float32")
                score = language.alloc_local((1,), "float32")
                score[0] = 0.0
                groups_by_slot = language.alloc_local((2,), "int32")
                for offset in language.unroll(2):
                    item = language.min(block * 2 + offset, count - 1)
                    groups_by_slot[offset] = language.if_then_else(peaks == 0 and restricted, candidates[sample, item], item)
                    address = segment_address(records, sample, 130, source, groups_by_slot[offset] * 8)
                    table = language.make_tensor_from_addr(address, (32768, 68), "uint8")
                    for row in language.unroll(2):
                        index = language.min(groups_by_slot[offset] * 8 + row * 4 + thread % 32 // 8, visible - 1) % 32768
                        for part in language.unroll(4):
                            for piece in language.unroll(4):
                                channel = piece * 8 + lane
                                keys[offset * 2 + row, part, piece] = decode_float4_e2m1(
                                    table[index, part * 16 + channel // 2], channel, table[index, 64 + part])
                for head in language.unroll(32, annotations={"pragma_unroll_factor": 4}):
                    products = language.alloc_local((4, 4), "float32")
                    for row in language.unroll(4):
                        for piece in language.unroll(4):
                            products[row, piece] = 0.0
                    for part in language.unroll(4):
                        query = language.alloc_local((4,), "float32")
                        for piece in language.vectorized(4):
                            query[piece] = query_tile[head, part, lane, piece]
                        for piece in language.unroll(4):
                            for row in language.unroll(4):
                                products[row, piece] += query[piece] * keys[row, part, piece]
                    totals = language.alloc_local((4,), "float32")
                    for row in language.unroll(4):
                        totals[row] = ((products[row, 0] + products[row, 2])
                                       + (products[row, 1] + products[row, 3]))
                    for stage in language.unroll(2):
                        offset = 2 >> stage
                        first = (lane & (offset * 2)) == 0
                        for index in language.unroll(offset):
                            kept = language.Select(first, totals[index], totals[index + offset])
                            sent = language.Select(first, totals[index + offset], totals[index])
                            totals[index] = kept + language.shfl_xor(sent, offset * 2, 32)
                    total = totals[0] + language.shfl_xor(totals[0], 1, 32)
                    score[0] += factors[head] * language.max(0.0, total)
                score[0] = rounded(score[0])
                output = block * 2 + lane // 4
                if peaks != 0:
                    for stage in language.unroll(3):
                        mask = language.Select(stage == 2, 2, 16 >> stage)
                        score[0] = language.max(score[0], language.shfl_xor(score[0], mask, 32))
                    if thread % 32 < 8 and lane % 4 == 0 and output < count:
                        scores[sample, output] = language.if_then_else(
                            source == 3 and (output + 1) * 8 >= visible, language.infinity("float32"), score[0])
                elif lane % 2 == 0:
                    slot = lane % 4 // 2 * 4 + thread % 32 // 8
                    group = language.Select(lane < 4, groups_by_slot[0], groups_by_slot[1])
                    if output < count and group * 8 + slot < visible:
                        scores[sample, output * 8 + slot] = score[0]


@language.macro
def score_order(value):
    bits = language.Select(value == 0.0, 0, language.reinterpret("int32", value) >> 16)
    return (bits ^ ((bits >> 31) & 32767)) + 32768


@language.macro
def preceding_count(value, thread, buckets):
    total = language.alloc_local((1,), "int32")
    total[0] = value
    for step in language.unroll(5):
        earlier = language.shfl_up(total[0], 1 << step)
        total[0] += language.Select(thread % 32 >= 1 << step, earlier, 0)
    if thread % 32 == 31:
        buckets[256 + thread // 32] = total[0]
    language.sync_threads()
    for warp in language.unroll(7):
        if thread // 32 > warp:
            total[0] += buckets[256 + warp]
    return total[0] - value


@language.prim_func
def select_index_rows(
    records: language.Tensor((batch, 2), "uint64"),
    scores: language.Tensor((batch, 131072), "float32"),
    candidates: language.Tensor((batch, 2048), "int32"),
    selected: language.Tensor((batch, 512), "int32"),
    ratio: language.int32,
    source: language.int32,
    peaks: language.int32,
):
    with language.Kernel(batch, threads=256) as sample:
        thread = language.get_thread_binding()
        visible = language.truncdiv(language.Cast("int32", records[sample, 1]) + 1, ratio)
        limit = language.if_then_else(source == 3, 2048, 512)
        restricted = visible > limit * 8
        if visible > 512 and (peaks == 0 or restricted):
            available = language.ceildiv(visible, 8)
            last = language.if_then_else(peaks == 0 and restricted, candidates[sample, limit - 1], available - 1)
            missing = language.if_then_else(last == available - 1, available * 8 - visible, 0)
            count = language.if_then_else(peaks != 0, available, language.min(available, limit) * 8 - missing)
            buckets = language.alloc_shared((264,), "int32")
            state = language.alloc_shared((2,), "int32")
            if thread == 0:
                state[0] = 0
                state[1] = language.if_then_else(peaks != 0, limit, 512)
            for pass_number in language.unroll(2):
                buckets[thread] = 0
                language.sync_threads()
                for part in language.serial(language.ceildiv(count, 256)):
                    slot = part * 256 + thread
                    if slot < count:
                        order = score_order(scores[sample, slot])
                        if pass_number == 0 or order >> 8 == state[0] >> 8:
                            language.atomic_add(buckets[(order >> ((1 - pass_number) * 8)) & 255], 1)
                language.sync_threads()
                required = language.alloc_local((1,), "int32")
                required[0] = state[1]
                size = buckets[255 - thread]
                skipped = preceding_count(size, thread, buckets)
                if skipped < required[0] and required[0] <= skipped + size:
                    state[0] += (255 - thread) << ((1 - pass_number) * 8)
                    state[1] = required[0] - skipped
                language.sync_threads()
            start = language.truncdiv(count * thread, 256)
            end = language.truncdiv(count * (thread + 1), 256)
            totals = language.alloc_local((1,), "int32")
            totals[0] = 0
            for slot in language.serial(start, end):
                order = score_order(scores[sample, slot])
                totals[0] += language.Select(order > state[0], 1 << 18, language.Cast("int32", order == state[0]))
            prefix = preceding_count(totals[0], thread, buckets)
            ties = prefix & ((1 << 18) - 1)
            rank = language.alloc_local((1,), "int32")
            allowance = language.alloc_local((1,), "int32")
            rank[0] = (prefix >> 18) + language.min(ties, state[1])
            allowance[0] = state[1] - ties
            for slot in language.serial(start, end):
                order = score_order(scores[sample, slot])
                if order > state[0] or (order == state[0] and allowance[0] > 0):
                    if peaks != 0:
                        candidates[sample, rank[0]] = slot
                    else:
                        selected[sample, rank[0]] = language.if_then_else(
                            restricted, candidates[sample, slot // 8] * 8 + slot % 8, slot)
                    rank[0] += 1
                    allowance[0] -= language.Cast("int32", order == state[0])


@language.macro
def normalization_factor(values, sample, channels, ordered, round_input=False):
    total = squared_norm(values, sample, channels, ordered != 0, round_input)
    mean = language.call_extern("float32", "__fdiv_rn", total, language.Cast("float32", channels))
    root = language.call_extern("float32", "__fsqrt_rn", mean + 1.0e-20)
    return language.call_extern("float32", "__fdiv_rn", language.float32(1.0), root)


@language.macro
def normalize_row(values, row, gain, output, sample, channels, ordered):
    lane = language.get_thread_binding()
    factor = normalization_factor(values, row, channels, ordered)
    for part in language.serial(channels // 128):
        column = part * 128 + lane
        output[sample, column] = rounded(values[row, column] * factor * gain[column])


@language.prim_func
def normalize_projection(
    values: language.Tensor((batch, width), "float32"),
    gain: language.Tensor((width,), "float32"),
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        normalize_row(values, sample, gain, values, sample, width, ordered)


@language.prim_func
def rotate_heads(
    queries: language.Tensor((batch, heads, 512), "float32"),
    rotations: language.Tensor((1048576, 32, 2), "float32"),
    records: language.Tensor((batch, 2), "uint64"),
    direction: language.float32,
):
    with language.Kernel(heads, batch, threads=32) as (head, sample):
        lane = language.get_thread_binding()
        channel = 448 + lane * 2
        position = language.Cast("int32", records[sample, 1])
        sine = rotations[position, lane, 0] * direction
        cosine = rotations[position, lane, 1]
        left = language.alloc_local((1,), "float32")
        right = language.alloc_local((1,), "float32")
        left[0] = queries[sample, head, channel]
        right[0] = queries[sample, head, channel + 1]
        first = (language.call_extern("float32", "__fmul_rn", left[0], cosine)
                 - language.call_extern("float32", "__fmul_rn", right[0], sine))
        second = (language.call_extern("float32", "__fmul_rn", left[0], sine)
                  + language.call_extern("float32", "__fmul_rn", right[0], cosine))
        queries[sample, head, channel] = language.Cast("float32", language.Cast("bfloat16", first))
        queries[sample, head, channel + 1] = language.Cast("float32", language.Cast("bfloat16", second))


partitions = language.dynamic("partitions")


@language.prim_func
def distribute_queries(
    values: language.Tensor((batch, 1280), "float32"),
    gain: language.Tensor((1280,), "float32"),
    destinations: language.Tensor((partitions,), "uint64"),
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        lane = language.get_thread_binding()
        factor = normalization_factor(values, sample, 1280, ordered)
        quantized = language.alloc_local((10,), "float32")
        for part in language.unroll(10):
            column = part * 128 + lane
            quantized[part] = quantized_lane(values[sample, column] * factor * gain[column])
            values[sample, column] = quantized[part]
        for rank in language.serial(1, partitions):
            peer = language.make_tensor_from_addr(destinations[rank], (batch, 1280), "float32")
            for part in language.unroll(10):
                peer[sample, part * 128 + lane] = quantized[part]


@language.macro
def rotated_lane(value, rotations, position, column, direction, start=448):
    pair = (column - start) // 2
    sine = rotations[position, pair, 0] * direction
    cosine = rotations[position, pair, 1]
    other = language.shfl_xor(value, 1, 32)
    diagonal = product(value, cosine)
    cross = product(other, sine)
    return language.if_then_else(column % 2 == 0, diagonal - cross, diagonal + cross)


@language.prim_func
def quantize_attention_output(
    source: language.Tensor((batch, heads, 512), "float32"),
    rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
    records: language.Tensor((batch, 2), "uint64"),
    result: language.Tensor((batch, heads, 512), "float32"),
):
    with language.Kernel(16, heads, batch, threads=32) as (group, head, sample):
        lane = language.get_thread_binding()
        column = group * 32 + lane
        value = language.alloc_local((1,), "float32")
        value[0] = source[sample, head, column]
        if group >= 14:
            position = language.Cast("int32", records[sample, 1])
            value[0] = rotated_lane(value[0], rotations, position, column, -1.0)
        result[sample, head, column] = quantized_lane(value[0])


@language.macro
def index_code(value, code, exponent):
    maximum = language.warp_reduce_max(language.abs(value))
    scale = language.call_extern("float32", "__fdiv_rn", maximum, language.float32(6.0))
    exponent[0] = language.max(1, (language.reinterpret("int32", scale) + 8388607) >> 23)
    magnitude = language.call_extern("float32", "__fdiv_rn", language.abs(value),
                                     language.reinterpret("float32", exponent[0] << 23))
    level = language.min(2.0 * magnitude, language.min(magnitude + 2.0, 0.5 * magnitude + 4.0))
    code[0] = language.Cast("int32", language.round(level)) | ((language.reinterpret("int32", value) >> 28) & 8)


@language.macro
def encode_index_lane(value, rotations, position, thread, code, exponent):
    rotated = language.alloc_local((1,), "float32")
    rotated[0] = value
    if thread >= 64:
        rotated[0] = rounded(rotated_lane(value, rotations, position, thread, 1.0, 64))
    index_code(rotated[0], code, exponent)


@language.prim_func
def store_index_keys(
    keys: language.Tensor((batch, 128), "float32"),
    gain: language.Tensor((128,), "float32"),
    rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
    records: language.Tensor((batch, 2), "uint64"),
    source: language.int32,
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        thread = language.get_thread_binding()
        position = language.Cast("int32", records[sample, 1])
        ratio = language.if_then_else(source == 3, 1, 2)
        if position % ratio == ratio - 1:
            factor = normalization_factor(keys, sample, 128, ordered, True)
            value = rounded(rounded(keys[sample, thread]) * factor * gain[thread])
            code = language.alloc_local((1,), "int32")
            exponent = language.alloc_local((1,), "int32")
            encode_index_lane(value, rotations, position - ratio + 1, thread, code, exponent)
            high = language.shfl_xor(code[0], 1, 32)
            row = language.truncdiv(position, ratio)
            address = segment_address(records, sample, 130, source, row)
            packed = language.make_tensor_from_addr(address, (32768, 68), "uint8")
            if thread % 2 == 0:
                packed[row % 32768, thread // 2] = language.Cast("uint8", code[0] | (high << 4))
            if thread % 32 == 0:
                packed[row % 32768, 64 + thread // 32] = language.Cast("uint8", exponent[0])


def encode_index_queries(heads_per_block):
    lanes = 512 // heads_per_block

    @language.prim_func
    def encode(
        queries: language.Tensor((batch, 32, 128), "float32"),
        weights: language.Tensor((batch, 32), "float32"),
        rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
        records: language.Tensor((batch, 2), "uint64"),
    ):
        with language.Kernel(32 // heads_per_block, batch, threads=512) as (group, sample):
            thread = language.get_thread_binding()
            first = group * heads_per_block
            head = first + thread // lanes
            lane = thread % lanes
            position = language.if_then_else(lanes < 128 or lane >= 64, language.Cast("int32", records[sample, 1]), 0)
            for offset in language.unroll(128 // lanes):
                column = lane + offset * lanes
                code = language.alloc_local((1,), "int32")
                exponent = language.alloc_local((1,), "int32")
                encode_index_lane(queries[sample, head, column], rotations, position, column, code, exponent)
                queries[sample, head, column] = decode_float4_e2m1(
                    language.Cast("uint8", code[0]), 0, language.Cast("uint8", exponent[0]))
            if thread < heads_per_block:
                weights[sample, first + thread] = rounded(weights[sample, first + thread]) / 64.0

    return encode.with_attr("global_symbol", f"encode_index_queries_{heads_per_block}")


@language.prim_func
def project_pair(
    inputs: language.Tensor((batch, 5120), "float32"),
    weights: language.Tensor((512, 5120), "float32"),
    gates: language.Tensor((512, 5120), "float32"),
    pairs: language.Tensor((batch,), "uint64"),
    records: language.Tensor((batch, 2), "uint64"),
    source: language.int32,
):
    with language.Kernel(512, batch, threads=32) as (row, sample):
        lane = language.get_thread_binding()
        total = language.alloc_local((2,), "float32")
        total[0] = 0.0
        total[1] = 0.0
        for group in language.serial(160):
            column = group * 32 + lane
            value = inputs[sample, column]
            total[0] += weights[row, column] * value
            total[1] += gates[row, column] * value
        left = language.warp_reduce_sum(total[0])
        right = language.warp_reduce_sum(total[1])
        if lane == 0:
            pair = language.make_tensor_from_addr(pairs[sample], (2, 3, 2, 512), "float32")
            position = language.Cast("int32", records[sample, 1]) % 2
            pair[position, source, 0, row] = left
            pair[position, source, 1, row] = right


@language.prim_func
def normalize_compressed_projection(
    pairs: language.Tensor((batch,), "uint64"),
    records: language.Tensor((batch, 2), "uint64"),
    gain: language.Tensor((512,), "float32"),
    result: language.Tensor((batch, 512), "float32"),
    source: language.int32,
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        pooled = language.alloc_shared((1, 512), "float32")
        for part in language.unroll(4):
            column = part * 128 + language.get_thread_binding()
            value = language.alloc_local((1,), "float32")
            value[0] = 0.0
            if source == 3:
                value[0] = result[sample, column]
            elif records[sample, 1] % 2 == 1:
                pair = language.make_tensor_from_addr(pairs[sample], (2, 3, 2, 512), "float32")
                delta = pair[0, source, 1, column] - pair[1, source, 1, column]
                first = 1.0 / (1.0 + language.exp(-delta))
                second = 1.0 / (1.0 + language.exp(delta))
                value[0] = product(first, pair[0, source, 0, column]) + product(second, pair[1, source, 0, column])
            pooled[0, column] = rounded(value[0])
        normalize_row(pooled, 0, gain, result, sample, 512, ordered)


@language.macro
def compressed_lane(compressed, sample, index, rotations, position, ratio) -> language.bfloat16:
    rotated = language.alloc_local((1,), "float32")
    rotated[0] = compressed[sample, index]
    if index >= 448:
        row = language.max(0, position + 1 - ratio)
        rotated[0] = rounded(rotated_lane(rotated[0], rotations, row, index, 1.0))
    value = rotated[0]
    peak = language.alloc_local((1,), "float32")
    peak[0] = language.abs(value)
    for stage in language.unroll(4):
        peak[0] = language.max(peak[0], language.shfl_xor(peak[0], 1 << stage, 16))
    raw = language.min(448.0, language.max(1.0 / 512.0, language.call_extern("float32", "__fdiv_rn", peak[0], language.float32(6.0))))
    bits = (language.reinterpret("int32", raw) & 2139095040) - 25165824
    step = language.max(1.0 / 512.0, language.reinterpret("float32", bits))
    scale = language.round(raw / step) * step
    scaled = language.min(6.0, language.max(-6.0, value / scale))
    spacing = language.if_then_else(language.abs(scaled) < 2.0, 0.5, language.if_then_else(language.abs(scaled) < 4.0, 1.0, 2.0))
    return language.Cast("bfloat16", language.round(scaled / spacing) * spacing * scale)


@language.macro
def store_key_row(keys, gain, rotations, page, sample, position, layer, row, ordered):
    factor = normalization_factor(keys, sample, 512, ordered)
    for side in language.unroll(4):
        channel = side * 128 + language.get_thread_binding()
        value = language.alloc_local((1,), "float32")
        value[0] = rounded(keys[sample, channel] * factor * gain[channel])
        if channel >= 448:
            value[0] = rotated_lane(value[0], rotations, position, channel, 1.0)
        page[layer, row, channel] = language.Cast("bfloat16", quantized_lane(value[0]))


def history_cache(indexed):
    @language.prim_func
    def cache_shared(
        records: language.Tensor((batch, 2), "uint64"),
        keys: language.Tensor((batch, 512), "float32"),
        gain: language.Tensor((512,), "float32"),
        rotations: language.Tensor((1048576, 32, 2), "float32"),
        ordered: language.int32,
        compressed: language.Tensor((batch, 512), "float32"),
        history: language.Tensor((batch, 641), "uint64"),
        selected: language.Tensor((batch, 512), "int32"),
        layer: language.int32,
        ratio: language.int32,
        source: language.int32,
        write_compressed: language.int32,
    ):
        with language.Kernel(6, batch, threads=128) as (section, sample):
            lane = language.get_thread_binding()
            position = language.Cast("int32", records[sample, 1])
            length = position + 1
            if indexed:
                table = language.make_tensor_from_addr(records[sample, 0], (258,), "uint64")
                page = language.make_tensor_from_addr(table[position // page_rows % 2], (40, page_rows, 512), "bfloat16")
            else:
                table = language.make_tensor_from_addr(records[sample, 0], (language.ceildiv(length, page_rows),), "uint64")
                page = language.make_tensor_from_addr(table[position // page_rows], (44, page_rows, 512), "bfloat16")
            if section == 0:
                store_key_row(keys, gain, rotations, page, sample, position, layer, position % page_rows, ordered)
            else:
                index = (section - 1) * 128 + lane
                if write_compressed != 0 and index < 512:
                    if indexed:
                        if length % ratio == 0:
                            row = language.truncdiv(position, ratio)
                            address = segment_address(records, sample, 2, source - 40, row)
                            segment = language.make_tensor_from_addr(address, (32768, 512), "bfloat16")
                            segment[row % 32768, index] = compressed_lane(compressed, sample, index, rotations, position, ratio)
                    else:
                        page[source, position % page_rows, index] = compressed_lane(compressed, sample, index, rotations, position, ratio)
                window = language.min(length, 128)
                visible = language.if_then_else(source == 0, 0, language.truncdiv(length, ratio))
                count = window + language.min(visible, 512)
                if index == 0:
                    history[sample, 0] = language.Cast("uint64", count)
                if index < count:
                    if indexed:
                        if index < window:
                            row = length - window + index
                            offset = (layer * page_rows + row % page_rows) * cache_row_bytes
                            history[sample, index + 1] = table[row // page_rows % 2] + language.Cast("uint64", offset)
                        else:
                            slot = index - window
                            row = language.if_then_else(visible > 512, selected[sample, slot], slot)
                            base = segment_address(records, sample, 2, source - 40, row)
                            history[sample, index + 1] = base + language.Cast("uint64", (row % 32768) * cache_row_bytes)
                    else:
                        row = language.if_then_else(index < window, length - window + index, (index - window + 1) * ratio - 1)
                        level = language.if_then_else(index < window, layer, source)
                        offset = (level * page_rows + row % page_rows) * cache_row_bytes
                        history[sample, index + 1] = table[row // page_rows] + language.Cast("uint64", offset)
    return cache_shared.with_attr("global_symbol", "cache_indexed" if indexed else "cache_shared")


def history_attention(grouped, draft=False):
    group = 8 if grouped else 1
    tile = 16 if grouped else 8
    warps_per_head = tile // group
    channels = 16 // warps_per_head
    stripes = 64 // tile
    slots = language.serial if grouped else language.unroll

    @language.macro
    def apply(query, history, sink, result, rotations, positions):
        with language.Kernel(query.shape[1] // group, history.shape[0], threads=tile * 32) as (shard, sample):
            length = language.Cast("int32", history[sample, 0])
            thread = language.get_thread_binding()
            warp = thread // 32
            owner = warp // warps_per_head
            head = shard * group + owner
            start = warp % warps_per_head * channels * 32
            lane = thread % 32
            rows = language.alloc_shared((tile, 512), "float32")
            scores = language.alloc_shared((group, 64), "float32")
            keys = language.alloc_local((stripes, 16), "float32")
            maximum = language.alloc_local((1,), "float32")
            denominator = language.alloc_local((1,), "float32")
            output = language.alloc_local((channels,), "float32")
            maximum[0] = -1.0e30
            denominator[0] = 0.0
            for index in language.unroll(channels):
                output[index] = 0.0
            if draft:
                rotated = language.alloc_local((channels,), "float32")
                source = language.min(sample, query.shape[0] - 1)
                position = language.Cast("int32", positions[sample, 1])
                for index in language.unroll(channels):
                    channel = start + index * 32 + lane
                    rotated[index] = query[source, head, channel]
                    if channel >= 448:
                        rotated[index] = rounded(rotated_lane(rotated[index], rotations, position, channel, 1.0))
            for block in language.serial(language.ceildiv(length, 64)):
                for index in language.unroll(channels):
                    channel = start + index * 32 + lane
                    if draft:
                        rows[owner, channel] = rotated[index]
                    else:
                        rows[owner, channel] = query[sample, head, channel]
                count = language.min(length - block * 64, 64)
                for stripe in language.unroll(stripes):
                    row = stripe * tile + warp
                    if row < count:
                        values = language.make_tensor_from_addr(history[sample, block * 64 + row + 1], (512,), "bfloat16")
                        for index in language.unroll(16):
                            keys[stripe, index] = language.Cast("float32", values[index * 32 + lane])
                    else:
                        for index in language.unroll(16):
                            keys[stripe, index] = -0.0
                language.sync_threads()
                for target in language.unroll(group):
                    total = language.alloc_local((stripes,), "float32")
                    for stripe in language.unroll(stripes):
                        total[stripe] = 0.0
                    for index in language.unroll(16):
                        value = rows[target, index * 32 + lane]
                        for stripe in language.unroll(stripes):
                            total[stripe] += value * keys[stripe, index]
                    for stripe in language.unroll(stripes):
                        score = language.warp_reduce_sum(total[stripe]) * (512 ** -0.5)
                        if lane == 0:
                            row = stripe * tile + warp
                            scores[target, row] = language.Select(row < count, score, -language.infinity("float32"))
                language.sync_threads()
                previous = language.alloc_local((1,), "float32")
                previous[0] = maximum[0]
                lower = scores[owner, lane]
                upper = scores[owner, lane + 32]
                peak = language.max(lower, upper)
                maximum[0] = language.max(maximum[0], language.warp_reduce_max(peak))
                probabilities = language.alloc_local((2,), "float32")
                probabilities[0] = language.exp(lower - maximum[0])
                probabilities[1] = language.exp(upper - maximum[0])
                factor = language.exp(previous[0] - maximum[0])
                denominator[0] *= factor
                for index in language.unroll(channels):
                    output[index] *= factor
                for stripe in language.unroll(stripes):
                    if stripe * tile < count:
                        for index in language.unroll(16):
                            rows[warp, index * 32 + lane] = keys[stripe, index]
                        language.sync_threads()
                        for slot in slots(language.min(count - stripe * tile, tile) if grouped else tile):
                            row = stripe * tile + slot
                            probability = language.call_extern("float32", "__shfl_sync", language.uint32(4294967295),
                                                               probabilities[stripe * tile // 32], row % 32)
                            denominator[0] += probability
                            coefficient = language.Cast("float32", language.Cast("bfloat16", probability))
                            for index in language.unroll(channels):
                                output[index] += coefficient * rows[slot, start + index * 32 + lane]
                        language.sync_threads()
            denominator[0] += language.exp(sink[head] - maximum[0])
            for index in language.unroll(channels):
                result[sample, head, start + index * 32 + lane] = language.Cast("float32", language.Cast("bfloat16", output[index] / denominator[0]))

    if draft:
        projected = language.dynamic("projected")

        @language.prim_func
        def dspark_attention(
            query: language.Tensor((projected, 64, 512), "float32"),
            history: language.Tensor((batch, 641), "uint64"),
            sink: language.Tensor((64,), "float32"),
            result: language.Tensor((batch, 64, 512), "float32"),
            rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
            positions: language.Tensor((batch, 2), "uint64"),
        ):
            apply(query, history, sink, result, rotations, positions)
        return dspark_attention

    @language.prim_func
    def attend(
        query: language.Tensor((batch, heads, 512), "float32"),
        history: language.Tensor((batch, 641), "uint64"),
        sink: language.Tensor((heads,), "float32"),
        result: language.Tensor((batch, heads, 512), "float32"),
    ):
        apply(query, history, sink, result, None, None)
    return attend.with_attr("global_symbol", "shared_attention" if grouped else "direct_attention")


@language.prim_func
def gather_projection(
    source: language.Tensor((batch, width), "float32"),
    destinations: language.Tensor((partitions,), "uint64"),
    rank: language.int32,
):
    with language.Kernel(width // 32, batch, threads=32) as (group, sample):
        column = group * 32 + language.get_thread_binding()
        value = quantized_lane(source[sample, column])
        for target in language.serial(partitions):
            destination = language.make_tensor_from_addr(destinations[target], (batch, partitions, width), "float32")
            destination[sample, rank, column] = value


launch_attention = """
#include <cuda.h>
extern "C" int device_allocation_granularity(size_t* granularity) {
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    auto status = cuCtxGetDevice(&properties.location.id);
    if (status != CUDA_SUCCESS) return status;
    return cuMemGetAllocationGranularity(granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
}
extern "C" int share_device_mapping(const void* address, size_t bytes, const int* peers, int count) {
    size_t granularity;
    auto status = device_allocation_granularity(&granularity);
    if (status != CUDA_SUCCESS) return status;
    CUmemAccessDesc access[8]{};
    for (int index = 0; index < count; ++index) {
        access[index].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[index].location.id = peers[index];
        access[index].flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
    }
    size_t capacity = (bytes + granularity - 1) / granularity * granularity;
    return cuMemSetAccess(reinterpret_cast<CUdeviceptr>(address), capacity, access, count);
}
extern "C" int normalize_projection(float* values, const float* gain, int batch, int width) {
    return submit(normalize_projection_kernel, batch, 128, reduction_storage(), gain, values, batch, ordered_reduction, width);
}
extern "C" int store_index_keys(const float* keys, const float* gain, const float* rotations, const uint64_t* records, int batch, int source) {
    return submit(store_index_keys_kernel, batch, 128, reduction_storage(128), gain, keys, records, rotations, batch, ordered_reduction, source);
}
extern "C" int prepare_index_queries(float* queries, float* weights, const float* rotations, const uint64_t* records, int batch) {
    if (batch < 16) return submit(encode_index_queries_4_kernel, dim3(8, batch), 512, 0, queries, records, rotations, weights, batch);
    return submit(encode_index_queries_16_kernel, dim3(2, batch), 512, 0, queries, records, rotations, weights, batch);
}
extern "C" int select_index_history(const uint64_t* records, const float* queries, const float* weights, float* scores, int* candidates, int* selected, int batch, int ratio, int source, int write_candidates, int extent) {
    int blocks = (extent / ratio + 7) / 8;
    int limit = source == 3 ? 2048 : 512;
    for (int peaks = write_candidates && blocks > limit; peaks >= 0; --peaks) {
        int groups = peaks ? blocks : std::min(blocks, limit);
        int status = submit(score_index_history_kernel, dim3(std::min((groups + 7) / 8, %d), batch), 128, 32 * (128 + 1) * sizeof(float), candidates, queries, records, scores, weights, batch, groups, peaks, ratio, source);
        if (status) return status;
        status = submit(select_index_rows_kernel, batch, 256, 266 * sizeof(int), candidates, records, scores, selected, batch, peaks, ratio, source);
        if (status) return status;
    }
    return 0;
}
extern "C" int project_pair(const float* inputs, const float* weights, const float* gates, const uint64_t* pairs,
                            const uint64_t* records, int batch, int source) {
    return submit(project_pair_kernel, dim3(512, batch), 32, 0, gates, inputs, pairs, records, weights, batch, source);
}
extern "C" int normalize_compressed_projection(const uint64_t* pairs, const uint64_t* records, const float* gain,
                                                float* result, int batch, int source) {
    return submit(normalize_compressed_projection_kernel, batch, 128, 512 * sizeof(float) + reduction_storage(512), gain, pairs, records, result, batch, ordered_reduction, source);
}
extern "C" int distribute_queries(float* values, const float* gain, const uint64_t* destinations, int batch, int partitions) {
    return submit(distribute_queries_kernel, batch, 128, reduction_storage(1280), destinations, gain, values, batch, ordered_reduction, partitions);
}
extern "C" int cache_attention_input(const uint64_t* records, const float* keys, const float* gain, const float* rotations,
                                     const float* compressed, uint64_t* history, const int* selected,
                                     int batch, int layer, int ratio, int source, int write_compressed) {
    if (selected) return submit(cache_indexed_kernel, dim3(6, batch), 128, reduction_storage(512), compressed, gain, history, keys, records, rotations, selected, batch, layer, ordered_reduction, ratio, source, write_compressed);
    return submit(cache_shared_kernel, dim3(6, batch), 128, reduction_storage(512), compressed, gain, history, keys, records, rotations, batch, layer, ordered_reduction, ratio, source, write_compressed);
}
static constexpr unsigned shared_attention_bytes = (16 * 512 + 8 * 64) * sizeof(float);
extern "C" int attend_shared(const float* query, const uint64_t* history, const float* sink, float* result, int batch) {
    return submit(shared_attention_kernel, dim3(8, batch), 512, shared_attention_bytes, history, query, result, sink, batch, 64);
}
extern "C" int append_rotation(KernelChain* chain, float* queries, const float* rotations, const uint64_t* records,
                               int batch, int heads, float direction) {
    void* arguments[] = {&queries, &records, &rotations, &batch, &direction, &heads};
    return chain->append(reinterpret_cast<const void*>(rotate_heads_kernel), dim3(heads, batch), 32, arguments);
}
extern "C" int append_attention(KernelChain* chain, const float* query, const uint64_t* history, const float* sink,
                                float* result, int batch, int heads, int grouped) {
    void* arguments[] = {&history, &query, &result, &sink, &batch, &heads};
    if (!grouped) return chain->append(reinterpret_cast<const void*>(direct_attention_kernel), dim3(heads, batch), 256, arguments, (8 * 512 + 64) * sizeof(float));
    return chain->append(reinterpret_cast<const void*>(shared_attention_kernel), dim3(heads / 8, batch), 512, arguments, shared_attention_bytes);
}
extern "C" int append_attention_output(KernelChain* chain, const float* source, const float* rotations,
                                      const uint64_t* records, float* result, int batch, int heads) {
    void* arguments[] = {&records, &result, &rotations, &source, &batch, &heads};
    return chain->append(reinterpret_cast<const void*>(quantize_attention_output_kernel), dim3(16, heads, batch), 32, arguments);
}
extern "C" int quantize_attention_output(const float* source, const float* rotations, const uint64_t* records,
                                        float* result, int batch, int heads) {
    return append_attention_output(&recording, source, rotations, records, result, batch, heads);
}
extern "C" int append_gather(KernelChain* chain, const float* source, const uint64_t* destinations,
                             int batch, int partitions, int rank, int width) {
    void* arguments[] = {&destinations, &source, &batch, &partitions, &rank, &width};
    return chain->append(reinterpret_cast<const void*>(gather_projection_kernel), dim3(width / 32, batch), 32, arguments);
}
""" % index_stripes
