import tilelang.language as language
from rwkernel.common.layout import (
    attention_block_rows, context_tokens, index_offset, page_rows, rotation_rows, score_rows,
    segment_rows, segments, table_size, window_pages,
)
from .mixing import product, rounded, squared_norm
from .experts import quantized_lane, quantized_value
from rwkernel.common.quantization import decode_float4_e2m1

batch = language.dynamic("batch")
score_stride = language.dynamic("score_stride")
heads = language.dynamic("heads")
width = language.dynamic("width")
index_stripes = 512
index_product_stride = 64 + 4
selection_threads = 512
selection_buckets = 256 + selection_threads // 32
cache_row_bytes = 512 * 2


@language.macro
def segment_address(records, sample, base, source, row):
    table = language.make_tensor_from_addr(records[sample, 0], (table_size,), "uint64")
    return table[base + source * segments + row // segment_rows]


@language.macro
def fold_score_pairs(totals, lane, offset, distance):
    first = (lane & distance) == 0
    for index in language.unroll(offset):
        kept = language.Select(first, totals[index], totals[index + offset])
        sent = language.Select(first, totals[index + offset], totals[index])
        totals[index] = kept + language.shfl_xor(sent, distance, 32)


@language.macro
def score_index_block(records, candidates, scores, query_tile, factors, sample, thread, block, count,
                      restricted, visible, source, peaks, matrix=False):
    lane = thread % 8
    keys = language.alloc_local((4, 4, 4), "float32")
    score = language.alloc_local((1,), "float32")
    score[0] = 0.0
    groups_by_slot = language.alloc_local((2,), "int32")
    for offset in language.unroll(2):
        item = language.min(block * 2 + offset, count - 1)
        groups_by_slot[offset] = language.if_then_else(peaks == 0 and restricted, candidates[sample, item], item)
        address = segment_address(records, sample, index_offset, source, groups_by_slot[offset] * 8)
        words = language.make_tensor_from_addr(address, (segment_rows, 17), "uint32")
        for row in language.unroll(2):
            index = language.min(groups_by_slot[offset] * 8 + row * 4 + thread % 32 // 8, visible - 1) % segment_rows
            for part in language.unroll(4):
                for piece in language.unroll(4):
                    code = language.Cast("uint8", words[index, part * 4 + piece] >> (lane * 4))
                    keys[offset * 2 + row, part, piece] = decode_float4_e2m1(
                        code, 0, words[index, 16], part)
    for head in language.unroll(32, annotations={"pragma_unroll_factor": 4}):
        products = language.alloc_local((4, 4), "float32")
        for row in language.unroll(4):
            for piece in language.unroll(4):
                products[row, piece] = 0.0
        for part in language.unroll(4):
            query = language.alloc_local((4,), "float32")
            for piece in language.vectorized(4):
                query[piece] = (language.Cast("float32", query_tile[head, part * 32 + piece * 8 + lane])
                                if matrix else query_tile[head, part, lane, piece])
            for piece in language.unroll(4):
                for row in language.unroll(4):
                    products[row, piece] += query[piece] * keys[row, part, piece]
        totals = language.alloc_local((4,), "float32")
        for row in language.unroll(4):
            totals[row] = ((products[row, 0] + products[row, 2])
                           + (products[row, 1] + products[row, 3]))
        for stage in language.unroll(2):
            fold_score_pairs(totals, lane, 2 >> stage, 4 >> stage)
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


@language.prim_func
def score_index_history(
    records: language.Tensor((batch, 2), "uint64"),
    queries: language.Tensor((batch, 32, 128), "float32"),
    weights: language.Tensor((batch, 32), "float32"),
    scores: language.Tensor((batch, score_stride), "float32"),
    candidates: language.Tensor((batch, 2048), "int32"),
    ratio: language.int32,
    source: language.int32,
    peaks: language.int32,
    groups: language.int32,
    first_group: language.int32,
    stripes: language.int32,
):
    with language.Kernel(stripes, batch, threads=128) as (stripe, sample):
        thread = language.get_thread_binding()
        lane = thread % 8
        visible = language.truncdiv(language.Cast("int32", records[sample, 1]) + 1, ratio)
        limit = language.if_then_else(source == 3, 2048, 512)
        restricted = visible > limit * 8
        count = language.min(groups, language.ceildiv(visible, 8))
        if visible > 512 and (peaks == 0 or restricted) and first_group + stripe * 8 < count:
            factors = language.alloc_shared((32,), "float32")
            if thread < 32:
                factors[thread] = weights[sample, thread]
            query_tile = language.alloc_shared((32, 4, 8, 4), "float32")
            for head in language.unroll(32):
                query_tile[head, thread // 32, lane, thread % 32 // 8] = queries[sample, head, thread]
            language.sync_threads()
            first_block = first_group // 2 + stripe * 4 + thread // 32
            for iteration in language.serial(language.ceildiv(language.ceildiv(count, 2) - first_block, stripes * 4)):
                block = first_block + iteration * stripes * 4
                score_index_block(records, candidates, scores, query_tile, factors, sample, thread, block, count,
                                  restricted, visible, source, peaks)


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
    for warp in language.unroll(selection_threads // 32 - 1):
        if thread // 32 > warp:
            total[0] += buckets[256 + warp]
    return total[0] - value


@language.macro
def select_restricted_rows(scores, candidates, selected, sample, thread, count, state, buckets):
    stronger = language.alloc_shared((selection_threads,), "uint32")
    equal = language.alloc_shared((selection_threads,), "uint32")
    for part in language.unroll(32, annotations={"pragma_unroll_factor": 4}):
        slot = part * selection_threads + thread
        value = language.alloc_local((1,), "int32")
        value[0] = -1
        if slot < count:
            value[0] = score_order(scores[sample, slot])
        greater = language.Cast("uint32", language.ballot_sync(value[0] > state[0]))
        tied = language.Cast("uint32", language.ballot_sync(value[0] == state[0]))
        if thread % 32 == 0:
            stronger[slot // 32] = greater
            equal[slot // 32] = tied
    language.sync_threads()
    active = language.alloc_local((1,), "uint32")
    matches = language.alloc_local((1,), "uint32")
    active[0] = stronger[thread]
    matches[0] = equal[thread]
    higher = language.call_extern("int32", "__popc", active[0])
    same = language.call_extern("int32", "__popc", matches[0])
    prefix = preceding_count((higher << 18) + same, thread, buckets)
    ties = prefix & ((1 << 18) - 1)
    rank = language.alloc_local((1,), "int32")
    rank[0] = (prefix >> 18) + language.min(ties, state[1])
    allowance = language.alloc_local((1,), "int32")
    allowance[0] = language.max(0, language.min(same, state[1] - ties))
    for item in language.serial(allowance[0]):
        active[0] |= matches[0] & (language.uint32(0) - matches[0])
        matches[0] &= matches[0] - language.uint32(1)
    while active[0] != 0:
        position = thread * 32 + language.call_extern("int32", "__ffs", active[0]) - 1
        selected[sample, rank[0]] = candidates[sample, position // 8] * 8 + position % 8
        rank[0] += 1
        active[0] &= active[0] - language.uint32(1)


@language.prim_func
def select_index_rows(
    records: language.Tensor((batch, 2), "uint64"),
    scores: language.Tensor((batch, score_stride), "float32"),
    candidates: language.Tensor((batch, 2048), "int32"),
    selected: language.Tensor((batch, 512), "int32"),
    ratio: language.int32,
    source: language.int32,
    peaks: language.int32,
):
    with language.Kernel(batch, threads=selection_threads) as sample:
        thread = language.get_thread_binding()
        visible = language.truncdiv(language.Cast("int32", records[sample, 1]) + 1, ratio)
        limit = language.if_then_else(source == 3, 2048, 512)
        restricted = visible > limit * 8
        if visible > 512 and (peaks == 0 or restricted):
            available = language.ceildiv(visible, 8)
            last = language.if_then_else(peaks == 0 and restricted, candidates[sample, limit - 1], available - 1)
            missing = language.if_then_else(last == available - 1, available * 8 - visible, 0)
            bound = language.alloc_local((1,), "int32")
            bound[0] = language.if_then_else(peaks != 0, available, language.min(available, limit) * 8 - missing)
            count = bound[0]
            buckets = language.alloc_shared((selection_buckets,), "int32")
            state = language.alloc_shared((2,), "int32")
            if thread == 0:
                state[0] = 0
                state[1] = language.if_then_else(peaks != 0, limit, 512)
            for pass_number in language.unroll(2):
                if thread < 256:
                    buckets[thread] = 0
                language.sync_threads()
                for part in language.unroll(language.ceildiv(count, selection_threads),
                                            annotations={"pragma_unroll_factor": 4}):
                    slot = part * selection_threads + thread
                    if slot < count:
                        order = score_order(scores[sample, slot])
                        if pass_number == 0 or order >> 8 == state[0] >> 8:
                            language.atomic_add(buckets[(order >> ((1 - pass_number) * 8)) & 255], 1)
                language.sync_threads()
                required = language.alloc_local((1,), "int32")
                required[0] = state[1]
                size = language.if_then_else(thread < 256, buckets[255 - thread], 0)
                skipped = preceding_count(size, thread, buckets)
                if skipped < required[0] and required[0] <= skipped + size:
                    state[0] += (255 - thread) << ((1 - pass_number) * 8)
                    state[1] = required[0] - skipped
                language.sync_threads()
            if source == 3 and peaks == 0 and restricted:
                select_restricted_rows(scores, candidates, selected, sample, thread, count, state, buckets)
            else:
                start = language.truncdiv(count * thread, selection_threads)
                end = language.truncdiv(count * (thread + 1), selection_threads)
                totals = language.alloc_local((1,), "int32")
                totals[0] = 0
                for slot in language.unroll(start, end, annotations={"pragma_unroll_factor": 4}):
                    order = score_order(scores[sample, slot])
                    totals[0] += language.Select(order > state[0], 1 << 18, language.Cast("int32", order == state[0]))
                prefix = preceding_count(totals[0], thread, buckets)
                ties = prefix & ((1 << 18) - 1)
                rank = language.alloc_local((1,), "int32")
                allowance = language.alloc_local((1,), "int32")
                rank[0] = (prefix >> 18) + language.min(ties, state[1])
                allowance[0] = state[1] - ties
                for slot in language.unroll(start, end, annotations={"pragma_unroll_factor": 4}):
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


projection_widths = (512, 1280, 5120)


def normalize_projection(channels):
    @language.prim_func
    def normalize(
        values: language.Tensor((batch, channels), "float32"),
        gain: language.Tensor((channels,), "float32"),
        ordered: language.int32,
    ):
        with language.Kernel(batch, threads=128) as sample:
            normalize_row(values, sample, gain, values, sample, channels, ordered)
    return normalize.with_attr("global_symbol", f"normalize_projection_{channels}")


partitions = language.dynamic("partitions")


@language.prim_func
def distribute_queries(
    values: language.Tensor((batch, 1280), "float32"),
    gain: language.Tensor((1280,), "float32"),
    partitions: language.int32,
    destination_1: language.uint64,
    destination_2: language.uint64,
    destination_3: language.uint64,
    destination_4: language.uint64,
    destination_5: language.uint64,
    destination_6: language.uint64,
    destination_7: language.uint64,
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
        for rank, address in enumerate((destination_1, destination_2, destination_3,
                                        destination_4, destination_5, destination_6, destination_7), 1):
            if rank < partitions:
                peer = language.make_tensor_from_addr(address, (batch, 1280), "float32")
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
            address = segment_address(records, sample, index_offset, source, row)
            packed = language.make_tensor_from_addr(address, (segment_rows, 68), "uint8")
            if thread % 2 == 0:
                packed[row % segment_rows, thread // 2] = language.Cast("uint8", code[0] | (high << 4))
            if thread % 32 == 0:
                packed[row % segment_rows, 64 + thread // 32] = language.Cast("uint8", exponent[0])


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
def attention_positions(
    requests: language.Tensor((1,), "uint64"),
    spans: language.Tensor((batch, 6), "uint64"),
    records: language.Tensor((batch, 2), "uint64"),
    pairs: language.Tensor((batch,), "uint64"),
):
    with language.Kernel(language.ceildiv(batch, 4), threads=128) as block:
        thread = language.get_thread_binding()
        request = block * 4 + thread // 32
        if request < language.Cast("int32", requests[0]):
            table = spans[request, 0]
            first = language.Cast("int32", spans[request, 1])
            destination = language.Cast("int32", spans[request, 2])
            length = language.Cast("int32", spans[request, 3])
            base = spans[request, 4]
            capacity = language.Cast("int32", spans[request, 5])
            for offset in language.serial(thread % 32, length, 32):
                position = first + offset
                row = destination + offset
                records[row, 0] = table
                records[row, 1] = spans[request, 1] + language.Cast("uint64", offset)
                slot = position // 2 % capacity
                pairs[row] = base + language.Cast("uint64", slot * 2 * 3 * 2 * 512 * 4)


def project_pair(tile):
    warps = 4 if tile == 16 else 1

    @language.prim_func
    def project(
        inputs: language.Tensor((batch, 5120), "float32"),
        weights: language.Tensor((512, 5120), "float32"),
        gates: language.Tensor((512, 5120), "float32"),
        pairs: language.Tensor((batch,), "uint64"),
        records: language.Tensor((batch, 2), "uint64"),
        source: language.int32,
    ):
        with language.Kernel(512 // warps, language.ceildiv(batch, tile), threads=warps * 32) as (stripe, block):
            thread = language.get_thread_binding()
            lane = thread % 32
            row = stripe * warps + thread // 32
            total = language.alloc_local((tile, 2), "float32")
            language.clear(total)
            for group in language.unroll(160, annotations={"pragma_unroll_factor": 4}):
                column = group * 32 + lane
                weight = weights[row, column]
                gate = gates[row, column]
                for index in language.unroll(tile):
                    sample = language.min(block * tile + index, batch - 1)
                    value = inputs[sample, column]
                    total[index, 0] += weight * value
                    total[index, 1] += gate * value
            for index in language.unroll(tile):
                sample = block * tile + index
                left = language.warp_reduce_sum(total[index, 0])
                right = language.warp_reduce_sum(total[index, 1])
                if lane == 0 and sample < batch:
                    pair = language.make_tensor_from_addr(pairs[sample], (2, 3, 2, 512), "float32")
                    position = language.Cast("int32", records[sample, 1]) % 2
                    pair[position, source, 0, row] = left
                    pair[position, source, 1, row] = right

    return project.with_attr("global_symbol", f"project_pair_{tile}")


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


def history_cache(indexed, *, store_only=False, replicated=False):
    ranks = 8 if replicated else 1
    sections = 5 if store_only else 6

    @language.prim_func
    def cache_shared(
        records: language.Tensor((batch, 2), "uint64"),
        keys: language.Tensor((batch, 512), "float32"),
        gain: language.Tensor((512,), "float32"),
        rotations: language.Tensor((context_tokens, 32, 2), "float32"),
        ordered: language.int32,
        compressed: language.Tensor((batch, 512), "float32"),
        history: language.Tensor((batch * ranks, 641), "uint64"),
        selected: language.Tensor((batch, 512), "int32"),
        layer: language.int32,
        ratio: language.int32,
        source: language.int32,
        write_compressed: language.int32,
    ):
        with language.Kernel(sections * ranks, batch, threads=128) as (block, sample):
            rank = block // sections
            section = block % sections
            destination = rank * batch + sample
            lane = language.get_thread_binding()
            position = language.Cast("int32", records[sample, 1])
            length = position + 1
            if indexed:
                tables = language.make_tensor_from_addr(records[sample, 0], (ranks, table_size), "uint64")
                owner = language.if_then_else(tables[rank, 0] == 0, 0, rank) if replicated else rank
                table_address = records[sample, 0] + language.Cast("uint64", owner * table_size * 8)
                table = language.make_tensor_from_addr(table_address, (table_size,), "uint64")
                page = language.make_tensor_from_addr(table[position // page_rows % window_pages], (40, page_rows, 512), "bfloat16")
            else:
                owner = rank
                table = language.make_tensor_from_addr(records[sample, 0], (language.ceildiv(length, page_rows),), "uint64")
                page = language.make_tensor_from_addr(table[position // page_rows], (44, page_rows, 512), "bfloat16")
            if section == 0:
                if owner == rank:
                    store_key_row(keys, gain, rotations, page, sample, position, layer, position % page_rows, ordered)
            else:
                index = (section - 1) * 128 + lane
                if write_compressed != 0 and index < 512 and owner == rank:
                    if indexed:
                        if length % ratio == 0:
                            row = language.truncdiv(position, ratio)
                            address = table[window_pages + (source - 40) * segments + row // segment_rows]
                            segment = language.make_tensor_from_addr(address, (segment_rows, 512), "bfloat16")
                            segment[row % segment_rows, index] = compressed_lane(compressed, sample, index, rotations, position, ratio)
                    else:
                        page[source, position % page_rows, index] = compressed_lane(compressed, sample, index, rotations, position, ratio)
                if not store_only:
                    limit = language.Cast("int32", records[sample, 1] >> 32)
                    # A transient prompt may omit entire decoder layers on early
                    # chunks. Do not address window rows that were never stored.
                    floor = language.if_then_else(
                        layer <= 20, 0, language.if_then_else(
                            (limit & 1073741824) != 0,
                            language.min(position, language.max(
                                0, ((limit & 1073741823) ^ 536870912) - 536870912
                                + (layer - 21) * (page_rows - 1))),
                            limit))
                    window = language.min(length - floor, page_rows)
                    visible = language.if_then_else(source == 0, 0, language.truncdiv(length, ratio))
                    count = window + language.min(visible, 512)
                    if index == 0:
                        history[destination, 0] = language.Cast("uint64", count)
                    if index < count:
                        if indexed:
                            if index < window:
                                row = length - window + index
                                offset = (layer * page_rows + row % page_rows) * cache_row_bytes
                                history[destination, index + 1] = table[row // page_rows % window_pages] + language.Cast("uint64", offset)
                            else:
                                slot = index - window
                                row = language.if_then_else(visible > 512, selected[sample, slot], slot)
                                base = table[window_pages + (source - 40) * segments + row // segment_rows]
                                history[destination, index + 1] = base + language.Cast("uint64", (row % segment_rows) * cache_row_bytes)
                        else:
                            row = language.if_then_else(index < window, length - window + index, (index - window + 1) * ratio - 1)
                            level = language.if_then_else(index < window, layer, source)
                            offset = (level * page_rows + row % page_rows) * cache_row_bytes
                            history[destination, index + 1] = table[row // page_rows] + language.Cast("uint64", offset)
    if replicated:
        return cache_shared.with_attr("global_symbol", "store_replicated_replay_source" if store_only else "cache_replicated_attention_input")
    if store_only:
        return cache_shared.with_attr("global_symbol", "store_replay_source")
    return cache_shared.with_attr("global_symbol", "cache_indexed" if indexed else "cache_shared")


history_groups = (1, 2, 4, 8)


def history_attention(group, projected=True, padded_load=False, paired=False):
    grouped = group == 8
    tile = 16 if grouped else 8
    warps_per_head = tile // group
    channels = 16 // warps_per_head
    stripes = attention_block_rows // tile
    heads_per_section = 8 // stripes
    stripes_per_step = 2 if paired else 1
    rows_per_step = tile * stripes_per_step
    storage = "bfloat16" if paired else "float32"
    symbol = f"project_history_{group}" + ("_paired" if paired else "")

    def slots(count):
        if paired:
            return language.unroll(count, annotations={"pragma_unroll_factor": 2})
        return language.serial(count) if grouped else language.unroll(count)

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
            rows = language.alloc_shared((tile, 8, 32, 2), "float32")
            scores = language.alloc_shared((group, attention_block_rows), "float32")
            keys = language.alloc_local((stripes, 16), "float32")
            maximum = language.alloc_local((1,), "float32")
            denominator = language.alloc_local((1,), "float32")
            output = language.alloc_local((channels,), "float32")
            maximum[0] = -1.0e30
            denominator[0] = 0.0
            for index in language.unroll(channels):
                output[index] = 0.0
            if projected:
                rotated = language.alloc_local((channels,), "float32")
                source = language.min(sample, query.shape[0] - 1)
                position = language.if_then_else(start + channels * 32 > 448, language.Cast("int32", positions[sample, 1]), 0)
                for index in language.unroll(channels):
                    channel = start + index * 32 + lane
                    rotated[index] = query[source, head, channel]
                    if channel >= 448:
                        rotated[index] = rounded(rotated_lane(rotated[index], rotations, position, channel, 1.0))
            pointers = language.alloc_local((2,), "uint64")
            for section in language.unroll(2):
                pointers[section] = history[sample, language.min(section * 32 + lane + 1, length)]
            for block in language.serial(language.ceildiv(length, attention_block_rows)):
                for index in language.unroll(channels):
                    channel = start + index * 32 + lane
                    if projected:
                        rows[owner, start // 64 + index // 2, lane, index % 2] = rotated[index]
                    else:
                        rows[owner, start // 64 + index // 2, lane, index % 2] = query[sample, head, channel]
                count = language.min(length - block * attention_block_rows, attention_block_rows)
                for stripe in language.unroll(stripes):
                    row = stripe * tile + warp
                    pointer = language.call_extern("uint64", "__shfl_sync", language.uint32(4294967295),
                                                   pointers[stripe * tile // 32], row % 32)
                    if padded_load or row < count:
                        values = language.make_tensor_from_addr(pointer, (512,), "bfloat16")
                        for index in language.unroll(16):
                            keys[stripe, index] = language.Cast("float32", values[index * 32 + lane])
                    else:
                        for index in language.unroll(16):
                            keys[stripe, index] = -0.0
                language.sync_threads()
                following = (block + 1) * attention_block_rows
                if following < length:
                    for section in language.unroll(2):
                        pointers[section] = history[sample, language.min(following + section * 32 + lane + 1, length)]
                for section in language.unroll(group // heads_per_section):
                    totals = language.alloc_local((8,), "float32")
                    for index in language.unroll(8):
                        totals[index] = 0.0
                    for index in language.unroll(16):
                        for target in language.unroll(heads_per_section):
                            value = rows[section * heads_per_section + target, index // 2, lane, index % 2]
                            for stripe in language.unroll(stripes):
                                totals[target * stripes + stripe] += value * keys[stripe, index]
                    for stage in language.unroll(3):
                        fold_score_pairs(totals, lane, 4 >> stage, 16 >> stage)
                    for stage in language.unroll(2):
                        totals[0] += language.shfl_xor(totals[0], 2 >> stage, 32)
                    if lane % 4 == 0:
                        target = section * heads_per_section + lane // 4 // stripes
                        row = lane // 4 % stripes * tile + warp
                        score = totals[0] * (512 ** -0.5)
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
                if not grouped:
                    coefficients = language.alloc_local((2,), "float32")
                    for section in language.unroll(2):
                        coefficients[section] = language.Cast("float32", language.Cast("bfloat16", probabilities[section]))
                factor = language.exp(previous[0] - maximum[0])
                denominator[0] *= factor
                for index in language.unroll(channels):
                    output[index] *= factor
                history_values = language.view(rows, (rows_per_step, 8, 32, 2), storage)
                for section in language.unroll(stripes // stripes_per_step):
                    first = section * rows_per_step
                    if first < count:
                        for part in language.unroll(stripes_per_step):
                            stripe = section * stripes_per_step + part
                            for index in language.unroll(16):
                                key = keys[stripe, index]
                                value = key if not padded_load else language.Select(stripe * tile + warp < count, key, -0.0)
                                history_values[part * tile + warp, index // 2, lane, index % 2] = language.Cast(storage, value)
                        language.sync_threads()
                        for slot in slots(language.min(count - first, rows_per_step) if grouped else rows_per_step):
                            row = first + slot
                            probability = language.call_extern("float32", "__shfl_sync", language.uint32(4294967295),
                                                               probabilities[first // 32], row % 32)
                            denominator[0] += probability
                            if grouped:
                                coefficient = language.Cast("float32", language.Cast("bfloat16", probability))
                            else:
                                coefficient = language.call_extern("float32", "__shfl_sync", language.uint32(4294967295),
                                                                   coefficients[first // 32], row % 32)
                            for index in language.unroll(channels):
                                value = history_values[slot, start // 64 + index // 2, lane, index % 2]
                                output[index] += coefficient * language.Cast("float32", value)
                        language.sync_threads()
            denominator[0] += language.exp(sink[head] - maximum[0])
            for index in language.unroll(channels):
                channel = start + index * 32 + lane
                output[index] = rounded(output[index] / denominator[0])
                if projected:
                    if channel >= 448:
                        output[index] = rotated_lane(output[index], rotations, position, channel, -1.0)
                    output[index] = quantized_lane(output[index])
                result[sample, head, channel] = output[index]

    if projected:
        sources = language.dynamic("sources")

        @language.prim_func
        def project_attention(
            query: language.Tensor((sources, heads, 512), "float32"),
            history: language.Tensor((batch, 641), "uint64"),
            sink: language.Tensor((heads,), "float32"),
            result: language.Tensor((batch, heads, 512), "float32"),
            rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
            positions: language.Tensor((batch, 2), "uint64"),
        ):
            apply(query, history, sink, result, rotations, positions)
        return project_attention.with_attr("global_symbol", symbol)

    @language.prim_func
    def attend(
        query: language.Tensor((batch, heads, 512), "float32"),
        history: language.Tensor((batch, 641), "uint64"),
        sink: language.Tensor((heads,), "float32"),
        result: language.Tensor((batch, heads, 512), "float32"),
    ):
        apply(query, history, sink, result, None, None)
    return attend.with_attr("global_symbol", "shared_attention")


@language.prim_func
def gather_projection(
    source: language.Tensor((batch, width, 4), "float32"),
    partitions: language.int32,
    destination_0: language.uint64,
    destination_1: language.uint64,
    destination_2: language.uint64,
    destination_3: language.uint64,
    destination_4: language.uint64,
    destination_5: language.uint64,
    destination_6: language.uint64,
    destination_7: language.uint64,
    rank: language.int32,
):
    with language.Kernel(width // 128, batch, threads=128) as (group, sample):
        column = group * 128 + language.get_thread_binding()
        language.assume(0 <= rank and rank < partitions)
        value = language.alloc_local((4,), "float32")
        maximum = language.alloc_local((1,), "float32")
        maximum[0] = 0.0001
        for index in language.vectorized(4):
            value[index] = source[sample, column, index]
        for index in language.unroll(4):
            value[index] = rounded(value[index])
            maximum[0] = language.max(maximum[0], language.abs(value[index]))
        for step in language.unroll(3):
            maximum[0] = language.max(maximum[0], language.shfl_xor(maximum[0], 1 << step, 32))
        for index in language.unroll(4):
            value[index] = quantized_value(value[index], maximum[0])
        for target, address in enumerate((destination_0, destination_1, destination_2, destination_3,
                                        destination_4, destination_5, destination_6, destination_7)):
            if target < partitions:
                destination = language.make_tensor_from_addr(address, (batch, partitions, width, 4), "float32")
                for index in language.vectorized(4):
                    destination[sample, rank, column, index] = value[index]


history_launches = "\n".join(
    f"        case {group}: return chain->append(reinterpret_cast<const void*>({kernel}), "
    f"dim3(heads / {group}, batch), {threads}, arguments, ({threads // 32} * 512 + {group} * {attention_block_rows}) * sizeof(float));"
    for group in history_groups for threads in [512 if group == 8 else 256]
    for kernel in ["batch >= 128 ? project_history_8_paired_kernel : project_history_8_kernel"
                   if group == 8 else f"project_history_{group}_kernel"]
)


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
extern "C" int share_device_mapping(const void* address, size_t bytes, const int* peers, int count, int writer) {
    size_t granularity;
    auto status = device_allocation_granularity(&granularity);
    if (status != CUDA_SUCCESS) return status;
    CUmemAccessDesc access[8]{};
    for (int index = 0; index < count; ++index) {
        access[index].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[index].location.id = peers[index];
        access[index].flags = peers[index] == writer ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
    }
    size_t capacity = (bytes + granularity - 1) / granularity * granularity;
    return cuMemSetAccess(reinterpret_cast<CUdeviceptr>(address), capacity, access, count);
}
extern "C" int normalize_projection(float* values, const float* gain, int batch, int width) {
    switch (width) {
""" + "".join(f"        case {channels}: return submit(normalize_projection_{channels}_kernel, batch, 128, reduction_storage(width), gain, values, batch, ordered_reduction);\n"
              for channels in projection_widths) + """
        default: return cudaErrorInvalidValue;
    }
}
extern "C" int store_index_keys(const float* keys, const float* gain, const float* rotations, const uint64_t* records, int batch, int source) {
    return submit(store_index_keys_kernel, batch, 128, reduction_storage(128), gain, keys, records, rotations, batch, ordered_reduction, source);
}
extern "C" int prepare_index_queries(float* queries, float* weights, const float* rotations, const uint64_t* records, int batch) {
    if (batch < 16) return submit(encode_index_queries_4_kernel, dim3(8, batch), 512, 0, queries, records, rotations, weights, batch);
    return submit(encode_index_queries_16_kernel, dim3(2, batch), 512, 0, queries, records, rotations, weights, batch);
}
extern "C" int index_score_stride(int extent) {
    return extent <= %d ? (extent + 7) / 8 * 8 : %d;
}
constexpr unsigned history_matrix_bytes(unsigned heads) {
    return (heads + 64) * 512 * 2 + heads * 64 * 6 + heads * sizeof(float);
}
extern "C" int prepare_history_matrix() {
#if RWKERNEL_BFLOAT16
    int status = cudaFuncSetAttribute(project_owned_history_matrix_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, history_matrix_bytes(16));
    if (status) return status;
    status = cudaFuncSetAttribute(project_packed_history_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, history_matrix_bytes(8));
    if (status) return status;
    return cudaFuncSetAttribute(project_history_matrix_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, history_matrix_bytes(8));
#else
    return cudaErrorNotSupported;
#endif
}
extern "C" int set_attention_matrices(int index, int history) {
    if (!RWKERNEL_BFLOAT16 && (index || history)) return cudaErrorNotSupported;
    index_matrix = index;
    history_matrix = history;
    return cudaSuccess;
}
static int score_index(KernelChain* chain, int* candidates, const float* queries, const uint64_t* records, float* scores,
                       const float* weights, int batch, int first, int groups, int peaks, int ratio, int stride, int source, int stripes) {
    void* arguments[] = {&candidates, &queries, &records, &scores, &weights, &batch, &first, &groups, &peaks, &ratio, &stride, &source, &stripes};
#if RWKERNEL_BFLOAT16
    if (index_matrix)
        return chain->append(reinterpret_cast<const void*>(score_index_matrix_kernel), dim3(stripes, batch), 128, arguments,
                             32 * sizeof(float) + (32 + 64) * 128 * 2 + 16 * %d * sizeof(float) + 4 * sizeof(int));
#endif
    return chain->append(reinterpret_cast<const void*>(score_index_history_kernel), dim3(stripes, batch), 128, arguments, 32 * (128 + 1) * sizeof(float));
}
extern "C" int append_index_segment(KernelChain* chain, const uint64_t* records, const float* queries, const float* weights,
                                    float* scores, int* candidates, int batch, int ratio, int source, int number) {
    int stride = %d;
    int first = number * %d;
    int groups = first + %d;
    int peaks = 1;
    int stripes = (%d + batch - 1) / batch;
    return score_index(chain, candidates, queries, records, scores, weights, batch, first, groups, peaks, ratio, stride, source, stripes);
}
static int select_groups(int stride, const uint64_t* records, float* scores, int* candidates, int* selected, int batch, int ratio, int source, int peaks) {
    return submit(select_index_rows_kernel, batch, %d, %d * sizeof(int), candidates, records, scores, selected, batch, peaks, ratio, stride, source);
}
extern "C" int select_index_groups(const uint64_t* records, float* scores, int* candidates, int* selected, int batch, int ratio, int source, int peaks) {
    return select_groups(%d, records, scores, candidates, selected, batch, ratio, source, peaks);
}
extern "C" int select_index_history(const uint64_t* records, const float* queries, const float* weights, float* scores, int* candidates, int* selected, int batch, int ratio, int source, int write_candidates, int extent) {
    int stride = index_score_stride(extent);
    int blocks = (extent / ratio + 7) / 8;
    int limit = source == 3 ? 2048 : 512;
    for (int peaks = write_candidates && blocks > limit; peaks >= 0; --peaks) {
        int groups = peaks ? blocks : std::min(blocks, limit);
        int stripe_limit = groups <= %d && batch > 32 ? (%d + batch - 1) / batch : %d;
        // Large prefill batches supply parallelism across samples. Bound
        // the number of CTAs that have to reload the same query and weights.
        if (groups > %d && batch >= 128) stripe_limit = (4096 + batch - 1) / batch;
        int stripes = std::min((groups + 7) / 8, stripe_limit);
        int status = score_index(&recording, candidates, queries, records, scores, weights, batch, 0, groups, peaks, ratio, stride, source, stripes);
        if (status) return status;
        status = select_groups(stride, records, scores, candidates, selected, batch, ratio, source, peaks);
        if (status) return status;
    }
    return 0;
}
extern "C" int expand_attention_windows(const uint64_t* requests, uint64_t* records, uint64_t* pairs, int batch) {
    return submit(attention_positions_kernel, (batch + 3) / 4, 128, 0, pairs, records, requests, requests + 1, batch);
}
extern "C" int project_pair(const float* inputs, const float* weights, const float* gates, const uint64_t* pairs,
                            const uint64_t* records, int batch, int source) {
    if (batch == 1) return submit(project_pair_1_kernel, 512, 32, 0, gates, inputs, pairs, records, weights, batch, source);
    if (batch <= 8) return submit(project_pair_8_kernel, 512, 32, 0, gates, inputs, pairs, records, weights, batch, source);
    return submit(project_pair_16_kernel, dim3(128, (batch + 15) / 16), 128, 0, gates, inputs, pairs, records, weights, batch, source);
}
extern "C" int normalize_compressed_projection(const uint64_t* pairs, const uint64_t* records, const float* gain,
                                                float* result, int batch, int source) {
    return submit(normalize_compressed_projection_kernel, batch, 128, 512 * sizeof(float) + reduction_storage(512), gain, pairs, records, result, batch, ordered_reduction, source);
}
extern "C" int distribute_attention_queries(float* values, const float* gain, const uint64_t* destinations, int batch, int partitions) {
    return submit(distribute_queries_kernel, batch, 128, reduction_storage(1280), gain, values,
                  destinations[1], destinations[2], destinations[3], destinations[4],
                  destinations[5], destinations[6], destinations[7], batch, ordered_reduction, partitions);
}
extern "C" int store_replay_source(const uint64_t* records, const float* keys, const float* gain, const float* rotations,
                                    const float* compressed, int batch, int layer, int source) {
    return submit(store_replay_source_kernel, dim3(5, batch), 128, reduction_storage(512), compressed, gain, keys, records, rotations, batch, layer, ordered_reduction, 1, source, 1);
}
extern "C" int cache_attention_input(const uint64_t* records, const float* keys, const float* gain, const float* rotations,
                                     const float* compressed, uint64_t* history, const int* selected,
                                     int batch, int layer, int ratio, int source, int write_compressed) {
    if (selected) return submit(cache_indexed_kernel, dim3(6, batch), 128, reduction_storage(512), compressed, gain, history, keys, records, rotations, selected, batch, layer, ordered_reduction, ratio, source, write_compressed);
    return submit(cache_shared_kernel, dim3(6, batch), 128, reduction_storage(512), compressed, gain, history, keys, records, rotations, batch, layer, ordered_reduction, ratio, source, write_compressed);
}
extern "C" int store_replicated_keys(const uint64_t* records, const float* keys, const float* gain, const float* rotations,
                                   const float* compressed, int batch, int layer, int ratio, int source, int write_compressed) {
    return submit(store_replicated_replay_source_kernel, dim3(5 * 8, batch), 128, reduction_storage(512), compressed, gain, keys, records, rotations, batch, layer, ordered_reduction, ratio, source, write_compressed);
}
extern "C" int store_replicated_replay_source(const uint64_t* records, const float* keys, const float* gain, const float* rotations,
                                    const float* compressed, int batch, int layer, int source) {
    return submit(store_replicated_replay_source_kernel, dim3(5 * 8, batch), 128, reduction_storage(512), compressed, gain, keys, records, rotations, batch, layer, ordered_reduction, 1, source, 1);
}
extern "C" int cache_replicated_attention_input(const uint64_t* records, const float* keys, const float* gain, const float* rotations,
                                     const float* compressed, uint64_t* history, const int* selected,
                                     int batch, int layer, int ratio, int source, int write_compressed) {
    return submit(cache_replicated_attention_input_kernel, dim3(6 * 8, batch), 128, reduction_storage(512), compressed, gain, history, keys, records, rotations, selected, batch, layer, ordered_reduction, ratio, source, write_compressed);
}
static constexpr unsigned shared_attention_bytes = (16 * 512 + 8 * 64) * sizeof(float);
extern "C" int attend_shared(const float* query, const uint64_t* history, const float* sink, float* result, int batch) {
    return submit(shared_attention_kernel, dim3(8, batch), 512, shared_attention_bytes, history, query, result, sink, batch, 64);
}
extern "C" int append_owned_history_attention(KernelChain* chain, const uint64_t* buffers, const uint64_t* history,
                                            const uint64_t* positions, const float* rotations, const int* samples,
                                            const float* sink, int batch, int width) {
#if RWKERNEL_BFLOAT16
    void* arguments[] = {&buffers, &history, &positions, &rotations, &samples, &sink, &batch, &width};
    return chain->append(reinterpret_cast<const void*>(project_owned_history_matrix_kernel), dim3(4, batch), 128, arguments, history_matrix_bytes(16));
#else
    return cudaErrorNotSupported;
#endif
}
extern "C" int append_packed_history(KernelChain* chain, const uint16_t* query, const uint64_t* history,
                                     const float* sink, const float* rotations, const uint64_t* positions,
                                     uint16_t* result, int batch, int heads) {
#if RWKERNEL_BFLOAT16
    void* arguments[] = {&history, &positions, &query, &result, &rotations, &sink, &batch, &heads, &batch};
    return chain->append(reinterpret_cast<const void*>(project_packed_history_kernel), dim3(heads / 8, batch), 128, arguments, history_matrix_bytes(8));
#else
    return cudaErrorNotSupported;
#endif
}
extern "C" int append_history_attention(KernelChain* chain, const float* query, const uint64_t* history,
                                           const float* sink, const float* rotations, const uint64_t* positions,
                                           float* result, int batch, int heads, int sources, int heads_per_block) {
    void* arguments[] = {&history, &positions, &query, &result, &rotations, &sink, &batch, &heads, &sources};
#if RWKERNEL_BFLOAT16
    if (history_matrix)
        return chain->append(reinterpret_cast<const void*>(project_history_matrix_kernel), dim3(heads / 8, batch), 128, arguments, history_matrix_bytes(8));
#endif
    switch (heads_per_block) {
%s
        default: return cudaErrorInvalidValue;
    }
}
extern "C" int append_attention_gather(KernelChain* chain, const float* source, uint64_t* destinations,
                             int batch, int partitions, int rank, int width) {
    int vectors = width / 4;
    void* arguments[] = {&source, destinations, destinations + 1, destinations + 2, destinations + 3,
                         destinations + 4, destinations + 5, destinations + 6, destinations + 7,
                         &batch, &partitions, &rank, &vectors};
    return chain->append(reinterpret_cast<const void*>(gather_projection_kernel), dim3(width / 512, batch), 128, arguments);
}
""" % (segment_rows, score_rows, index_product_stride, score_rows, segment_rows // 8, segment_rows // 8, index_stripes, selection_threads, selection_buckets + 2 + 2 * selection_threads, score_rows, segment_rows // 8, 2 * index_stripes, index_stripes, segment_rows // 8, history_launches)
