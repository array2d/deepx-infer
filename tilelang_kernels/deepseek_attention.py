import tilelang.language as language
from decoder import page_rows
from deepseek_mixing import squared_norm
from experts import quantized_lane
from quantization import decode_float4_e2m1

batch = language.dynamic("batch")
outputs = language.dynamic("outputs")
heads = language.dynamic("heads")
width = language.dynamic("width")
segments = language.dynamic("segments")


@language.macro
def index_score(packed, row, query, weights, sample, lane):
    key = language.alloc_local((4,), "float32")
    for part in language.unroll(4):
        key[part] = decode_float4_e2m1(packed[row, part * 16 + lane // 2],
                                        lane, packed[row, 64 + part])
    score = language.alloc_local((1,), "float32")
    score[0] = 0.0
    for head in language.serial(32):
        product = language.alloc_local((1,), "float32")
        product[0] = 0.0
        for part in language.unroll(4):
            product[0] += query[sample, head, part * 32 + lane] * key[part]
        score[0] += weights[sample, head] * language.max(0.0, language.warp_reduce_sum(product[0]))
    return language.Cast("float32", language.Cast("bfloat16", score[0]))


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
    with language.Kernel(groups, batch, threads=256) as (block, sample):
        thread = language.get_thread_binding()
        visible = language.truncdiv(language.Cast("int32", records[sample, 1]) + 1, ratio)
        limit = language.if_then_else(source == 3, 2048, 512)
        restricted = visible > limit * 8
        values = language.alloc_shared((8,), "float32")
        if visible > 512 and (peaks == 0 or restricted) and block * 8 < visible:
            group = language.if_then_else(peaks == 0 and restricted, candidates[sample, block], block)
            row = group * 8 + thread // 32
            if row < visible:
                address = segment_address(records, sample, 130, source, row)
                table = language.make_tensor_from_addr(address, (32768, 68), "uint8")
                value = index_score(table, row % 32768, queries, weights, sample, thread % 32)
                if thread % 32 == 0:
                    if peaks != 0:
                        values[thread // 32] = value
                    else:
                        scores[sample, block * 8 + thread // 32] = value
            if peaks != 0:
                language.sync_threads()
                if thread < 32:
                    item = language.if_then_else(thread < language.min(8, visible - block * 8),
                                                 values[thread % 8], -language.infinity("float32"))
                    peak = language.warp_reduce_max(item)
                    if thread == 0:
                        scores[sample, block] = language.if_then_else(
                            source == 3 and (block + 1) * 8 >= visible, language.infinity("float32"), peak)


@language.macro
def score_order(value):
    bits = language.if_then_else(value == 0.0, 0, language.reinterpret("int32", value) >> 16)
    return (bits ^ ((bits >> 31) & 32767)) + 32768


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
            buckets = language.alloc_shared((256,), "int32")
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
                if thread == 0:
                    remaining = language.alloc_local((1,), "int32")
                    remaining[0] = state[1]
                    for digit in language.serial(256):
                        if remaining[0] > 0:
                            size = buckets[255 - digit]
                            if remaining[0] <= size:
                                state[0] += (255 - digit) << ((1 - pass_number) * 8)
                                state[1] = remaining[0]
                            remaining[0] -= size
                language.sync_threads()
            start = language.truncdiv(count * thread, 256)
            end = language.truncdiv(count * (thread + 1), 256)
            totals = language.alloc_local((1,), "int32")
            totals[0] = 0
            for slot in language.serial(start, end):
                order = score_order(scores[sample, slot])
                totals[0] += language.if_then_else(order > state[0], 65536, language.Cast("int32", order == state[0]))
            buckets[thread] = totals[0]
            language.sync_threads()
            if thread == 0:
                prefix = language.alloc_local((1,), "int32")
                ties = language.alloc_local((1,), "int32")
                prefix[0] = 0
                ties[0] = state[1]
                for group in language.serial(256):
                    size = language.alloc_local((1,), "int32")
                    size[0] = buckets[group]
                    buckets[group] = (prefix[0] << 16) | ties[0]
                    kept = language.min(ties[0], size[0] & 65535)
                    prefix[0] += (size[0] >> 16) + kept
                    ties[0] -= kept
            language.sync_threads()
            rank = language.alloc_local((1,), "int32")
            allowance = language.alloc_local((1,), "int32")
            rank[0] = buckets[thread] >> 16
            allowance[0] = buckets[thread] & 65535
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


@language.prim_func
def index_scores(
    table: language.Tensor((segments,), "uint64"),
    query: language.Tensor((32, 128), "float32"),
    weights: language.Tensor((32,), "float32"),
    blocks: language.Tensor((2048,), "int32"),
    scores: language.Tensor((outputs,), "float32"),
    rows: language.int32,
    restricted: language.int32,
    reduce_blocks: language.int32,
):
    with language.Kernel(language.ceildiv(rows, 8), threads=256) as block:
        thread = language.get_thread_binding()
        lane = thread % 32
        values = language.alloc_shared((8,), "float32")
        slot = block * 8 + thread // 32
        if slot < rows:
            row = language.if_then_else(restricted != 0, blocks[block] * 8 + thread // 32, slot)
            segment = language.make_tensor_from_addr(table[row // 32768], (32768, 68), "uint8")
            value = index_score(segment, row % 32768, language.view(query, (1, 32, 128)), language.view(weights, (1, 32)), 0, lane)
            if lane == 0:
                if reduce_blocks != 0:
                    values[thread // 32] = language.if_then_else(
                        language.isnan(value) or language.isinf(value), language.infinity("float32"), value)
                else:
                    scores[slot] = value
        if reduce_blocks != 0:
            language.sync_threads()
            if thread < 32:
                value = language.if_then_else(thread < language.min(8, rows - block * 8),
                                              values[thread % 8], -language.infinity("float32"))
                peak = language.warp_reduce_max(value)
                if thread == 0:
                    scores[block] = peak


@language.prim_func
def normalize_projection(
    values: language.Tensor((batch, width), "float32"),
    gain: language.Tensor((width,), "float32"),
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        lane = language.get_thread_binding()
        total = squared_norm(values, sample, width, ordered != 0)
        mean = language.call_extern("float32", "__fdiv_rn", total, language.Cast("float32", width))
        root = language.call_extern("float32", "__fsqrt_rn", mean + 1.0e-20)
        factor = language.call_extern("float32", "__fdiv_rn", language.float32(1.0), root)
        for part in language.serial(width // 128):
            column = part * 128 + lane
            normalized = values[sample, column] * factor * gain[column]
            values[sample, column] = language.Cast("float32", language.Cast("bfloat16", normalized))


def rotation(channels):
    @language.prim_func
    def rotate_heads(
        queries: language.Tensor((batch, heads, channels), "float32"),
        rotations: language.Tensor((1048576, 32, 2), "float32"),
        records: language.Tensor((batch, 2), "uint64"),
        direction: language.float32,
        offset: language.int32,
    ):
        with language.Kernel(heads, batch, threads=32) as (head, sample):
            lane = language.get_thread_binding()
            channel = channels - 64 + lane * 2
            position = language.max(0, language.Cast("int32", records[sample, 1]) - offset)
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
    return rotate_heads.with_attr("global_symbol", "rotate_heads" if channels == 512 else "rotate_index_heads")


@language.prim_func
def normalize_index_keys(
    keys: language.Tensor((batch, 128), "float32"),
    gain: language.Tensor((128,), "float32"),
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        lane = language.get_thread_binding()
        keys[sample, lane] = language.Cast("float32", language.Cast("bfloat16", keys[sample, lane]))
        language.sync_threads()
        total = squared_norm(keys, sample, 128, ordered != 0)
        root = language.call_extern("float32", "__fsqrt_rn", total * (1.0 / 128.0) + 1.0e-20)
        factor = language.call_extern("float32", "__fdiv_rn", language.float32(1.0), root)
        value = keys[sample, lane] * factor * gain[lane]
        keys[sample, lane] = language.Cast("float32", language.Cast("bfloat16", value))


@language.macro
def index_code(value, code, exponent):
    maximum = language.warp_reduce_max(language.abs(value))
    scale = language.call_extern("float32", "__fdiv_rn", maximum, language.float32(6.0))
    exponent[0] = language.max(1, (language.reinterpret("int32", scale) + 8388607) >> 23)
    magnitude = language.call_extern("float32", "__fdiv_rn", language.abs(value),
                                     language.reinterpret("float32", exponent[0] << 23))
    level = language.min(2.0 * magnitude, language.min(magnitude + 2.0, 0.5 * magnitude + 4.0))
    code[0] = language.Cast("int32", language.round(level)) | ((language.reinterpret("int32", value) >> 28) & 8)


@language.prim_func
def encode_index_keys(
    keys: language.Tensor((batch, 128), "float32"),
    records: language.Tensor((batch, 2), "uint64"),
    source: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        thread = language.get_thread_binding()
        code = language.alloc_local((1,), "int32")
        exponent = language.alloc_local((1,), "int32")
        position = language.Cast("int32", records[sample, 1])
        ratio = language.if_then_else(source == 3, 1, 2)
        row = language.truncdiv(position, ratio)
        index_code(keys[sample, thread], code, exponent)
        high = language.shfl_xor(code[0], 1, 32)
        if position % ratio == ratio - 1:
            address = segment_address(records, sample, 130, source, row)
            packed = language.make_tensor_from_addr(address, (32768, 68), "uint8")
            if thread % 2 == 0:
                packed[row % 32768, thread // 2] = language.Cast("uint8", code[0] | (high << 4))
            if thread % 32 == 0:
                packed[row % 32768, 64 + thread // 32] = language.Cast("uint8", exponent[0])


@language.prim_func
def encode_index_queries(
    queries: language.Tensor((batch, 32, 128), "float32"),
    weights: language.Tensor((batch, 32), "float32"),
):
    with language.Kernel(32, batch, threads=128) as (head, sample):
        thread = language.get_thread_binding()
        code = language.alloc_local((1,), "int32")
        exponent = language.alloc_local((1,), "int32")
        index_code(queries[sample, head, thread], code, exponent)
        queries[sample, head, thread] = decode_float4_e2m1(
            language.Cast("uint8", code[0]), 0, language.Cast("uint8", exponent[0]))
        if thread == 0:
            weights[sample, head] = language.Cast("float32", language.Cast("bfloat16", weights[sample, head])) / 64.0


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
def pool_projection(
    pairs: language.Tensor((batch,), "uint64"),
    records: language.Tensor((batch, 2), "uint64"),
    result: language.Tensor((batch, 512), "float32"),
    source: language.int32,
):
    with language.Kernel(2, batch, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        value = language.alloc_local((1,), "float32")
        value[0] = 0.0
        if source == 3:
            value[0] = result[sample, column]
        elif records[sample, 1] % 2 == 1:
            pair = language.make_tensor_from_addr(pairs[sample], (2, 3, 2, 512), "float32")
            delta = pair[0, source, 1, column] - pair[1, source, 1, column]
            first = 1.0 / (1.0 + language.exp(-delta))
            second = 1.0 / (1.0 + language.exp(delta))
            value[0] = (language.call_extern("float32", "__fmul_rn", first, pair[0, source, 0, column])
                        + language.call_extern("float32", "__fmul_rn", second, pair[1, source, 0, column]))
        result[sample, column] = language.Cast("float32", language.Cast("bfloat16", value[0]))


@language.macro
def compressed_lane(value: language.float32) -> language.float32:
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
    return language.Cast("float32", language.Cast("bfloat16", language.round(scaled / spacing) * spacing * scale))


def history_cache(indexed):
    @language.prim_func
    def cache_shared(
        records: language.Tensor((batch, 2), "uint64"),
        keys: language.Tensor((batch, 512), "float32"),
        compressed: language.Tensor((batch, 512), "float32"),
        history: language.Tensor((batch, 641), "uint64"),
        selected: language.Tensor((batch, 512), "int32"),
        layer: language.int32,
        ratio: language.int32,
        source: language.int32,
        write_compressed: language.int32,
    ):
        with language.Kernel(batch, threads=256) as sample:
            lane = language.get_thread_binding()
            position = language.Cast("int32", records[sample, 1])
            length = position + 1
            if indexed:
                table = language.make_tensor_from_addr(records[sample, 0], (258,), "uint64")
                page = language.make_tensor_from_addr(table[position // page_rows % 2], (40, page_rows, 512), "float32")
            else:
                table = language.make_tensor_from_addr(records[sample, 0], (language.ceildiv(length, page_rows),), "uint64")
                page = language.make_tensor_from_addr(table[position // page_rows], (44, page_rows, 512), "float32")
            for side in language.unroll(2):
                channel = side * 256 + lane
                page[layer, position % page_rows, channel] = quantized_lane(keys[sample, channel])
                if indexed:
                    if write_compressed != 0 and length % ratio == 0:
                        row = language.truncdiv(position, ratio)
                        address = segment_address(records, sample, 2, source - 40, row)
                        segment = language.make_tensor_from_addr(address, (32768, 512), "float32")
                        segment[row % 32768, channel] = compressed_lane(compressed[sample, channel])
                else:
                    if write_compressed != 0:
                        page[source, position % page_rows, channel] = compressed_lane(compressed[sample, channel])
            window = language.min(length, 128)
            visible = language.if_then_else(source == 0, 0, language.truncdiv(length, ratio))
            count = window + language.min(visible, 512)
            if lane == 0:
                history[sample, 0] = language.Cast("uint64", count)
            for part in language.unroll(3):
                index = part * 256 + lane
                if index < count:
                    if indexed:
                        if index < window:
                            row = length - window + index
                            offset = (layer * page_rows + row % page_rows) * 2048
                            history[sample, index + 1] = table[row // page_rows % 2] + language.Cast("uint64", offset)
                        else:
                            slot = index - window
                            row = language.if_then_else(visible > 512, selected[sample, slot], slot)
                            base = segment_address(records, sample, 2, source - 40, row)
                            history[sample, index + 1] = base + language.Cast("uint64", (row % 32768) * 2048)
                    else:
                        row = language.if_then_else(index < window, length - window + index, (index - window + 1) * ratio - 1)
                        level = language.if_then_else(index < window, layer, source)
                        offset = (level * page_rows + row % page_rows) * 2048
                        history[sample, index + 1] = table[row // page_rows] + language.Cast("uint64", offset)
    return cache_shared.with_attr("global_symbol", "cache_indexed" if indexed else "cache_shared")


@language.macro
def read_history(history, sample, start, count, rows):
    thread = language.get_thread_binding()
    row = thread // 32
    if row < count:
        values = language.make_tensor_from_addr(history[sample, start + row + 1], (512,), "float32")
        for index in language.unroll(16):
            channel = index * 32 + thread % 32
            rows[row, channel] = values[channel]
    language.sync_threads()


def history_attention(grouped):
    group = 8 if grouped else 1

    @language.prim_func
    def attend(
        query: language.Tensor((batch, heads, 512), "float32"),
        history: language.Tensor((batch, 641), "uint64"),
        sink: language.Tensor((heads,), "float32"),
        result: language.Tensor((batch, heads, 512), "float32"),
    ):
        with language.Kernel(heads // group, batch, threads=group * 32) as (shard, sample):
            length = language.Cast("int32", history[sample, 0])
            thread = language.get_thread_binding()
            head = shard * group + thread // 32
            lane = thread % 32
            if grouped:
                rows = language.alloc_shared((8, 512), "float32")
            maximum = language.alloc_local((1,), "float32")
            denominator = language.alloc_local((1,), "float32")
            scores = language.alloc_local((64,), "float32")
            output = language.alloc_local((16,), "float32")
            maximum[0] = -1.0e30
            denominator[0] = 0.0
            for index in language.unroll(16):
                output[index] = 0.0
            for block in language.serial(language.ceildiv(length, 64)):
                previous = language.alloc_local((1,), "float32")
                previous[0] = maximum[0]
                count = language.min(length - block * 64, 64)
                for tile in language.serial(language.ceildiv(count, 8) if grouped else 1):
                    valid = language.min(count - tile * 8, 8) if grouped else count
                    if grouped:
                        read_history(history, sample, block * 64 + tile * 8, valid, rows)
                    for slot in language.serial(valid):
                        row = tile * 8 + slot
                        if not grouped:
                            values = language.make_tensor_from_addr(history[sample, block * 64 + row + 1], (512,), "float32")
                        total = language.alloc_local((1,), "float32")
                        total[0] = 0.0
                        for index in language.unroll(16):
                            channel = index * 32 + lane
                            total[0] += query[sample, head, channel] * (rows[slot, channel] if grouped else values[channel])
                        scores[row] = language.warp_reduce_sum(total[0]) * (512 ** -0.5)
                        maximum[0] = language.max(maximum[0], scores[row])
                    if grouped:
                        language.sync_threads()
                factor = language.exp(previous[0] - maximum[0])
                denominator[0] *= factor
                for index in language.unroll(16):
                    output[index] *= factor
                for tile in language.serial(language.ceildiv(count, 8) if grouped else 1):
                    valid = language.min(count - tile * 8, 8) if grouped else count
                    if grouped:
                        read_history(history, sample, block * 64 + tile * 8, valid, rows)
                    for slot in language.serial(valid):
                        row = tile * 8 + slot
                        if not grouped:
                            values = language.make_tensor_from_addr(history[sample, block * 64 + row + 1], (512,), "float32")
                        probability = language.exp(scores[row] - maximum[0])
                        denominator[0] += probability
                        coefficient = language.Cast("float32", language.Cast("bfloat16", probability))
                        for index in language.unroll(16):
                            channel = index * 32 + lane
                            output[index] += coefficient * (rows[slot, channel] if grouped else values[channel])
                    if grouped:
                        language.sync_threads()
            denominator[0] += language.exp(sink[head] - maximum[0])
            for index in language.unroll(16):
                result[sample, head, index * 32 + lane] = language.Cast("float32", language.Cast("bfloat16", output[index] / denominator[0]))

    return attend.with_attr("global_symbol", "shared_attention" if grouped else "direct_attention")


partitions = language.dynamic("partitions")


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
extern "C" int share_device_mapping(const void* address, size_t bytes, const int* peers, int count) {
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    auto status = cuCtxGetDevice(&properties.location.id);
    if (status != CUDA_SUCCESS) return status;
    size_t granularity;
    status = cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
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
extern "C" int rotate_heads(float* queries, const float* rotations, const uint64_t* records, int batch, int heads, float direction, int offset) {
    return submit(rotate_heads_kernel, dim3(heads, batch), 32, 0, queries, records, rotations, batch, direction, heads, offset);
}
extern "C" int prepare_index_keys(float* keys, const float* gain, const float* rotations, const uint64_t* records, int batch, int offset, int source) {
    int status = submit(normalize_index_keys_kernel, batch, 128, reduction_storage(), gain, keys, batch, ordered_reduction);
    if (status) return status;
    status = submit(rotate_index_heads_kernel, dim3(1, batch), 32, 0, keys, records, rotations, batch, 1.0f, 1, offset);
    if (status) return status;
    return submit(encode_index_keys_kernel, batch, 128, 0, keys, records, batch, source);
}
extern "C" int prepare_index_queries(float* queries, float* weights, const float* rotations, const uint64_t* records, int batch) {
    int status = submit(rotate_index_heads_kernel, dim3(32, batch), 32, 0, queries, records, rotations, batch, 1.0f, 32, 0);
    if (status) return status;
    return submit(encode_index_queries_kernel, dim3(32, batch), 128, 0, queries, weights, batch);
}
extern "C" int select_index_history(const uint64_t* records, const float* queries, const float* weights, float* scores, int* candidates, int* selected, int batch, int ratio, int source, int write_candidates, int extent) {
    int blocks = (extent / ratio + 7) / 8;
    int limit = source == 3 ? 2048 : 512;
    for (int peaks = write_candidates && blocks > limit; peaks >= 0; --peaks) {
        int groups = peaks ? blocks : std::min(blocks, limit);
        int status = submit(score_index_history_kernel, dim3(groups, batch), 256, 8 * sizeof(float), candidates, queries, records, scores, weights, batch, groups, peaks, ratio, source);
        if (status) return status;
        status = submit(select_index_rows_kernel, batch, 256, 258 * sizeof(int), candidates, records, scores, selected, batch, peaks, ratio, source);
        if (status) return status;
    }
    return 0;
}
extern "C" int index_scores(const uint64_t* table, const float* query, const float* weights, const int* blocks, float* scores, int rows, int segments, int restricted, int reduce_blocks) {
    const int groups = (rows + 7) / 8;
    return submit(index_scores_kernel, groups, 256, 8 * sizeof(float), blocks, query, scores, table, weights, reduce_blocks ? groups : rows, reduce_blocks, restricted, rows, segments);
}
extern "C" int project_pair(const float* inputs, const float* weights, const float* gates, const uint64_t* pairs,
                            const uint64_t* records, int batch, int source) {
    return submit(project_pair_kernel, dim3(512, batch), 32, 0, gates, inputs, pairs, records, weights, batch, source);
}
extern "C" int pool_projection(const uint64_t* pairs, const uint64_t* records, float* result, int batch, int source) {
    return submit(pool_projection_kernel, dim3(2, batch), 256, 0, pairs, records, result, batch, source);
}
extern "C" int cache_shared(const uint64_t* records, const float* keys, const float* compressed, uint64_t* history, const int* selected, int batch, int layer, int ratio, int source, int write_compressed) {
    if (selected) return submit(cache_indexed_kernel, batch, 256, 0, compressed, history, keys, records, selected, batch, layer, ratio, source, write_compressed);
    return submit(cache_shared_kernel, batch, 256, 0, compressed, history, keys, records, batch, layer, ratio, source, write_compressed);
}
extern "C" int attend_shared(const float* query, const uint64_t* history, const float* sink, float* result, int batch) {
    return submit(shared_attention_kernel, dim3(8, batch), 256, 8 * 512 * sizeof(float), history, query, result, sink, batch, 64);
}
extern "C" int append_rotation(KernelChain* chain, float* queries, const float* rotations, const uint64_t* records,
                               int batch, int heads, float direction) {
    int offset = 0;
    void* arguments[] = {&queries, &records, &rotations, &batch, &direction, &heads, &offset};
    return chain->append(reinterpret_cast<const void*>(rotate_heads_kernel), dim3(heads, batch), 32, arguments);
}
extern "C" int append_attention(KernelChain* chain, const float* query, const uint64_t* history, const float* sink,
                                float* result, int batch, int heads, int grouped) {
    void* arguments[] = {&history, &query, &result, &sink, &batch, &heads};
    if (!grouped) return chain->append(reinterpret_cast<const void*>(direct_attention_kernel), dim3(heads, batch), 32, arguments);
    return chain->append(reinterpret_cast<const void*>(shared_attention_kernel), dim3(heads / 8, batch), 256, arguments, 8 * 512 * sizeof(float));
}
extern "C" int append_gather(KernelChain* chain, const float* source, const uint64_t* destinations,
                             int batch, int partitions, int rank, int width) {
    void* arguments[] = {&destinations, &source, &batch, &partitions, &rank, &width};
    return chain->append(reinterpret_cast<const void*>(gather_projection_kernel), dim3(width / 32, batch), 32, arguments);
}
"""
