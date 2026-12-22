import tilelang.language as language
from rwkernel.common.layout import attention_block_rows, index_offset, rotation_rows, segment_rows
from rwkernel.common.quantization import unpack_float4_e2m1_bfloat16
from .attention import batch, heads, index_product_stride, rotated_lane, score_stride, segment_address, score_index_block
from .experts import quantized_lane
from .mixing import rounded

sources = language.dynamic("sources")
exponent_bias = 127
dot_product_terms = 128
significand_bits = 24
accumulator_guard_bits = 1
product_fraction_bits = 2
maximum_product = 2 * 6
maximum_product_units = (1 << product_fraction_bits) * maximum_product
minimum_product_exponent = 2 * exponent_bias - 126 + product_fraction_bits
maximum_product_exponent = 2 * exponent_bias + 127 - (dot_product_terms * maximum_product - 1).bit_length()
exact_exponent_span = significand_bits - accumulator_guard_bits - (dot_product_terms * maximum_product_units - 1).bit_length()


@language.prim_func
def score_index_matrix(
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
        visible = language.truncdiv(language.Cast("int32", records[sample, 1]) + 1, ratio)
        limit = language.if_then_else(source == 3, 2048, 512)
        restricted = visible > limit * 8
        count = language.min(groups, language.ceildiv(visible, 8))
        first = first_group + stripe * 8
        if visible > 512 and (peaks == 0 or restricted) and first < count:
            factors = language.alloc_shared((32,), "float32")
            query = language.alloc_shared((32, 128), "bfloat16")
            keys = language.alloc_shared((64, 128), "bfloat16")
            spans = language.alloc_shared((4,), "int32")
            if thread < 32:
                factors[thread] = weights[sample, thread]
            maximum = language.alloc_local((1,), "int32")
            minimum = language.alloc_local((1,), "int32")
            maximum[0] = 0
            minimum[0] = 255
            for head in language.unroll(32):
                value = queries[sample, head, thread]
                query[head, thread] = language.Cast("bfloat16", value)
                exponent = (language.reinterpret("int32", value) >> 23) & 255
                minimum[0] = language.min(minimum[0], language.Select(value == 0.0, 255, exponent))
                maximum[0] = language.max(maximum[0], exponent)
            low = language.warp_reduce_min(minimum[0])
            high = language.warp_reduce_max(maximum[0])
            if thread % 32 == 0:
                spans[thread // 32] = low | (high << 8)
            language.sync_threads()
            for part in language.unroll(4):
                minimum[0] = language.min(minimum[0], spans[part] & 255)
                maximum[0] = language.max(maximum[0], spans[part] >> 8)
            for iteration in language.serial(language.ceildiv(count - first, stripes * 8)):
                start = first + iteration * stripes * 8
                slot = thread // 16
                lane = thread % 16
                item = language.min(start + slot, count - 1)
                group = language.if_then_else(peaks == 0 and restricted, candidates[sample, item], item)
                address = segment_address(records, sample, index_offset, source, group * 8)
                words = language.make_tensor_from_addr(address, (segment_rows, 17), "uint32")
                packed = language.alloc_local((8,), "uint32")
                for index in language.unroll(8):
                    row = language.min(group * 8 + index, visible - 1) % segment_rows
                    packed[index] = words[row, lane]
                key = language.min(group * 8 + lane % 8, visible - 1) % segment_rows
                scales = words[key, 16]
                lowest = language.alloc_local((1,), "int32")
                highest = language.alloc_local((1,), "int32")
                lowest[0] = 255
                highest[0] = 0
                for part in language.unroll(4):
                    exponent = language.Cast("int32", (scales >> (part * 8)) & 255)
                    lowest[0] = language.min(lowest[0], exponent)
                    highest[0] = language.max(highest[0], exponent)
                lower = minimum[0] + lowest[0]
                upper = maximum[0] + highest[0]
                outside = (upper - lower > exact_exponent_span or lower < minimum_product_exponent
                           or upper > maximum_product_exponent or minimum[0] == 0 or lowest[0] < 2 or highest[0] > 252)
                wide = language.call_extern("int32", "__syncthreads_or", language.Cast("int32", outside))
                if wide != 0:
                    block = start // 2 + thread // 32
                    if block * 2 < count:
                        score_index_block(records, candidates, scores, query, factors, sample, thread, block, count,
                                          restricted, visible, source, peaks, True)
                else:
                    products = language.alloc_shared((16, index_product_stride), "float32")
                    products_fragment = language.alloc_fragment((64, 32), "float32")
                    for offset in language.unroll(8):
                        row = slot * 8 + offset
                        codes = packed[offset]
                        row_scales = language.call_extern(
                            "uint32", "__shfl_sync", language.uint32(4294967295), scales, offset, 16)
                        decoded = language.alloc_local((8,), "bfloat16")
                        unpack_float4_e2m1_bfloat16(codes, (row_scales >> (lane // 4 * 8)) & 255, decoded)
                        for piece in language.vectorized(8):
                            keys[row, lane * 8 + piece] = decoded[piece]
                    language.clear(products_fragment)
                    language.gemm(keys, query, products_fragment, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
                    score = language.alloc_local((1,), "float32")
                    score[0] = 0.0
                    for half in language.unroll(2):
                        for row, head in language.Parallel(64, 16):
                            products[head, row] = products_fragment[row, half * 16 + head]
                        language.sync_threads()
                        if thread < 64:
                            for head in language.unroll(16):
                                score[0] += factors[half * 16 + head] * language.max(0.0, products[head, thread])
                        language.sync_threads()
                    if thread < 64:
                        score[0] = rounded(score[0])
                        output = start + thread // 8
                        if peaks != 0:
                            for stage in language.unroll(3):
                                score[0] = language.max(score[0], language.shfl_xor(score[0], 1 << stage, 32))
                            if thread % 8 == 0 and output < count:
                                scores[sample, output] = language.if_then_else(
                                    source == 3 and (output + 1) * 8 >= visible, language.infinity("float32"), score[0])
                        elif output < count:
                            group = language.if_then_else(restricted, candidates[sample, output], output)
                            if group * 8 + thread % 8 < visible:
                                scores[sample, start * 8 + thread] = score[0]


@language.macro
def attend_history_rows(query, history, sink, result, rotations, positions, source, sample, offset_head, offset_sink):
    thread = language.get_thread_binding()
    lane = thread % 32
    length = language.Cast("int32", history[sample, 0])
    position = language.Cast("int32", positions[sample, 1])
    projected = language.alloc_shared((8, 512), "bfloat16")
    keys = language.alloc_shared((attention_block_rows, 512), "bfloat16")
    scores = language.alloc_shared((8, attention_block_rows), "float32")
    weights = language.alloc_shared((8, attention_block_rows), "bfloat16")
    factors = language.alloc_shared((8,), "float32")
    products = language.alloc_fragment((attention_block_rows, 8), "float32")
    output = language.alloc_fragment((512, 8), "float32")
    pointer = language.alloc_local((1,), "uint64")
    first_row = thread // 64 * 32
    offset = first_row + lane + 1
    pointer[0] = history[sample, language.min(offset, length)]
    maximum = language.alloc_local((2,), "float32")
    denominator = language.alloc_local((2,), "float32")
    for index in language.unroll(2):
        maximum[index] = -1.0e30
        denominator[index] = 0.0
    for index in language.unroll(32):
        head = index // 4
        column = index % 4 * 128 + thread
        value = query[source, offset_head + head, column]
        if column >= 448:
            projected[head, column] = language.Cast("bfloat16", rotated_lane(value, rotations, position, column, 1.0))
        else:
            projected[head, column] = language.Cast("bfloat16", value)
    language.clear(output)
    for block in language.serial(language.ceildiv(length, attention_block_rows)):
        count = language.min(length - block * attention_block_rows, attention_block_rows)
        for index in language.unroll(32):
            row = first_row + index
            address = language.call_extern("uint64", "__shfl_sync", language.uint32(4294967295), pointer[0], index)
            values = language.make_tensor_from_addr(address, (512,), "bfloat16")
            column = thread % 64 * 8
            language.evaluate(language.call_extern(
                "handle", "tl::cp_async_gs_conditional<16>",
                language.access_ptr(keys[row, column], "w", 8), language.address_of(values[column]), row < count))
            if index % 8 == 7:
                language.ptx_commit_group()
        following = (block + 1) * attention_block_rows
        if following < length:
            pointer[0] = history[sample, language.min(following + offset, length)]
        language.clear(products)
        language.ptx_wait_group(0)
        language.sync_threads()
        language.gemm(keys, projected, products, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
        for row, head in language.Parallel(attention_block_rows, 8):
            scores[head, row] = language.Select(row < count, products[row, head] * (512 ** -0.5), -language.infinity("float32"))
        language.sync_threads()
        for index in language.unroll(2):
            head = index * 4 + thread // 32
            lower = scores[head, lane]
            upper = scores[head, lane + 32]
            previous = maximum[index]
            maximum[index] = language.max(previous, language.warp_reduce_max(language.max(lower, upper)))
            scale = language.exp(previous - maximum[index])
            first = language.exp(lower - maximum[index])
            second = language.exp(upper - maximum[index])
            weights[head, lane] = language.Cast("bfloat16", first)
            weights[head, lane + 32] = language.Cast("bfloat16", second)
            denominator[index] = denominator[index] * scale + language.warp_reduce_sum(first + second)
            if lane == 0:
                factors[head] = scale
        language.sync_threads()
        for column, head in language.Parallel(512, 8):
            output[column, head] *= factors[head]
        language.gemm(keys, weights, output, transpose_A=True, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
    for index in language.unroll(2):
        head = index * 4 + thread // 32
        if lane == 0:
            factors[head] = denominator[index] + language.exp(sink[offset_sink + head] - maximum[index])
    language.sync_threads()
    for column, head in language.Parallel(512, 8):
        projected[head, column] = language.Cast("bfloat16", output[column, head] / factors[head])
    language.sync_threads()
    for index in language.unroll(32):
        head = index // 4
        column = index % 4 * 128 + thread
        value = language.alloc_local((1,), "float32")
        value[0] = language.Cast("float32", projected[head, column])
        if column >= 448:
            value[0] = rotated_lane(value[0], rotations, position, column, -1.0)
        result[sample, offset_head + head, column] = quantized_lane(value[0])


@language.prim_func
def project_history_matrix(
    query: language.Tensor((sources, heads, 512), "float32"),
    history: language.Tensor((batch, 641), "uint64"),
    sink: language.Tensor((heads,), "float32"),
    result: language.Tensor((batch, heads, 512), "float32"),
    rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
    positions: language.Tensor((batch, 2), "uint64"),
):
    with language.Kernel(heads // 8, batch, threads=128) as (shard, sample):
        attend_history_rows(query, history, sink, result, rotations, positions,
                            language.min(sample, sources - 1), sample, shard * 8, shard * 8)


@language.prim_func
def project_owned_history_matrix(
    buffers: language.Tensor((8, 2), "uint64"),
    history: language.Tensor((batch, 641), "uint64"),
    sink: language.Tensor((64,), "float32"),
    rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
    positions: language.Tensor((batch, 2), "uint64"),
    samples: language.Tensor((batch + 1,), "int32"),
    width: language.int32,
):
    with language.Kernel(8, batch, threads=128) as (group, row):
        language.assume(width >= 8)
        if row < samples[0]:
            sample = samples[row + 1]
            language.assume(sample >= 0 and sample < batch)
            rank = group * 8 // width
            query = language.make_tensor_from_addr(buffers[rank, 0], (batch, width, 512), "float32")
            result = language.make_tensor_from_addr(buffers[rank, 1], (batch, width, 512), "float32")
            attend_history_rows(query, history, sink, result, rotations, positions,
                                sample, sample, group * 8 % width, group * 8)
