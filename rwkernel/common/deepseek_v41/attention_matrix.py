import tilelang.language as language
from rwkernel.common.layout import attention_block_rows, index_offset, rotation_rows, segment_rows
from rwkernel.common.quantization import decode_float4_e2m1
from .attention import batch, heads, rotated_lane, score_stride, segment_address
from .experts import quantized_lane
from .mixing import rounded

sources = language.dynamic("sources")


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
            products = language.alloc_shared((32, 64), "float32")
            products_fragment = language.alloc_fragment((64, 32), "float32")
            if thread < 32:
                factors[thread] = weights[sample, thread]
            for head, column in language.Parallel(32, 128):
                query[head, column] = language.Cast("bfloat16", queries[sample, head, column])
            for iteration in language.serial(language.ceildiv(count - first, stripes * 8)):
                start = first + iteration * stripes * 8
                for offset in language.unroll(8, annotations={"pragma_unroll_factor": 2}):
                    row = offset * 8 + thread // 16
                    item = language.min(start + row // 8, count - 1)
                    group = language.if_then_else(peaks == 0 and restricted, candidates[sample, item], item)
                    address = segment_address(records, sample, index_offset, source, group * 8)
                    words = language.make_tensor_from_addr(address, (segment_rows, 17), "uint32")
                    index = language.min(group * 8 + row % 8, visible - 1) % segment_rows
                    codes = words[index, thread % 16]
                    scales = words[index, 16]
                    for piece in language.unroll(8):
                        value = decode_float4_e2m1(language.Cast("uint8", codes >> (piece * 4)), 0, scales, thread % 16 // 4)
                        keys[row, thread % 16 * 8 + piece] = language.Cast("bfloat16", value)
                language.clear(products_fragment)
                language.gemm(keys, query, products_fragment, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
                for row, head in language.Parallel(64, 32):
                    products[head, row] = products_fragment[row, head]
                language.sync_threads()
                if thread < 64:
                    score = language.alloc_local((1,), "float32")
                    score[0] = 0.0
                    for head in language.unroll(32, annotations={"pragma_unroll_factor": 8}):
                        score[0] += factors[head] * language.max(0.0, products[head, thread])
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
        thread = language.get_thread_binding()
        lane = thread % 32
        length = language.Cast("int32", history[sample, 0])
        position = language.Cast("int32", positions[sample, 1])
        source = language.min(sample, sources - 1)
        projected = language.alloc_shared((8, 512), "bfloat16")
        keys = language.alloc_shared((attention_block_rows, 512), "bfloat16")
        scores = language.alloc_shared((8, attention_block_rows), "float32")
        weights = language.alloc_shared((8, attention_block_rows), "bfloat16")
        factors = language.alloc_shared((8,), "float32")
        products = language.alloc_fragment((attention_block_rows, 8), "float32")
        output = language.alloc_fragment((512, 8), "float32")
        maximum = language.alloc_local((2,), "float32")
        denominator = language.alloc_local((2,), "float32")
        for index in language.unroll(2):
            maximum[index] = -1.0e30
            denominator[index] = 0.0
        for index in language.unroll(32):
            head = index // 4
            column = index % 4 * 128 + thread
            value = query[source, shard * 8 + head, column]
            if column >= 448:
                projected[head, column] = language.Cast("bfloat16", rotated_lane(value, rotations, position, column, 1.0))
            else:
                projected[head, column] = language.Cast("bfloat16", value)
        language.clear(output)
        for block in language.serial(language.ceildiv(length, attention_block_rows)):
            count = language.min(length - block * attention_block_rows, attention_block_rows)
            for row, column in language.Parallel(attention_block_rows, 512):
                address = history[sample, language.min(block * attention_block_rows + row + 1, length)]
                values = language.make_tensor_from_addr(address, (512,), "bfloat16")
                keys[row, column] = language.if_then_else(row < count, values[column], language.bfloat16(0))
            language.clear(products)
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
                factors[head] = denominator[index] + language.exp(sink[shard * 8 + head] - maximum[index])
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
            result[sample, shard * 8 + head, column] = quantized_lane(value[0])
