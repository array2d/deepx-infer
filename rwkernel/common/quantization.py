import tilelang.language as language


@language.macro
def decode_float4_e2m1(pair: language.uint8, lane: language.int32, scales: language.uint32, position=0) -> language.float32:
    code = language.Cast("uint32", pair) >> ((lane % 2) * 4)
    lower_bits = language.call_extern("uint32", "__byte_perm", language.uint32(0xFFFEFC00), 0x03020100, code & 7)
    value = language.reinterpret("float32", ((code & 12) << 28) | (lower_bits << 22))
    aligned = language.call_extern("uint32", "__funnelshift_r", scales, scales, (position * 8 + 32 - 23) % 32)
    exponent = language.Cast("int32", aligned & 0x7F800000)
    factor = language.reinterpret("float32", language.max(exponent, 0x400000))
    return value * factor


@language.macro
def unpack_float4_e2m1_bfloat16(packed, exponent, decoded):
    pairs = language.view(decoded, (4,), "uint32")
    scale = language.max(exponent << 7, language.uint32(64)) * 0x10001
    for part in language.unroll(2):
        codes = packed >> (part * 16)
        low = language.call_extern("uint32", "__byte_perm", language.uint32(0xC0800000), language.uint32(0xC0804000), codes)
        high = language.call_extern("uint32", "__byte_perm", 0x3F3F3F00, 0x40404040, codes)
        signs = language.call_extern("uint32", "__byte_perm", 0, language.uint32(0x80808080), codes >> 1)
        for index in language.unroll(2):
            bits = language.call_extern("uint32", "__byte_perm", low, high | signs, 0x5140 + 0x2222 * index)
            value = language.reinterpret("bfloat16x2", bits) * language.reinterpret("bfloat16x2", scale)
            pairs[part * 2 + index] = language.reinterpret("uint32", value)


batch = language.dynamic("batch")
rows = language.dynamic("rows")
columns = language.dynamic("columns")


def quantized8_tensor_core(output, tile):
    @language.prim_func
    def multiply(
        activation: language.Tensor((batch, columns), "float16"),
        weight: language.Tensor((rows, columns // 32, 34), "uint8"),
        result: language.Tensor((batch, rows), output),
    ):
        with language.Kernel(rows // 64, language.ceildiv(batch, tile), threads=128) as (row, group):
            coefficients = language.alloc_shared((64, 32), "float16")
            inputs = language.alloc_shared((tile, 32), "float16")
            total = language.alloc_fragment((64, tile), "float32")
            scales = language.view(weight, (rows, columns // 32, 17), "float16")
            language.clear(total)
            for block in language.serial(columns // 32):
                for sample, lane in language.Parallel(tile, 32):
                    index = group * tile + sample
                    inputs[sample, lane] = language.if_then_else(index < batch, activation[index, block * 32 + lane], language.float16(0))
                for offset, lane in language.Parallel(64, 32):
                    position = row * 64 + offset
                    code = language.Cast("int8", weight[position, block, lane + 2])
                    coefficients[offset, lane] = language.Cast("float16", code) * scales[position, block, 0]
                language.gemm(coefficients, inputs, total, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
            for offset, sample in language.Parallel(64, tile):
                if group * tile + sample < batch:
                    result[group * tile + sample, row * 64 + offset] = language.Cast(output, total[offset, sample])

    return multiply.with_attr("global_symbol", f"quantized8_tensor_core_{output}_{tile}")


def quantized8_pairs(output, tile):
    items = 2
    warps = 4

    @language.prim_func
    def multiply(
        activation: language.Tensor((tile, columns), "float16"),
        weight: language.Tensor((rows, columns // 32, 34), "uint8"),
        result: language.Tensor((tile, rows), output),
    ):
        with language.Kernel(rows // warps, threads=32 * warps) as block:
            thread = language.get_thread_binding()
            row = block * warps + thread // 32
            lane = thread % 32
            scales = language.view(weight, (rows, columns // 32 * 17), "float16")
            codes = language.view(weight, (rows, columns // 32 * 34), "int8")
            total = language.alloc_local((tile,), "float32")
            for sample in language.unroll(tile):
                total[sample] = 0.0
            for section in language.unroll(columns // (32 * items), annotations={"pragma_unroll_factor": 4}):
                column = section * 32 * items + lane * items
                group = column // 32
                scale = language.Cast("float32", scales[row, group * 17])
                offset = column + group * 2 + 2
                local_codes = language.alloc_local((items,), "int8")
                local_input = language.alloc_local((tile, items), "float16")
                for i in language.vectorized(items):
                    local_codes[i] = codes[row, offset + i]
                for sample in language.unroll(tile):
                    for i in language.vectorized(items):
                        local_input[sample, i] = activation[sample, column + i]
                    for i in language.unroll(items):
                        total[sample] += scale * language.Cast("float32", local_codes[i]) * language.Cast("float32", local_input[sample, i])
            for sample in language.unroll(tile):
                answer = language.warp_reduce_sum(total[sample])
                if lane == 0:
                    result[sample, row] = language.Cast(output, answer)
    return multiply.with_attr("global_symbol", f"quantized8_pairs_{output}_{tile}")


def embedding(format):
    vocabulary = language.dynamic("vocabulary")
    capacity = language.dynamic("capacity")
    storage = {"quantized8": "uint8", "float16_e8m7": "uint16", "float32": "float32"}[format]
    stride = columns // 32 * 34 if format == "quantized8" else columns

    @language.prim_func
    def gather(
        inputs: language.Tensor((batch,), "int32"),
        previous: language.Tensor((capacity,), "uint32"),
        output: language.Tensor((batch, columns), "float32"),
        weight: language.Tensor((vocabulary, stride), storage),
    ):
        with language.Kernel(language.ceildiv(columns, 256), batch, threads=256) as (block, sample):
            column = block * 256 + language.get_thread_binding()
            if column < columns:
                source = inputs[sample]
                token = language.if_then_else(source < 0, language.Cast("int32", previous[-1 - source]), source)
                if format == "quantized8":
                    scales = language.view(weight, (vocabulary, columns // 32, 17), "float16")
                    group = column // 32
                    code = language.Cast("int8", weight[token, column + group * 2 + 2])
                    output[sample, column] = language.Cast("float32", scales[token, group, 0]) * language.Cast("float32", code)
                elif format == "float16_e8m7":
                    output[sample, column] = language.reinterpret("float32", language.Cast("uint32", weight[token, column]) << 16)
                else:
                    output[sample, column] = weight[token, column]

    return gather.with_attr("global_symbol", f"embedding_{format}")
