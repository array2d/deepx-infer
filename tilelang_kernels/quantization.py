import tilelang.language as language


@language.macro
def decode_float4_e2m1(pair: language.uint8, lane: language.int32, scale: language.uint8) -> language.float32:
    code = (language.Cast("int32", pair) >> ((lane % 2) * 4)) & 15
    magnitude = code & 7
    bits = language.Select(magnitude < 2, (magnitude & 1) * 0x3F000000, (magnitude + 252) << 22)
    value = language.reinterpret("float32", bits | ((code & 8) << 28))
    factor = language.reinterpret("float32", language.max(language.Cast("int32", scale) << 23, 4194304))
    return value * factor


batch = language.dynamic("batch")
rows = language.dynamic("rows")
columns = language.dynamic("columns")


def quantized8_tensor_core(output):
    @language.prim_func
    def multiply(
        activation: language.Tensor((batch, columns), "float16"),
        weight: language.Tensor((rows, columns // 32, 34), "uint8"),
        result: language.Tensor((batch, rows), output),
    ):
        with language.Kernel(rows // 64, language.ceildiv(batch, 16), threads=128) as (row, group):
            coefficients = language.alloc_shared((64, 32), "float16")
            inputs = language.alloc_shared((16, 32), "float16")
            total = language.alloc_fragment((64, 16), "float32")
            scales = language.view(weight, (rows, columns // 32, 17), "float16")
            language.clear(total)
            for block in language.serial(columns // 32):
                for sample, lane in language.Parallel(16, 32):
                    index = group * 16 + sample
                    inputs[sample, lane] = language.if_then_else(index < batch, activation[index, block * 32 + lane], language.float16(0))
                for offset, lane in language.Parallel(64, 32):
                    position = row * 64 + offset
                    code = language.Cast("int8", weight[position, block, lane + 2])
                    coefficients[offset, lane] = language.Cast("float16", code) * scales[position, block, 0]
                language.gemm(coefficients, inputs, total, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
            for offset, sample in language.Parallel(64, 16):
                if group * 16 + sample < batch:
                    result[group * 16 + sample, row * 64 + offset] = language.Cast(output, total[offset, sample])

    return multiply.with_attr("global_symbol", f"quantized8_tensor_core_{output}")
