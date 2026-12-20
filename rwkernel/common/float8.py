import tilelang.language as language


@language.macro
def decode(encoded: language.uint8, scale: language.uint8) -> language.float32:
    code = language.Cast("int32", encoded)
    magnitude = code & 127
    normal = (magnitude + 960) << 20
    subnormal = language.reinterpret("float32", normal) * 2.0 - (1.0 / 64.0)
    bits = language.Select(magnitude < 8, language.reinterpret("int32", subnormal), normal)
    value = language.reinterpret("float32", bits | ((code & 128) << 24))
    exponent = language.Cast("int32", scale)
    return value * language.reinterpret("float32", language.max(exponent << 23, 4194304))


def projection_float8(tile, warps=4, unroll=8):
    stripes = 32 // warps
    blocks = language.dynamic("blocks")
    groups = language.dynamic("groups")
    column_blocks = language.dynamic("column_blocks")
    row_blocks = language.dynamic("row_blocks")
    partitions = language.dynamic("partitions")

    @language.prim_func
    def quantized(
        vector: language.Tensor((blocks, tile, groups, column_blocks, 32), "float32"),
        result: language.Tensor((blocks, tile, partitions, groups, row_blocks, 32), "float32"),
        weight: language.Tensor((groups, row_blocks, 32, column_blocks, 32), "uint8"),
        scales: language.Tensor((groups, row_blocks, column_blocks // 8), "uint64"),
    ):
        with language.Kernel(row_blocks * stripes, blocks, groups, threads=warps * 32) as (stripe, block, group):
            thread = language.get_thread_binding()
            lane = thread % 32
            row = stripe // stripes
            offset = stripe % stripes * warps + thread // 32
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for pack in language.unroll(column_blocks // 8, annotations={"pragma_unroll_factor": unroll // 8}):
                exponents = scales[group, row, pack]
                for position in language.unroll(8):
                    column = pack * 8 + position
                    exponent = language.Cast("uint8", exponents >> (position * 8))
                    decoded = decode(weight[group, row, offset, column, lane], exponent)
                    for index in language.unroll(tile):
                        total[index] += decoded * vector[block, index, group, column, lane]
            for index in language.unroll(tile):
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0:
                    result[block, index, 0, group, row, offset] = language.Cast("float32", language.Cast("bfloat16", total[index]))

    return quantized.with_attr("global_symbol", f"project_grouped_float8_{tile}")


def tensor_core_projection(tile):
    blocks = language.dynamic("blocks")
    groups = language.dynamic("groups")
    column_blocks = language.dynamic("column_blocks")
    row_blocks = language.dynamic("row_blocks")
    partitions = language.dynamic("partitions")

    @language.prim_func
    def multiply(
        vector: language.Tensor((blocks, tile, groups, column_blocks, 32), "float32"),
        result: language.Tensor((blocks, tile, partitions, groups, row_blocks, 32), "float32"),
        weight: language.Tensor((groups, row_blocks, 32, column_blocks, 32), "uint8"),
        scale: language.Tensor((groups, row_blocks, column_blocks), "uint8"),
    ):
        with language.Kernel(row_blocks, blocks, groups, threads=64) as (row, block, group):
            thread = language.get_thread_binding()
            coefficients = language.alloc_shared((32, 32), "bfloat16")
            activation = language.alloc_shared((tile, 32), "bfloat16")
            total = language.alloc_fragment((32, tile), "float32")
            packed = language.alloc_local((16,), "uint8")
            language.clear(total)
            for column in language.serial(column_blocks):
                for index in language.vectorized(16):
                    packed[index] = weight[group, row, thread // 2, column, thread % 2 * 16 + index]
                for index, lane in language.Parallel(tile, 32):
                    activation[index, lane] = language.Cast("bfloat16", vector[block, index, group, column, lane])
                exponent = scale[group, row, column]
                for index in language.unroll(16):
                    value = decode(packed[index], exponent)
                    coefficients[thread // 2, thread % 2 * 16 + index] = language.Cast("bfloat16", value)
                language.gemm(coefficients, activation, total, transpose_B=True, policy=language.GemmWarpPolicy.FullRow)
            for offset, index in language.Parallel(32, tile):
                result[block, index, 0, group, row, offset] = language.Cast("float32", language.Cast("bfloat16", total[offset, index]))

    return multiply.with_attr("global_symbol", f"project_float8_tensor_core_{tile}")


def grouped_projections():
    return [projection_float8(tile) for tile in range(1, 10)]
