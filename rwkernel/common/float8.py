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


def projection_float8(tile, warps=4, unroll=8, rows_per_warp=1):
    stripes = 32 // warps // rows_per_warp
    packs = max(1, unroll // 8)
    positions = min(8, unroll)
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
            offset = (stripe % stripes * warps + thread // 32) * rows_per_warp
            total = language.alloc_local((rows_per_warp, tile), "float32")
            decoded = language.alloc_local((rows_per_warp,), "float32")
            language.clear(total)
            for pack in language.unroll(column_blocks // 8, annotations={"pragma_unroll_factor": packs}):
                exponents = scales[group, row, pack]
                for position in language.unroll(8, annotations={"pragma_unroll_factor": positions}):
                    column = pack * 8 + position
                    exponent = language.Cast("uint8", exponents >> (position * 8))
                    for output in language.unroll(rows_per_warp):
                        decoded[output] = decode(weight[group, row, offset + output, column, lane], exponent)
                    for index in language.unroll(tile):
                        value = vector[block, index, group, column, lane]
                        for output in language.unroll(rows_per_warp):
                            total[output, index] += decoded[output] * value
            for output in language.unroll(rows_per_warp):
                for index in language.unroll(tile):
                    total[output, index] = language.warp_reduce_sum(total[output, index])
                    if lane == 0:
                        result[block, index, 0, group, row, offset + output] = language.Cast("float32", language.Cast("bfloat16", total[output, index]))

    suffix = "" if rows_per_warp == 1 else f"_rows_{rows_per_warp}"
    return quantized.with_attr("global_symbol", f"project_grouped_float8_{tile}{suffix}")


def tensor_core_projection(tile, partial=False):
    output_channels = 64 if tile >= 64 else 32
    channel_blocks = output_channels // 32
    pack = 8 if tile == 128 else 16
    lanes = 32 // pack
    policy = language.GemmWarpPolicy.Square if tile > 32 else language.GemmWarpPolicy.FullRow
    extent = language.dynamic("batch" if partial else "blocks")
    shape = (extent,) if partial else (extent, tile)
    groups = language.dynamic("groups")
    column_blocks = language.dynamic("column_blocks")
    row_blocks = language.dynamic("row_blocks")
    partitions = language.dynamic("partitions")

    @language.prim_func
    def multiply(
        vector: language.Tensor(shape + (groups, column_blocks, 32), "float32"),
        result: language.Tensor(shape + (partitions, groups, row_blocks, 32), "float32"),
        weight: language.Tensor((groups, row_blocks, 32, column_blocks, 32), "uint8"),
        scale: language.Tensor((groups, row_blocks, column_blocks), "uint8"),
    ):
        with language.Kernel(language.ceildiv(row_blocks, channel_blocks), language.ceildiv(extent, tile) if partial else extent,
                             groups, threads=output_channels * lanes) as (row, block, group):
            thread = language.get_thread_binding()
            first = language.min(block * tile, extent - tile) if partial else block * tile
            if partial:
                language.assume(0 <= first and first + tile <= extent)
            source = row if channel_blocks == 1 else language.min(row * channel_blocks + thread // (32 * lanes), row_blocks - 1)
            coefficients = language.alloc_shared((output_channels, 32), "bfloat16")
            activation = language.alloc_shared((tile, 32), "bfloat16")
            total = language.alloc_fragment((output_channels, tile), "float32")
            packed = language.alloc_local((pack,), "uint8")
            language.clear(total)
            for column in language.serial(column_blocks):
                for index in language.vectorized(pack):
                    packed[index] = weight[group, source, thread // lanes % 32, column, thread % lanes * pack + index]
                for index, lane in language.Parallel(tile, 32):
                    value = vector[first + index, group, column, lane] if partial else vector[block, index, group, column, lane]
                    activation[index, lane] = language.Cast("bfloat16", value)
                exponent = scale[group, source, column]
                for index in language.unroll(pack):
                    value = decode(packed[index], exponent)
                    coefficients[thread // lanes, thread % lanes * pack + index] = language.Cast("bfloat16", value)
                language.gemm(coefficients, activation, total, transpose_B=True, policy=policy)
            for offset, index in language.Parallel(output_channels, tile):
                destination = row * channel_blocks + offset // 32
                if destination < row_blocks:
                    rounded = language.Cast("float32", language.Cast("bfloat16", total[offset, index]))
                    if partial:
                        if first + index >= block * tile:
                            result[first + index, 0, group, destination, offset % 32] = rounded
                    else:
                        result[block, index, 0, group, destination, offset % 32] = rounded

    suffix = "_partial" if partial else ""
    return multiply.with_attr("global_symbol", f"project_float8_tensor_core_{tile}{suffix}")


def grouped_projections(minimum_blocks=64, single_tile_minimum_blocks=(64,) * 7):
    single = [projection_float8(tile) for tile in range(1, 10)]
    paired = [projection_float8(tile, rows_per_warp=2) for tile in range(3, 10)]
    thresholds = ", ".join(str(count) for _, count in zip(paired, single_tile_minimum_blocks, strict=True))
    wide = projection_float8(8, rows_per_warp=4)
    prefill = projection_float8(16, unroll=2, rows_per_warp=4)

    def addresses(functions):
        return ", ".join(f"reinterpret_cast<const void*>({function.attrs['global_symbol']}_kernel)"
                         for function in functions)

    return [*single, *paired, wide, prefill], """
static int eight_row_blocks(int batch) {
    return batch / 8 - (batch > 8 && batch % 8 == 1);
}
extern "C" int append_grouped(KernelChain* chain, const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, int groups, int batch, int partitions, int minimum, int narrow) {
    if (columns % 256) return cudaErrorInvalidValue;
    if (narrow && (minimum || (narrow != 1 && narrow != 4 && narrow != 8) || batch % narrow)) return cudaErrorInvalidValue;
    int row_blocks = rows / groups / 32;
    int column_blocks = columns / 32;
    static const void* const single[] = {""" + addresses(single) + """};
    static const void* const paired[] = {""" + addresses(paired) + """};
    static constexpr int single_tile_minimum_blocks[] = {""" + thresholds + """};
    for (int start = 0; start < batch;) {
        int remaining = batch - start;
        int tile = remaining <= 9 ? remaining : 8;
        int channel_blocks = 0;
        unsigned shared = 0;
        int rows_per_warp = 1;
        int blocks;
        bool partial = false;
        const void* kernel;
        if (narrow) {
            tile = narrow;
            blocks = remaining / tile;
            kernel = tile == 1 ? reinterpret_cast<const void*>(project_narrow_1_kernel)
                   : tile == 4 ? reinterpret_cast<const void*>(project_narrow_4_kernel)
                               : reinterpret_cast<const void*>(project_narrow_8_kernel);
        }
#if RWKERNEL_BFLOAT16
        else if (minimum && remaining >= minimum) {
            tile = minimum >= 32 ? minimum : remaining >= 32 ? 32 : remaining >= 16 ? 16 : 8;
            partial = remaining % tile != 0;
            blocks = remaining / tile + partial;
            kernel = partial && tile == 128 ? reinterpret_cast<const void*>(project_float8_tensor_core_128_partial_kernel)
                   : partial && tile == 64 ? reinterpret_cast<const void*>(project_float8_tensor_core_64_partial_kernel)
                   : partial && tile == 32 ? reinterpret_cast<const void*>(project_float8_tensor_core_32_partial_kernel)
                   : partial && tile == 16 ? reinterpret_cast<const void*>(project_float8_tensor_core_16_partial_kernel)
                   : partial ? reinterpret_cast<const void*>(project_float8_tensor_core_8_partial_kernel)
                   : tile == 128 ? reinterpret_cast<const void*>(project_float8_tensor_core_128_kernel)
                   : tile == 64 ? reinterpret_cast<const void*>(project_float8_tensor_core_64_kernel)
                   : tile == 32 ? reinterpret_cast<const void*>(project_float8_tensor_core_32_kernel)
                   : tile == 16 ? reinterpret_cast<const void*>(project_float8_tensor_core_16_kernel)
                                : reinterpret_cast<const void*>(project_float8_tensor_core_8_kernel);
            channel_blocks = tile >= 64 ? 2 : 1;
            shared = (channel_blocks * 32 + tile) * 32 * sizeof(bfloat16_t);
        }
#endif
        else {
            blocks = tile == 8 ? eight_row_blocks(remaining) : remaining / tile;
            constexpr int minimum_blocks = """ + str(minimum_blocks) + """;
            int work = rows * blocks;
            if (remaining >= 128 && rows >= 16 * minimum_blocks) {
                tile = 16;
                blocks /= 2;
                kernel = """ + addresses([prefill]) + """;
                rows_per_warp = 4;
            } else if (tile == 8 && blocks >= 2 && work >= 16 * minimum_blocks) {
                kernel = """ + addresses([wide]) + """;
                rows_per_warp = 4;
            } else if (tile >= 3 && work >= 8 * (blocks == 1 ? single_tile_minimum_blocks[tile - 3] : minimum_blocks)) {
                kernel = paired[tile - 3];
                rows_per_warp = 2;
            } else {
                kernel = single[tile - 1];
            }
        }
        auto* destination = output + start * rows * partitions;
        auto* vector = input + start * columns * groups;
        int extent = partial ? remaining : blocks;
        void* arguments[] = {&destination, &scale, &vector, &weight, &extent, &column_blocks, &groups, &partitions, &row_blocks};
        int warps = narrow ? 1 : 4;
        int grid = channel_blocks ? (row_blocks + channel_blocks - 1) / channel_blocks : rows / groups / warps / rows_per_warp;
        int threads = channel_blocks ? (tile >= 64 ? 2 * tile : 64) : warps * 32;
        auto status = chain->append(kernel, dim3(grid, blocks, groups), threads, arguments, shared);
        if (status != cudaSuccess) return status;
        start += partial ? remaining : blocks * tile;
    }
    return cudaSuccess;
}
extern "C" int project_grouped_float8(const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, int groups, int batch, int minimum) {
    return append_grouped(&recording, weight, scale, input, output, rows, columns, groups, batch, 1, minimum, 0);
}
"""
