import tilelang.language as language

rows = language.dynamic("rows")
columns = language.dynamic("columns")


def projection(dtype, tile, activation="float32", output="float32"):
    quantized = dtype == "uint8"
    batch = tile if tile in (1, 8) else language.dynamic("batch")
    shape = (rows, columns // 32, 34) if quantized else (rows, columns)

    def blocks():
        if quantized:
            return language.unroll(columns // 32, annotations={"pragma_unroll_factor": 16 if tile == 1 else 8})
        if dtype == "uint16":
            return language.unroll(language.ceildiv(columns, 32), annotations={"pragma_unroll_factor": 8})
        return language.serial(language.ceildiv(columns, 32))

    @language.prim_func
    def multiply(
        vector: language.Tensor((batch, columns), activation),
        result: language.Tensor((batch, rows), output),
        weight: language.Tensor(shape, dtype),
    ):
        with language.Kernel(rows, language.ceildiv(batch, tile), threads=32) as (row, first):
            lane = language.get_thread_binding()
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for block in blocks():
                column = block * 32 + lane
                if quantized or column < columns:
                    if quantized:
                        weight_scales = language.view(weight, (rows, columns // 32, 17), "float16")
                        scale = weight_scales[row, block, 0]
                        code = language.Cast("int8", weight[row, block, 2 + lane])
                        value = language.Cast("float32", scale) * language.Cast("float32", code)
                    elif dtype == "uint16":
                        bits = language.Cast("uint32", weight[row, column]) << 16
                        value = language.reinterpret("float32", bits)
                    else:
                        value = weight[row, column]
                    for index in language.unroll(tile):
                        sample = first * tile + index
                        if sample < batch:
                            total[index] += value * language.Cast("float32", vector[sample, column])
            for index in language.unroll(tile):
                sample = first * tile + index
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0 and sample < batch:
                    result[sample, row] = total[index]

    name = {"uint8": "projection_signed8", "uint16": "projection_float16_e8m7", "float32": "projection"}[dtype]
    if activation == "float16":
        name = f"quantized8_scalar_{output}"
    return multiply.with_attr("global_symbol", f"{name}_{tile}")


def launchers(tiles):
    signatures = []
    for suffix, storage in [("", "float"), ("_signed8", "unsigned char"), ("_float16_e8m7", "unsigned short")]:
        for tile in (1, 4, 8):
            grid = "dim3(rows, (batch + 3) / 4)" if tile == 4 else "rows"
            parameters = "output, input, weight, " + ("batch, " if tile == 4 else "") + "columns, rows"
            name = f"projection{suffix}_{tile}"
            signatures.append(f"""
static int {name}(const void* source, const void* activation, void* destination, int rows, int columns, int batch, cudaStream_t stream) {{
    auto weight = static_cast<const {storage}*>(source);
    auto input = static_cast<const float*>(activation);
    auto output = static_cast<float*>(destination);
    if (recording.graph) return submit({name}_kernel, {grid}, 32, 0, {parameters});
    {name}_kernel<<<{grid}, 32, 0, stream>>>({parameters});
    return cudaGetLastError();
}}""")
    for dtype, scalar in [("float32", "float"), ("float16", "half_t")]:
        kernels = [
            ("scalar", 1, "rows, 32, 0", "output, input, weight, columns, rows"),
            ("scalar", 4, "dim3(rows, (batch + 3) / 4), 32, 0", "output, input, weight, batch, columns, rows"),
            *(("pairs", tile, "rows / 4, 128, 0", "input, weight, output, columns, rows") for tile in (1, 2, 3, 4)),
            *(("tensor_core", tile, f"dim3(rows / 64, (batch + {tile - 1}) / {tile}), 128, {(64 + tile) * 64}",
               "input, output, weight, batch, columns, rows") for tile in tiles),
        ]
        for method, tile, grid, parameters in kernels:
            name = f"quantized8_{method}_{dtype}_{tile}"
            signatures.append(f"""
static int {name}(const void* source, const void* activation, void* destination, int rows, int columns, int batch, cudaStream_t stream) {{
    auto weight = static_cast<const unsigned char*>(source);
    auto input = static_cast<const half_t*>(activation);
    auto output = static_cast<{scalar}*>(destination);
    {name}_kernel<<<{grid}, stream>>>({parameters});
    return cudaGetLastError();
}}""")

    def entry(format, batch, pairs, tensor):
        single = (format + "_" + str(batch if batch in (1, 8) else 4))
        if format != "projection_signed8":
            return "{" + single + ", nullptr, nullptr}"
        if pairs and batch <= 4:
            method, tile = "pairs", batch
        elif tensor and batch >= 8:
            method, tile = "tensor_core", next((width for width in tiles if batch <= width), tiles[-1])
        else:
            method, tile = "scalar", 1 if batch == 1 else 4
        return f"{{{single}, quantized8_{method}_float32_{tile}, quantized8_{method}_float16_{tile}}}"

    plans = []
    for format, pairs, tensor in [
        ("projection", False, False), ("projection_float16_e8m7", False, False),
        *(("projection_signed8", index & 1, index & 2) for index in range(4)),
    ]:
        plans.append("{" + ",\n".join(entry(format, batch, pairs, tensor) for batch in range(1, tiles[-1] + 1)) + "}")
    signatures.append("""
using Projection = int (*)(const void*, const void*, void*, int, int, int, cudaStream_t);
using Precision = Projection[3];
static const Precision projections[][""" + str(tiles[-1]) + """] = {
""" + ",\n".join(plans) + """
};
extern "C" const Precision* resolve_projection(int format, int rows, int columns, size_t* length) {
    *length = sizeof(projections[0]) / sizeof(Precision);
    if (format == 0) return projections[0];
    if (format == 2) return projections[1];
    return projections[2 + (columns % 64 == 0 && rows % 4 == 0) + 2 * (rows % 64 == 0)];
}
""")
    for index, suffix, dtype in [(0, "", "float"), (1, "_float16_e8m7", "unsigned short")]:
        signatures.append(f"""
extern "C" int project{suffix}(const {dtype}* weight, const float* vector, float* result, int rows, int columns, int batch) {{
    return projections[{index}][batch > 8 ? 8 : batch - 1][0](weight, vector, result, rows, columns, batch, nullptr);
}}""")
    return "\n".join(signatures)
