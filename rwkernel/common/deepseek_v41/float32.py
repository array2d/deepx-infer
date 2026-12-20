import tilelang.language as language


elements = language.dynamic("elements")


@language.prim_func
def vocabulary_input(
    source: language.Tensor((elements,), "float32"),
    local: language.Tensor((elements,), "float32"),
):
    with language.Kernel(elements // 256, threads=256) as block:
        index = block * 256 + language.get_thread_binding()
        local[index] = source[index]


def projection(name, rows, columns, tile, warps, unroll, rows_per_warp):
    blocks = language.dynamic("blocks")
    stride = language.dynamic("stride") if name == "vocabulary_partition" else rows

    @language.prim_func
    def predict(
        vector: language.Tensor((blocks, tile, columns), "float32"),
        result: language.Tensor((blocks, tile, stride), "float32"),
        weight: language.Tensor((rows, columns), "float32"),
    ):
        with language.Kernel(rows // (warps * rows_per_warp), blocks, threads=warps * 32) as (stripe, block):
            thread = language.get_thread_binding()
            row = (stripe * warps + thread // 32) * rows_per_warp
            lane = thread % 32
            total = language.alloc_local((tile, rows_per_warp), "float32")
            weights = language.alloc_local((rows_per_warp,), "float32")
            language.clear(total)
            for group in language.unroll(columns // 32, annotations={"pragma_unroll_factor": unroll}):
                column = group * 32 + lane
                for output in language.unroll(rows_per_warp):
                    weights[output] = weight[row + output, column]
                for index in language.unroll(tile):
                    value = vector[block, index, column]
                    for output in language.unroll(rows_per_warp):
                        total[index, output] += weights[output] * value
            for index in language.unroll(tile):
                for output in language.unroll(rows_per_warp):
                    summed = language.warp_reduce_sum(total[index, output])
                    if lane == 0:
                        result[block, index, row + output] = summed

    return predict.with_attr("global_symbol", f"{name}_projection_{tile}")


def grouped_projections(short_unroll_limit=9):
    projections = [vocabulary_input]
    launchers = ["""
extern "C" int distribute_vocabulary_input(const float* source, float* local, int elements) {
    return submit(vocabulary_input_kernel, elements / 256, 256, 0, local, source, elements);
}
"""]
    for name, rows, columns, warps, limit, unroll in [
        ("mixing", 24, 20480, 1, 4, 32),
        ("router", 384, 5120, 1, 8, 4),
        ("vocabulary", 129280, 5120, 4, 32, 4),
        ("vocabulary_partition", 129280 // 8, 5120, 4, 32, 4),
    ]:
        parameter = ", int stride" if name == "vocabulary_partition" else ""
        argument = ", stride" if parameter else ""
        pitch = "stride" if parameter else rows
        kernels = []
        vocabulary = name.startswith("vocabulary")
        for tile in range(1, limit + 1):
            factor = 2 if vocabulary and tile <= short_unroll_limit else unroll
            rows_per_warp = 4 if vocabulary and tile >= 8 else 1
            stripes = rows // (warps * rows_per_warp)
            projections.append(projection(name, rows, columns, tile, warps, factor, rows_per_warp))
            kernels.append(f"{{reinterpret_cast<const void*>({name}_projection_{tile}_kernel), {stripes}}}")
        launchers.append(f"""
extern "C" int project_{name}(const float* weight, const float* vector, float* result, int batch{parameter}) {{
    static const struct {{ const void* function; unsigned stripes; }} kernels[] = {{{", ".join(kernels)}}};
    for (int start = 0; start < batch;) {{
        int remaining = batch - start;
        int tile = remaining < {limit} ? remaining : {limit};
        int blocks = remaining / tile;
        auto kernel = kernels[tile - 1];
        int status = submit(kernel.function, dim3(kernel.stripes, blocks), {warps * 32}, 0,
                            result + start * {pitch}, vector + start * {columns}, weight, blocks{argument});
        if (status) return status;
        start += blocks * tile;
    }}
    return cudaSuccess;
}}
""")
    return projections, launchers
