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


def projection(name, rows, columns, tile, warps, unroll):
    blocks = language.dynamic("blocks")
    stride = language.dynamic("stride") if name == "vocabulary_partition" else rows

    @language.prim_func
    def predict(
        vector: language.Tensor((blocks, tile, columns), "float32"),
        result: language.Tensor((blocks, tile, stride), "float32"),
        weight: language.Tensor((rows, columns), "float32"),
    ):
        with language.Kernel(rows // warps, blocks, threads=warps * 32) as (stripe, block):
            thread = language.get_thread_binding()
            row = stripe * warps + thread // 32
            lane = thread % 32
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for group in language.unroll(columns // 32, annotations={"pragma_unroll_factor": unroll}):
                column = group * 32 + lane
                value = weight[row, column]
                for index in language.unroll(tile):
                    total[index] += value * vector[block, index, column]
            for index in language.unroll(tile):
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0:
                    result[block, index, row] = total[index]

    return predict.with_attr("global_symbol", f"{name}_projection_{tile}")


def grouped_projections(vocabulary_tile=32, vocabulary_limit=32, short_unroll_limit=9):
    projections = [vocabulary_input]
    launchers = ["""
extern "C" int distribute_vocabulary_input(const float* source, float* local, int elements) {
    return submit(vocabulary_input_kernel, elements / 256, 256, 0, local, source, elements);
}
"""]
    for name, rows, columns, warps, width, limit, unroll in [
        ("mixing", 24, 20480, 1, 4, 4, 32),
        ("router", 384, 5120, 1, 8, 8, 4),
        ("vocabulary", 129280, 5120, 4, vocabulary_tile, vocabulary_limit, 4),
        ("vocabulary_partition", 129280 // 8, 5120, 4, vocabulary_tile, vocabulary_limit, 4),
    ]:
        parameter = ", int stride" if name == "vocabulary_partition" else ""
        argument = ", stride" if parameter else ""
        pitch = "stride" if parameter else rows
        tiles = range(1, limit + 1)
        for tile in tiles:
            factor = 2 if name.startswith("vocabulary") and tile <= short_unroll_limit else unroll
            projections.append(projection(name, rows, columns, tile, warps, factor))
        kernels = ", ".join(f"reinterpret_cast<const void*>({name}_projection_{tile}_kernel)" for tile in tiles)
        launchers.append(f"""
extern "C" int project_{name}(const float* weight, const float* vector, float* result, int batch{parameter}) {{
    static const void* const kernels[] = {{{kernels}}};
    for (int start = 0; start < batch;) {{
        int remaining = batch - start;
        int tile = remaining <= {limit} ? remaining : {width};
        int tail = remaining % tile;
        int blocks = remaining / tile - (tail && tile + tail <= {limit});
        int status = submit(kernels[tile - 1], dim3({rows // warps}, blocks), {warps * 32}, 0,
                            result + start * {pitch}, vector + start * {columns}, weight, blocks{argument});
        if (status) return status;
        start += blocks * tile;
    }}
    return cudaSuccess;
}}
""")
    return projections, launchers
