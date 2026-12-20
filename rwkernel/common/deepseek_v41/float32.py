import tilelang.language as language


def projection(name, rows, columns, tile, warps, unroll):
    blocks = language.dynamic("blocks")

    @language.prim_func
    def predict(
        vector: language.Tensor((blocks, tile, columns), "float32"),
        result: language.Tensor((blocks, tile, rows), "float32"),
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
    projections = []
    launchers = []
    for name, rows, columns, warps, width, limit, unroll in [
        ("mixing", 24, 20480, 1, 4, 4, 32),
        ("router", 384, 5120, 1, 8, 8, 4),
        ("vocabulary", 129280, 5120, 4, vocabulary_tile, vocabulary_limit, 4),
    ]:
        tiles = range(1, limit + 1)
        for tile in tiles:
            factor = 2 if name == "vocabulary" and tile <= short_unroll_limit else unroll
            projections.append(projection(name, rows, columns, tile, warps, factor))
        kernels = ", ".join(f"reinterpret_cast<const void*>({name}_projection_{tile}_kernel)" for tile in tiles)
        launchers.append(f"""
extern "C" int project_{name}(const float* weight, const float* vector, float* result, int batch) {{
    static const void* const kernels[] = {{{kernels}}};
    while (batch > 0) {{
        int tile = batch <= {limit} ? batch : {width};
        int tail = batch % tile;
        int blocks = batch / tile - (tail && tile + tail <= {limit});
        int status = submit(kernels[tile - 1], dim3({rows // warps}, blocks), {warps * 32}, 0, result, vector, weight, blocks);
        if (status) return status;
        batch -= blocks * tile;
        result += blocks * tile * {rows};
        vector += blocks * tile * {columns};
    }}
    return cudaSuccess;
}}
""")
    return projections, launchers
