import tilelang.language as language


def vocabulary_projection(tile):
    unroll = 2 if tile <= 9 else 4
    blocks = language.dynamic("blocks")

    @language.prim_func
    def predict(
        vector: language.Tensor((blocks, tile, 5120), "float32"),
        result: language.Tensor((blocks, tile, 129280), "float32"),
        weight: language.Tensor((129280, 5120), "float32"),
    ):
        with language.Kernel(129280 // 4, blocks, threads=128) as (stripe, block):
            thread = language.get_thread_binding()
            row = stripe * 4 + thread // 32
            lane = thread % 32
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for group in language.unroll(160, annotations={"pragma_unroll_factor": unroll}):
                column = group * 32 + lane
                value = weight[row, column]
                for index in language.unroll(tile):
                    total[index] += value * vector[block, index, column]
            for index in language.unroll(tile):
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0:
                    result[block, index, row] = total[index]

    return predict.with_attr("global_symbol", f"vocabulary_projection_{tile}")

tiles = range(1, 33)
projections = [vocabulary_projection(tile) for tile in tiles]
kernels = ", ".join(f"reinterpret_cast<const void*>(vocabulary_projection_{tile}_kernel)" for tile in tiles)
launcher = f"""
extern "C" int project_vocabulary(const float* weight, const float* vector, float* result, int batch) {{
    static const void* const kernels[] = {{{kernels}}};
    while (batch > 0) {{
        int tile = min(batch, {max(tiles)});
        int blocks = batch / tile;
        int status = submit(kernels[tile - 1], dim3(32320, blocks), 128, 0, result, vector, weight, blocks);
        if (status) return status;
        batch -= blocks * tile;
        result += blocks * tile * 129280;
        vector += blocks * tile * 5120;
    }}
    return cudaSuccess;
}}
"""
