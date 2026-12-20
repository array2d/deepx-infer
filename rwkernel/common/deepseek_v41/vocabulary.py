import tilelang.language as language

def vocabulary_projection(tile):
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
            for group in language.unroll(160, annotations={"pragma_unroll_factor": 4}):
                column = group * 32 + lane
                value = weight[row, column]
                for index in language.unroll(tile):
                    total[index] += value * vector[block, index, column]
            for index in language.unroll(tile):
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0:
                    result[block, index, row] = total[index]

    return predict.with_attr("global_symbol", f"vocabulary_projection_{tile}")
