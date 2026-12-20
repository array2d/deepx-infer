import tilelang.language as language


@language.prim_func
def convolution(
    source: language.Tensor((8, 4096), "float32"),
    projection: language.Tensor((8, 2, 2, 256), "float32"),
    weight: language.Tensor((2, 2, 4096), "float32"),
    result: language.Tensor((8, 4096), "float32"),
    side: language.int32,
):
    with language.Kernel(16, 8, threads=256) as (block, row):
        column = block * 256 + language.get_thread_binding()
        group = column // 16
        result[row, column] = source[row, column] * (weight[side, 0, column] + projection[row, side, 0, group])
        if row > 0:
            result[row, column] += source[row - 1, column] * (weight[side, 1, column] + projection[row, side, 1, group])


def shortlist(columns, name, first=False):
    groups = (columns + 1023) // 1024
    scalar = "float32" if first else "uint64"

    @language.prim_func
    def select(
        source: language.Tensor((7, columns), scalar),
        target: language.Tensor((7, groups, 16), "uint64"),
        count: language.int32,
    ):
        with language.Kernel(groups, count, threads=32) as (group, row):
            lane = language.get_thread_binding()
            keys = language.alloc_local((32,), "uint64")
            for index in language.unroll(32):
                column = group * 1024 + index * 32 + lane
                keys[index] = language.uint64(0)
                if column < columns:
                    if first:
                        bits = language.reinterpret("uint32", source[row, column])
                        mask = language.Select(bits >= language.uint32(0x80000000),
                                               language.uint32(0xFFFFFFFF), language.uint32(0x80000000))
                        keys[index] = (language.Cast("uint64", bits ^ mask) << 32) | language.Cast("uint64", columns - column)
                    else:
                        keys[index] = source[row, column]
            for pick in language.serial(16):
                best = language.alloc_local((1,), "uint64")
                best[0] = language.uint64(0)
                for index in language.unroll(32):
                    best[0] = language.max(best[0], keys[index])
                winner = language.warp_reduce_max(best[0])
                if lane == 0:
                    target[row, group, pick] = winner
                for index in language.unroll(32):
                    if keys[index] == winner:
                        keys[index] = language.uint64(0)

    return select.with_attr("global_symbol", name)


@language.prim_func
def draft_chain(
    logits: language.Tensor((7, 151936), "float32"),
    projected: language.Tensor((7, 256), "float32"),
    predecessor: language.Tensor((151936, 256), "bfloat16"),
    successor: language.Tensor((151936, 256), "bfloat16"),
    keys: language.Tensor((7, 16), "uint64"),
    tokens: language.Tensor((7,), "uint32"),
    count: language.int32,
    anchor: language.int32,
):
    with language.Kernel(1, threads=32):
        lane = language.get_thread_binding()
        previous = language.alloc_local((1,), "int32")
        previous[0] = anchor
        for row in language.serial(count):
            token = 151936 - language.Cast("int32", keys[row, lane % 16])
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for index in language.serial(256):
                left = language.Cast("float32", predecessor[previous[0], index]) * projected[row, index]
                right = language.Cast("float32", successor[token, index])
                total[0] += language.call_extern("float32", "__fmul_rn", left, right)
            value = logits[row, token] + total[0]
            valid = language.ballot_sync(not (language.isnan(value) or language.isinf(value)))
            best = language.warp_reduce_max(value)
            winner = language.warp_reduce_min(language.Select(value == best, token, 151936))
            previous[0] = language.if_then_else(winner < 151936, winner, anchor)
            if lane == 0:
                tokens[row] = language.Select(language.Cast("uint32", valid) == language.uint32(4294967295), language.Cast("uint32", winner), language.uint32(151936))


selection = [shortlist(151936, "draft_shortlist", True), shortlist(149 * 16, "draft_merge"),
             shortlist(3 * 16, "draft_final"), draft_chain]


launch_draft = """
extern "C" int select_draft_tokens(const float* logits, const float* projected, const void* predecessor, const void* successor,
                                    uint64_t* candidates, uint32_t* tokens, int count, int anchor) {
    auto merged = candidates + 7 * 149 * 16;
    auto finalists = merged + 7 * 3 * 16;
    draft_shortlist_kernel<<<dim3(149, count), 32>>>(logits, candidates, count);
    draft_merge_kernel<<<dim3(3, count), 32>>>(candidates, merged, count);
    draft_final_kernel<<<dim3(1, count), 32>>>(merged, finalists, count);
    draft_chain_kernel<<<1, 32>>>(finalists, logits, static_cast<const bfloat16_t*>(predecessor), projected,
                                   static_cast<const bfloat16_t*>(successor), tokens, anchor, count);
    return cudaGetLastError();
}
extern "C" int draft_convolution(const float* source, const float* projection, const float* weight, float* result, int side) {
    convolution_kernel<<<dim3(16, 8), 256>>>(projection, result, source, weight, side);
    return cudaGetLastError();
}
extern "C" int attend_draft(const float* query, const uint64_t* records, float* output, int layer) {
    draft_attention_kernel<<<dim3(32, 8), 32>>>(query, records, output, 8, 8, 32, layer);
    return cudaGetLastError();
}
"""
