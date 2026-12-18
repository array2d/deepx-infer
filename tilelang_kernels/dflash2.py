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


launch_draft = """
extern "C" int draft_convolution(const float* source, const float* projection, const float* weight, float* result, int side) {
    convolution_kernel<<<dim3(16, 8), 256>>>(projection, result, source, weight, side);
    return cudaGetLastError();
}
extern "C" int attend_draft(const float* query, const uint64_t* records, float* output, int layer) {
    draft_attention_kernel<<<dim3(32, 8), 32>>>(query, records, output, 8, 8, 32, layer);
    return cudaGetLastError();
}
"""
