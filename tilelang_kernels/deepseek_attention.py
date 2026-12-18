import tilelang.language as language


@language.prim_func
def shared_attention(
    query: language.Tensor((64, 512), "float32"),
    history: language.Tensor((640,), "uint64"),
    sink: language.Tensor((64,), "float32"),
    result: language.Tensor((64, 512), "float32"),
    length: language.int32,
):
    with language.Kernel(64, threads=32) as head:
        lane = language.get_thread_binding()
        maximum = language.alloc_local((1,), "float32")
        denominator = language.alloc_local((1,), "float32")
        scores = language.alloc_local((64,), "float32")
        output = language.alloc_local((16,), "float32")
        maximum[0] = -1.0e30
        denominator[0] = 0.0
        for index in language.unroll(16):
            output[index] = 0.0
        for block in language.serial(language.ceildiv(length, 64)):
            previous = language.alloc_local((1,), "float32")
            previous[0] = maximum[0]
            count = language.min(length - block * 64, 64)
            for row in language.serial(count):
                values = language.make_tensor_from_addr(history[block * 64 + row], (512,), "float32")
                total = language.alloc_local((1,), "float32")
                total[0] = 0.0
                for index in language.unroll(16):
                    channel = index * 32 + lane
                    total[0] += query[head, channel] * values[channel]
                scores[row] = language.warp_reduce_sum(total[0]) * (512 ** -0.5)
                maximum[0] = language.max(maximum[0], scores[row])
            factor = language.exp(previous[0] - maximum[0])
            denominator[0] *= factor
            for index in language.unroll(16):
                output[index] *= factor
            for row in language.serial(count):
                values = language.make_tensor_from_addr(history[block * 64 + row], (512,), "float32")
                probability = language.exp(scores[row] - maximum[0])
                denominator[0] += probability
                coefficient = language.Cast("float32", language.Cast("bfloat16", probability))
                for index in language.unroll(16):
                    output[index] += coefficient * values[index * 32 + lane]
        denominator[0] += language.exp(sink[head] - maximum[0])
        for index in language.unroll(16):
            result[head, index * 32 + lane] = language.Cast("float32", language.Cast("bfloat16", output[index] / denominator[0]))


launch_attention = """
extern "C" int attend_shared(const float* query, const uint64_t* history, const float* sink, float* result, int length) {
    shared_attention_kernel<<<64, 32>>>(history, query, result, sink, length);
    return cudaGetLastError();
}
"""
