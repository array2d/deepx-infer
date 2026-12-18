from pathlib import Path
import tilelang
import tilelang.language as T

rows = T.dynamic("rows")
columns = T.dynamic("columns")


@T.prim_func
def projection(
    weight: T.Tensor((rows, columns), "float32"),
    vector: T.Tensor((columns,), "float32"),
    result: T.Tensor((rows,), "float32"),
):
    with T.Kernel(rows, threads=32) as row:
        lane = T.get_thread_binding()
        total = T.alloc_local((1,), "float32")
        total[0] = 0.0
        for group in T.serial(T.ceildiv(columns, 32)):
            column = group * 32 + lane
            if column < columns:
                total[0] += weight[row, column] * vector[column]
        total[0] = T.warp_reduce_sum(total[0])
        if lane == 0:
            result[row] = total[0]


def attention(width):
    heads = T.dynamic("heads")
    groups = T.dynamic("groups")
    length = T.dynamic("length")

    @T.prim_func
    def attend(
        query: T.Tensor((heads, width), "float32"),
        history: T.Tensor((length, 2, groups, width), "float32"),
        result: T.Tensor((heads, width), "float32"),
    ):
        with T.Kernel(heads, threads=32) as head:
            lane = T.get_thread_binding()
            group = T.truncdiv(head, T.truncdiv(heads, groups))
            maximum = T.alloc_local((1,), "float32")
            score = T.alloc_local((1,), "float32")
            denominator = T.alloc_local((1,), "float32")
            output = T.alloc_local((width // 32,), "float32")
            maximum[0] = -T.infinity("float32")
            denominator[0] = 0.0
            for index in T.unroll(width // 32):
                output[index] = 0.0
            for position in T.serial(length):
                score[0] = 0.0
                for index in T.unroll(width // 32):
                    channel = index * 32 + lane
                    score[0] += query[head, channel] * history[position, 0, group, channel]
                score[0] = T.warp_reduce_sum(score[0]) * (width ** -0.5)
                peak = T.max(maximum[0], score[0])
                previous = T.exp(maximum[0] - peak)
                current = T.exp(score[0] - peak)
                denominator[0] = previous * denominator[0] + current
                for index in T.unroll(width // 32):
                    output[index] = previous * output[index] + current * history[position, 1, group, index * 32 + lane]
                maximum[0] = peak
            for index in T.unroll(width // 32):
                result[head, index * 32 + lane] = output[index] / denominator[0]

    return attend.with_attr("global_symbol", f"attention{width}")


widths = (64, 128, 256)
sources = [
    tilelang.lower(function, target="cuda").kernel_source
    for function in [projection, *map(attention, widths)]
]
sources.append("""
extern "C" int project(const float* weight, const float* vector, float* result, int rows, int columns) {
    projection_kernel<<<rows, 32>>>(result, vector, weight, columns, rows);
    return cudaGetLastError();
}
""")
for width in widths:
    sources.append(f"""
extern "C" int attend{width}(const float* query, const float* history, float* result, int heads, int groups, int length) {{
    attention{width}_kernel<<<heads, 32>>>(history, query, result, groups, heads, length);
    return cudaGetLastError();
}}
""")

Path("target/inference.cu").write_text("\n".join(sources))
