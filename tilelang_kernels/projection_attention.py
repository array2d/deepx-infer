from pathlib import Path
import re
import tilelang
import tilelang.language as language

rows = language.dynamic("rows")
columns = language.dynamic("columns")


@language.prim_func
def projection(
    weight: language.Tensor((rows, columns), "float32"),
    vector: language.Tensor((columns,), "float32"),
    result: language.Tensor((rows,), "float32"),
):
    with language.Kernel(rows, threads=32) as row:
        lane = language.get_thread_binding()
        total = language.alloc_local((1,), "float32")
        total[0] = 0.0
        for group in language.serial(language.ceildiv(columns, 32)):
            column = group * 32 + lane
            if column < columns:
                total[0] += weight[row, column] * vector[column]
        total[0] = language.warp_reduce_sum(total[0])
        if lane == 0:
            result[row] = total[0]


def attention(width):
    heads = language.dynamic("heads")
    groups = language.dynamic("groups")
    length = language.dynamic("length")

    @language.prim_func
    def attend(
        query: language.Tensor((heads, width), "float32"),
        history: language.Tensor((length, 2, groups, width), "float32"),
        result: language.Tensor((heads, width), "float32"),
    ):
        with language.Kernel(heads, threads=32) as head:
            lane = language.get_thread_binding()
            group = language.truncdiv(head, language.truncdiv(heads, groups))
            maximum = language.alloc_local((1,), "float32")
            score = language.alloc_local((1,), "float32")
            denominator = language.alloc_local((1,), "float32")
            output = language.alloc_local((width // 32,), "float32")
            maximum[0] = -language.infinity("float32")
            denominator[0] = 0.0
            for index in language.unroll(width // 32):
                output[index] = 0.0
            for position in language.serial(length):
                score[0] = 0.0
                for index in language.unroll(width // 32):
                    channel = index * 32 + lane
                    score[0] += query[head, channel] * history[position, 0, group, channel]
                score[0] = language.warp_reduce_sum(score[0]) * (width ** -0.5)
                peak = language.max(maximum[0], score[0])
                previous = language.exp(maximum[0] - peak)
                current = language.exp(score[0] - peak)
                denominator[0] = previous * denominator[0] + current
                for index in language.unroll(width // 32):
                    output[index] = previous * output[index] + current * history[position, 1, group, index * 32 + lane]
                maximum[0] = peak
            for index in language.unroll(width // 32):
                result[head, index * 32 + lane] = output[index] / denominator[0]

    return attend.with_attr("global_symbol", f"attention{width}")


widths = (64, 128, 256)
sources = [
    re.sub(r"/\*[-+.e0-9]+\*/", "", tilelang.lower(function, target="cuda").kernel_source)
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

cases = "\n".join(f"case {width}: return attend{width};" for width in widths)
sources.append(f"""
using Attention = int (*)(const float*, const float*, float*, int, int, int);
extern "C" Attention resolve_attention(int width) {{
    switch (width) {{
        {cases}
        default: return nullptr;
    }}
}}
""")

Path("target/inference.cu").write_text("\n".join(sources))
