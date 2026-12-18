from pathlib import Path
import re
import tilelang
import tilelang.language as language
from deepseek_attention import shared_attention, launch_attention
from experts import expert_functions, expert_launches

page_rows = 128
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


@language.prim_func
def projection_signed8(
    vector: language.Tensor((columns,), "float32"),
    result: language.Tensor((rows,), "float32"),
    weight: language.Tensor((rows, columns // 32, 34), "uint8"),
):
    with language.Kernel(rows, threads=32) as row:
        lane = language.get_thread_binding()
        total = language.alloc_local((1,), "float32")
        total[0] = 0.0
        for block in language.serial(columns // 32):
            low = language.Cast("uint16", weight[row, block, 0])
            high = language.Cast("uint16", weight[row, block, 1])
            scale = language.reinterpret("float16", low | (high << 8))
            code = language.Cast("int8", weight[row, block, 2 + lane])
            total[0] += language.Cast("float32", scale) * language.Cast("float32", code) * vector[block * 32 + lane]
        total[0] = language.warp_reduce_sum(total[0])
        if lane == 0:
            result[row] = total[0]


def attention(width):
    heads = language.dynamic("heads")
    page_count = language.dynamic("page_count")

    @language.prim_func
    def attend(
        query: language.Tensor((heads, width), "float32"),
        pages: language.Tensor((page_count,), "uint64"),
        result: language.Tensor((heads, width), "float32"),
        groups: language.int32,
        length: language.int32,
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
                history = language.make_tensor_from_addr(
                    pages[language.truncdiv(position, page_rows)], (page_rows, 2, groups, width), "float32"
                )
                row = language.truncmod(position, page_rows)
                score[0] = 0.0
                for index in language.unroll(width // 32):
                    channel = index * 32 + lane
                    score[0] += query[head, channel] * history[row, 0, group, channel]
                score[0] = language.warp_reduce_sum(score[0]) * (width ** -0.5)
                peak = language.max(maximum[0], score[0])
                previous = language.exp(maximum[0] - peak)
                current = language.exp(score[0] - peak)
                denominator[0] = previous * denominator[0] + current
                for index in language.unroll(width // 32):
                    output[index] = previous * output[index] + current * history[row, 1, group, index * 32 + lane]
                maximum[0] = peak
            for index in language.unroll(width // 32):
                result[head, index * 32 + lane] = output[index] / denominator[0]

    return attend.with_attr("global_symbol", f"attention{width}")


widths = (64, 128, 256)
sources = [
    re.sub(r"/\*[-+.e0-9]+\*/", "", tilelang.lower(function, target="cuda").kernel_source)
    for function in [projection, projection_signed8, *map(attention, widths), shared_attention, *expert_functions]
]
sources.extend([expert_launches, launch_attention])
sources.append("""
extern "C" int project_signed8(const unsigned char* weight, const float* vector, float* result, int rows, int columns) {
    projection_signed8_kernel<<<rows, 32>>>(result, vector, weight, columns, rows);
    return cudaGetLastError();
}
extern "C" int project(const float* weight, const float* vector, float* result, int rows, int columns) {
    projection_kernel<<<rows, 32>>>(result, vector, weight, columns, rows);
    return cudaGetLastError();
}
""")
for width in widths:
    sources.append(f"""
extern "C" int attend{width}(const float* query, const uint64_t* pages, float* result, int heads, int groups, int length) {{
    attention{width}_kernel<<<heads, 32>>>(pages, query, result, groups, heads, length, (length + {page_rows - 1}) / {page_rows});
    return cudaGetLastError();
}}
""")

cases = "\n".join(f"case {width}: return attend{width};" for width in widths)
sources.append(f"""
using Attention = int (*)(const float*, const uint64_t*, float*, int, int, int);
extern "C" Attention resolve_paged_attention(int width, int page_rows) {{
    if (page_rows != {page_rows}) return nullptr;
    switch (width) {{
        {cases}
        default: return nullptr;
    }}
}}
""")

Path("target/inference.cu").write_text("\n".join(sources))
