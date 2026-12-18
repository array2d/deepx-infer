from pathlib import Path
import re
import tilelang
import tilelang.language as language
from deepseek_attention import shared_attention, launch_attention
from experts import expert_functions, expert_launches

page_rows = 128
rows = language.dynamic("rows")
columns = language.dynamic("columns")


def projection(quantized, tile):
    batch = 1 if tile == 1 else language.dynamic("batch")
    shape = (rows, columns // 32, 34) if quantized else (rows, columns)

    def blocks():
        if quantized:
            return language.unroll(columns // 32, annotations={"pragma_unroll_factor": 16 if tile == 1 else 8})
        return language.serial(language.ceildiv(columns, 32))

    @language.prim_func
    def multiply(
        vector: language.Tensor((batch, columns), "float32"),
        result: language.Tensor((batch, rows), "float32"),
        weight: language.Tensor(shape, "uint8" if quantized else "float32"),
    ):
        with language.Kernel(rows, language.ceildiv(batch, tile), threads=32) as (row, first):
            lane = language.get_thread_binding()
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for block in blocks():
                column = block * 32 + lane
                if quantized or column < columns:
                    if quantized:
                        weight_scales = language.view(weight, (rows, columns // 32, 17), "float16")
                        scale = weight_scales[row, block, 0]
                        code = language.Cast("int8", weight[row, block, 2 + lane])
                        value = language.Cast("float32", scale) * language.Cast("float32", code)
                    else:
                        value = weight[row, column]
                    for index in language.unroll(tile):
                        sample = first * tile + index
                        if sample < batch:
                            total[index] += value * vector[sample, column]
            for index in language.unroll(tile):
                sample = first * tile + index
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0 and sample < batch:
                    result[sample, row] = total[index]

    name = "projection_signed8" if quantized else "projection"
    return multiply.with_attr("global_symbol", f"{name}_{tile}")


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
projections = [projection(quantized, tile) for quantized in (False, True) for tile in (1, 4)]
sources = [
    re.sub(r"/\*[-+.e0-9]+\*/", "", tilelang.lower(function, target="cuda").kernel_source)
    for function in [*projections, *map(attention, widths), shared_attention, *expert_functions]
]
sources.extend([expert_launches, launch_attention])
for suffix, dtype in [("", "float"), ("_signed8", "unsigned char")]:
    sources.append(f"""
extern "C" int project{suffix}(const {dtype}* weight, const float* vector, float* result, int rows, int columns, int batch) {{
    if (batch == 1) projection{suffix}_1_kernel<<<rows, 32>>>(result, vector, weight, columns, rows);
    else projection{suffix}_4_kernel<<<dim3(rows, (batch + 3) / 4), 32>>>(result, vector, weight, batch, columns, rows);
    return cudaGetLastError();
}}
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
