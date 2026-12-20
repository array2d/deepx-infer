from pathlib import Path
import re
import tilelang
from float8 import tensor_core_projection
from quantization import embedding, quantized8_pairs, quantized8_tensor_core
from sampling import sampling_functions, sampling_headers, sampling_launches
import tilelang.language as language
from deepseek_attention import gather_projection, project_pair, pool_projection, history_cache, score_index_history, select_index_rows, normalize_projection, rotation, normalize_index_keys, encode_index_keys, encode_index_queries, history_attention, launch_attention
from deepseek_mixing import mixing_functions, mixing_launches
from experts import expert_functions, expert_launches

from dspark import dspark_functions, dspark_launches
from dflash2 import convolution, launch_draft
from decoder import attention, attention_partitions, flash_attention, silu_multiply, page_rows, prepare_heads, residual_normalization

rows = language.dynamic("rows")
columns = language.dynamic("columns")


def projection(dtype, tile, activation="float32", output="float32"):
    quantized = dtype == "uint8"
    batch = tile if tile in (1, 8) else language.dynamic("batch")
    shape = (rows, columns // 32, 34) if quantized else (rows, columns)

    def blocks():
        if quantized:
            return language.unroll(columns // 32, annotations={"pragma_unroll_factor": 16 if tile == 1 else 8})
        if dtype == "uint16":
            return language.unroll(language.ceildiv(columns, 32), annotations={"pragma_unroll_factor": 8})
        return language.serial(language.ceildiv(columns, 32))

    @language.prim_func
    def multiply(
        vector: language.Tensor((batch, columns), activation),
        result: language.Tensor((batch, rows), output),
        weight: language.Tensor(shape, dtype),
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
                    elif dtype == "uint16":
                        bits = language.Cast("uint32", weight[row, column]) << 16
                        value = language.reinterpret("float32", bits)
                    else:
                        value = weight[row, column]
                    for index in language.unroll(tile):
                        sample = first * tile + index
                        if sample < batch:
                            total[index] += value * language.Cast("float32", vector[sample, column])
            for index in language.unroll(tile):
                sample = first * tile + index
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0 and sample < batch:
                    result[sample, row] = total[index]

    name = {"uint8": "projection_signed8", "uint16": "projection_float16_e8m7", "float32": "projection"}[dtype]
    if activation == "float16":
        name = f"quantized8_scalar_{output}"
    return multiply.with_attr("global_symbol", f"{name}_{tile}")


scored = language.dynamic("scored")
vocabulary = language.dynamic("vocabulary")


@language.prim_func
def greedy_tokens(
    logits: language.Tensor((scored, vocabulary), "float32"),
    tokens: language.Tensor((scored,), "uint32"),
):
    with language.Kernel(scored, threads=256) as sample:
        thread = language.get_thread_binding()
        best = language.alloc_local((1,), "uint64")
        winners = language.alloc_shared((8,), "uint64")
        best[0] = language.uint64(0)
        for group in language.serial(language.ceildiv(vocabulary, 256)):
            index = group * 256 + thread
            bits = language.reinterpret("uint32", language.if_then_else(index < vocabulary, logits[sample, index], 0.0))
            mask = language.Select(bits >= language.uint32(0x80000000),
                                   language.uint32(0xFFFFFFFF), language.uint32(0x80000000))
            key = (language.Cast("uint64", bits ^ mask) << 32) | language.Cast("uint64", vocabulary - index)
            invalid = (bits & language.uint32(0x7FFFFFFF)) >= language.uint32(0x7F800000)
            if index < vocabulary:
                best[0] = language.max(best[0], language.Select(invalid, language.uint64(0xFFFFFFFF) << 32, key))
        winner = language.warp_reduce_max(best[0])
        if thread % 32 == 0:
            winners[thread // 32] = winner
        language.sync_threads()
        if thread == 0:
            for warp in language.unroll(8):
                best[0] = language.max(best[0], winners[warp])
            tokens[sample] = language.Cast("uint32", vocabulary) - language.Cast("uint32", best[0])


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


widths = (64, 128, 256)
projections = [projection(dtype, tile) for dtype in ("float32", "uint8", "uint16") for tile in (1, 4, 8)]
projections.extend(embedding(format) for format in ("quantized8", "float16_e8m7", "float32"))
projections.extend(vocabulary_projection(tile) for tile in (8, 9))
formats = ("float32", "float16")
quantized8_tiles = (16, 32, 64)
projections.extend(projection("uint8", tile, "float16", output) for output in formats for tile in (1, 4))
decoder_functions = [function(width, dtype) for dtype in formats for width in widths for function in (attention, prepare_heads)]
decoder_functions.extend(function(dtype) for dtype in formats for function in (residual_normalization, silu_multiply))
sources = [sampling_headers] + [
    re.sub(r"/\*[-+.e0-9]+\*/", "", tilelang.lower(function, target="cuda").kernel_source)
    for function in [convolution, greedy_tokens, *sampling_functions, attention(128, "float32", True), *projections, *decoder_functions, gather_projection, project_pair, pool_projection, history_cache(False), history_cache(True), score_index_history, select_index_rows, normalize_projection, rotation(512), rotation(128), normalize_index_keys, encode_index_keys, encode_index_queries, history_attention(False), history_attention(True), *mixing_functions, *expert_functions, *dspark_functions]
]
target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_75"})
with target:
    sources.extend(tilelang.lower(quantized8_pairs(output, tile), target=target).kernel_source for output in formats for tile in (1, 2, 3, 4))
    sources.append(tilelang.lower(flash_attention(), target=target).kernel_source)
    sources.extend(tilelang.lower(quantized8_tensor_core(output, tile), target=target).kernel_source for output in formats for tile in quantized8_tiles)
target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
sources.append("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800")
with target:
    sources.extend(tilelang.lower(tensor_core_projection(tile), target=target).kernel_source for tile in (8, 16, 32))
sources.append("#endif")
sources.extend([expert_launches, mixing_launches, launch_attention, launch_draft, dspark_launches, sampling_launches])
for suffix, dtype in [("", "float"), ("_signed8", "unsigned char"), ("_float16_e8m7", "unsigned short")]:
    sources.append(f"""
extern "C" int project{suffix}_stream(const {dtype}* weight, const float* vector, float* result, int rows, int columns, int batch, cudaStream_t stream) {{
    if (recording.graph) {{
        if (batch == 1) return submit(projection{suffix}_1_kernel, rows, 32, 0, result, vector, weight, columns, rows);
        if (batch == 8) return submit(projection{suffix}_8_kernel, rows, 32, 0, result, vector, weight, columns, rows);
        return submit(projection{suffix}_4_kernel, dim3(rows, (batch + 3) / 4), 32, 0, result, vector, weight, batch, columns, rows);
    }}
    if (batch == 1) projection{suffix}_1_kernel<<<rows, 32, 0, stream>>>(result, vector, weight, columns, rows);
    else if (batch == 8) projection{suffix}_8_kernel<<<rows, 32, 0, stream>>>(result, vector, weight, columns, rows);
    else projection{suffix}_4_kernel<<<dim3(rows, (batch + 3) / 4), 32, 0, stream>>>(result, vector, weight, batch, columns, rows);
    return cudaGetLastError();
}}
extern "C" int project{suffix}(const {dtype}* weight, const float* vector, float* result, int rows, int columns, int batch) {{
    return project{suffix}_stream(weight, vector, result, rows, columns, batch, nullptr);
}}
""")

sources.append("""
extern "C" int flash_attention(const half_t* query, const uint64_t* records, half_t* result, const int* spans, int batch, int groups, int heads, int layer, int tiles, cudaStream_t stream) {
    flash_attention_kernel<<<dim3(heads, tiles), 32, 20480, stream>>>(query, records, result, spans, batch, groups, heads, layer, tiles);
    return cudaGetLastError();
}
extern "C" int select_greedy_stream(const float* logits, uint32_t* selected, uint32_t* tokens, int scored, int vocabulary, cudaStream_t stream) {
    greedy_tokens_kernel<<<scored, 256, 8 * sizeof(uint64_t), stream>>>(logits, selected, scored, vocabulary);
    auto status = cudaGetLastError();
    if (status) return status;
    return cudaMemcpyAsync(tokens, selected, scored * sizeof(uint32_t), cudaMemcpyDefault, stream);
}
extern "C" int gather_embedding(const void* weight, const int* inputs, const uint32_t* previous, float* output, int format, int batch, int capacity, int columns, int vocabulary, cudaStream_t stream) {
    dim3 grid((columns + 255) / 256, batch);
    switch (format) {
        case 0: embedding_float32_kernel<<<grid, 256, 0, stream>>>(inputs, output, previous, (const float*)weight, batch, capacity, columns, vocabulary); break;
        case 1: embedding_quantized8_kernel<<<grid, 256, 0, stream>>>(inputs, output, previous, (const unsigned char*)weight, batch, capacity, columns, vocabulary); break;
        case 2: embedding_float16_e8m7_kernel<<<grid, 256, 0, stream>>>(inputs, output, previous, (const unsigned short*)weight, batch, capacity, columns, vocabulary); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" int select_greedy_tokens(const float* logits, uint32_t* tokens, int scored, int vocabulary) {
    return submit(greedy_tokens_kernel, scored, 256, 8 * sizeof(uint64_t), logits, tokens, scored, vocabulary);
}
extern "C" int project_vocabulary(const float* weight, const float* vector, float* result, int batch) {
    int blocks = batch > 8 ? eight_row_blocks(batch) : 0;
    if (blocks) {
        int status = submit(vocabulary_projection_8_kernel, dim3(32320, blocks), 128, 0, result, vector, weight, blocks);
        if (status || blocks * 8 == batch) return status;
        batch -= blocks * 8;
        result += blocks * 8 * 129280;
        vector += blocks * 8 * 5120;
    }
    if (batch == 9) return submit(vocabulary_projection_9_kernel, 32320, 128, 0, result, vector, weight, 1);
    return project(weight, vector, result, 129280, 5120, batch);
}
""")

for dtype, scalar in [("float32", "float"), ("float16", "half_t")]:
    tensor_core = " else ".join(
        (f"if (batch <= {tile}) " if tile < quantized8_tiles[-1] else "")
        + f"quantized8_tensor_core_{dtype}_{tile}_kernel<<<dim3(rows / 64, (batch + {tile - 1}) / {tile}), 128, {(64 + tile) * 64}, stream>>>(input, result, weight, batch, columns, rows);"
        for tile in quantized8_tiles
    )
    pairs = "\n".join(f"case {tile}: quantized8_pairs_{dtype}_{tile}_kernel<<<rows / 4, 128, 0, stream>>>(input, weight, result, columns, rows); break;" for tile in (1, 2, 3, 4))
    sources.append(f"""
extern "C" int project_quantized8_{dtype}(const unsigned char* weight, const half_t* input, {scalar}* result, int rows, int columns, int batch, cudaStream_t stream) {{
    if (batch >= 8 && rows % 64 == 0) {{
        {tensor_core}
    }} else if (batch <= 4 && columns % 64 == 0 && rows % 4 == 0) {{
        switch (batch) {{
            {pairs}
        }}
    }} else if (batch == 1) {{
        quantized8_scalar_{dtype}_1_kernel<<<rows, 32, 0, stream>>>(result, input, weight, columns, rows);
    }} else {{
        quantized8_scalar_{dtype}_4_kernel<<<dim3(rows, (batch + 3) / 4), 32, 0, stream>>>(result, input, weight, batch, columns, rows);
    }}
    return cudaGetLastError();
}}
""")
    for width in widths:
        partitions = attention_partitions(width, dtype)
        shared_bytes = partitions * (width + 2) * 4 if partitions > 1 else 0
        sources.append(f"""
extern "C" int attend{width}_{dtype}(const void* query, const uint64_t* records, void* result, int heads, int groups, int layer, int batch, cudaStream_t stream) {{
    attention{width}_{dtype}_kernel<<<dim3(heads, batch), {32 * partitions}, {shared_bytes}, stream>>>((const {scalar}*)query, records, ({scalar}*)result, batch, groups, heads, layer);
    return cudaGetLastError();
}}
""")

cases = "\n".join(f"case {width}: return half_precision ? attend{width}_float16 : attend{width}_float32;" for width in widths)
prepare = "\n".join(f"""case {width}:
    if (half_precision) prepare_heads{width}_float16_kernel<<<dim3(heads + groups, batch), 32, 0, stream>>>((const half_t*)key, (half_t*)query, records, rotations, (const half_t*)value, weight, batch, bias, coefficients, epsilon, groups, heads, layer);
    else prepare_heads{width}_float32_kernel<<<dim3(heads + groups, batch), 32, 0, stream>>>((const float*)key, (float*)query, records, rotations, (const float*)value, weight, batch, bias, coefficients, epsilon, groups, heads, layer);
    break;""" for width in widths)
sources.append(f"""
using Attention = int (*)(const void*, const uint64_t*, void*, int, int, int, int, cudaStream_t);
extern "C" Attention resolve_paged_attention(int width, int page_rows, int half_precision) {{
    if (page_rows != {page_rows}) return nullptr;
    switch (width) {{
        {cases}
        default: return nullptr;
    }}
}}
extern "C" int prepare_heads(void* query, const void* key, const void* value, const float* weight,
    const float* rotations, const uint64_t* records, int batch, int heads, int groups, int width,
    int layer, int coefficients, float epsilon, int bias, int half_precision, cudaStream_t stream) {{
    switch (width) {{
        {prepare}
        default: return cudaErrorInvalidValue;
    }}
    return cudaGetLastError();
}}
extern "C" int residual_normalization(float* hidden, const float* residual, const float* weight, const uint64_t* records,
    void* output, int batch, int columns, float epsilon, int accumulate, int select_rows, int half_precision, cudaStream_t stream) {{
    if (half_precision) residual_normalization_float16_kernel<<<batch, 512, 16 * sizeof(float), stream>>>(hidden, (half_t*)output, records, residual, weight, accumulate, batch, columns, epsilon, select_rows);
    else residual_normalization_float32_kernel<<<batch, 32, 0, stream>>>(hidden, (float*)output, records, residual, weight, accumulate, batch, columns, epsilon, select_rows);
    return cudaGetLastError();
}}
extern "C" int silu_multiply(void* gate, const void* up, int columns, int half_precision, cudaStream_t stream) {{
    if (half_precision) silu_multiply_float16_kernel<<<(columns + 255) / 256, 256, 0, stream>>>((half_t*)gate, (const half_t*)up, columns);
    else silu_multiply_float32_kernel<<<(columns + 255) / 256, 256, 0, stream>>>((float*)gate, (const float*)up, columns);
    return cudaGetLastError();
}}
""")

Path("target/inference.cu").write_text("\n".join(sources))
