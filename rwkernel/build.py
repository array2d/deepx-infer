from pathlib import Path
import sys
from rwkernel.copy_audit import audit, native_sites
import tilelang
from rwkernel.resolve import resolve
from rwkernel.common.layout import attention_block_rows, indexed_layout, page_rows


architecture, destination = sys.argv[1:]
audit(Path("rwkernel"))
capability = int(architecture.removeprefix("sm"))
target = tilelang.tvm.target.Target({"kind": "cuda", "arch": f"sm_{capability}"})
dense = "dense_qwen"
deepseek = "deepseek_v41"
sampling = resolve(architecture, "common", "sampling")
quantization = resolve(architecture, dense, "quantization")
projection = resolve(architecture, dense, "projection")
decoder = resolve(architecture, dense, "dense_qwen/decoder")
draft = resolve(architecture, dense, "dense_qwen/dflash2")
attention = resolve(architecture, deepseek, "deepseek_v41/attention")
mixing = resolve(architecture, deepseek, "deepseek_v41/mixing")
experts = resolve(architecture, deepseek, "deepseek_v41/experts")
dspark = resolve(architecture, deepseek, "deepseek_v41/dspark")
float32_projections, float32_launchers = resolve(architecture, deepseek, "deepseek_v41/float32").grouped_projections()
float8 = resolve(architecture, deepseek, "float8")
float8_projections, float8_launchers = float8.grouped_projections()
narrow = resolve(architecture, deepseek, "narrow")
geometry = resolve(architecture, dense, "geometry")
quantized8_tiles = geometry.quantized8_tiles
padded_load = capability != 80
widths = (64, 128, 256)
formats = ("float32", "float16")
functions = [
    draft.convolution, *draft.selection, sampling.greedy_tokens, sampling.predict_tokens, sampling.vocabulary_candidate, sampling.merge_vocabulary,
    decoder.residual_normalization("float16", True), *sampling.sampling_functions, decoder.attention(128, "float32", True),
    *(projection.projection(dtype, tile) for dtype in ("float32", "uint8", "uint16") for tile in (1, 4, 8)),
    *(quantization.embedding(format) for format in ("quantized8", "float16_e8m7", "float32")),
    *float32_projections,
    *(projection.projection("uint8", tile, "float16", output) for output in formats for tile in (1, 4)),
    *(decoder.prepare_heads(width, dtype) for dtype in formats for width in widths),
    *(function(dtype) for dtype in formats for function in (decoder.residual_normalization, decoder.silu_multiply)),
    attention.gather_projection, attention.attention_positions, *(attention.project_pair(tile) for tile in (1, 8, 16)),
    attention.normalize_compressed_projection, attention.history_cache(False),
    *(attention.history_cache(True, store_only=store, replicated=replicated)
      for store in (False, True) for replicated in (False, True)),
    attention.score_index_history, attention.select_index_rows,
    *(attention.normalize_projection(channels) for channels in attention.projection_widths),
    attention.distribute_queries, attention.store_index_keys,
    attention.encode_index_queries(4), attention.encode_index_queries(16),
    *(attention.history_attention(group, padded_load=group != 8 and padded_load) for group in attention.history_groups),
    attention.history_attention(8, paired=True), attention.history_attention(8, projected=False),
    *mixing.mixing_functions, *float8_projections, *narrow.projections(), *experts.expert_functions,
    *dspark.dspark_functions,
    *(quantization.quantized8_pairs(output, tile) for output in formats for tile in (1, 2, 3, 4)),
    decoder.flash_attention(),
    *(quantization.quantized8_tensor_core(output, tile) for output in formats for tile in quantized8_tiles),
]
attention_variants = {}
for dtype in formats:
    for width in widths:
        variants = geometry.attention_rows_per_warp if decoder.attention_partitions(width, dtype) > 1 else (1,)
        attention_variants[width, dtype] = variants
        for rows in variants:
            functions.append(decoder.attention(width, dtype, rows_per_warp=rows))
if capability >= 80:
    matrices = resolve(architecture, deepseek, "deepseek_v41/attention_matrix")
    functions.extend([matrices.score_index_matrix, matrices.project_history_matrix, matrices.project_packed_history, matrices.project_owned_history_matrix])
    functions.extend([mixing.expand_and_collapse_streams(True, "bfloat16"), mixing.inject_engram("bfloat16")])
    functions.extend(experts.a16_functions())
    functions.append(experts.routed_activation("bfloat16"))
    functions.extend(experts.expert_matrix(down, size) for size in experts.expert_tile_rows for down in (False, True))
    functions.extend(float8.tensor_core_projection(tile, partial) for partial in (False, True) for tile in (8, 16, 32, 64, 128))
sources = [sampling.sampling_headers, f"#define RWKERNEL_BFLOAT16 {int(capability >= 80)}"]
sources.append(f'extern "C" const int {indexed_layout} = 1;')
sources.append(f'extern "C" const int direct_attention_alignment = {attention_block_rows if padded_load else 1};')
with target:
    sources.extend(tilelang.lower(function, target=target).kernel_source for function in functions)
sources.extend([experts.expert_launches, float8_launchers, *float32_launchers, mixing.mixing_launches, attention.launch_attention,
                draft.launch_draft, dspark.dspark_launches, sampling.sampling_launches])
sources.append(projection.launchers(quantized8_tiles))
sources.append(f"constexpr int greedy_threads = {sampling.greedy_threads};")

sources.append("""
extern "C" int flash_attention(const half_t* query, const uint64_t* records, half_t* result, const int* spans, int batch, int groups, int heads, int layer, int tiles, cudaStream_t stream) {
    flash_attention_kernel<<<dim3(heads, tiles), 32, 20480, stream>>>(query, records, result, spans, batch, groups, heads, layer, tiles);
    return cudaGetLastError();
}
extern "C" int select_greedy_stream(const float* logits, uint32_t* selected, uint32_t* tokens, int scored, int vocabulary, cudaStream_t stream) {
    predict_tokens_kernel<<<scored, greedy_threads, 32 * sizeof(uint64_t), stream>>>(logits, selected, tokens, scored, vocabulary);
    return cudaGetLastError();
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
    return submit(greedy_tokens_kernel, scored, greedy_threads, 32 * sizeof(uint64_t), logits, tokens, scored, vocabulary);
}
extern "C" int select_vocabulary_candidate(const float* logits, uint64_t* candidates, int scored, int vocabulary, int remaining) {
    return submit(vocabulary_candidate_kernel, scored, greedy_threads, 32 * sizeof(uint64_t), candidates, logits, remaining, scored, vocabulary);
}
extern "C" int merge_vocabulary_candidates(const uint64_t* candidates, uint32_t* tokens, int scored, int size) {
    return submit(merge_vocabulary_kernel, (scored + 31) / 32, 32, 0, candidates, tokens, scored, size);
}
""")

for dtype, scalar in [("float32", "float"), ("float16", "half_t")]:
    for width in widths:
        partitions = decoder.attention_partitions(width, dtype)
        shared_bytes = partitions * (width + 2) * 4 if partitions > 1 else 0
        variants = attention_variants[width, dtype]
        launches = [f"attention{width}_{dtype}_{rows}_kernel<<<dim3(heads, batch), {32 * partitions}, {shared_bytes}, stream>>>((const {scalar}*)query, records, ({scalar}*)result, batch, groups, heads, layer);" for rows in variants]
        launch = launches[0] if len(launches) == 1 else f"if (batch == 1) {launches[0]} else {launches[1]}"
        sources.append(f"""
extern "C" int attend{width}_{dtype}(const void* query, const uint64_t* records, void* result, int heads, int groups, int layer, int batch, cudaStream_t stream) {{
    {launch}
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
    void* output, int batch, int columns, float epsilon, int accumulate, int select_rows, int half_precision, float* features, int slot, cudaStream_t stream) {{
    if (features) capture_residual_kernel<<<batch, 512, 16 * sizeof(float), stream>>>(features, hidden, (half_t*)output, records, residual, weight, accumulate, batch, columns, epsilon, select_rows, slot);
    else if (half_precision) residual_normalization_float16_kernel<<<batch, 512, 16 * sizeof(float), stream>>>(hidden, (half_t*)output, records, residual, weight, accumulate, batch, columns, epsilon, select_rows);
    else residual_normalization_float32_kernel<<<batch, 32, 0, stream>>>(hidden, (float*)output, records, residual, weight, accumulate, batch, columns, epsilon, select_rows);
    return cudaGetLastError();
}}
extern "C" int silu_multiply(void* gate, const void* up, int columns, int half_precision, cudaStream_t stream) {{
    if (half_precision) silu_multiply_float16_kernel<<<(columns + 255) / 256, 256, 0, stream>>>((half_t*)gate, (const half_t*)up, columns);
    else silu_multiply_float32_kernel<<<(columns + 255) / 256, 256, 0, stream>>>((float*)gate, (const float*)up, columns);
    return cudaGetLastError();
}}
""")

source = "\n".join(sources)
for line, col, op in native_sites(source, stores=False):
    print(f"{destination}:{line}:{col}: warning: [copy] generated CUDA via {op}", file=sys.stderr)
Path(destination).write_text(source)
