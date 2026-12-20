import tilelang.language as language
from .attention import cache_row_bytes, history_attention, normalize_row, rotated_lane, rotation_rows, store_key_row
from .experts import quantized_lane, routed_launches, routed_projection, routing

batch = language.dynamic("batch")


@language.prim_func
def capture_streams(
    hidden: language.Tensor((batch, 4, 5120), "float32"),
    result: language.Tensor((batch, 3, 5120), "float32"),
    layer: language.int32,
):
    with language.Kernel(20, batch, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        total = language.alloc_local((1,), "float32")
        total[0] = 0.0
        for stream in language.unroll(4):
            total[0] += hidden[sample, stream, column]
        result[sample, layer, column] = quantized_lane(total[0] * 0.25)


@language.prim_func
def store_draft_keys(
    keys: language.Tensor((batch, 512), "float32"),
    gain: language.Tensor((512,), "float32"),
    rotations: language.Tensor((1048576, 32, 2), "float32"),
    records: language.Tensor((batch, 2), "uint64"),
    layer: language.int32,
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        if records[sample, 0] != 0:
            cache = language.make_tensor_from_addr(records[sample, 0], (3, 256, 512), "bfloat16")
            position = language.Cast("int32", records[sample, 1])
            store_key_row(keys, gain, rotations, cache, sample, position, layer, position % 256, ordered)


requests = language.dynamic("requests")


@language.prim_func
def prepare_draft_inputs(
    anchors: language.Tensor((requests, 5120), "float32"),
    noise: language.Tensor((5120,), "float32"),
    metadata: language.Tensor((requests, 3), "uint64"),
    tokens: language.Tensor((requests,), "uint32"),
    hidden: language.Tensor((5, requests, 4, 5120), "float32"),
    inputs: language.Tensor((requests + 1, 5120), "float32"),
    positions: language.Tensor((5, requests, 2), "uint64"),
):
    with language.Kernel(20, requests, 5, threads=256) as (group, request, position):
        column = group * 256 + language.get_thread_binding()
        value = language.if_then_else(position == 0, anchors[request, column], noise[column])
        if position * requests + request <= requests:
            inputs[position * requests + request, column] = value
        for stream in language.unroll(4):
            hidden[position, request, stream, column] = value
        if column == 0:
            positions[position, request, 0] = metadata[request, 0]
            positions[position, request, 1] = metadata[request, 1] + language.Cast("uint64", position)
            if position == 0:
                tokens[request] = language.Cast("uint32", metadata[request, 2])


@language.prim_func
def index_draft_history(
    records: language.Tensor((requests, 2), "uint64"),
    history: language.Tensor((5, requests, 641), "uint64"),
    source: language.Tensor((batch, 512), "float32"),
    rotations: language.Tensor((rotation_rows, 32, 2), "float32"),
    keys: language.uint64,
    layer: language.int32,
):
    with language.Kernel(5, requests, threads=256) as (sample, request):
        index = language.get_thread_binding()
        packed = language.make_tensor_from_addr(keys, (5, requests, 512), "bfloat16")
        row = language.min(sample * requests + request, batch - 1)
        position = language.Cast("int32", records[request, 1])
        for part in language.unroll(2):
            column = part * 256 + index
            value = language.alloc_local((1,), "float32")
            value[0] = source[row, column]
            if column >= 448:
                value[0] = rotated_lane(value[0], rotations, position + sample, column, 1.0)
            packed[sample, request, column] = language.Cast("bfloat16", quantized_lane(value[0]))
        count = language.min(128, position)
        if index == 0:
            history[sample, request, 0] = language.Cast("uint64", count + 5)
        if index < count:
            row = (position - 1) // 128 * 128 + index
            slot = language.if_then_else(row < position, row, row - 128) % 256
            history[sample, request, 1 + index] = records[request, 0] + language.Cast("uint64", (layer * 256 + slot) * cache_row_bytes)
        if index < 5:
            history[sample, request, 1 + count + index] = keys + language.Cast("uint64", (index * requests + request) * cache_row_bytes)


@language.prim_func
def dispatch_draft_groups(
    inputs: language.Tensor((batch, 5120), "float32"),
    routes: language.Tensor((batch, 3, 2), "float32"),
    records: language.Tensor((batch * 3 + 1, 3), "uint64"),
    indices: language.Tensor((batch, 6), "int32"),
    routed: language.Tensor((batch, 5120), "bfloat16"),
    shared: language.Tensor((batch, 5120), "float32"),
    experts: language.uint64,
):
    with language.Kernel(20, batch, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        value = quantized_lane(inputs[sample, column])
        shared[sample, column] = value
        routed[sample, column] = language.Cast("bfloat16", value)
        if column == 0 and sample == 0:
            records[0, 0] = language.Cast("uint64", batch * 3)
        if column < 96:
            pick = column // 32
            item = sample * 3 + pick
            expert = routes[sample, pick, 0]
            earlier = language.alloc_local((1,), "int32")
            peers = language.alloc_local((3,), "int32")
            available = language.alloc_local((1,), "uint32")
            earlier[0] = 0
            language.clear(peers)
            for block in language.serial(language.ceildiv(batch * 3, 32)):
                slot = block * 32 + column % 32
                source = language.min(slot, batch * 3 - 1)
                matches = routes[source // 3, source % 3, 0] == expert
                earlier[0] += language.Cast("int32", matches and slot < item)
                available[0] = language.Cast("uint32", language.ballot_sync(matches and item < slot and slot < batch * 3))
                for index in language.unroll(3):
                    if peers[index] == 0 and available[0] != 0:
                        peers[index] = block * 32 + language.call_extern("int32", "__ffs", available[0])
                        available[0] = available[0] & (available[0] - language.uint32(1))
            ordinal = language.warp_reduce_sum(earlier[0]) % 4
            if column % 32 == 0:
                follower = ordinal % 2 == 1 or (ordinal == 2 and peers[0] != 0)
                paired = language.if_then_else(follower, item + 1, peers[0])
                extra = (language.Cast("uint64", peers[1]) << 32) | language.Cast("uint64", peers[2])
                records[item + 1, 0] = experts + language.Cast("uint64", expert) * (3 * 2304 * 5120 * 17 // 32)
                records[item + 1, 1] = language.if_then_else(ordinal == 0 and peers[2] != 0, extra, language.uint64(0))
                records[item + 1, 2] = ((language.Cast("uint64", paired) << 32)
                                         | language.Cast("uint64", language.reinterpret("uint32", routes[sample, pick, 1])))
                indices[sample, pick] = item
                indices[sample, pick + 3] = -1


def markov_bias(tile, rows_per_warp):
    @language.prim_func
    def project(
        embedding: language.Tensor((129280, 256), "float32"),
        head: language.Tensor((129280, 256), "float32"),
        logits: language.Tensor((requests, 129280), "float32"),
        previous: language.Tensor((requests,), "uint32"),
    ):
        with language.Kernel(32320 // rows_per_warp, language.ceildiv(requests, tile), threads=128) as (group, block):
            thread = language.get_thread_binding()
            row = (group * 4 + thread // 32) * rows_per_warp
            scores = language.alloc_local((tile, rows_per_warp), "float32")
            weights = language.alloc_local((rows_per_warp,), "float32")
            tokens = language.alloc_local((tile,), "int32")
            language.clear(scores)
            for index in language.unroll(tile):
                request = block * tile + index
                tokens[index] = language.if_then_else(request < requests, language.Cast("int32", previous[request]), 129280)
            for part in language.unroll(8):
                column = part * 32 + thread % 32
                for output in language.unroll(rows_per_warp):
                    weights[output] = head[row + output, column]
                for index in language.unroll(tile):
                    if tokens[index] < 129280:
                        value = embedding[tokens[index], column]
                        for output in language.unroll(rows_per_warp):
                            scores[index, output] += value * weights[output]
            for index in language.unroll(tile):
                request = block * tile + index
                for output in language.unroll(rows_per_warp):
                    total = language.warp_reduce_sum(scores[index, output])
                    if thread % 32 == 0 and request < requests:
                        logits[request, row + output] += total

    return project.with_attr("global_symbol", f"markov_bias_{tile}")


@language.prim_func
def normalize_draft(
    values: language.Tensor((batch, 5120), "float32"),
    gain: language.Tensor((5120,), "float32"),
    output: language.Tensor((batch, 5120), "float32"),
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        normalize_row(values, gain, output, sample, 5120, ordered)


@language.prim_func
def draft_confidence(
    embedding: language.Tensor((129280, 256), "float32"),
    hidden: language.Tensor((5, requests, 5120), "float32"),
    previous: language.Tensor((6, requests), "uint32"),
    weight: language.Tensor((5376,), "float32"),
    result: language.Tensor((requests, 5, 2), "uint32"),
):
    with language.Kernel(5, requests, threads=32) as (position, request):
        lane = language.get_thread_binding()
        token = language.Cast("int32", previous[position, request])
        score = language.alloc_local((1,), "float32")
        score[0] = 0.0
        for part in language.serial(160):
            column = part * 32 + lane
            score[0] += hidden[position, request, column] * weight[column]
        if token < 129280:
            for part in language.unroll(8):
                column = part * 32 + lane
                score[0] += embedding[token, column] * weight[column + 5120]
        total = language.warp_reduce_sum(score[0])
        if lane == 0:
            result[request, position, 0] = previous[position + 1, request]
            result[request, position, 1] = language.reinterpret("uint32", 1.0 / (1.0 + language.exp(-total)))


dspark_functions = [history_attention(True, draft=True), prepare_draft_inputs, capture_streams, store_draft_keys, index_draft_history, routing(128, 3, "route_draft"),
                    dispatch_draft_groups, routed_projection(False, True), routed_projection(True, True), normalize_draft, markov_bias(1, 1), markov_bias(8, 2), draft_confidence]
dspark_launches = """
extern "C" int capture_streams(const float* hidden, float* result, int batch, int layer) {
    return submit(capture_streams_kernel, dim3(20, batch), 256, 0, hidden, result, batch, layer);
}
extern "C" int normalize_and_store_draft_keys(const float* keys, const float* gain, const float* rotations,
                                             const uint64_t* records, int batch, int layer) {
    return submit(store_draft_keys_kernel, batch, 128, reduction_storage(512), gain, keys, records, rotations, batch, layer, ordered_reduction);
}
extern "C" int prepare_draft_inputs(const float* anchors, const float* noise, const uint64_t* metadata, uint32_t* tokens,
                                    float* hidden, float* inputs, uint64_t* positions, int requests) {
    return submit(prepare_draft_inputs_kernel, dim3(20, requests, 5), 256, 0, anchors, hidden, inputs, metadata, noise, positions, tokens, requests);
}
extern "C" int index_draft_history(const uint64_t* records, uint64_t* history, const float* source, const float* rotations,
                                   uint16_t* keys, int layer, int requests, int projected) {
    return submit(index_draft_history_kernel, dim3(5, requests), 256, 0, history, records, rotations, source,
                  projected, reinterpret_cast<uint64_t>(keys), layer, requests);
}
extern "C" int attend_draft_positions(const float* query, const uint64_t* history, const float* sink, const float* rotations,
                                       const uint64_t* positions, float* result, int batch, int projected) {
    return submit(dspark_attention_kernel, dim3(8, batch), 512, shared_attention_bytes, history, positions, query, result, rotations, sink, batch, projected);
}
""" + routed_launches("draft") + """extern "C" int dispatch_draft_groups(const float* inputs, const float* logits, const float* bias, const void* experts,
                              float* routes, uint64_t* records, int* indices, void* routed, float* shared, int batch) {
    int status = submit(route_draft_kernel, batch, 128, (2 * 128 + 3) * sizeof(float), bias, logits, routes, batch, 1.5f);
    if (status) return status;
    return submit(dispatch_draft_groups_kernel, dim3(20, batch), 256, 0, indices, inputs, records,
                  static_cast<bfloat16_t*>(routed), routes, shared, batch, reinterpret_cast<uint64_t>(experts));
}
extern "C" int draft_head_inputs(const float* hidden, const float* coefficients, const float* update,
                                 const float* gain, float* confidence, float* vocabulary, int predictions) {
    int status = submit(collapse_draft_kernel, dim3(20, predictions), 256, 0, coefficients, hidden, confidence, update, predictions);
    if (status) return status;
    return submit(normalize_draft_kernel, predictions, 128, reduction_storage(), gain, vocabulary, confidence, predictions, ordered_reduction);
}
extern "C" int markov_bias(const float* embedding, const float* head, float* logits, const uint32_t* previous, int requests) {
    if (requests == 1) return submit(markov_bias_1_kernel, 32320, 128, 0, embedding, head, logits, previous, requests);
    return submit(markov_bias_8_kernel, dim3(16160, (requests + 7) / 8), 128, 0, embedding, head, logits, previous, requests);
}
extern "C" int draft_prefix_confidence(const float* embedding, const float* hidden, const uint32_t* previous,
                                        const float* weight, uint32_t* result, int requests, int width) {
    if (width < 1 || width > 5) return cudaErrorInvalidValue;
    return submit(draft_confidence_kernel, dim3(width, requests), 32, 0, embedding, hidden, previous, result, weight, requests);
}
"""
