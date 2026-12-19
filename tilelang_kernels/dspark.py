import tilelang.language as language
from experts import quantized_lane, routing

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
    records: language.Tensor((batch, 2), "uint64"),
    layer: language.int32,
):
    with language.Kernel(2, batch, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        if records[sample, 0] != 0:
            cache = language.make_tensor_from_addr(records[sample, 0], (3, 256, 512), "float32")
            row = language.Cast("int32", records[sample, 1]) % 256
            cache[layer, row, column] = quantized_lane(keys[sample, column])


@language.prim_func
def draft_history(
    records: language.Tensor((5, 2), "uint64"),
    history: language.Tensor((5, 641), "uint64"),
    keys: language.uint64,
    layer: language.int32,
):
    with language.Kernel(5, threads=160) as sample:
        index = language.get_thread_binding()
        position = language.Cast("int32", records[0, 1])
        count = language.min(128, position)
        if index == 0:
            history[sample, 0] = language.Cast("uint64", count + 5)
        if index < count:
            row = (position - 1) // 128 * 128 + index
            slot = language.if_then_else(row < position, row, row - 128) % 256
            history[sample, 1 + index] = records[0, 0] + language.Cast("uint64", (layer * 256 + slot) * 2048)
        if index < 5:
            history[sample, 1 + count + index] = keys + language.Cast("uint64", index * 2048)


@language.prim_func
def dispatch_draft(
    inputs: language.Tensor((5, 5120), "float32"),
    routes: language.Tensor((5, 3, 2), "float32"),
    records: language.Tensor((16, 3), "uint64"),
    indices: language.Tensor((5, 6), "int32"),
    routed: language.Tensor((5, 5120), "bfloat16"),
    shared: language.Tensor((5, 5120), "float32"),
    experts: language.uint64,
):
    with language.Kernel(20, 5, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        value = quantized_lane(inputs[sample, column])
        shared[sample, column] = value
        routed[sample, column] = language.Cast("bfloat16", value)
        if column == 0 and sample == 0:
            records[0, 0] = language.uint64(15)
        if column < 3:
            item = sample * 3 + column
            expert = language.Cast("uint64", routes[sample, column, 0])
            records[item + 1, 0] = experts + expert * (3 * 2304 * 5120 * 17 // 32)
            records[item + 1, 1] = language.Cast("uint64", sample)
            records[item + 1, 2] = language.Cast("uint64", language.reinterpret("uint32", routes[sample, column, 1]))
            indices[sample, column] = item
            indices[sample, column + 3] = -1


@language.prim_func
def markov_bias(
    embedding: language.Tensor((129280, 256), "float32"),
    head: language.Tensor((129280, 256), "float32"),
    logits: language.Tensor((129280,), "float32"),
    previous: language.Tensor((1,), "uint32"),
):
    with language.Kernel(32320, threads=128) as group:
        thread = language.get_thread_binding()
        row = group * 4 + thread // 32
        token = language.Cast("int32", previous[0])
        score = language.alloc_local((1,), "float32")
        score[0] = 0.0
        if token < 129280:
            for part in language.unroll(8):
                column = part * 32 + thread % 32
                score[0] += embedding[token, column] * head[row, column]
            total = language.warp_reduce_sum(score[0])
            if thread % 32 == 0:
                logits[row] += total


@language.prim_func
def draft_confidence(
    embedding: language.Tensor((129280, 256), "float32"),
    hidden: language.Tensor((5, 5120), "float32"),
    previous: language.Tensor((6,), "uint32"),
    weight: language.Tensor((5376,), "float32"),
    result: language.Tensor((5,), "float32"),
):
    with language.Kernel(5, threads=32) as sample:
        lane = language.get_thread_binding()
        token = language.Cast("int32", previous[sample])
        score = language.alloc_local((1,), "float32")
        score[0] = 0.0
        for part in language.serial(160):
            column = part * 32 + lane
            score[0] += hidden[sample, column] * weight[column]
        if token < 129280:
            for part in language.unroll(8):
                column = part * 32 + lane
                score[0] += embedding[token, column] * weight[column + 5120]
        total = language.warp_reduce_sum(score[0])
        if lane == 0:
            result[sample] = 1.0 / (1.0 + language.exp(-total))


dspark_functions = [capture_streams, store_draft_keys, draft_history, routing(128, 3, "route_draft"),
                    dispatch_draft, markov_bias, draft_confidence]
dspark_launches = """
extern "C" int capture_streams(const float* hidden, float* result, int batch, int layer) {
    return submit(capture_streams_kernel, dim3(20, batch), 256, 0, hidden, result, batch, layer);
}
extern "C" int store_draft_keys(const float* keys, const uint64_t* records, int batch, int layer) {
    return submit(store_draft_keys_kernel, dim3(2, batch), 256, 0, keys, records, batch, layer);
}
extern "C" int draft_history(const uint64_t* records, uint64_t* history, const float* keys, int layer) {
    return submit(draft_history_kernel, 5, 160, 0, history, records, reinterpret_cast<uint64_t>(keys), layer);
}
extern "C" int dispatch_draft(const float* inputs, const float* logits, const float* bias, const void* experts,
                              float* routes, uint64_t* records, int* indices, void* routed, float* shared) {
    int status = submit(route_draft_kernel, 5, 128, (2 * 128 + 3) * sizeof(float), bias, logits, routes, 5, 1.5f);
    if (status) return status;
    return submit(dispatch_draft_kernel, dim3(20, 5), 256, 0, indices, inputs, records,
                  static_cast<bfloat16_t*>(routed), routes, shared, reinterpret_cast<uint64_t>(experts));
}
extern "C" int markov_bias(const float* embedding, const float* head, float* logits, const uint32_t* previous) {
    return submit(markov_bias_kernel, 32320, 128, 0, embedding, head, logits, previous);
}
extern "C" int draft_confidence(const float* embedding, const float* hidden, const uint32_t* previous,
                                 const float* weight, float* result) {
    return submit(draft_confidence_kernel, 5, 32, 0, embedding, hidden, previous, result, weight);
}
"""
