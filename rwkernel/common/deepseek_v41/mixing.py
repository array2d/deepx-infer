import tilelang.language as language

batch = language.dynamic("batch")


@language.macro
def product(left: language.float32, right: language.float32) -> language.float32:
    return language.call_extern("float32", "__fmul_rn", left, right)


@language.macro
def rounded(value: language.float32) -> language.float32:
    return language.Cast("float32", language.Cast("bfloat16", value))


@language.prim_func
def collapse_streams(
    embedding: language.Tensor((batch, 5120), "float32"),
    hidden: language.Tensor((batch, 4, 5120), "float32"),
    coefficients: language.Tensor((batch, 24), "float32"),
    indices: language.Tensor((batch,), "int32"),
    output: language.Tensor((batch, 5120), "float32"),
    first: language.int32,
    select_rows: language.int32,
):
    with language.Kernel(20, batch, threads=256) as (block, row):
        column = block * 256 + language.get_thread_binding()
        sample = language.if_then_else(select_rows != 0, indices[row], row)
        total = language.alloc_local((1,), "float32")
        total[0] = 0.0
        if first != 0:
            total[0] = embedding[sample, column]
            for stream in language.unroll(4):
                hidden[sample, stream, column] = total[0]
        else:
            for stream in language.unroll(4):
                total[0] += product(hidden[sample, stream, column], coefficients[sample, stream])
        output[row, column] = rounded(total[0])


@language.macro
def squared_norm(values, sample, width, ordered, round_input=False):
    lane = language.get_thread_binding()
    total = language.alloc_local((1,), "float32")
    sums = language.alloc_shared((5120,), "float32")
    total[0] = 0.0
    if ordered:
        for section in language.serial(language.ceildiv(width, 5120)):
            length = language.min(width - section * 5120, 5120)
            for part in language.serial(length // 128):
                index = part * 128 + lane
                value = values[sample, section * 5120 + index]
                operand = rounded(value) if round_input else value
                sums[index] = product(operand, operand)
            language.sync_threads()
            if lane == 0:
                for group in language.serial(length // 16):
                    for part in language.unroll(16):
                        total[0] += sums[group * 16 + part]
            language.sync_threads()
        if lane == 0:
            sums[0] = total[0]
        language.sync_threads()
        total[0] = sums[0]
    else:
        for block in language.serial(width // 128):
            value = values[sample, block * 128 + lane]
            operand = rounded(value) if round_input else value
            total[0] += product(operand, operand)
        subtotal = language.warp_reduce_sum(total[0])
        if lane % 32 == 0:
            sums[lane // 32] = subtotal
        language.sync_threads()
        total[0] = (sums[0] + sums[1]) + (sums[2] + sums[3])
    return total[0]


@language.prim_func
def mixing_squared_norm(
    hidden: language.Tensor((batch, 20480), "float32"),
    norms: language.Tensor((batch,), "float32"),
    ordered: language.int32,
):
    with language.Kernel(batch, threads=128) as sample:
        lane = language.get_thread_binding()
        total = squared_norm(hidden, sample, 20480, ordered != 0)
        if lane == 0:
            norms[sample] = total


@language.macro
def matrix_entry(value: language.float32, lane: language.int32) -> language.float32:
    return language.call_extern("float32", "__shfl_sync", language.uint32(65535), value, lane)


@language.macro
def matrix_sum(value: language.float32, start: language.int32, stride: language.int32) -> language.float32:
    return (matrix_entry(value, start) + matrix_entry(value, start + stride)
            + matrix_entry(value, start + 2 * stride) + matrix_entry(value, start + 3 * stride))


@language.prim_func
def mix_coefficients(
    norms: language.Tensor((batch,), "float32"),
    coefficients: language.Tensor((batch, 24), "float32"),
    parameters: language.Tensor((27,), "float32"),
):
    with language.Kernel(batch, threads=32) as sample:
        lane = language.get_thread_binding()
        scale = 1.0 / language.sqrt(norms[sample] / 20480.0 + 1.0e-20)
        if lane < 8:
            value = product(coefficients[sample, lane], scale)
            gate = product(value, parameters[lane // 4]) + parameters[lane + 3]
            coefficients[sample, lane] = language.if_then_else(
                lane < 4, 1.0 / (1.0 + language.exp(-gate)) + 1.0e-6, 2.0 / (1.0 + language.exp(-gate)))
        if lane < 16:
            row = lane // 4 * 4
            column = lane % 4
            projected = product(coefficients[sample, 8 + lane], scale)
            entry = product(projected, parameters[2]) + parameters[11 + lane]
            peak = language.max(language.max(matrix_entry(entry, row), matrix_entry(entry, row + 1)),
                                language.max(matrix_entry(entry, row + 2), matrix_entry(entry, row + 3)))
            weight = language.alloc_local((1,), "float32")
            weight[0] = language.exp(entry - peak)
            for iteration in language.serial(20):
                total = matrix_sum(weight[0], row, 1)
                weight[0] = language.if_then_else(
                    iteration == 0, weight[0] / total + 1.0e-6, weight[0] / (total + 1.0e-6))
                weight[0] /= matrix_sum(weight[0], column, 4) + 1.0e-6
            coefficients[sample, 8 + lane] = weight[0]


@language.macro
def expand_column(hidden, coefficients, update, sample, column, expanded, store_hidden):
    previous = language.alloc_local((4,), "float32")
    for source in language.unroll(4):
        previous[source] = hidden[sample, source, column]
    for stream in language.unroll(4):
        total = language.alloc_local((1,), "float32")
        total[0] = 0.0
        for source in language.unroll(4):
            total[0] += product(coefficients[sample, 8 + source * 4 + stream], previous[source])
        delta = product(coefficients[sample, 4 + stream], rounded(language.Cast("float32", update[sample, column])))
        expanded[stream] = rounded(delta + total[0])
        if store_hidden:
            hidden[sample, stream, column] = expanded[stream]


@language.prim_func
def expand_streams(
    hidden: language.Tensor((batch, 4, 5120), "float32"),
    coefficients: language.Tensor((batch, 24), "float32"),
    update: language.Tensor((batch, 5120), "float32"),
):
    with language.Kernel(20, batch, threads=256) as (block, sample):
        column = block * 256 + language.get_thread_binding()
        expanded = language.alloc_local((4,), "float32")
        expand_column(hidden, coefficients, update, sample, column, expanded, True)


def expand_and_collapse_streams(store_hidden, dtype="float32"):
    @language.prim_func
    def apply(
        hidden: language.Tensor((batch, 4, 5120), "float32"),
        coefficients: language.Tensor((batch, 24), "float32"),
        update: language.Tensor((batch, 5120), dtype),
        output: language.Tensor((batch, 5120), "float32"),
    ):
        with language.Kernel(20, batch, threads=256) as (block, sample):
            column = block * 256 + language.get_thread_binding()
            expanded = language.alloc_local((4,), "float32")
            expand_column(hidden, coefficients, update, sample, column, expanded, store_hidden)
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for stream in language.unroll(4):
                total[0] += product(expanded[stream], coefficients[sample, stream])
            output[sample, column] = rounded(total[0])
    name = "expand_and_collapse_streams" if store_hidden else "collapse_draft"
    return apply.with_attr("global_symbol", name + ("_bf16" if dtype == "bfloat16" else ""))


def inject_engram(dtype):
    @language.prim_func
    def apply(
        hidden: language.Tensor((batch, 4, 5120), "float32"),
        projection: language.Tensor((batch, 5, 5120), dtype),
        weights: language.Tensor((4, 5120), "float32"),
    ):
        with language.Kernel(4, batch, threads=128) as (stream, sample):
            lane = language.get_thread_binding()
            sums = language.alloc_local((3,), "float32")
            partial = language.alloc_shared((3, 1024), "float32")
            for index in language.unroll(3):
                sums[index] = 0.0
            for section in language.serial(5):
                for part in language.unroll(8):
                    slot = part * 128 + lane
                    column = 1024 * section + slot
                    value = hidden[sample, stream, column]
                    key = language.Cast("float32", projection[sample, stream, column])
                    partial[0, slot] = value * value
                    partial[1, slot] = key * key
                    partial[2, slot] = value * weights[stream, column] * key
                language.sync_threads()
                if lane == 0:
                    for group in language.serial(128):
                        for offset in language.unroll(8):
                            for index in language.unroll(3):
                                sums[index] += partial[index, group * 8 + offset]
                language.sync_threads()
            if lane == 0:
                scale = (1.0 / language.sqrt(sums[0] / 5120.0 + 1.0e-20)) * (1.0 / language.sqrt(sums[1] / 5120.0 + 1.0e-20))
                dot = sums[2] * scale * (5120 ** -0.5)
                score = language.sqrt(language.max(language.abs(dot), 1.0e-6))
                partial[0, 0] = 1.0 / (1.0 + language.exp(language.if_then_else(dot < 0, score, -score)))
            language.sync_threads()
            for part in language.serial(40):
                column = part * 128 + lane
                delta = product(partial[0, 0], language.Cast("float32", projection[sample, 4, column]))
                hidden[sample, stream, column] = rounded(hidden[sample, stream, column] + delta)
    return apply.with_attr("global_symbol", "inject_engram_bf16" if dtype == "bfloat16" else "inject_engram")


mixing_functions = [collapse_streams, mixing_squared_norm, mix_coefficients, expand_streams,
                    expand_and_collapse_streams(True), expand_and_collapse_streams(False), inject_engram("float32")]
mixing_launches = """
extern "C" int collapse_streams(const float* embedding, float* hidden, const float* coefficients, const int* indices,
                              float* output, int batch, int rows, int first, int select_rows) {
    return submit(collapse_streams_kernel, dim3(20, rows), 256, 0, coefficients, embedding, hidden, indices, output, batch, first, select_rows);
}
extern "C" int mixing_squared_norm(const float* hidden, float* norms, int batch) {
    return submit(mixing_squared_norm_kernel, batch, 128, reduction_storage(), hidden, norms, batch, ordered_reduction);
}
extern "C" int mix_coefficients(const float* norms, float* coefficients, const float* parameters, int batch) {
    return submit(mix_coefficients_kernel, batch, 32, 0, coefficients, norms, parameters, batch);
}
extern "C" int expand_streams(float* hidden, const float* coefficients, const float* update, int batch) {
    return submit(expand_streams_kernel, dim3(20, batch), 256, 0, coefficients, hidden, update, batch);
}
extern "C" int expand_and_collapse_streams(float* hidden, const float* coefficients, const float* update, float* output, int batch) {
    return submit(expand_and_collapse_streams_kernel, dim3(20, batch), 256, 0, coefficients, hidden, output, update, batch);
}
extern "C" int inject_engram(float* hidden, const float* projection, const float* weights, int batch) {
    return submit(inject_engram_kernel, dim3(4, batch), 128, 3072 * sizeof(float), hidden, projection, weights, batch);
}
extern "C" int expand_and_collapse_streams_bf16(float* hidden, const float* coefficients, const uint16_t* update, float* output, int batch) {
#if RWKERNEL_BFLOAT16
    return submit(expand_and_collapse_streams_bf16_kernel, dim3(20, batch), 256, 0, coefficients, hidden, output, update, batch);
#else
    return cudaErrorNotSupported;
#endif
}
extern "C" int inject_engram_bf16(float* hidden, const uint16_t* projection, const float* weights, int batch) {
#if RWKERNEL_BFLOAT16
    return submit(inject_engram_bf16_kernel, dim3(4, batch), 128, 3072 * sizeof(float), hidden, projection, weights, batch);
#else
    return cudaErrorNotSupported;
#endif
}
"""
