import tilelang.language as language

rows = language.dynamic("rows")
columns = language.dynamic("columns")


def projection_float8(tile):
    blocks = language.dynamic("blocks")
    groups = language.dynamic("groups")

    @language.prim_func
    def quantized(
        vector: language.Tensor((blocks, tile, groups, columns), "float32"),
        result: language.Tensor((blocks, tile, rows), "float32"),
        weight: language.Tensor((rows, columns), "uint8"),
        scale: language.Tensor((rows // 32, columns // 32), "uint8"),
    ):
        with language.Kernel(rows, blocks, threads=32) as (row, block):
            lane = language.get_thread_binding()
            partition = language.truncdiv(row, language.truncdiv(rows, groups))
            total = language.alloc_local((tile,), "float32")
            for index in language.unroll(tile):
                total[index] = 0.0
            for group in language.unroll(columns // 32, annotations={"pragma_unroll_factor": 8}):
                column = group * 32 + lane
                code = language.Cast("int32", weight[row, column])
                magnitude = code & 127
                value = language.if_then_else(magnitude < 8, language.Cast("float32", magnitude) / 512.0, language.reinterpret("float32", (magnitude + 960) << 20))
                decoded_weight = language.if_then_else(code < 128, value, -value)
                exponent = language.Cast("int32", scale[row // 32, group])
                factor = language.reinterpret("float32", language.max(exponent << 23, 4194304))
                for index in language.unroll(tile):
                    total[index] += decoded_weight * factor * vector[block, index, partition, column]
            for index in language.unroll(tile):
                total[index] = language.warp_reduce_sum(total[index])
                if lane == 0:
                    result[block, index, row] = language.Cast("float32", language.Cast("bfloat16", total[index]))

    return quantized.with_attr("global_symbol", f"project_grouped_float8_{tile}")


@language.prim_func
def quantize_activation(
    source: language.Tensor((columns,), "float32"),
    result: language.Tensor((columns,), "float32"),
):
    with language.Kernel(columns // 32, threads=32) as group:
        index = group * 32 + language.get_thread_binding()
        value = language.Cast("float32", language.Cast("bfloat16", source[index]))
        maximum = language.max(language.warp_reduce_max(language.abs(value)), 0.0001)
        bits = language.reinterpret("int32", maximum * (1.0 / 448.0))
        scale = language.reinterpret("float32", (bits + 8388607) & 2139095040)
        scaled = language.min(448.0, language.max(-448.0, value / scale))
        exponent = language.reinterpret("int32", language.abs(scaled)) & 2139095040
        step = language.reinterpret("float32", language.max(exponent - 25165824, 989855744))
        result[index] = language.round(scaled / step) * step * scale


assignments = language.dynamic("assignments")
batch = language.dynamic("batch")


def routed_projection(down):
    inputs, outputs = (2304, 5120) if down else (5120, 2304)
    stride = inputs * outputs * 17 // 32

    @language.prim_func
    def routed(
        records: language.Tensor((assignments, 3), "uint64"),
        vector: language.Tensor((batch, inputs), "float32"),
        result: language.Tensor((assignments, outputs), "float32"),
        part: language.int32,
    ):
        with language.Kernel(assignments, outputs, threads=32) as (item, row):
            lane = language.get_thread_binding()
            address = records[item, 0] + language.Cast("uint64", part) * stride
            weight = language.make_tensor_from_addr(address, (outputs, inputs // 2), "uint8")
            scale = language.make_tensor_from_addr(address + inputs * outputs // 2, (outputs, inputs // 32), "uint8")
            sample = item if down else language.Cast("int32", records[item, 1])
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for group in language.unroll(inputs // 32, annotations={"pragma_unroll_factor": 8}):
                column = group * 32 + lane
                pair = language.Cast("int32", weight[row, column // 2])
                code = (pair >> ((lane % 2) * 4)) & 15
                magnitude = code & 7
                value = language.if_then_else(magnitude < 2, language.Cast("float32", magnitude) * 0.5,
                                              language.reinterpret("float32", (magnitude + 252) << 22))
                decoded_weight = language.if_then_else(code < 8, value, -value)
                exponent = language.Cast("int32", scale[row, group])
                factor = language.reinterpret("float32", language.max(exponent << 23, 4194304))
                total[0] += decoded_weight * factor * vector[sample, column]
            total[0] = language.warp_reduce_sum(total[0])
            if lane == 0:
                result[item, row] = language.Cast("float32", language.Cast("bfloat16", total[0]))

    return routed.with_attr("global_symbol", "routed_down" if down else "routed_input")


@language.prim_func
def gated_activation(
    gate: language.Tensor((assignments, 2304), "float32"),
    up: language.Tensor((assignments, 2304), "float32"),
    records: language.Tensor((assignments, 3), "uint64"),
    result: language.Tensor((assignments, 2304), "float32"),
    shared: language.int32,
):
    with language.Kernel(9, assignments, threads=256) as (group, item):
        column = group * 256 + language.get_thread_binding()
        coefficient = language.if_then_else(shared != 0, 1.0,
            language.reinterpret("float32", language.Cast("uint32", records[item, 2])))
        value = language.min(gate[item, column], 10.0)
        result[item, column] = coefficient * (value / (1.0 + language.exp(-value))) * language.min(10.0, language.max(-10.0, up[item, column]))


@language.prim_func
def reduce_experts(
    partial: language.Tensor((assignments, 5120), "float32"),
    indices: language.Tensor((batch, 6), "int32"),
    result: language.Tensor((batch, 5120), "float32"),
    shared: language.int32,
):
    with language.Kernel(20, batch, threads=256) as (group, sample):
        column = group * 256 + language.get_thread_binding()
        total = language.alloc_local((1,), "float32")
        total[0] = language.if_then_else(shared != 0, result[sample, column], 0.0)
        for index in language.unroll(6):
            item = indices[sample, index]
            if item >= 0:
                total[0] += partial[item, column]
        result[sample, column] = total[0]


@language.prim_func
def accumulate(
    partial: language.Tensor((columns,), "float32"),
    result: language.Tensor((columns,), "float32"),
):
    with language.Kernel(columns // 32, threads=32) as group:
        index = group * 32 + language.get_thread_binding()
        result[index] += partial[index]


expert_functions = [*[projection_float8(tile) for tile in (1, 2, 4)], routed_projection(False), routed_projection(True), reduce_experts, quantize_activation, gated_activation, accumulate]


expert_launches = """
extern "C" int quantize_vector(const float* source, float* result, int columns) {
    quantize_activation_kernel<<<columns / 32, 32>>>(result, source, columns);
    return cudaGetLastError();
}
extern "C" int project_grouped(const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, int groups, int batch) {
    if (batch >= 4) project_grouped_float8_4_kernel<<<dim3(rows, batch / 4), 32>>>(output, scale, input, weight, batch / 4, columns, groups, rows);
    int first = batch / 4 * 4;
    if (batch & 2) project_grouped_float8_2_kernel<<<rows, 32>>>(output + first * rows, scale, input + first * columns * groups, weight, 1, columns, groups, rows);
    if (batch & 1) project_grouped_float8_1_kernel<<<rows, 32>>>(output + (batch - 1) * rows, scale, input + (batch - 1) * columns * groups, weight, 1, columns, groups, rows);
    return cudaGetLastError();
}
extern "C" int project_routed(const uint64_t* records, const float* input, float* output, int part, int assignments, int batch) {
    if (part == 1) routed_down_kernel<<<dim3(assignments, 5120), 32>>>(records, output, input, assignments, batch, part);
    else routed_input_kernel<<<dim3(assignments, 2304), 32>>>(records, output, input, assignments, batch, part);
    return cudaGetLastError();
}
extern "C" int gate_expert(const float* gate, const float* up, const uint64_t* records, float* result, int assignments, int shared) {
    gated_activation_kernel<<<dim3(9, assignments), 256>>>(gate, records, result, up, assignments, shared);
    return cudaGetLastError();
}
extern "C" int sum_experts(const float* partial, const int* indices, float* result, int assignments, int batch, int shared) {
    reduce_experts_kernel<<<dim3(20, batch), 256>>>(indices, partial, result, assignments, batch, shared);
    return cudaGetLastError();
}
extern "C" int add_vector(const float* partial, float* result, int columns) {
    accumulate_kernel<<<columns / 32, 32>>>(partial, result, columns);
    return cudaGetLastError();
}
"""
