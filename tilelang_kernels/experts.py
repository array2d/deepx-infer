import tilelang.language as language

rows = language.dynamic("rows")
columns = language.dynamic("columns")


def projection_quantized(packed):
    @language.prim_func
    def quantized(
        vector: language.Tensor((columns,), "float32"),
        result: language.Tensor((rows,), "float32"),
        weight: language.Tensor((rows, columns // (2 if packed else 1)), "uint8"),
        scale: language.Tensor((rows if packed else rows // 32, columns // 32), "uint8"),
    ):
        with language.Kernel(rows, threads=32) as row:
            lane = language.get_thread_binding()
            total = language.alloc_local((1,), "float32")
            total[0] = 0.0
            for group in language.serial(columns // 32):
                column = group * 32 + lane
                if packed:
                    pair = language.Cast("int32", weight[row, column // 2])
                    code = (pair >> ((lane % 2) * 4)) & 15
                    magnitude = code & 7
                    value = language.if_then_else(magnitude < 2, language.Cast("float32", magnitude) * 0.5, language.reinterpret("float32", (magnitude + 252) << 22))
                    decoded_weight = language.if_then_else(code < 8, value, -value)
                    exponent = language.Cast("int32", scale[row, group])
                else:
                    code = language.Cast("int32", weight[row, column])
                    magnitude = code & 127
                    value = language.if_then_else(magnitude < 8, language.Cast("float32", magnitude) / 512.0, language.reinterpret("float32", (magnitude + 960) << 20))
                    decoded_weight = language.if_then_else(code < 128, value, -value)
                    exponent = language.Cast("int32", scale[row // 32, group])
                factor = language.reinterpret("float32", language.max(exponent << 23, 4194304))
                total[0] += decoded_weight * factor * vector[column]
            total[0] = language.warp_reduce_sum(total[0])
            if lane == 0:
                result[row] = language.Cast("float32", language.Cast("bfloat16", total[0]))

    return quantized.with_attr("global_symbol", "project_float4" if packed else "project_float8")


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


@language.prim_func
def gated_activation(
    gate: language.Tensor((columns,), "float32"),
    up: language.Tensor((columns,), "float32"),
    result: language.Tensor((columns,), "float32"),
    coefficient: language.float32,
):
    with language.Kernel(columns // 32, threads=32) as group:
        index = group * 32 + language.get_thread_binding()
        value = language.min(gate[index], 10.0)
        result[index] = coefficient * (value / (1.0 + language.exp(-value))) * language.min(10.0, language.max(-10.0, up[index]))


@language.prim_func
def accumulate(
    partial: language.Tensor((columns,), "float32"),
    result: language.Tensor((columns,), "float32"),
):
    with language.Kernel(columns // 32, threads=32) as group:
        index = group * 32 + language.get_thread_binding()
        result[index] += partial[index]


expert_functions = [projection_quantized(True), projection_quantized(False), quantize_activation, gated_activation, accumulate]


expert_launches = """
extern "C" int quantize_vector(const float* source, float* result, int columns) {
    quantize_activation_kernel<<<columns / 32, 32>>>(result, source, columns);
    return cudaGetLastError();
}
extern "C" int project_quantized(const unsigned char* weight, const unsigned char* scale, const float* input, float* output, int rows, int columns, bool packed) {
    if (packed) project_float4_kernel<<<rows, 32>>>(output, scale, input, weight, columns, rows);
    else project_float8_kernel<<<rows, 32>>>(output, scale, input, weight, columns, rows);
    return cudaGetLastError();
}
extern "C" int gate_expert(const float* gate, const float* up, float* result, float coefficient, int columns) {
    gated_activation_kernel<<<columns / 32, 32>>>(gate, result, up, coefficient, columns);
    return cudaGetLastError();
}
extern "C" int add_vector(const float* partial, float* result, int columns) {
    accumulate_kernel<<<columns / 32, 32>>>(partial, result, columns);
    return cudaGetLastError();
}
"""
