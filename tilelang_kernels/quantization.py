import tilelang.language as language


@language.macro
def decode_float4_e2m1(pair: language.uint8, lane: language.int32, scale: language.uint8) -> language.float32:
    code = (language.Cast("int32", pair) >> ((lane % 2) * 4)) & 15
    magnitude = code & 7
    value = language.if_then_else(magnitude < 2, language.Cast("float32", magnitude) * 0.5,
                                  language.reinterpret("float32", (magnitude + 252) << 22))
    factor = language.reinterpret("float32", language.max(language.Cast("int32", scale) << 23, 4194304))
    return language.if_then_else(code < 8, value, -value) * factor
