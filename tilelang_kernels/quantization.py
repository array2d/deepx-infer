import tilelang.language as language


@language.macro
def decode_float4_e2m1(pair: language.uint8, lane: language.int32, scale: language.uint8) -> language.float32:
    code = (language.Cast("int32", pair) >> ((lane % 2) * 4)) & 15
    magnitude = code & 7
    bits = language.Select(magnitude < 2, (magnitude & 1) * 0x3F000000, (magnitude + 252) << 22)
    value = language.reinterpret("float32", bits | ((code & 8) << 28))
    factor = language.reinterpret("float32", language.max(language.Cast("int32", scale) << 23, 4194304))
    return value * factor
