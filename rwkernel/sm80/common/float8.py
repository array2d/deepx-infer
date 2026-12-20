from rwkernel.common.float8 import projection_float8, tensor_core_projection


def grouped_projections():
    return [projection_float8(tile, warps=4, unroll=8) for tile in range(1, 10)]
