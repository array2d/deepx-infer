from rwkernel.common.float8 import projection_float8


def projections():
    return [projection_float8(tile, 1, unroll).with_attr("global_symbol", f"project_narrow_{tile}")
            for tile, unroll in [(1, 32), (4, 16), (8, 32)]]
