from rwkernel.common.float8 import projection_float8


def projections():
    return [projection_float8(tile, 1).with_attr("global_symbol", f"project_narrow_{tile}") for tile in (1, 4, 8)]
