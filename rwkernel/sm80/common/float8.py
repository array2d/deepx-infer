from rwkernel.common import float8
from rwkernel.common.float8 import tensor_core_projection


def grouped_projections():
    return float8.grouped_projections(minimum_blocks=128, single_tile_minimum_blocks=(216, 128, 128, 128, 216, 216, 216))
