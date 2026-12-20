from rwkernel.common import float8
from rwkernel.common.float8 import tensor_core_projection


def grouped_projections():
    return float8.grouped_projections(minimum_blocks=128)
