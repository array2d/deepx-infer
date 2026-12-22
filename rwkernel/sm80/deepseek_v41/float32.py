from rwkernel.common.deepseek_v41 import float32


def grouped_projections():
    return float32.grouped_projections(short_unroll_limit=7, mixing_batches=(192, 1024), router_batches=(64, 256))
