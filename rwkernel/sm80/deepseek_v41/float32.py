from rwkernel.common.deepseek_v41 import float32


def grouped_projections():
    return float32.grouped_projections(vocabulary_tile=8, vocabulary_limit=13, short_unroll_limit=7)
