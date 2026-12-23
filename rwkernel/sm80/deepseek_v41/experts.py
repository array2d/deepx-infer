from pathlib import Path

from rwkernel.common.deepseek_v41.experts import (
    a16_functions, a16_launches, base_launches, expert_functions, expert_matrix, routed_activation, tile_launches,
)

# The SM80 implementation consumes the same records, padded groups and MXFP4
# weights as the generic version. Only the two 64-row GEMMs use direct MMA.
expert_tile_rows = (16, 32)
expert_launches = (
    Path(__file__).with_name("grouped.cuh").read_text()
    + base_launches(grouped=True) + a16_launches
    + "".join(tile_launches(size) for size in expert_tile_rows)
    + Path(__file__).with_name("routed.cuh").read_text()
    + tile_launches(64, direct_mma=True)
    + """
extern "C" int combine_packed_64(const uint64_t* outputs, float* result, int batch, int rank) {
    return submit(combine_bf16_rows, batch, 160, 0, outputs, result, rank);
}
extern "C" int combine_token_rows(const uint64_t* outputs, float* result, int batch) {
    return submit(combine_bf16_rows, dim3(batch, 8), 160, 0, outputs, result, 0);
}
"""
)
