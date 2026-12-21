page_rows = 128
attention_block_rows = 64
segment_rows = 32_768
window_pages = 2
context_tokens = 1_048_576
maximum_output_tokens = 384 * 1024
segments = context_tokens // segment_rows
index_offset = window_pages + 4 * segments
table_size = index_offset + 4 * segments
score_rows = context_tokens // 8
draft_block = 5
rotation_rows = context_tokens + draft_block


if __name__ == "__main__":
    for name, value in tuple(globals().items()):
        if isinstance(value, int):
            print(f"pub(crate) const {name.upper()}: usize = {value};")
