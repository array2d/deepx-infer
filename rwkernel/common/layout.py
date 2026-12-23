page_rows = 128
attention_block_rows = 64
segment_rows = 32_768
window_pages = 128
context_tokens = 1_048_576
maximum_output_tokens = 384 * 1024
segments = context_tokens // segment_rows
index_offset = window_pages + 4 * segments
table_size = index_offset + 4 * segments
score_rows = context_tokens // 8
draft_block = 5
rotation_rows = context_tokens + draft_block
indexed_layout = f"indexed_layout_{context_tokens}_{page_rows}_{window_pages}_{segment_rows}"


if __name__ == "__main__":
    print(f'pub(crate) const INDEXED_LAYOUT: &str = "{indexed_layout}\\0";')
    for name, value in tuple(globals().items()):
        if isinstance(value, int):
            print(f"pub(crate) const {name.upper()}: usize = {value};")
