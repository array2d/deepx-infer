from kernel_library import indexed_library, kernel_library, layout
import ctypes

import torch


def rounded(values):
    return values.bfloat16().float()


def rotate(values, angles):
    left, right = values[..., -64::2], values[..., -63::2]
    sine, cosine = angles.unbind(-1)
    values[..., -64:] = rounded(torch.stack((left * cosine - right * sine,
                                             left * sine + right * cosine), dim=-1).flatten(-2))


def quantize(values):
    groups = values.reshape(-1, 32)
    step = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(1, keepdim=True) / 6)).clamp_min(-126))
    magnitude = groups.abs() / step
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    codes = torch.bucketize(magnitude, (levels[1:] + levels[:-1]) / 2)
    for threshold in (0.75, 1.75, 3.5):
        codes += (magnitude == threshold).long()
    decoded = torch.copysign(levels[codes] * step, groups).view_as(values)
    codes = (codes | (groups.signbit().long() << 3)).to(torch.uint8)
    pairs = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(-1, 64)
    scales = (step.log2() + 127).to(torch.uint8).view(-1, 4)
    return decoded, torch.cat([pairs, scales], 1)


def kernel(library, name, pointers, integers):
    function = getattr(library, name)
    function.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers

    def launch(*args):
        assert function(*(value.data_ptr() for value in args[:pointers]), *args[pointers:]) == 0

    return launch


def projections(library):
    store = kernel(library, "store_index_keys", 4, 2)
    prepare_queries = kernel(library, "prepare_index_queries", 4, 1)
    positions = torch.tensor([0, 1, 126, 127, 510, 511, 512, 1023, 1024, 1025, 4095], device="cuda")
    batch = len(positions)
    records = torch.stack((torch.zeros_like(positions), positions), 1)
    angles = torch.randn(4096, 32, device="cuda")
    angles = torch.stack([angles.sin(), angles.cos()], -1)
    storage = torch.full((4, 4096, 68), 255, device="cuda", dtype=torch.uint8)
    table = torch.zeros(layout.table_size, device="cuda", dtype=torch.int64)
    records[:, 0] = table.data_ptr()
    for source in range(4):
        offset = int(source < 3)
        keys = torch.randn(batch, 128, device="cuda")
        gain = rounded(torch.randn(128, device="cuda"))
        expected = rounded(keys)
        expected = rounded(expected * (expected.square().mean(1, keepdim=True) + 1e-20).sqrt().reciprocal() * gain)
        rotate(expected, angles[(positions - offset).clamp_min(0)])
        table[layout.index_offset + source * layout.segments] = storage[source].data_ptr()
        original = keys.clone()
        store(keys, gain, angles, records, batch, source)
        assert torch.equal(keys, original)
        complete = (positions + 1) % (offset + 1) == 0
        rows = positions[complete] // (offset + 1)
        packed = torch.full_like(storage[source], 255)
        packed[rows] = quantize(expected)[1][complete]
        assert torch.equal(storage[source], packed)
    for count in (1, 15, 16, 17):
        samples = torch.arange(count, device="cuda") % batch
        queries = rounded(torch.randn(count, 32, 128, device="cuda"))
        queries[0, 0, :32] = 0
        queries[0, 1, :8] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5., -6.])
        weights = torch.randn(count, 32, device="cuda")
        expected = queries.clone()
        rotate(expected, angles[positions[samples], None])
        expected_weights = rounded(weights) / 64
        prepare_queries(queries, weights, angles, records[samples], count)
        torch.testing.assert_close(queries, quantize(expected)[0], atol=0, rtol=0)
        torch.testing.assert_close(weights, expected_weights, atol=0, rtol=0)
    print("index projections passed", batch)


def prefill_windows(library):
    cache = kernel(library, "cache_attention_input", 7, 5)
    table = torch.zeros(layout.table_size, dtype=torch.int64, device="cuda")
    gain = torch.ones(512, device="cuda")
    rotations = torch.zeros(4096, 32, 2, device="cuda")
    rotations[:, :, 1] = 1
    for pages in (2, 4, 8, layout.window_pages):
        batch = (pages - 1) * layout.page_rows
        positions = torch.arange(2047, 2047 + batch, device="cuda")
        records = torch.stack((torch.full_like(positions, table.data_ptr()), positions), 1)
        window = torch.full((pages, 128, 512), torch.nan, dtype=torch.bfloat16, device="cuda")
        for slot in range(layout.window_pages):
            table[slot] = window[slot % pages].data_ptr()
        keys = torch.randint(2, (batch, 512), device="cuda").float() * 2 - 1
        history = torch.empty(batch, 641, dtype=torch.int64, device="cuda")
        selected = torch.empty(batch, 512, dtype=torch.int32, device="cuda")
        cache(records, keys, gain, rotations, keys, history, selected, batch, 0, 2, 0, 0)
        rows = positions[:, None] - torch.arange(127, -1, -1, device="cuda")
        expected = window.data_ptr() + (rows % (pages * 128)) * 1024
        assert torch.equal(history[:, 1:129], expected)
        assert torch.equal(window[positions // 128 % pages, positions % 128].float(), keys)
        assert window.isnan().sum() == 128 * 512
        print("indexed prefill rows passed", batch)


def decoder_replay(library):
    cache = kernel(library, "cache_attention_input", 7, 5)
    store = kernel(library, "store_replay_source", 5, 3)
    attend = library.append_history_attention
    attend.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4
    chain = (ctypes.c_void_p * 2)()
    length, batch = 4096, 1024
    floor = length - 19 * 127 - 129
    pages = torch.empty(layout.window_pages, 40, 128, 512, dtype=torch.bfloat16, device="cuda")
    compressed = torch.empty(length, 512, dtype=torch.bfloat16, device="cuda")
    projected = torch.randn(length, 512, device="cuda")
    table = torch.zeros(layout.table_size, dtype=torch.int64, device="cuda")
    table[:layout.window_pages] = torch.tensor([page.data_ptr() for page in pages])
    table[layout.window_pages + 3 * layout.segments] = compressed.data_ptr()
    selected = torch.arange(512, dtype=torch.int32, device="cuda").repeat(batch, 1)
    history = torch.empty(batch, 641, dtype=torch.int64, device="cuda")
    gain = torch.ones(512, device="cuda")
    angles = torch.randn(length, 32, device="cuda")
    rotations = torch.stack((angles.sin(), angles.cos()), -1)
    sink = torch.zeros(8, device="cuda")
    positions = torch.arange(length, device="cuda")
    records = torch.stack((torch.full_like(positions, table.data_ptr()), positions), 1)
    hidden = torch.randn(length, 8, 512, device="cuda").repeat(2, 1, 1, 1)
    for layer in range(20, 40):
        update = torch.full_like(hidden, torch.nan)
        for index, first in enumerate((0, floor // batch * batch)):
            pages.fill_(torch.nan)
            if layer == 20:
                compressed.fill_(torch.nan)
            for start in range(0 if layer == 20 else first, length, batch):
                rows = slice(start, start + batch)
                boundary = min(start, floor) if index else 0
                records[rows, 1] = positions[rows] | (boundary << 32)
                query = hidden[index, rows]
                keys = query[:, 0].contiguous()
                if start < first:
                    store(records[rows], keys, gain, rotations, projected[rows], batch, layer, 43)
                    assert torch.equal(compressed[rows].view(torch.int16), prefix_compressed)
                    assert torch.equal(pages[:batch // 128, layer].view(torch.int16), prefix_window)
                    continue
                cache(records[rows], keys, gain, rotations, projected[rows], history, selected, batch, layer, 1, 43, int(layer == 20))
                if layer == 20 and start == 0:
                    prefix_compressed = compressed[rows].view(torch.int16).clone()
                    prefix_window = pages[:batch // 128, layer].view(torch.int16).clone()
                assert attend(chain, query.data_ptr(), history.data_ptr(), sink.data_ptr(), rotations.data_ptr(),
                              records[rows].data_ptr(), update[index, rows].data_ptr(), batch, 8, batch, 8) == 0
            assert update[index, first:].isfinite().all()
        valid = floor + (layer - 20) * 127
        assert torch.equal(*update[:, valid:].view(torch.int32)), layer
        hidden.add_(update)
    print("decoder replay matched source cache, all 20 layers and final 129 rows")


def selection(library):
    select = kernel(library, "select_index_history", 6, 5)
    cache = kernel(library, "cache_attention_input", 7, 5)
    lengths = [511, 512, 513, 1023, 1024, 1025, 1026, 2048, 4095, 4096]
    batch = len(lengths)
    values = torch.randint(-3, 4, (2, 4096, 4, 128), device="cuda").float()
    decoded, packed = quantize(values)
    packed = packed.view(2, 4096, 4, 68).transpose(1, 2).contiguous()
    pages = torch.empty(batch, 2, 40, 128, 512, device="cuda", dtype=torch.bfloat16)
    memory = torch.empty(4, 4096, 512, device="cuda", dtype=torch.bfloat16)
    tables = torch.zeros(batch, layout.table_size, device="cuda", dtype=torch.int64)
    for sample in range(batch):
        for page in range(layout.window_pages):
            tables[sample, page] = pages[sample, page % 2].data_ptr()
        for source in range(4):
            tables[sample, layout.index_offset + source * layout.segments] = packed[sample % 2, source].data_ptr()
            tables[sample, layout.window_pages + source * layout.segments] = memory[source].data_ptr()
    records = torch.tensor([[tables[i].data_ptr(), length - 1] for i, length in enumerate(lengths)],
                           device="cuda", dtype=torch.int64)
    scores = torch.empty(batch, lengths[-1], device="cuda")
    candidates = torch.empty(batch, 2048, device="cuda", dtype=torch.int32)
    rows = torch.empty(batch, 512, device="cuda", dtype=torch.int32)
    history = torch.empty(batch, 641, device="cuda", dtype=torch.int64)
    keys, compressed = torch.randn(2, batch, 512, device="cuda")
    gain = torch.ones(512, device="cuda")
    rotations = torch.zeros(lengths[-1], 32, 2, device="cuda")
    rotations[:, :, 1] = 1
    for layer in (2, 8, 14, 20, 24, 28, 32, 36):
        source = min(3, (layer - 2) // 6)
        ratio = 2 if layer < 20 else 1
        query = torch.randint(-3, 4, (batch, 32, 128), device="cuda").float()
        weights = torch.randint(-4, 5, (batch, 32), device="cuda").float()
        weights[-2].zero_()
        weights[-1] = -weights[-1].abs()
        scores.fill_(torch.nan)
        rows.fill_(-1)
        select(records, query, weights, scores, candidates, rows, batch, ratio, source, int(layer <= 20), 4096)
        cache(records, keys, gain, rotations, compressed, history, rows, batch, layer, ratio, 40 + source, int(layer <= 20))
        for sample, length in enumerate(lengths):
            visible = length // ratio
            expected = torch.arange(visible, device="cuda")
            if visible > 512:
                keys_visible = decoded[sample % 2, :visible, source]
                expected_scores = rounded((keys_visible @ query[sample].T).relu() @ weights[sample])
                torch.testing.assert_close(scores[sample, :visible], expected_scores, atol=0, rtol=0)
                expected = expected_scores.argsort(stable=True, descending=True)[:512].sort().values
                assert torch.equal(rows[sample], expected), (layer, length)
            else:
                assert (rows[sample] == -1).all()
            assert scores[sample, visible:].isnan().all()
            offsets = torch.arange(length - 128, length, device="cuda")
            window = tables[sample, offsets // 128 % 2] + (layer * 128 + offsets % 128) * 1024
            assert torch.equal(history[sample, 1:129], window)
            pointers = memory[source].data_ptr() + expected * 1024
            assert history[sample, 0] == 128 + len(expected)
            assert torch.equal(history[sample, 129:129 + len(expected)], pointers), (layer, length)
    print("visible index selections and addresses passed", 8 * batch)


def segments(library):
    select = kernel(library, "select_index_history", 6, 5)
    lengths = [1026, 1039, 4095, 4097, 4104, 4105, 8192, 8193, 8194, 8209, 8210, 16383, 16384,
               *range(16385, 16394), 32767, 32768,
               32769, 65537, 131072, 131073, 262145, 524305, 655359, 655360, 655361, 1_000_000,
               1048561, layout.context_tokens - 1, layout.context_tokens]
    total = lengths[-1]
    packed = torch.randint(256, (total, 68), device="cuda", dtype=torch.uint8)
    packed[:, 64:].random_(124, 131)
    channels = torch.tensor([0, 9, 50, 59, 68, 77, 118, 127], device="cuda")
    codes = packed[:, channels // 2] >> ((channels % 2) * 4).byte()
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
    scales = torch.exp2(packed[:, 64 + channels // 32].float() - 127)
    features = levels[(codes & 7).long()] * scales * torch.where(codes & 8 != 0, -1., 1.)
    addresses = torch.tensor([part.data_ptr() for part in packed.split(layout.segment_rows)], device="cuda", dtype=torch.int64)
    table = torch.zeros(layout.table_size, device="cuda", dtype=torch.int64)
    table[layout.index_offset:] = addresses.repeat(4)
    batch = len(lengths)
    records = torch.tensor([[table.data_ptr(), length - 1] for length in lengths], device="cuda", dtype=torch.int64)
    query = torch.zeros(batch, 32, 128, device="cuda")
    query[:, :8, channels] = torch.eye(8, device="cuda")
    query[:, 8:16, channels] = -torch.eye(8, device="cuda")
    weights = torch.zeros(batch, 32, device="cuda")
    scores = torch.empty(batch, layout.score_rows, device="cuda")
    candidates = torch.empty(batch, 2048, device="cuda", dtype=torch.int32)
    selected = torch.empty(batch, 512, device="cuda", dtype=torch.int32)
    cache = kernel(library, "cache_attention_input", 7, 5)
    memory = torch.empty(layout.segment_rows + layout.segments, 512, device="cuda", dtype=torch.bfloat16)
    bases = torch.tensor([memory[i].data_ptr() for i in range(layout.segments)], device="cuda", dtype=torch.int64)
    pages = torch.empty(2, 40, 128, 512, device="cuda", dtype=torch.bfloat16)
    table[layout.window_pages:layout.index_offset] = bases.repeat(4)
    for page in range(layout.window_pages):
        table[page] = pages[page % 2].data_ptr()
    keys, compressed = torch.randn(2, 1, 512, device="cuda")
    history = torch.empty(1, 641, device="cuda", dtype=torch.int64)
    shortlist = {}
    gain = torch.ones(512, device="cuda")
    rotations = torch.zeros(lengths[-1], 32, 2, device="cuda")
    rotations[:, :, 1] = 1
    rotations[-2, :, 0] = 1
    rotations[-2, :, 1] = 0
    for layer in (2, 8, 14, 20, 24, 28, 32, 36):
        source = min(3, (layer - 2) // 6)
        ratio = 2 if layer < 20 else 1
        weights[:, :8] = torch.tensor([layer - 22, 8, -32, 10, -2, 11, 17, -7], device="cuda")
        weights[:, 8:16] = -weights[:, :8]
        expected = rounded(features @ weights[0, :8])
        select(records, query, weights, scores, candidates, selected, batch, ratio, source, int(layer <= 20), total)
        for sample, length in enumerate(lengths):
            visible = length // ratio
            values = expected[:visible]
            limit = 2048 if source == 3 else 512
            if layer <= 20 and visible > limit * 8:
                padded = torch.nn.functional.pad(values, (0, -visible % 8), value=-torch.inf)
                peaks = padded.view(-1, 8).amax(1)
                if source == 3:
                    peaks[-1] = torch.inf
                assert torch.equal(scores[sample, limit * 8:peaks.numel()], peaks[limit * 8:]), (layer, length, "peaks")
                kept = peaks.argsort(stable=True, descending=True)[:limit].sort().values
                assert torch.equal(kept, candidates[sample, :limit]), (layer, length, "blocks")
                rows = (kept[:, None] * 8 + torch.arange(8, device="cuda")).flatten()
                chosen = values[rows[rows < visible]]
                assert torch.equal(scores[sample, :chosen.numel()], chosen), (layer, length, "scores")
                if source == 3:
                    shortlist[length] = torch.zeros_like(peaks, dtype=torch.bool)
                    shortlist[length][kept] = True
            if layer > 20 and visible > 16384:
                values = values.masked_fill(~shortlist[length].repeat_interleave(8)[:visible], -torch.inf)
            rows = values.argsort(stable=True, descending=True)[:512].sort().values
            assert torch.equal(rows, selected[sample]), (layer, length, "rows", (rows != selected[sample]).sum().item())
        cache(records[-1:], keys, gain, rotations, compressed, history, selected[-1:], 1, layer, ratio, 40 + source, int(layer <= 20))
        assert history[0, 0] == 640
        assert torch.equal(history[0, 129:], bases[rows // layout.segment_rows] + (rows % layout.segment_rows) * 1024)
        if layer <= 20:
            from deepseek_attention import quantized_compression
            last = layout.segment_rows - 1 + (total // ratio - 1) // layout.segment_rows
            rotated = compressed.clone()
            rotate(rotated, rotations[total - ratio])
            assert torch.equal(memory[last], quantized_compression(rotated)[0])
    print("segmented index comparisons passed", len(lengths) * 8)
    weights.zero_()
    select(records, query, weights, scores, candidates, selected, batch, 1, 3, 1, total)
    for sample, length in enumerate(lengths):
        assert torch.equal(selected[sample], torch.arange(512, device="cuda"))
        if length > 16384:
            assert torch.equal(candidates[sample, :-1], torch.arange(2047, device="cuda"))
            assert candidates[sample, -1] == (length - 1) // 8
    print("stable index ties passed", len(lengths))


if __name__ == "__main__":
    torch.manual_seed(398)
    torch.backends.cuda.matmul.allow_tf32 = False
    library = indexed_library(kernel_library())
    projections(library)
    prefill_windows(library)
    selection(library)
    segments(library)
    decoder_replay(library)
