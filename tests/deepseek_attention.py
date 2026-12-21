from kernel_library import indexed_library, kernel_library, layout
import argparse
import ctypes
from pathlib import Path

import torch


def reference(query, history, sink):
    maximum = torch.full_like(sink, -1e30)
    denominator = torch.zeros_like(sink)
    result = torch.zeros_like(query)
    for block in history.split(64):
        scores = query @ block.T / (512 ** 0.5)
        peak = torch.maximum(maximum, scores.amax(-1))
        previous = (maximum - peak).exp()
        probability = (scores - peak[:, None]).exp()
        denominator = previous * denominator + probability.sum(-1)
        result = result * previous[:, None] + probability.bfloat16().float() @ block
        maximum = peak
    return (result / (denominator + (sink - maximum).exp())[:, None]).bfloat16().float()


def verify_index(library):
    from deepseek_indexer import kernel
    select = kernel(library, "select_index_history", 6, 5)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    codes = torch.randint(16, (65536, 128), dtype=torch.uint8, device="cuda")
    scales = torch.randint(124, 131, (65536, 4), dtype=torch.uint8, device="cuda")
    packed = torch.cat((codes[:, ::2] | (codes[:, 1::2] << 4), scales), dim=1)
    keys = values[(codes & 7).long()] * torch.where(codes < 8, 1., -1.)
    keys *= torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
    table = torch.zeros(layout.table_size, dtype=torch.int64, device="cuda")
    for source in (0, 3):
        start = layout.index_offset + source * layout.segments
        table[start], table[start + 1] = packed.data_ptr(), packed[layout.segment_rows].data_ptr()
    query = torch.randint(-3, 4, (32, 128), device="cuda").float()
    weights = torch.randint(-4, 5, (32,), device="cuda").float()
    expected = ((keys @ query.T).relu() @ weights).bfloat16().float()
    counts = [1, 511, 512, 513, 4095, 4096, 4097, 16383, 16384, 16385, 32767, 32768, 32769, 65536]
    for source, ratio, limit in [(0, 2, 512), (3, 1, 2048)]:
        for count in counts:
            length = count * ratio
            record = torch.tensor([table.data_ptr(), length - 1], dtype=torch.int64, device="cuda")
            scores = torch.full((layout.score_rows,), torch.nan, device="cuda")
            candidates = torch.full((2048,), -1, dtype=torch.int32, device="cuda")
            selected = torch.full((512,), -1, dtype=torch.int32, device="cuda")
            select(record, query, weights, scores, candidates, selected, 1, ratio, source, 1, length)
            if count <= 512:
                assert scores.isnan().all() and (selected == -1).all()
                continue
            reference = expected[:count]
            rows = reference.argsort(descending=True, stable=True)[:512].sort().values
            assert torch.equal(selected, rows)
            if count > limit * 8:
                padded = torch.nn.functional.pad(reference, (0, -count % 8), value=-torch.inf)
                peaks = padded.view(-1, 8).amax(1)
                if source == 3:
                    peaks[-1] = torch.inf
                blocks = peaks.argsort(descending=True, stable=True)[:limit].sort().values
                assert torch.equal(candidates[:limit], blocks)
                slots = (blocks[:, None] * 8 + torch.arange(8, device="cuda")).flatten()
                reference = reference[slots[slots < count]]
            torch.testing.assert_close(scores[:len(reference)], reference, rtol=0, atol=0)
            assert scores[max(len(reference), (count + 7) // 8):].isnan().all()
    print(2 * len(counts), "sparse index cases passed")


def verify_projections(library):
    project = library.project_grouped_float8
    project.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
    quantize = library.quantize_vector
    quantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    for groups in range(1, 10):
        values = torch.randn(groups, 32, device="cuda").bfloat16().float()
        values.mul_(torch.exp2(torch.arange(groups, device="cuda"))[:, None])
        values[0].zero_()
        expected = quantized_keys(values)
        assert quantize(values.data_ptr(), values.data_ptr(), values.numel()) == 0
        assert torch.equal(values.view(torch.int32), expected.view(torch.int32))
    for groups in (1, 8):
        rows, columns = groups * 64, 256
        weight = torch.randn(rows, columns, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.randint(123, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
        matrix = weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
        for batch in range(1, 10):
            source = torch.randn(batch, groups, columns, device="cuda")
            inputs = torch.empty_like(source)
            assert quantize(source.data_ptr(), inputs.data_ptr(), source.numel()) == 0
            output = torch.empty(batch, rows, device="cuda")
            assert project(weight.data_ptr(), scale.data_ptr(), inputs.data_ptr(), output.data_ptr(),
                           rows, columns, groups, batch, 0) == 0
            individual = torch.empty_like(output)
            for row in range(batch):
                assert project(weight.data_ptr(), scale.data_ptr(), inputs[row].data_ptr(), individual[row].data_ptr(),
                               rows, columns, groups, 1, 0) == 0
            torch.testing.assert_close(output, individual, rtol=0, atol=0)
            expected = torch.einsum("bgc,grc->bgr", inputs, matrix.view(groups, -1, columns)).reshape(batch, rows)
            torch.testing.assert_close(output, expected.bfloat16().float(), rtol=0.008, atol=0.001)
    print("18 grouped projection cases passed")


def quantized_keys(keys):
    grouped = keys.reshape(-1, 32)
    peak = grouped.abs().amax(1, keepdim=True).clamp_min(0.0001)
    scale = torch.exp2(torch.ceil(torch.log2(peak / 448)))
    return ((grouped / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(keys)


def quantized_compression(values):
    grouped = values.reshape(-1, 16)
    raw = (grouped.abs().amax(1, keepdim=True) / 6).clamp(1 / 512, 448)
    scale = raw.to(torch.float8_e4m3fn).float()
    scaled = (grouped / scale).clamp(-6, 6)
    step = torch.where(scaled.abs() < 2, 0.5, torch.where(scaled.abs() < 4, 1., 2.))
    return ((scaled / step).round() * step * scale).bfloat16().float().reshape_as(values)


def projection_input(values, angles):
    from deepseek_indexer import rotate

    inverse = angles.clone()
    inverse[..., 0].neg_()
    rotate(values, inverse)
    return quantized_keys(values)


def verify_partial_stripes(append):
    rows = torch.zeros(2, 512, device="cuda", dtype=torch.bfloat16)
    rows[0, 0] = 2048
    rows[1, 1] = -1e-8
    history = torch.zeros(1, 641, dtype=torch.int64, device="cuda")
    history[0, :3] = torch.tensor([2, rows[0].data_ptr(), rows[1].data_ptr()], device="cuda")
    query = torch.ones(1, 8, 512, device="cuda")
    sink = torch.zeros(8, device="cuda")
    positions = torch.zeros(1, 2, device="cuda", dtype=torch.int64)
    rotations = torch.zeros(1, 32, 2, device="cuda")
    rotations[:, :, 1] = 1
    results = torch.full((4, *query.shape), torch.nan, device="cuda")
    for group, output in zip((1, 2, 4, 8), results):
        chain = (ctypes.c_void_p * 2)()
        assert append(chain, query.data_ptr(), history.data_ptr(), sink.data_ptr(), rotations.data_ptr(),
                      positions.data_ptr(), output.data_ptr(), 1, 8, 1, group) == 0
    assert torch.isfinite(results).all() and all(torch.equal(v.view(torch.int32), results[0].view(torch.int32)) for v in results[1:])
    assert (results[:, :, :, 1] == 0).all() and results[:, :, :, 1].signbit().all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--float32-cache-baseline", type=Path)
    baseline = parser.parse_args().float32_cache_baseline
    torch.manual_seed(257)
    torch.backends.cuda.matmul.allow_tf32 = False
    library = indexed_library(kernel_library())
    cache = library.cache_attention_input
    cache.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5
    append = library.append_history_attention
    append.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4
    verify_partial_stripes(append)
    chain = (ctypes.c_void_p * 2)()
    attention = library.attend_shared
    attention.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
    if baseline:
        original = ctypes.CDLL(str(baseline.resolve())).attend_shared
        original.argtypes = attention.argtypes
    samples = [(0, 0), (0, 1), (1, 126), (1, 127), (1, 128), (0, 510), (0, 511), (1, 1)]
    batch = len(samples)
    pages = torch.randn(2, 4, 44, 128, 512, device="cuda").bfloat16()
    tables = torch.tensor([[page.data_ptr() for page in session] for session in pages], device="cuda", dtype=torch.int64)
    records = torch.tensor([[tables[session].data_ptr(), position] for session, position in samples],
                           device="cuda", dtype=torch.int64)
    query = torch.randn(batch, 64, 512, device="cuda").bfloat16().float()
    sink = torch.linspace(-12, 12, 64, device="cuda")
    result = torch.empty_like(query)
    history = torch.empty(batch, 641, device="cuda", dtype=torch.int64)
    from deepseek_indexer import rotate, rounded
    angles = torch.randn(512, 32, device="cuda")
    rotations = torch.stack((angles.sin(), angles.cos()), dim=-1)
    gain = rounded(torch.randn(512, device="cuda"))
    maximum_error = 0.0
    layers = [(0, 0), (1, 0), (2, 40), (7, 40), (8, 41), (14, 42), (19, 42), (20, 43), (39, 43)]
    for layer, source in layers:
        ratio = 2 if layer < 20 else 1
        write = layer in (2, 8, 14, 20)
        keys, compressed = torch.randn(2, batch, 512, device="cuda").bfloat16().float()
        compressed[0, :16] = torch.tensor([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -6, -1.25, 1, 2, 3, 4, 6, -5])
        normalized = rounded(keys * (keys.square().mean(1, keepdim=True) + 1e-20).sqrt().reciprocal() * gain)
        rotate(normalized, rotations[records[:, 1]])
        expected_keys = quantized_keys(normalized)
        rotated = compressed.clone()
        rotate(rotated, rotations[(records[:, 1] + 1 - ratio).clamp_min(0)])
        expected_compressed = quantized_compression(rotated)
        previous = pages[:, :, source].clone()
        assert cache(records.data_ptr(), keys.data_ptr(), gain.data_ptr(), rotations.data_ptr(),
                     compressed.data_ptr(), history.data_ptr(), None,
                     batch, layer, ratio, source, write) == 0
        assert attention(query.data_ptr(), history.data_ptr(), sink.data_ptr(), result.data_ptr(), batch) == 0
        selected_angles = rotations[records[:, 1], None]
        heads = query.clone()
        rotate(heads, selected_angles)
        projected = torch.empty_like(heads)
        assert attention(heads.data_ptr(), history.data_ptr(), sink.data_ptr(), projected.data_ptr(), batch) == 0
        projected = projection_input(projected, selected_angles)
        for group in (1, 2, 4, 8):
            candidate = torch.full_like(result, torch.nan)
            assert append(chain, query.data_ptr(), history.data_ptr(), sink.data_ptr(), rotations.data_ptr(),
                          records.data_ptr(), candidate.data_ptr(), batch, 64, batch, group) == 0
            assert torch.equal(candidate.view(torch.int32), projected.view(torch.int32))
        if baseline:
            before = torch.empty_like(query)
            original_pages = pages.float()
            original_history = history.clone()
            original_history[:, 1:] = original_pages.data_ptr() + (history[:, 1:] - pages.data_ptr()) * 2
            assert original(query.data_ptr(), original_history.data_ptr(), sink.data_ptr(), before.data_ptr(), batch) == 0
            assert torch.equal(result.view(torch.int32), before.view(torch.int32))
        if source and not write:
            assert torch.equal(pages[:, :, source], previous)
        for sample, (session, position) in enumerate(samples):
            def row(level, index):
                return pages[session, index // 128, level, index % 128]

            assert torch.equal(row(layer, position), expected_keys[sample])
            if write:
                assert torch.equal(row(source, position), expected_compressed[sample])
            rows = [row(layer, index) for index in range(max(0, position - 127), position + 1)]
            if source:
                rows.extend(row(source, index) for index in range(ratio - 1, position + 1, ratio))
            assert history[sample, :len(rows) + 1].tolist() == [len(rows), *(value.data_ptr() for value in rows)]
            expected = reference(query[sample], torch.stack(rows).float(), sink)
            error = ((result[sample] - expected).norm() / expected.norm()).item()
            assert error < 0.002, (layer, session, position, error)
            maximum_error = max(maximum_error, error)
            single = torch.empty_like(expected)
            assert attention(query[sample].data_ptr(), history[sample].data_ptr(), sink.data_ptr(), single.data_ptr(), 1) == 0
            assert torch.equal(result[sample], single)
    print(dict(cases=batch * len(layers), maximum_relative_error=maximum_error))
    verify_projections(library)
    verify_index(library)


if __name__ == "__main__":
    main()
