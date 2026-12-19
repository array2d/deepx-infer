import ctypes
from pathlib import Path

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
    prepare_keys = kernel(library, "prepare_index_keys", 5, 3)
    prepare_queries = kernel(library, "prepare_index_queries", 4, 1)
    positions = torch.tensor([0, 1, 126, 127, 510, 511, 512, 1023, 1024, 1025, 4095], device="cuda")
    batch = len(positions)
    records = torch.stack((torch.zeros_like(positions), positions), 1)
    angles = torch.randn(4096, 32, device="cuda")
    angles = torch.stack([angles.sin(), angles.cos()], -1)
    storage = torch.full((4096, 4, 68), 255, device="cuda", dtype=torch.uint8)
    tables = torch.full((batch,), storage.data_ptr(), device="cuda", dtype=torch.int64)
    for source in range(4):
        offset = int(source < 3)
        keys = torch.randn(batch, 128, device="cuda")
        gain = rounded(torch.randn(128, device="cuda"))
        expected = rounded(keys)
        expected = rounded(expected * (expected.square().mean(1, keepdim=True) + 1e-20).sqrt().reciprocal() * gain)
        rotate(expected, angles[(positions - offset).clamp_min(0)])
        prepare_keys(keys, gain, angles, records, tables, batch, offset, source)
        torch.testing.assert_close(keys, expected, atol=0, rtol=0)
        torch.testing.assert_close(storage[positions, source], quantize(expected)[1], atol=0, rtol=0)
    assert (storage[2] == 255).all()
    queries = rounded(torch.randn(batch, 32, 128, device="cuda"))
    queries[0, 0, :32] = 0
    queries[0, 1, :8] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5., -6.])
    weights = torch.randn(batch, 32, device="cuda")
    expected = queries.clone()
    rotate(expected, angles[positions, None])
    expected_weights = rounded(weights) / 64
    prepare_queries(queries, weights, angles, records, batch)
    torch.testing.assert_close(queries, quantize(expected)[0], atol=0, rtol=0)
    torch.testing.assert_close(weights, expected_weights, atol=0, rtol=0)
    print("index projections passed", batch)


def selection(library):
    select = kernel(library, "select_index_history", 6, 3)
    cache = kernel(library, "cache_shared", 5, 5)
    lengths = [511, 512, 513, 1023, 1024, 1025, 1026, 2048, 4095, 4096]
    batch = len(lengths)
    values = torch.randint(-3, 4, (2, 4096, 4, 128), device="cuda").float()
    decoded, packed = quantize(values)
    packed = packed.view(2, 4096, 4, 68)
    tables = torch.tensor([packed[i % 2].data_ptr() for i in range(batch)], device="cuda", dtype=torch.int64)
    pages = torch.empty(32, 44, 128, 512, device="cuda")
    addresses = torch.tensor([page.data_ptr() for page in pages], device="cuda", dtype=torch.int64)
    records = torch.tensor([[addresses.data_ptr(), length - 1] for length in lengths], device="cuda", dtype=torch.int64)
    scores = torch.empty(batch, 4096, device="cuda")
    rows = torch.empty(batch, 512, device="cuda", dtype=torch.int32)
    history = torch.empty(batch, 641, device="cuda", dtype=torch.int64)
    keys, compressed = torch.randn(2, batch, 512, device="cuda")
    for layer in (2, 8, 14, 20, 24, 28, 32, 36):
        source = min(3, (layer - 2) // 6)
        ratio = 2 if layer < 20 else 1
        query = torch.randint(-3, 4, (batch, 32, 128), device="cuda").float()
        weights = torch.randint(-4, 5, (batch, 32), device="cuda").float()
        weights[-2].zero_()
        weights[-1] = -weights[-1].abs()
        scores.fill_(torch.nan)
        rows.fill_(-1)
        select(records, tables, query, weights, scores, rows, batch, ratio, source)
        cache(records, keys, compressed, history, rows, batch, layer, ratio, 40 + source, int(layer <= 20))
        for sample, length in enumerate(lengths):
            visible = length // ratio
            expected = torch.arange(visible, device="cuda")
            if visible > 512:
                keys_visible = decoded[sample % 2, ratio - 1:length:ratio, source]
                expected_scores = rounded((keys_visible @ query[sample].T).relu() @ weights[sample])
                torch.testing.assert_close(scores[sample, :visible], expected_scores, atol=0, rtol=0)
                expected = expected_scores.argsort(stable=True, descending=True)[:512].sort().values
                assert torch.equal(rows[sample], expected), (layer, length)
            else:
                assert (rows[sample] == -1).all()
            assert scores[sample, visible:].isnan().all()
            offsets = (expected + 1) * ratio - 1
            pointers = addresses[offsets // 128] + ((40 + source) * 128 + offsets % 128) * 2048
            assert history[sample, 0] == 128 + len(expected)
            assert torch.equal(history[sample, 129:129 + len(expected)], pointers), (layer, length)
    print("visible index selections and addresses passed", 8 * batch)


if __name__ == "__main__":
    torch.manual_seed(398)
    torch.backends.cuda.matmul.allow_tf32 = False
    library = ctypes.CDLL(str(Path("target/libinference.so").resolve()))
    projections(library)
    selection(library)
