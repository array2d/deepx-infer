from kernel_library import kernel_library
import argparse
import ctypes
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import numpy
import torch
from cuda_graph import paired_replay
from deepseek_float8 import measure
from deepseek_indexer import kernel


def inverse_norm(values):
    squares = values.square().cpu().numpy()
    lanes = squares.reshape(*squares.shape[:-1], -1, 128)
    sums = numpy.add.accumulate(lanes, axis=-2)[..., -1, :].reshape(*squares.shape[:-1], 4, 32)
    for width in [16, 8, 4, 2, 1]:
        sums = sums[..., :width] + sums[..., width:]
    total = (sums[..., 0, :] + sums[..., 1, :]) + (sums[..., 2, :] + sums[..., 3, :])
    return torch.from_numpy(total / values.size(-1) + 1e-20).sqrt().reciprocal().cuda()


def collapse(hidden, coefficients):
    values = hidden * coefficients[:, :4, None]
    return (values[:, 0] + values[:, 1] + values[:, 2] + values[:, 3]).bfloat16().float()


def coefficients_for(hidden, projection, parameters):
    projection = projection * inverse_norm(hidden.flatten(1))
    gates = projection[:, :8].view(-1, 2, 4) * parameters[None, :2, None] + parameters[3:11].view(2, 4)
    gates = gates.sigmoid()
    weights = projection[:, 8:] * parameters[2] + parameters[11:]
    weights = weights.view(-1, 4, 4).softmax(-1) + 1e-6
    for step in range(20):
        if step:
            weights = weights / (weights.sum(2, keepdim=True) + 1e-6)
        weights = weights / (weights.sum(1, keepdim=True) + 1e-6)
    return torch.cat((gates[:, 0] + 1e-6, gates[:, 1] * 2, weights.flatten(1)), dim=1)


def group_routes(selected):
    groups = {}
    for item, expert in enumerate(selected.flatten().tolist(), 1):
        groups.setdefault(expert, []).append(item)
    records = [[0, 0] for _ in range(selected.numel())]
    counts = [0] * 5
    for group in groups.values():
        for start in range(0, len(group), 4):
            items = group[start:start + 4]
            counts[len(items)] += 1
            for owner, extra in zip(items, items[2:]):
                records[owner - 1][0] = extra
            if len(items) > 1:
                records[items[0] - 1][1] = items[1]
            for follower in items[1:]:
                records[follower - 1][1] = follower
    links = torch.tensor(records, device=selected.device, dtype=torch.int64).reshape(-1, 2)
    return links, counts[2:]


def dispatch(library, routes):
    batch = routes.shape[0]
    schedule = library.dispatch_experts
    schedule.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5
    stride = 3 * 5120 * 2304 * 17 // 32
    for partitions in (1, 2, 4, 8):
        experts = 384 // partitions
        statistics = torch.full((partitions, 2), -1, dtype=torch.int32, device="cuda")
        records = torch.full((partitions, batch * 6 + 1, 3), -1, dtype=torch.int64, device="cuda")
        indices = torch.full((partitions, batch * 6), -2, dtype=torch.int32, device="cuda")
        endpoints = torch.full((partitions, batch, partitions, 2), -1, dtype=torch.int64, device="cuda")
        addresses = torch.zeros((partitions, 46), dtype=torch.int64, device="cuda")
        for rank in range(partitions):
            addresses[rank, 39] = (rank + 1) << 36
            addresses[rank, 40] = records[rank].data_ptr()
            addresses[rank, 41] = indices[rank].data_ptr()
            addresses[rank, 42] = endpoints[rank].data_ptr()
            addresses[rank, 43] = (rank + 1) << 32
            addresses[rank, 44] = (rank + 1) << 40
        assert schedule(routes.data_ptr(), addresses.data_ptr(), statistics.data_ptr(), batch, partitions, 39, experts, stride) == 0
        targets = routes[:, :, 0].long() // experts
        enabled = torch.zeros((batch, partitions), dtype=torch.bool, device="cuda")
        enabled.scatter_(1, targets, True)
        enabled[:, 0] = True
        offset = torch.arange(batch, device="cuda")[:, None, None] * 5120 * torch.tensor([2, 4], device="cuda")
        expected = torch.where(enabled[:, :, None], addresses[None, :, 43:45] + offset, 0)
        assert torch.equal(endpoints, expected.expand_as(endpoints))
        slots = routes.reshape(-1, 2)
        for rank in range(partitions):
            selected = (slots[:, 0].int() // experts == rank).nonzero().flatten()
            assert statistics[rank, 0] == records[rank, 0, 0] == selected.numel()
            assert statistics[rank, 1] == (selected // 6).unique().numel()
            expected = torch.full_like(indices[rank], -1)
            expected[selected] = torch.arange(len(selected), device="cuda", dtype=torch.int32)
            assert torch.equal(indices[rank], expected)
            rows = records[rank, 1:len(selected) + 1]
            assert torch.equal(rows[:, 0], addresses[rank, 39] + slots[selected, 0].long() % experts * stride)
            links, _ = group_routes(rows[:, 0])
            assert torch.equal(rows[:, 1], (links[:, 0] << 32) | (selected // 6))
            assert torch.equal(rows[:, 2], (links[:, 1] << 32) | slots[selected, 1].contiguous().view(torch.int32).long())


def router(library):
    route = library.route_experts
    route.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_float]
    return route


def compare_routing(libraries, batch):
    functions = list(map(router, libraries))
    logits = torch.randn(batch, 384, device="cuda") * 15
    bias = torch.randn(384, device="cuda")
    outputs = torch.full((2, batch + 2, 6, 2), torch.nan, device="cuda")
    arguments = [(logits.data_ptr(), bias.data_ptr(), output[1].data_ptr(), batch, 1.5) for output in outputs]

    def launch(index):
        assert functions[index](*arguments[index]) == 0

    def verify():
        launch(0)
        launch(1)
        assert outputs[:, [0, -1]].isnan().all() and outputs[:, 1:-1].isfinite().all()
        assert torch.equal(outputs[0, 1:-1], outputs[1, 1:-1])

    verify()
    samples = [[], []]
    for turn in range(8):
        for index in (turn % 2, 1 - turn % 2):
            samples[index].append(measure(lambda: launch(index), 150))
    before, after = map(median, samples)
    bias.zero_()
    for winners in ([31, 63, 95, 127, 159, 191], [0, 31, 32, 47, 48, 63, 64, 383], [378, 379, 380, 381, 382, 383]):
        logits.fill_(-20)
        logits[:, winners] = 5
        verify()
        expected = torch.tensor(winners[:6], device="cuda")
        assert torch.equal(outputs[1, 1:-1, :, 0], expected.expand(batch, 6))
    print(json.dumps(dict(batch=batch, baseline_ms=before, candidate_ms=after, speedup=before / after)), flush=True)


def routing(library, batch):
    route = router(library)
    logits = torch.randn(batch, 384, device="cuda") * 15
    logits[0].fill_(-3)
    output = torch.empty(batch, 6, 2, device="cuda")
    for bias in (torch.randn(384, device="cuda"), torch.zeros(384, device="cuda")):
        assert route(logits.data_ptr(), bias.data_ptr(), output.data_ptr(), batch, 1.5) == 0
        dispatch(library, output)
        score = (logits.clamp_min(0) + (-logits.abs()).exp().log1p()).sqrt()
        indices = (score + bias).argsort(dim=-1, descending=True, stable=True)[:, :6].sort().values
        assert torch.equal(output[:, :, 0], indices)
        weights = score.gather(1, indices)
        expected = weights / (weights.sum(1, keepdim=True) + 1e-20) * 1.5
        torch.testing.assert_close(output[:, :, 1], expected, atol=1e-7, rtol=1e-6)


def check(library, batch):
    def random(*shape):
        return torch.randn(batch, *shape, device="cuda").bfloat16().float()

    def launch(function, tensors, *numbers):
        function.argtypes = [ctypes.c_void_p] * len(tensors) + [ctypes.c_int] * len(numbers)
        assert function(*(item.data_ptr() for item in tensors), *numbers) == 0

    embedding = random(5120)
    hidden = torch.empty((batch, 4, 5120), device="cuda")
    address = hidden.data_ptr()
    coefficients = random(24)
    parameters = torch.randn(27, device="cuda")
    indices = torch.arange(batch - 1, -1, -2, dtype=torch.int32, device="cuda")
    output = torch.empty(batch, 5120, device="cuda")
    launch(library.collapse_streams, [embedding, hidden, coefficients, indices, output], batch, batch, 1, 0)
    assert torch.equal(hidden, embedding[:, None, :].expand_as(hidden))
    assert torch.equal(output, hidden[:, 0])
    hidden.copy_(random(4, 5120))
    norms = torch.empty(batch, device="cuda")
    for _ in range(4):
        projection = random(24)
        coefficients.copy_(projection)
        expected = coefficients_for(hidden, projection, parameters)
        launch(library.mixing_squared_norm, [hidden, norms], batch)
        launch(library.mix_coefficients, [norms, coefficients, parameters], batch)
        torch.testing.assert_close(coefficients, expected, rtol=5e-6, atol=5e-7)
        update = torch.randn_like(output)
        weights = coefficients[:, 8:].view(batch, 4, 4)
        previous = hidden.clone()
        expected = torch.zeros_like(hidden)
        for stream in range(4):
            expected += previous[:, stream, None, :] * weights[:, stream, :, None]
        expected += coefficients[:, 4:8, None] * update.bfloat16().float()[:, None, :]
        launch(library.expand_streams, [hidden, coefficients, update], batch)
        assert hidden.data_ptr() == address
        assert torch.equal(hidden, expected.bfloat16().float())
        expected = collapse(hidden, coefficients)
        launch(library.collapse_streams, [embedding, hidden, coefficients, indices, output], batch, batch, 0, 0)
        assert torch.equal(output, expected)
        fused = torch.empty_like(output)
        launch(library.expand_and_collapse_streams, [previous, coefficients, update, fused], batch)
        assert torch.equal(previous.view(torch.int32), hidden.view(torch.int32))
        assert torch.equal(fused.view(torch.int32), output.view(torch.int32))
        gain = random(5120)[0]
        expected = (expected * inverse_norm(expected) * gain).bfloat16().float()
        launch(library.normalize_projection, [output, gain], batch, 5120)
        assert torch.equal(output, expected)
    output.fill_(torch.nan)
    launch(library.collapse_streams, [embedding, hidden, coefficients, indices, output], batch, len(indices), 0, 1)
    assert torch.equal(output[:len(indices)], collapse(hidden, coefficients)[indices])
    assert output[len(indices):].isnan().all()
    projection = random(5, 5120)
    gate = random(4, 5120)[0]
    keys = projection[:, :4]
    dot = numpy.add.accumulate((hidden * gate * keys).cpu().numpy(), axis=-1)[..., -1:]
    score = torch.from_numpy(dot).cuda() * (inverse_norm(hidden) * inverse_norm(keys)) * (5120 ** -0.5)
    gate_values = score.abs().clamp_min(1e-6).sqrt().copysign(score).sigmoid()
    expected = (hidden + gate_values * projection[:, 4:]).bfloat16().float()
    launch(library.inject_engram, [hidden, projection, gate], batch)
    torch.testing.assert_close(hidden, expected, rtol=0.008, atol=1e-5)


@contextmanager
def recording(library, graph):
    record = library.record_kernels
    record.restype = None
    record(graph, None)
    try:
        yield
    finally:
        record(None, None)


def compare_coefficients(libraries, batch):
    norms = torch.rand(80, batch, device="cuda") * 40960
    projections = torch.randn(80, batch, 24, device="cuda")
    parameters = torch.randn(80, 27, device="cuda")
    norms[0].zero_()
    projections[0].zero_()
    projections[1].fill_(1)
    projections[2].mul_(100)
    outputs = projections.repeat(2, 1, 1, 1)

    def build(index, graph):
        library = libraries[index]
        mix = kernel(library, "mix_coefficients", 3, 1)
        with recording(library, graph):
            for stage in range(80):
                mix(norms[stage], outputs[index, stage], parameters[stage], batch)

    with paired_replay(build) as (graphs, (before, after)):
        assert torch.equal(*outputs.view(torch.int32))
        for _ in range(4):
            outputs[:] = projections
            for replay in graphs:
                replay()
            assert torch.equal(*outputs.view(torch.int32))
            assert outputs.isfinite().all()
            projections.normal_()
    print(json.dumps(dict(batch=batch, stages=80, serial_ms=before, parallel_ms=after,
                          speedup=before / after)), flush=True)


def compare_streams(library, batch):
    expand = kernel(library, "expand_streams", 3, 1)
    combine = kernel(library, "collapse_streams", 5, 4)
    fused = kernel(library, "expand_and_collapse_streams", 4, 1)
    hidden = torch.randn(batch, 4, 5120, device="cuda").repeat(2, 1, 1, 1)
    coefficients = torch.rand(batch, 24, device="cuda")
    coefficients[:, 8:] *= 0.24
    update = torch.randn(batch, 5120, device="cuda")
    output = torch.empty(2, batch, 5120, device="cuda")
    indices = torch.arange(batch, device="cuda", dtype=torch.int32)

    def build(index, graph):
        with recording(library, graph):
            for _ in range(77):
                if index:
                    fused(hidden[index], coefficients, update, output[index], batch)
                else:
                    expand(hidden[index], coefficients, update, batch)
                    combine(update, hidden[index], coefficients, indices, output[index], batch, batch, 0, 0)

    with paired_replay(build) as (graphs, (before, after)):
        original = output[0].clone()
        assert torch.equal(*hidden.view(torch.int32)) and torch.equal(*output.view(torch.int32))
        update.neg_()
        for replay in graphs:
            replay()
        assert torch.equal(*hidden.view(torch.int32)) and torch.equal(*output.view(torch.int32))
        assert not torch.equal(output[0], original)
    print(json.dumps(dict(batch=batch, transitions=77, separate_ms=before, fused_ms=after,
                          speedup=before / after)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(975)
    library = ctypes.CDLL(str(kernel_library().resolve()))
    for size in [1, 2, 3, 5, 7, 8, 9, 32]:
        check(library, size)
        routing(library, size)
        print("mixing and routing passed", size, flush=True)
    for size in (1, 4, 8, 16, 32, 64, 160):
        compare_streams(library, size)
    if arguments.baseline:
        baseline = ctypes.CDLL(str(arguments.baseline.resolve()))
        for size in (1, 4, 8, 9, 16, 24, 32):
            compare_routing((baseline, library), size)
        for size in (1, 4, 8, 16, 32, 64, 160):
            compare_coefficients((baseline, library), size)
