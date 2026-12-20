import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay
from deepseek_mixing import recording
from deepseek_routed import group_routes
from kernel_library import kernel_library


def group_records(records):
    rows = records[1:records[0, 0].item() + 1]
    extra, partners = group_routes(rows[:, 0])
    rows[:, 1] |= extra << 32
    rows[:, 2] = (rows[:, 2] & 0xffffffff) | (partners << 32)


def compare_projection(libraries, weights, batch, pattern):
    from deepseek_indexer import kernel

    assignments = batch * 6
    inputs = torch.randn(batch, 5120, dtype=torch.bfloat16, device="cuda")
    routes = torch.rand(batch, 6, 2, device="cuda")
    match pattern:
        case "mixed":
            routes[:, :, 0] = torch.rand(batch, 384, device="cuda").argsort()[:, :6].sort().values
        case "clustered":
            routes[:, :, 0] = torch.arange(6, device="cuda") * 48 + torch.randint(6, (batch, 6), device="cuda")
        case "striped":
            routes[:, :, 0] = torch.arange(assignments, device="cuda").view(batch, 6) % 48
        case "hot":
            routes[:, :, 0] = torch.arange(6, device="cuda")
    records = torch.empty(8, assignments + 1, 3, dtype=torch.int64, device="cuda")
    indices = torch.empty(8, assignments, dtype=torch.int32, device="cuda")
    endpoints = torch.empty(8, batch, 8, 2, dtype=torch.int64, device="cuda")
    addresses = torch.zeros(8, 46, dtype=torch.int64, pin_memory=True)
    statistics = torch.empty(8, 2, dtype=torch.int32, pin_memory=True)
    addresses[:, 0] = weights.data_ptr()
    for rank in range(8):
        addresses[rank, 40:43] = torch.tensor([tensor[rank].data_ptr() for tensor in (records, indices, endpoints)])
    storage = [torch.empty(2, assignments + 2, width, device="cuda") for width in (2304, 2304, 2304, 5120)]
    result = torch.empty(2, batch, 5120, device="cuda")

    def build(index, graph):
        library = libraries[index]
        family = "grouped" if index else "routed"
        gate, up, activated, partial = (tensor[index, 1:-1] for tensor in storage)
        with recording(library, graph):
            kernel(library, "dispatch_experts", 3, 5)(routes, addresses, statistics, batch, 8, 0, 48, weights.stride(0))
            kernel(library, f"project_{family}_gate_up", 4, 1)(records[0], inputs, gate, up, assignments)
            kernel(library, "gate_expert", 4, 2)(gate, up, records[0], activated, assignments, 0)
            kernel(library, f"project_{family}_down", 3, 1)(records[0], activated, partial, assignments)
            kernel(library, "sum_experts", 3, 3)(partial, indices[0], result[index], assignments, batch, 0)

    with paired_replay(build) as (graphs, (before, after)):
        for _ in range(2):
            for tensor in storage:
                tensor.fill_(torch.nan)
            result.fill_(torch.nan)
            tables = []
            for replay in graphs:
                replay()
                tables.append(records[0].cpu())
            count = tables[0][0, 0].item()
            previous, current = [(table[1:count + 1, 2] >> 32).count_nonzero().item() // 2 for table in tables]
            groups = (tables[1][1:count + 1, 1] >> 32).count_nonzero().item() // 2
            group_records(tables[0])
            assert torch.equal(*(table[:count + 1] for table in tables))
            for tensor in storage:
                assert tensor[:, 0].isnan().all() and tensor[:, count + 1:].isnan().all()
                active = tensor[:, 1:count + 1]
                assert active.isfinite().all() and torch.equal(*active.view(torch.int32))
            assert result.isfinite().all() and torch.equal(*result.view(torch.int32))
            assert not count or result.count_nonzero()
            inputs.neg_()
            routes[:, :, 1].neg_()
    print(f"batch={batch} pattern={pattern} rank=0 assigned={count} pairs_before={previous} "
          f"pairs_after={current - 2 * groups} groups_of_four={groups} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare(libraries, devices, batch, balanced):
    partitions = len(devices)
    experts = 384 // partitions
    shared_rows = batch // partitions if batch % partitions == 0 else batch
    records = [torch.empty(batch * 6 + 1, 3, dtype=torch.int64, device=device) for device in devices]
    indices = [torch.empty(batch * 6, dtype=torch.int32, device=device) for device in devices]
    endpoints = [torch.empty(batch, partitions, 2, dtype=torch.int64, device=device) for device in devices]
    addresses = torch.zeros(partitions, 46, dtype=torch.int64, pin_memory=True)
    for rank in range(partitions):
        addresses[rank, :40] = (rank + 1) * (1 << 46) + torch.arange(40) * (1 << 36)
        addresses[rank, 40:] = torch.tensor([records[rank].data_ptr(), indices[rank].data_ptr(), endpoints[rank].data_ptr(),
                                             (rank + 1) << 32, (rank + 1) << 40, (rank + 1) << 44])
    statistics = torch.empty(40, partitions, 2, dtype=torch.int32, pin_memory=True)
    outputs = torch.empty(batch, 7, dtype=torch.int64, device="cuda")
    histogram = torch.zeros(384, dtype=torch.int32, device="cuda")
    placement = torch.empty(384, 8, dtype=torch.int64, device="cuda")
    expert = torch.arange(384, device="cuda")[:, None]
    replicas = (expert // experts + torch.arange(8, device="cuda")) % partitions
    placement.copy_(((expert + 1) << 32) + replicas)
    routes = torch.empty(batch, 6, 2, device="cuda")
    routes[:, :, 1].uniform_(-1., 1.)
    routes[:, :, 0] = torch.rand(batch, 384, device="cuda").argsort()[:, :6].sort().values
    buffers = [statistics, outputs, histogram, *records, *indices, *endpoints]

    owners = replicas if balanced else (expert // experts).expand_as(replicas)
    stripes = torch.arange(batch * 6, device="cuda").view(batch, 6) // 32 % 8

    def build(index, graph):
        library = libraries[index]
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        library.dispatch_balanced.argtypes = [pointer] * 3 + [integer] * 3 + [pointer] * 3 + [integer]
        library.dispatch_experts.argtypes = [pointer] * 3 + [integer] * 5
        with recording(library, graph):
            for layer in range(40):
                arguments = routes.data_ptr(), addresses.data_ptr(), statistics[layer].data_ptr(), batch, partitions
                if balanced:
                    counter = histogram.data_ptr() if layer % 2 else None
                    assert library.dispatch_balanced(*arguments, experts, placement.data_ptr(), counter,
                                                     outputs.data_ptr(), shared_rows) == 0
                else:
                    assert library.dispatch_experts(*arguments, layer, experts, 3 * 5120 * 2304 * 17 // 32) == 0

    def evaluate(replay):
        for buffer in buffers:
            buffer.fill_(-1)
        histogram.zero_()
        for device in set(devices):
            torch.cuda.synchronize(device)
        replay()
        torch.cuda.synchronize()
        return [buffer.to("cpu", copy=True) for buffer in buffers]

    with paired_replay(build) as (graphs, (before, after)):
        for scenario in ("mixed", "striped", "hot", "invalid"):
            if scenario == "striped":
                routes[:, :, 0] = torch.arange(batch * 6, device="cuda").view(batch, 6) % 48
            if scenario == "hot":
                routes[:, :, 0] = torch.arange(6, device="cuda")
            if scenario == "invalid":
                routes[-1, -1, 1] = torch.nan
            expected, actual = map(evaluate, graphs)
            for table in expected[3:3 + partitions]:
                group_records(table)
            for slot, (old, new) in enumerate(zip(expected, actual, strict=True)):
                assert torch.equal(old, new), (partitions, batch, balanced, scenario, slot)
            if scenario == "invalid":
                assert (statistics[:, :, 0] == -1).all()
            else:
                targets = owners[routes[:, :, 0].long(), stripes]
                assigned = targets[:, :, None] == torch.arange(partitions, device="cuda")
                counts = torch.stack((assigned.sum((0, 1)), assigned.any(1).sum(0)), dim=1).cpu()
                assert torch.equal(statistics, counts.expand_as(statistics))
            if balanced:
                assert torch.equal(histogram, 20 * torch.bincount(routes[:, :, 0].long().flatten(), minlength=384))

    print(f"partitions={partitions} batch={batch} balanced={int(balanced)} layers=40 "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 8), default=1)
    parser.add_argument("--projection", action="store_true")
    arguments = parser.parse_args()
    torch.manual_seed(613)
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in range(1, arguments.devices):
        assert torch.cuda.can_device_access_peer(0, device)
        assert runtime.cudaDeviceEnablePeerAccess(device, 0) == 0
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    if arguments.projection:
        assert arguments.devices == 1
        elements = 5120 * 2304
        weights = torch.randint(0, 256, (48, 3, elements * 17 // 32), device="cuda", dtype=torch.uint8)
        weights[:, :, elements // 2:].random_(115, 130)
        for batch in (8, 32, 64):
            for pattern in ("mixed", "clustered", "striped", "hot"):
                compare_projection(libraries, weights, batch, pattern)
        raise SystemExit
    for balanced in (False, True):
        for partitions in (1, 2, 4, 8):
            devices = [rank % arguments.devices for rank in range(partitions)]
            for batch in ((1, 4, 5, 6, 8, 16, 31, 32, 33, 64, 160) if partitions == 8 else (1, 33)):
                compare(libraries, devices, batch, balanced)
