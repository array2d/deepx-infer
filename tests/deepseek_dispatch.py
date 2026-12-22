import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay
from deepseek_mixing import recording
from deepseek_routed import compare_groups
from kernel_library import kernel_library


def route_storage(assignments, device, tile_rows):
    words = [(min(384, assignments) + (assignments + size - 1) // size) * (size + 1) for size in (16, 32)]
    extra = (max(words) + 1) // 2 if tile_rows else 0
    return torch.empty((assignments + 1) * 3 + extra, dtype=torch.int64, device=device)


def verify_tiles(before, after, assignments, tile_rows):
    end = (assignments + 1) * 3
    count, groups = after[:2].tolist()
    assert count == before[0] and 0 <= count <= assignments
    assert 0 <= groups <= min(384, assignments) + (assignments + tile_rows - 1) // tile_rows
    previous, current = (buffer[:end].view(-1, 3)[1:count + 1] for buffer in (before, after))
    assert torch.equal(previous[:, 0], current[:, 0])
    assert torch.equal(previous[:, 1:].int(), current[:, 1:].int())
    expected = {}
    for item, address in enumerate(current[:, 0].tolist(), 1):
        expected.setdefault(address, []).append(item)
    chunks = [items[i:i + tile_rows] for items in expected.values() for i in range(0, len(items), tile_rows)]
    tiles = after[end:].view(torch.int32)[:groups * (tile_rows + 1)].view(-1, tile_rows + 1).tolist()
    assert all(1 <= tile[0] <= tile_rows for tile in tiles)
    assert sorted(tile[1:1 + tile[0]] for tile in tiles) == sorted(chunks)
    return groups


def compare_activation(libraries, batch, shared):
    from deepseek_indexer import kernel

    assignments = batch if shared else batch * 6
    gate, up = torch.randn(2, assignments, 2304, device="cuda")
    records = torch.zeros(assignments + 1, 3, dtype=torch.int64, device="cuda")
    records[1:, 2] = torch.randn(assignments, device="cuda").view(torch.int32)
    outputs = torch.empty(2, assignments + 2, 2304, device="cuda")
    rows = assignments if shared else (assignments + 7) // 8
    records[0, 0] = rows

    def build(index, graph):
        with recording(libraries[index], graph):
            kernel(libraries[index], "gate_expert", 4, 2)(
                gate, up, records, outputs[index, 1:-1], assignments, int(shared))

    with paired_replay(build) as (graphs, (before, after)):
        for count in sorted({0, 1, 127, 128, 129, rows, assignments}):
            if count > assignments:
                continue
            records[0, 0] = count
            outputs.fill_(torch.nan)
            for replay in graphs:
                replay()
            end = 1 + (assignments if shared else count)
            assert outputs[:, 1:end].isfinite().all()
            assert outputs[:, 0].isnan().all() and outputs[:, end:].isnan().all()
            assert torch.equal(*outputs.view(torch.int32))
            up.neg_()
    print(f"batch={batch} shared={shared} rows={rows} baseline_ms={before:.6f} "
          f"candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare_projection(libraries, weights, batch, pattern, tiled, tiled_baseline):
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
    records = [route_storage(assignments, "cuda", tiled) for _ in range(8)]
    indices = torch.empty(8, assignments, dtype=torch.int32, device="cuda")
    endpoints = torch.empty(8, batch, 8, 2, dtype=torch.int64, device="cuda")
    addresses = torch.zeros(8, 46, dtype=torch.int64, pin_memory=True)
    statistics = torch.empty(8, 2, dtype=torch.int32, pin_memory=True)
    addresses[:, 0] = weights.data_ptr()
    for rank in range(8):
        addresses[rank, 40:43] = torch.tensor([tensor[rank].data_ptr() for tensor in (records, indices, endpoints)])
    def buffers(precision):
        return [torch.empty(assignments + 2, width, device="cuda", dtype=precision if width == 2304 else torch.float32)
                for width in (2304, 2304, 2304, 5120)]

    storage = [buffers(torch.bfloat16 if tiled_baseline == "bfloat16" else torch.float32),
               buffers(torch.bfloat16 if tiled else torch.float32)]
    result = torch.empty(2, batch, 5120, device="cuda")

    def build(index, graph):
        library = libraries[index]
        gate, up, activated, partial = (tensor[1:-1] for tensor in storage[index])
        with recording(library, graph):
            if tiled and (index or tiled_baseline):
                size = tiled if index or tiled_baseline == "float32" else 16
                precision = "bfloat16_" if gate.dtype == torch.bfloat16 else ""
                kernel(library, f"dispatch_experts_tiled_{size}", 3, 5)(routes, addresses, statistics, batch, 8, 0, 48, weights.stride(0))
                kernel(library, f"project_tiled_experts_{precision}{size}", 6, 1)(records[0], inputs, gate, up, activated, partial, assignments)
            else:
                kernel(library, "dispatch_experts", 3, 5)(routes, addresses, statistics, batch, 8, 0, 48, weights.stride(0))
                kernel(library, "project_grouped_gate_up", 4, 1)(records[0], inputs, gate, up, assignments)
                kernel(library, "gate_expert", 4, 2)(gate, up, records[0], activated, assignments, 0)
                kernel(library, "project_grouped_down", 3, 1)(records[0], activated, partial, assignments)
            kernel(library, "sum_experts", 3, 3)(partial, indices[0], result[index], assignments, batch, 0)

    with paired_replay(build) as (graphs, (before, after)):
        for _ in range(2):
            for tensors in storage:
                for tensor in tensors:
                    tensor.fill_(torch.nan)
            result.fill_(torch.nan)
            tables = []
            for replay in graphs:
                replay()
                tables.append(records[0].cpu())
            count = tables[0][0].item()
            if tiled:
                groups = verify_tiles(*tables, assignments, tiled)
            else:
                _, triples, groups = compare_groups(*(table.view(-1, 3) for table in tables))
                if pattern == "hot":
                    assert triples == 6 * (batch % 4 == 3)
            for tensors in storage:
                for tensor in tensors:
                    assert tensor[0].isnan().all() and tensor[count + 1:].isnan().all()
            errors = []
            pairs = [(left[1:count + 1], right[1:count + 1]) for left, right in zip(*storage, strict=True)]
            for (left, right), limit in zip([*pairs, result], [0.006, 0.006, 0.02, 0.02, 0.02], strict=True):
                baseline, candidate = left.float(), right.float()
                assert baseline.isfinite().all() and candidate.isfinite().all()
                error = ((candidate - baseline).norm() / baseline.norm().clamp_min(1e-20)).item()
                if tiled and not tiled_baseline:
                    assert error <= limit, (pattern, batch, error, limit)
                else:
                    assert torch.equal(baseline.view(torch.int32), candidate.view(torch.int32))
                errors.append(error)
            assert not count or result.count_nonzero()
            inputs.neg_()
            routes[:, :, 1].neg_()
    print(f"batch={batch} pattern={pattern} rank=0 assigned={count} tile_rows={tiled} groups={groups} errors={errors} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare_reduction(libraries, devices, batch, balanced):
    from deepseek_indexer import kernel

    partitions = len(devices)
    values = [torch.randn(batch, 5120, device=device) for device in devices]
    pointers = torch.tensor([value.data_ptr() for value in values], device="cuda")
    addresses = pointers + torch.arange(batch, device="cuda")[:, None] * 20480
    storage = torch.empty(2, batch + 2, 5120, device="cuda")
    outputs = storage[:, 1:-1]
    routes = torch.randint(partitions, (batch, 6), device="cuda").sort().values
    tables = [torch.empty(batch, 7 if balanced else 2 * partitions, device=device, dtype=torch.int64)
              for device in (devices[:1] if balanced else devices)]

    def prepare():
        if balanced:
            order = torch.arange(6, device="cuda") % partitions
            table = torch.cat((addresses[:, :1], addresses[:, order] | routes), 1)
        else:
            table = torch.zeros(batch, partitions, 2, device="cuda", dtype=torch.int64)
            table[:, :, 1].scatter_(1, routes, addresses.gather(1, routes))
            table[:, 0, 1] = addresses[:, 0]
        for destination in tables:
            destination.copy_(table.view(batch, -1))
        for device in set(devices):
            torch.cuda.synchronize(device)

    def build(index, graph):
        library = libraries[index]
        launch = kernel(library, "combine_balanced" if balanced else "combine_channels", 2, 3)
        for rank, device in enumerate(devices):
            with torch.cuda.device(device), recording(library, graph):
                launch(tables[0 if balanced else rank], outputs[index], batch, partitions, rank)

    prepare()
    with paired_replay(build) as (graphs, (before, after)):
        for scenario in ("mixed", "hot", "striped"):
            if scenario == "hot":
                routes.zero_()
            if scenario == "striped":
                routes.copy_(torch.arange(6, device="cuda") * partitions // 6)
            storage.fill_(torch.nan)
            values[0].neg_()
            prepare()
            for replay in graphs:
                replay()
            assert storage[:, [0, -1]].isnan().all() and outputs.isfinite().all()
            assert torch.equal(*outputs.view(torch.int32)), (partitions, batch, scenario, balanced)
    print(f"partitions={partitions} batch={batch} balanced={int(balanced)} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare(libraries, devices, batch, balanced, tiled, tiled_baseline):
    partitions = len(devices)
    experts = 384 // partitions
    shared_rows = batch // partitions if batch % partitions == 0 else batch
    records = [route_storage(batch * 6, device, tiled) for device in devices]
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
        suffix = f"_tiled_{tiled if index else 16}" if tiled and (index or tiled_baseline) else ""
        dispatch_balanced = getattr(library, "dispatch_balanced" + suffix)
        dispatch_experts = getattr(library, "dispatch_experts" + suffix)
        dispatch_balanced.argtypes = [pointer] * 3 + [integer] * 3 + [pointer] * 3 + [integer]
        dispatch_experts.argtypes = [pointer] * 3 + [integer] * 5
        with recording(library, graph):
            for layer in range(40):
                arguments = routes.data_ptr(), addresses.data_ptr(), statistics[layer].data_ptr(), batch, partitions
                if balanced:
                    counter = histogram.data_ptr() if layer % 2 else None
                    assert dispatch_balanced(*arguments, experts, placement.data_ptr(), counter,
                                                     outputs.data_ptr(), shared_rows) == 0
                else:
                    assert dispatch_experts(*arguments, layer, experts, 3 * 5120 * 2304 * 17 // 32) == 0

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
        for scenario in ("mixed", "striped", "hot", "invalid", "recovered"):
            if scenario == "striped":
                routes[:, :, 0] = torch.arange(batch * 6, device="cuda").view(batch, 6) % 48
            if scenario == "hot":
                routes[:, :, 0] = torch.arange(6, device="cuda")
            if scenario == "invalid":
                routes[0, 0, 1] = torch.inf
                routes[-1, -1, 1] = torch.nan
            if scenario == "recovered":
                routes[:, :, 1].uniform_(-1., 1.)
                routes[:, :, 0] = torch.arange(378, 384, device="cuda")
            expected, actual = map(evaluate, graphs)
            for slot, (old, new) in enumerate(zip(expected, actual, strict=True)):
                if 3 <= slot < 3 + partitions:
                    if tiled:
                        verify_tiles(old, new, batch * 6, tiled)
                    else:
                        compare_groups(old.view(-1, 3), new.view(-1, 3))
                else:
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

    print(f"partitions={partitions} batch={batch} balanced={int(balanced)} tile_rows={tiled} layers=40 "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 8), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--activation", action="store_true")
    mode.add_argument("--projection", action="store_true")
    mode.add_argument("--reduction", action="store_true")
    parser.add_argument("--tiled", type=int, nargs="?", const=16, default=0, choices=(16, 32))
    parser.add_argument("--tiled-baseline", choices=("float32", "bfloat16"))
    arguments = parser.parse_args()
    if arguments.tiled_baseline == "float32":
        assert arguments.projection and arguments.tiled and not arguments.baseline.samefile(kernel_library())
    if arguments.tiled_baseline == "bfloat16":
        assert arguments.tiled == 32
    torch.manual_seed(613)
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in range(1, arguments.devices):
        assert torch.cuda.can_device_access_peer(0, device)
        assert runtime.cudaDeviceEnablePeerAccess(device, 0) == 0
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    if arguments.activation:
        assert arguments.devices == 1 and not arguments.tiled and not arguments.baseline.samefile(kernel_library())
        for batch in (1, 32, 64, 256, 512, 1024):
            for shared in (False, True):
                compare_activation(libraries, batch, shared)
        raise SystemExit
    if arguments.reduction:
        assert not arguments.tiled
        for device in range(1, arguments.devices):
            with torch.cuda.device(device):
                for peer in range(arguments.devices):
                    if peer != device:
                        assert torch.cuda.can_device_access_peer(device, peer)
                        assert runtime.cudaDeviceEnablePeerAccess(peer, 0) == 0
        for partitions in (1, 2, 4, 8):
            devices = [rank % arguments.devices for rank in range(partitions)]
            for balanced in (False, True):
                for batch in (1, 8, 32, 64, 127, 128, 129, 256, 512, 1024):
                    compare_reduction(libraries, devices, batch, balanced)
        raise SystemExit
    if arguments.projection:
        assert arguments.devices == 1
        elements = 5120 * 2304
        weights = torch.randint(0, 256, (48, 3, elements * 17 // 32), device="cuda", dtype=torch.uint8)
        weights[:, :, elements // 2:].random_(115, 130)
        if arguments.tiled:
            assert torch.cuda.get_device_capability()[0] >= 8
        batches = {
            0: (1, 3, 7, 8, 16, 24, 32, 64, 128, 255, 256, 257, 512, 1024),
            16: (64, 127, 256, 512, 1024),
            32: (64, 127, 256, 512, 1024, 1025, 2048, 4096),
        }
        for batch in batches[arguments.tiled]:
            for pattern in ("mixed", "clustered", "striped", "hot"):
                compare_projection(libraries, weights, batch, pattern, arguments.tiled, arguments.tiled_baseline)
        raise SystemExit
    for balanced in (False, True):
        for partitions in (1, 2, 4, 8):
            devices = [rank % arguments.devices for rank in range(partitions)]
            batches = (1, 4, 5, 6, 8, 16, 31, 32, 33, 64, 160) if partitions == 8 else (1, 33)
            for batch in ((1, 63, 64, 65, 127, 128, 129, 383, 384, 385, 511, 512, 1024, 4096) if arguments.tiled else batches):
                compare(libraries, devices, batch, balanced, arguments.tiled, arguments.tiled_baseline)
