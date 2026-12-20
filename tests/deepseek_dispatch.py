import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay
from deepseek_mixing import recording
from kernel_library import kernel_library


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
        for scenario in ("mixed", "hot", "invalid"):
            if scenario == "hot":
                routes[:, :, 0] = torch.arange(6, device="cuda")
            if scenario == "invalid":
                routes[-1, -1, 1] = torch.nan
            expected, actual = map(evaluate, graphs)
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
    arguments = parser.parse_args()
    torch.manual_seed(613)
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in range(1, arguments.devices):
        assert torch.cuda.can_device_access_peer(0, device)
        assert runtime.cudaDeviceEnablePeerAccess(device, 0) == 0
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    for balanced in (False, True):
        for partitions in (1, 2, 4, 8):
            devices = [rank % arguments.devices for rank in range(partitions)]
            for batch in ((1, 4, 8, 16, 31, 32, 33, 64, 160) if partitions == 8 else (1, 33)):
                compare(libraries, devices, batch, balanced)
