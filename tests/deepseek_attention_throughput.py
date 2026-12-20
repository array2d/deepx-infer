from kernel_library import kernel_library
import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay


def compare(libraries, devices, lengths, grouped, workload):
    batch = len(lengths)
    rows = torch.randn(batch * 640, 512, device="cuda")
    history = torch.zeros(batch, 641, device="cuda", dtype=torch.int64)
    history[:, 0] = torch.tensor(lengths, device="cuda")
    offsets = torch.randperm(len(rows), device="cuda").view(batch, 640)
    if workload == "prefill":
        offsets[:, :128] = torch.arange(batch, device="cuda")[:, None] + torch.arange(128, device="cuda")
    history[:, 1:] = rows.data_ptr() + offsets * rows.stride(0) * rows.element_size()
    history[:, 1:].masked_fill_(torch.arange(640, device="cuda") >= history[:, :1], 0)
    sinks = torch.linspace(-10, 10, len(devices) * 8, device="cuda").view(-1, 8)
    queries = [torch.randn(batch, 8, 512, device=device) for device in devices]
    results = [torch.full((2, *query.shape), torch.nan, device=query.device) for query in queries]
    for device in devices:
        torch.cuda.synchronize(device)

    def build(index, graph):
        append = libraries[index].append_attention
        append.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        for device in devices:
            with torch.cuda.device(device):
                chain = (ctypes.c_void_p * 2)(graph, None)
                assert append(chain, queries[device].data_ptr(), history.data_ptr(), sinks[device].data_ptr(),
                              results[device][index].data_ptr(), batch, 8, grouped) == 0

    with paired_replay(build) as (graphs, (before, after)):
        for output in results:
            assert torch.isfinite(output).all() and torch.equal(*output.view(torch.int32)), (workload, batch, grouped, output.device, "initial")
        previous = [output[0].clone() for output in results]
        for device in devices:
            torch.cuda.synchronize(device)
        rows.neg_()
        for replay in graphs:
            replay()
        torch.cuda.synchronize()
        for output, prior in zip(results, previous):
            assert torch.equal(*output.view(torch.int32)) and not torch.equal(output[0], prior), (workload, batch, grouped, output.device, "replay")
    print(f"workload={workload} devices={len(devices)} batch={batch} rows={max(lengths)} grouped={grouped} "
          f"baseline_ms={before:.5f} candidate_ms={after:.5f} speedup={before / after:.3f}", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 8), required=True)
    arguments = parser.parse_args()
    torch.manual_seed(9261)
    devices = range(arguments.devices)
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in devices[1:]:
        with torch.cuda.device(device):
            assert torch.cuda.can_device_access_peer(device, 0)
            assert runtime.cudaDeviceEnablePeerAccess(0, 0) == 0
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    for mode in (0, 1):
        for start in range(1, 641, 32):
            compare(libraries, devices, range(start, start + 32), mode, "boundary")
    for count in (1, 2, 4, 8, 16, 32):
        for length in (128, 640):
            compare(libraries, devices, [length] * count, int(count >= 4), "decode")
    compare(libraries, devices, [640] * 32, 1, "prefill")
    compare(libraries, devices, [640, *range(98, 129)], 1, "mixed")
