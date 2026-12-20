from kernel_library import kernel_library
import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay


def compare(libraries, devices, lengths, grouped, workload):
    batch = len(lengths)
    rows = torch.randn(batch * 640, 512, device="cuda").bfloat16()
    caches = (rows.float(), rows)
    history = torch.zeros(2, batch, 641, device="cuda", dtype=torch.int64)
    history[:, :, 0] = torch.tensor(lengths, device="cuda")
    offsets = torch.randperm(len(rows), device="cuda").view(batch, 640)
    if workload == "prefill":
        offsets[:, :128] = torch.arange(batch, device="cuda")[:, None] + torch.arange(128, device="cuda")
    for pointers, cache in zip(history, caches):
        pointers[:, 1:] = cache.data_ptr() + offsets * cache.stride(0) * cache.element_size()
        pointers[:, 1:].masked_fill_(torch.arange(640, device="cuda") >= pointers[:, :1], 0)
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
                assert append(chain, queries[device].data_ptr(), history[index].data_ptr(), sinks[device].data_ptr(),
                              results[device][index].data_ptr(), batch, 8, grouped) == 0

    with paired_replay(build) as (graphs, (before, after)):
        for output in results:
            assert torch.isfinite(output).all() and torch.equal(*output.view(torch.int32)), (workload, batch, grouped, output.device, "initial")
        previous = [output[0].clone() for output in results]
        for device in devices:
            torch.cuda.synchronize(device)
        for cache in caches:
            cache.neg_()
        for replay in graphs:
            replay()
        torch.cuda.synchronize()
        for output, prior in zip(results, previous):
            assert torch.equal(*output.view(torch.int32)) and not torch.equal(output[0], prior), (workload, batch, grouped, output.device, "replay")
    print(f"workload={workload} devices={len(devices)} batch={batch} rows={max(lengths)} grouped={grouped} "
          f"baseline_ms={before:.5f} candidate_ms={after:.5f} speedup={before / after:.3f}", flush=True)


def compare_inputs(libraries, batch, indexed, ordered):
    from deepseek_mixing import recording

    layers = 40
    limit = 1048576 if indexed else 512
    page_count = 2 if indexed else 4
    page_rows = (40 if indexed else 44) * 128
    segment_rows = 32768 if indexed else 0
    window_rows = page_count * page_rows
    selected = torch.arange(512, dtype=torch.int32, device="cuda").repeat(batch, 1) if indexed else None
    compressed = torch.empty(batch, 512, device="cuda")
    rotations = torch.empty(limit, 32, 2, device="cuda")
    angles = torch.randn(batch, 32, device="cuda")
    rotations[-batch:] = torch.stack((angles.sin(), angles.cos()), dim=-1)
    gain = torch.randn(layers, 512, device="cuda")
    keys = torch.empty(layers, batch, 512, device="cuda")
    positions = limit - batch + torch.randperm(batch, device="cuda")
    records = torch.empty(2, batch, 2, dtype=torch.int64, device="cuda")
    records[:, :, 1] = positions
    history = torch.zeros(2, layers, batch, 641, device="cuda", dtype=torch.int64)
    tables = torch.zeros(2, 258, dtype=torch.int64, device="cuda")
    caches = [torch.empty(window_rows + 4 * segment_rows, 512, dtype=kind, device="cuda")
              for kind in (torch.float32, torch.bfloat16)]
    for index, cache in enumerate(caches):
        tables[index, :page_count] = torch.tensor([cache[i * page_rows].data_ptr() for i in range(page_count)], device="cuda")
        if indexed:
            for source in range(4):
                tables[index, 2 + 32 * source:2 + 32 * (source + 1)] = cache[window_rows + source * segment_rows].data_ptr()
        records[index, :, 0] = tables[index].data_ptr()

    def build(index, graph):
        library = libraries[index]
        append = library.cache_attention_input
        append.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5
        with recording(library, graph):
            library.set_reduction_order(ordered)
            source = 0
            for layer in range(layers):
                write = layer in (2, 8, 14, 20)
                if write:
                    source = max(40, source + 1)
                assert append(records[index].data_ptr(), keys[layer].data_ptr(), gain[layer].data_ptr(),
                              rotations.data_ptr(), compressed.data_ptr(), history[index, layer].data_ptr(),
                              selected.data_ptr() if indexed else None, batch, layer, 2 if layer < 20 else 1, source, write) == 0

    keys.normal_()
    compressed.normal_()
    with paired_replay(build) as (graphs, (before, after)):
        for scale in [1., 0., 1e-10, 100.]:
            keys.normal_().mul_(scale)
            compressed.normal_().mul_(scale)
            records[:, :, 1] = records[:, :, 1].roll(1, dims=1)
            history.zero_()
            for cache, replay in zip(caches, graphs):
                cache.fill_(17)
                replay()
            original, candidate = caches
            assert torch.equal(original.view(torch.int32), candidate.float().view(torch.int32)), (batch, ordered, scale, "cache")
            addresses = history[1, :, :, 1:]
            active = addresses != 0
            addresses[active] = original.data_ptr() + (addresses[active] - candidate.data_ptr()) * 2
            assert torch.equal(*history), (batch, ordered, scale, "history")
    print(f"workload=input devices=1 batch={batch} indexed={int(indexed)} ordered={ordered} layers={layers} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("float32_cache_baseline", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 8), required=True)
    arguments = parser.parse_args()
    torch.manual_seed(9261)
    devices = range(arguments.devices)
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in devices[1:]:
        assert torch.cuda.can_device_access_peer(0, device)
        assert runtime.cudaDeviceEnablePeerAccess(device, 0) == 0
        with torch.cuda.device(device):
            assert torch.cuda.can_device_access_peer(device, 0)
            assert runtime.cudaDeviceEnablePeerAccess(0, 0) == 0
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.float32_cache_baseline, kernel_library())]
    for mode in (0, 1):
        for start in range(1, 641, 32):
            compare(libraries, devices, range(start, start + 32), mode, "boundary")
    for count in (1, 2, 4, 8, 16, 32):
        for length in (128, 640):
            compare(libraries, devices, [length] * count, int(count >= 4), "decode")
    compare(libraries, devices, [640] * 32, 1, "prefill")
    compare(libraries, devices, [640, *range(98, 129)], 1, "mixed")
    for ordered in (0, 1):
        for indexed in (False, True):
            for size in (1, 4, 8, 16, 32, 64):
                compare_inputs(libraries, size, indexed, ordered)
