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
    from deepseek_indexer import kernel, rotate
    from deepseek_mixing import recording

    layers = 40
    limit = 1048576 if indexed else 512
    page_count = 2 if indexed else 4
    page_rows = (40 if indexed else 44) * 128
    segment_rows = 32768 if indexed else 0
    window_rows = page_count * page_rows
    selected = torch.arange(512, dtype=torch.int32, device="cuda").repeat(batch, 1) if indexed else None
    pair_data = torch.randn(batch, 2, 3, 2, 512, device="cuda")
    pairs = torch.tensor([row.data_ptr() for row in pair_data], dtype=torch.int64, device="cuda")
    projected = torch.randn(batch, 512, device="cuda")
    compressed = torch.empty(2, 4, batch, 512, device="cuda")
    gains = torch.randn(4, 512, device="cuda")
    rotations = torch.empty(limit, 32, 2, device="cuda")
    angles = torch.randn(batch + 1, 32, device="cuda")
    rotations[-batch - 1:] = torch.stack((angles.sin(), angles.cos()), dim=-1)
    rotations[:batch] = rotations[-batch:]
    gain = torch.randn(layers, 512, device="cuda")
    keys = torch.empty(layers, batch, 512, device="cuda")
    positions = limit - batch + torch.randperm(batch, device="cuda")
    records = torch.empty(2, batch, 2, dtype=torch.int64, device="cuda")
    records[:, :, 1] = positions
    history = torch.zeros(2, layers, batch, 641, device="cuda", dtype=torch.int64)
    tables = torch.zeros(2, 258, dtype=torch.int64, device="cuda")
    caches = torch.empty(2, window_rows + 4 * segment_rows, 512, dtype=torch.bfloat16, device="cuda")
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
                ratio = 2 if layer < 20 else 1
                write = layer in (2, 8, 14, 20)
                if write:
                    source = max(40, source + 1)
                    slot = source - 40
                    output = compressed[index, slot]
                    if index:
                        kernel(library, "normalize_compressed_projection", 4, 2)(
                            pairs, records[index], gains[slot], output, batch, slot)
                    else:
                        kernel(library, "pool_projection", 3, 2)(pairs, records[index], output, batch, slot)
                        kernel(library, "normalize_projection", 2, 2)(output, gains[slot], batch, 512)
                        rotate_heads = library.rotate_heads
                        rotate_heads.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_int]
                        assert rotate_heads(output.data_ptr(), rotations.data_ptr(), records[index].data_ptr(),
                                            batch, 1, 1., ratio - 1) == 0
                assert append(records[index].data_ptr(), keys[layer].data_ptr(), gain[layer].data_ptr(),
                              rotations.data_ptr(), compressed[index, source % 40].data_ptr(), history[index, layer].data_ptr(),
                              selected.data_ptr() if indexed else None, batch, layer, ratio, source, write) == 0

    def prepare():
        compressed[:, 3] = projected

    keys.normal_()
    with paired_replay(build, prepare) as (graphs, (before, after)):
        for scale in [1., 0., 1e-10, 100.]:
            keys.normal_().mul_(scale)
            pair_data.normal_().mul_(scale)
            projected.normal_().mul_(scale)
            prepare()
            records[:, :, 1] = positions if scale >= 1 else torch.arange(batch, device="cuda")
            history.zero_()
            for cache, replay in zip(caches, graphs):
                cache.fill_(17)
                replay()
            original, candidate = caches
            expected = compressed[1].clone()
            for slot, row in enumerate(expected):
                rotate(row, rotations[(records[1, :, 1] - int(slot < 3)).clamp_min(0)])
            assert torch.equal(expected.view(torch.int32), compressed[0].view(torch.int32)), (batch, ordered, scale, "pool")
            assert torch.equal(original.view(torch.int16), candidate.view(torch.int16)), (batch, ordered, scale, "cache")
            addresses = history[1, :, :, 1:]
            active = addresses != 0
            addresses[active] += original.data_ptr() - candidate.data_ptr()
            assert torch.equal(*history), (batch, ordered, scale, "history")
    print(f"workload=input devices=1 batch={batch} indexed={int(indexed)} ordered={ordered} layers={layers} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 8), required=True)
    parser.add_argument("--inputs", action="store_true")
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
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    if arguments.inputs:
        assert arguments.devices == 1
        for ordered in (0, 1):
            for indexed in (False, True):
                for size in (1, 4, 8, 16, 32, 64):
                    compare_inputs(libraries, size, indexed, ordered)
        raise SystemExit
    for mode in (0, 1):
        for start in range(1, 641, 32):
            compare(libraries, devices, range(start, start + 32), mode, "boundary")
    for count in (1, 2, 4, 8, 16, 32):
        for length in (128, 640):
            compare(libraries, devices, [length] * count, int(count >= 4), "decode")
    compare(libraries, devices, [640] * 32, 1, "prefill")
    compare(libraries, devices, [640, *range(98, 129)], 1, "mixed")
