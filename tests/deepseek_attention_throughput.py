from kernel_library import kernel_library
import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay


def compare(libraries, devices, rotations, lengths, grouped, workload, sources=None):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    draft = workload == "draft"
    batch = len(lengths)
    heads = 64 if draft else 8
    layers = 1 if draft else 8
    projected = sources if draft else batch
    rows = torch.randn(layers, batch, 640, 512, device="cuda").bfloat16()
    history = torch.zeros(layers, batch, 641, device="cuda", dtype=torch.int64)
    history[:, :, 0] = torch.tensor(lengths, device="cuda")
    offsets = torch.randperm(batch * 640, device="cuda").view(batch, 640)
    if workload == "prefill":
        offsets[:, :128] = torch.arange(batch, device="cuda")[:, None] + torch.arange(128, device="cuda")
    for pointers, cache in zip(history, rows):
        pointers[:, 1:] = cache.data_ptr() + offsets * 512 * cache.element_size()
        pointers[:, 1:].masked_fill_(torch.arange(640, device="cuda") >= pointers[:, :1], 0)
    positions = torch.zeros(batch, 2, dtype=torch.int64, pin_memory=True)
    positions[:, 1] = torch.arange(batch) + 1048576 - batch
    if draft:
        positions = positions.cuda()
        positions[:, 1] += 4
    sinks = torch.linspace(-10, 10, len(devices) * heads, device="cuda").view(-1, heads)
    original = [torch.randn(layers, projected, heads, 512, device=device).bfloat16().float() for device in devices]
    queries = [torch.empty_like(tensor) for tensor in original]
    temporary = [torch.empty(layers, batch, heads, 512, device=device) for device in devices]
    results = [torch.full((2, *tensor.shape), torch.nan, device=tensor.device) for tensor in temporary]
    before, after = libraries
    for device in devices:
        torch.cuda.synchronize(device)

    def prepare():
        for device in devices:
            queries[device].copy_(original[device])
        for device in devices[1:]:
            torch.cuda.synchronize(device)

    def build(index, graph):
        if draft:
            name = "project_draft_attention" if index else "attend_draft_positions"
            attend = kernel(libraries[index], name, 6, 2)
            with recording(libraries[index], graph):
                output = results[0][1] if index else temporary[0]
                attend(queries[0], history, sinks, rotations, positions, output, batch, projected)
                if not index:
                    kernel(before, "quantize_attention_output", 4, 2)(output, rotations, positions, results[0][0], batch, heads)
            return
        rotate = before.append_rotation
        rotate.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float]
        attend = before.append_attention
        attend.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        output = before.append_attention_output
        output.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2
        fused = after.append_projected_attention
        fused.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4
        for device in devices:
            with torch.cuda.device(device):
                chain = (ctypes.c_void_p * 2)(graph, None)
                sink = sinks[device].data_ptr()
                for layer in range(layers):
                    query = queries[device][layer].data_ptr()
                    addresses = history[layer].data_ptr()
                    result = results[device][index, layer].data_ptr()
                    if index:
                        assert fused(chain, query, addresses, sink, rotations.data_ptr(), positions.data_ptr(),
                                     result, batch, heads, batch, grouped) == 0
                    else:
                        raw = temporary[device][layer].data_ptr()
                        assert rotate(chain, query, rotations.data_ptr(), positions.data_ptr(), batch, heads, 1.) == 0
                        assert attend(chain, query, addresses, sink, raw, batch, heads, grouped) == 0
                        assert output(chain, raw, rotations.data_ptr(), positions.data_ptr(), result, batch, heads) == 0

    with paired_replay(build, prepare) as (graphs, (baseline, candidate)):
        for changed in (False, True):
            if changed:
                previous = [output[0].clone() for output in results]
                rows.neg_()
                positions[:, 1] = torch.arange(batch)
                for query in original:
                    query.neg_()
            for output in results:
                output.fill_(torch.nan)
            for replay in graphs:
                prepare()
                replay()
                torch.cuda.synchronize()
            for device, output in enumerate(results):
                assert torch.isfinite(output).all() and torch.equal(*output.view(torch.int32)), (workload, batch, grouped, device)
                assert torch.equal(queries[device].view(torch.int32), original[device].view(torch.int32))
                if changed:
                    assert not torch.equal(output[0], previous[device])
    print(f"workload={workload} devices={len(devices)} batch={batch} rows={max(lengths)} grouped={grouped} "
          f"sources={projected} heads={heads} layers={layers} baseline_ms={baseline:.6f} candidate_ms={candidate:.6f} "
          f"speedup={baseline / candidate:.4f}", flush=True)


def compare_projections(libraries, batch):
    pointer = ctypes.c_void_p
    join = ctypes.CDLL("libcudart.so.12").cudaGraphAddEmptyNode
    join.argtypes = [pointer, pointer, pointer, ctypes.c_size_t]
    layers = 40
    rows = (512, 1280)
    inputs = torch.randn(layers, batch, 5120, device="cuda").bfloat16().float()
    weights = [torch.randint(0, 255, (layers, size, 5120), device="cuda", dtype=torch.uint8) for size in rows]
    for weight in weights:
        weight[weight == 127] = 126
    scales = [torch.randint(114, 122, (layers, size // 32, 160), device="cuda", dtype=torch.uint8) for size in rows]
    outputs = [torch.empty(2, layers, batch, size, device="cuda") for size in rows]

    def build(index, graph):
        project = libraries[index].append_grouped
        project.argtypes = [pointer] * 5 + [ctypes.c_int] * 7
        chain = (pointer * 2)(graph, None)
        for layer in range(layers):
            start = chain[1]
            for matrix, size in enumerate(rows):
                if matrix and index:
                    key = chain[1]
                    chain[1] = start
                assert project(chain, weights[matrix][layer].data_ptr(), scales[matrix][layer].data_ptr(),
                               inputs[layer].data_ptr(), outputs[matrix][index, layer].data_ptr(),
                               size, 5120, 1, batch, 1, 0, 0) == 0
            if index:
                dependencies = (pointer * 2)(key, chain[1])
                done = pointer()
                assert join(ctypes.byref(done), graph, dependencies, 2) == 0
                chain[1] = done.value

    with paired_replay(build) as (graphs, (before, after)):
        for _ in range(2):
            inputs.neg_()
            for output in outputs:
                output.fill_(torch.nan)
            for replay in graphs:
                replay()
            assert all(output.isfinite().all() and torch.equal(*output.view(torch.int32)) for output in outputs)
    print(f"workload=projection batch={batch} layers={layers} baseline_ms={before:.6f} "
          f"candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare_activation(libraries, batch, channels):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    inputs = torch.randn(32, batch, channels, device="cuda")
    outputs = torch.empty(2, *inputs.shape, device="cuda")

    def build(index, graph):
        library = libraries[index]
        quantize = kernel(library, "quantize_vector", 2, 1)
        with recording(library, graph):
            for source, result in zip(inputs, outputs[index]):
                quantize(source, result, batch * channels)

    with paired_replay(build) as (graphs, (before, after)):
        for _ in range(2):
            inputs.neg_()
            outputs.fill_(torch.nan)
            for replay in graphs:
                replay()
            assert outputs.isfinite().all() and torch.equal(*outputs.view(torch.int32))
    print(f"workload=activation batch={batch} channels={channels} baseline_ms={before:.6f} "
          f"candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare_normalization(libraries, batch, channels, ordered):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    values = torch.empty(2, 32, batch, channels, device="cuda")
    original = torch.randn_like(values[0]).bfloat16().float()
    original[0, 0].zero_()
    gain = torch.randn(channels, device="cuda")

    def prepare():
        values.copy_(original)

    def build(index, graph):
        library = libraries[index]
        normalize = kernel(library, "normalize_projection", 2, 2)
        with recording(library, graph):
            library.set_reduction_order(ordered)
            for row in values[index]:
                normalize(row, gain, batch, channels)

    with paired_replay(build, prepare) as (graphs, (before, after)):
        for _ in range(2):
            original.neg_()
            prepare()
            for replay in graphs:
                replay()
            assert values.isfinite().all() and torch.equal(*values.view(torch.int32))
    print(f"workload=normalization batch={batch} channels={channels} ordered={ordered} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inputs", action="store_true")
    modes.add_argument("--projections", action="store_true")
    modes.add_argument("--draft", action="store_true")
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
    if arguments.projections:
        assert arguments.devices == 1
        for count in (1, 2, 8, 16, 32, 64, 160):
            compare_projections(libraries, count)
            for channels in (1280, 5120, 6144, 8192):
                compare_activation(libraries, count, channels)
            for channels in (512, 1280, 5120):
                for ordered in (0, 1):
                    compare_normalization(libraries, count, channels, ordered)
        raise SystemExit
    if arguments.inputs:
        assert arguments.devices == 1
        for ordered in (0, 1):
            for indexed in (False, True):
                for size in (1, 4, 8, 16, 32, 64):
                    compare_inputs(libraries, size, indexed, ordered)
        raise SystemExit
    angles = torch.randn(1048581, 32, device="cuda")
    rotations = torch.stack((angles.sin(), angles.cos()), -1)
    if arguments.draft:
        assert arguments.devices == 1
        for requests in (1, 8, 32):
            for length in (30, 133):
                for sources in (requests + 1, requests * 5):
                    compare(libraries, devices, rotations, [length] * (requests * 5), 1, "draft", sources)
                compare(libraries, devices, rotations, [length] * requests, 1, "draft", requests)
        raise SystemExit
    for mode in (0, 1):
        for start in range(1, 641, 32):
            compare(libraries, devices, rotations, range(start, start + 32), mode, "boundary")
    for count in (1, 2, 4, 8, 16, 32, 64):
        for length in (32, 128, 640):
            compare(libraries, devices, rotations, [length] * count, int(count >= 4), "decode")
    compare(libraries, devices, rotations, [640] * 32, 1, "prefill")
    compare(libraries, devices, rotations, [640, *range(98, 129)], 1, "mixed")
