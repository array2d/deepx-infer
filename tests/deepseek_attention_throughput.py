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


def compare_rotation(libraries, batch, heads):
    layers = 40 if heads == 8 else 3
    angles = torch.randn(batch, 32, device="cuda")
    rotations = torch.stack((angles.sin(), angles.cos()), dim=-1)
    records = torch.zeros(batch, 2, device="cuda", dtype=torch.int64)
    records[:, 1] = torch.randperm(batch, device="cuda")
    source = torch.randn(layers, batch, heads, 512, device="cuda").bfloat16().float()
    inputs = torch.empty_like(source)
    outputs = torch.empty(2, *source.shape, device="cuda")
    rotate = libraries[0].append_rotation
    rotate.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float]
    quantize = libraries[0].append_quantization
    quantize.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    fused = libraries[1].append_attention_output
    fused.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2

    def build(index, graph):
        chain = (ctypes.c_void_p * 2)(graph, None)
        for layer in range(layers):
            if index:
                assert fused(chain, inputs[layer].data_ptr(), rotations.data_ptr(), records.data_ptr(),
                             outputs[1, layer].data_ptr(), batch, heads) == 0
            else:
                assert rotate(chain, inputs[layer].data_ptr(), rotations.data_ptr(), records.data_ptr(),
                              batch, heads, -1.) == 0
                assert quantize(chain, inputs[layer].data_ptr(), outputs[0, layer].data_ptr(), batch * heads * 512) == 0

    def prepare():
        inputs.copy_(source)

    with paired_replay(build, prepare) as (graphs, (before, after)):
        for scale in [1., 0., 0.00001, 100., 0.5]:
            source.normal_().mul_(scale)
            for replay in graphs:
                prepare()
                replay()
            assert torch.isfinite(outputs).all() and torch.equal(*outputs.view(torch.int32)), (batch, heads, scale)
    print(f"workload=rotation devices=1 batch={batch} heads={heads} layers={layers} separate_ms={before:.6f} fused_ms={after:.6f} "
          f"speedup={before / after:.4f}", flush=True)


def compare_inputs(libraries, devices, batch, indexed, ordered):
    from deepseek_mixing import recording

    layers = 40
    limit = 1048576 if indexed else 512
    page_count = 2 if indexed else 4
    pages = torch.empty(page_count, 40 if indexed else 44, 128, 512, device="cuda")
    table = torch.zeros(258, dtype=torch.int64, device="cuda")
    table[:page_count] = torch.tensor([page.data_ptr() for page in pages], device="cuda")
    selected = torch.arange(512, dtype=torch.int32, device="cuda").repeat(batch, 1) if indexed else None
    compressed = torch.randn(batch, 512, device="cuda")
    storage = torch.empty(32768, 512, device="cuda") if indexed else None
    if indexed:
        table[2:130] = storage.data_ptr()
    records = torch.empty(batch, 2, dtype=torch.int64, device="cuda")
    records[:, 0] = table.data_ptr()
    records[:, 1] = limit - batch + torch.randperm(batch, device="cuda")
    rotations = torch.empty(limit, 32, 2, device="cuda")
    angles = torch.randn(batch, 32, device="cuda")
    rotations[-batch:] = torch.stack((angles.sin(), angles.cos()), dim=-1)
    key_gain = torch.randn(layers, 512, device="cuda")
    query_gain = torch.randn(layers, 1280, device="cuda")
    sources = torch.empty(layers, batch, 1792, device="cuda")
    keys = torch.empty(layers, batch, 512, device="cuda")
    queries = torch.empty(layers, batch, 1280, device="cuda")
    output = torch.empty_like(queries)
    peers = [torch.empty_like(queries, device=device) for device in devices[1:]]
    destinations = torch.tensor([[buffer[layer].data_ptr() for buffer in [queries, *peers]]
                                 for layer in range(layers)], dtype=torch.int64, pin_memory=True)
    history = torch.empty(layers, batch, 641, device="cuda", dtype=torch.int64)
    original, candidate = libraries
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    original.normalize_projection.argtypes = [pointer, pointer, integer, integer]
    original.rotate_heads.argtypes = [pointer] * 3 + [integer, integer, ctypes.c_float, integer]
    original.append_quantization.argtypes = [pointer, pointer, pointer, integer]
    original.last_kernel.restype = pointer
    runtime = ctypes.CDLL("libcudart.so.12")
    original.cache_shared.argtypes = [pointer] * 5 + [integer] * 5
    candidate.distribute_queries.argtypes = [pointer] * 3 + [integer] * 2
    candidate.cache_attention_input.argtypes = [pointer] * 7 + [integer] * 5

    def build(index, graph):
        with recording(libraries[index], graph):
            libraries[index].set_reduction_order(ordered)
            source = 0
            for layer in range(layers):
                write = layer in (2, 8, 14, 20)
                if write:
                    source = max(40, source + 1)
                cache = (compressed.data_ptr(), history[layer].data_ptr(), selected.data_ptr() if indexed else None,
                         batch, layer, 2 if layer < 20 else 1, source, write)
                query = queries[layer].data_ptr()
                key = keys[layer].data_ptr()
                if index:
                    assert candidate.distribute_queries(query, query_gain[layer].data_ptr(),
                                                        destinations[layer].data_ptr(), batch, len(devices)) == 0
                    assert candidate.cache_attention_input(records.data_ptr(), key, key_gain[layer].data_ptr(),
                                                           rotations.data_ptr(), *cache) == 0
                else:
                    assert original.normalize_projection(key, key_gain[layer].data_ptr(), batch, 512) == 0
                    assert original.rotate_heads(key, rotations.data_ptr(), records.data_ptr(), batch, 1, 1., 0) == 0
                    assert original.normalize_projection(query, query_gain[layer].data_ptr(), batch, 1280) == 0
                    assert original.cache_shared(records.data_ptr(), key, *cache) == 0
                    dependency = original.last_kernel()
                    finished = (pointer * len(devices))()
                    for rank, buffer in enumerate([output, *peers]):
                        with torch.cuda.device(buffer.device):
                            chain = (pointer * 2)(graph, dependency)
                            assert original.append_quantization(chain, query, buffer[layer].data_ptr(), batch * 1280) == 0
                            finished[rank] = chain[1]
                    previous = pointer(finished[0])
                    if len(devices) > 1:
                        assert runtime.cudaGraphAddEmptyNode(ctypes.byref(previous), graph, finished, ctypes.c_size_t(len(devices))) == 0
                    original.record_kernels(graph, previous)

    def prepare():
        keys.copy_(sources[:, :, :512])
        queries.copy_(sources[:, :, 512:])

    sources.normal_()
    with paired_replay(build, prepare) as (graphs, (before, after)):
        for scale in [1., 0., 1e-10, 100.]:
            sources.normal_().mul_(scale)
            records[:, 1] = records[:, 1].roll(1)
            for index, replay in enumerate(graphs):
                prepare()
                for peer in peers:
                    peer.fill_(torch.nan)
                    torch.cuda.synchronize(peer.device)
                pages.fill_(17)
                history.zero_()
                if indexed:
                    storage.fill_(17)
                replay()
                torch.cuda.synchronize()
                for peer in peers:
                    assert torch.equal(peer.view(torch.int32), output.to(peer.device).view(torch.int32))
                if not index:
                    reference = pages.clone(), history.clone(), storage.clone() if indexed else None
                else:
                    assert torch.equal(output.view(torch.int32), queries.view(torch.int32)), (batch, ordered, scale, "query")
                    assert torch.equal(pages.view(torch.int32), reference[0].view(torch.int32)), (batch, ordered, scale, "pages")
                    assert torch.equal(history, reference[1]), (batch, ordered, scale, "history")
                    if indexed:
                        assert torch.equal(storage.view(torch.int32), reference[2].view(torch.int32))
    print(f"workload=input devices={len(devices)} batch={batch} indexed={int(indexed)} ordered={ordered} layers={layers} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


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
        assert torch.cuda.can_device_access_peer(0, device)
        assert runtime.cudaDeviceEnablePeerAccess(device, 0) == 0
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
    for size in (1, 4, 8, 16, 32, 64):
        compare_rotation(libraries, size, 8)
    for size in (5, 20, 40, 80, 160):
        compare_rotation(libraries, size, 64)

    for ordered in (0, 1):
        for indexed in (False, True):
            for size in (1, 4, 8, 16, 32, 64):
                compare_inputs(libraries, devices, size, indexed, ordered)
