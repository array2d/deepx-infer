from kernel_library import indexed_library, kernel_library, layout
import argparse
import ctypes
from pathlib import Path
from statistics import median

import torch

from cuda_graph import paired_replay


history_lengths = ((100, 100), (100, 150), (100, 200), (128, 128), (128, 628), (128, 640))


def compare(libraries, devices, rotations, lengths, grouped, workload, sources=None, window=None, candidate_heads=None):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    control = 8 if grouped else 1
    groups = (control, candidate_heads or control)
    draft = workload == "draft"
    locality = workload in ("locality", "matrix_locality", "matrix_local")
    primary = workload in ("primary_execution", "matrix_primary_execution")
    matrix = workload == "matrix"
    uses_matrix = workload.startswith("matrix")
    batch = len(lengths)
    heads = 64 if draft else 8
    layers = 1 if draft else 8
    projected = sources if draft else batch

    def cache_rows(device):
        generator = torch.Generator(device=device).manual_seed(9261) if window is not None or locality else None
        return torch.randn(layers, batch, 640, 512, device=device, generator=generator, dtype=torch.bfloat16)

    rows = cache_rows(0)
    history = torch.zeros(layers, batch, 641, device="cuda", dtype=torch.int64)
    history[:, :, 0] = torch.tensor(lengths, device="cuda")
    histories = [history, history]
    if window is not None:
        placements = [cache_rows(device) for device in devices]
        histories[1] = torch.empty_like(history)
        if workload == "sharing":
            histories[0] = histories[1]
        shifts = torch.tensor([cache.data_ptr() - rows.data_ptr() for cache in placements], device="cuda")
        shifts = shifts[torch.arange(batch, device="cuda") % len(devices)]
        offsets = torch.rand(batch, 640, device="cuda").argsort(dim=1)
        offsets += torch.arange(batch, device="cuda")[:, None] * 640
    else:
        offsets = torch.randperm(batch * 640, device="cuda").view(batch, 640)
    if locality:
        replicas = [rows, *(cache_rows(device) for device in devices[1:])]
        local_addresses = torch.empty((len(devices), *history.shape), device="cuda", dtype=torch.int64)
    if workload == "prefill" or locality or matrix or primary:
        offsets[:, :128] = torch.arange(batch, device="cuda")[:, None] + torch.arange(128, device="cuda")

    def set_history(indices):
        for pointers, cache in zip(history, rows):
            pointers[:, 1:] = cache.data_ptr() + indices * 512 * cache.element_size()
            pointers[:, 1:].masked_fill_(torch.arange(640, device="cuda") >= pointers[:, :1], 0)

        if locality:
            for addresses, replica in zip(local_addresses, replicas):
                addresses[:, :, 0] = history[:, :, 0]
                pointers = history[:, :, 1:]
                torch.add(pointers, replica.data_ptr() - rows.data_ptr(), out=addresses[:, :, 1:])
                addresses[:, :, 1:].masked_fill_(pointers == 0, 0)

        if window is not None:
            columns = torch.arange(641, device="cuda")
            compressed = (columns > window) & (columns <= history[:, :, :1])
            torch.add(history, compressed * shifts[:, None], out=histories[1])

    set_history(offsets)
    positions = torch.zeros(batch, 2, dtype=torch.int64, pin_memory=True)
    positions[:, 1] = torch.arange(batch) + max(lengths)
    if draft:
        positions = positions.cuda()
        positions[:, 1] += 4
    sinks = torch.linspace(-10, 10, len(devices) * heads, device="cuda").view(-1, heads)
    original = [torch.randn(layers, projected, heads, 512, device=device).bfloat16().float() for device in devices]
    queries = [torch.empty_like(tensor) for tensor in original]
    results = [torch.empty(2, layers, batch, heads, 512, device=device) for device in devices]
    for device in devices:
        torch.cuda.synchronize(device)

    def prepare():
        for device in devices:
            queries[device].copy_(original[device])
        for device in devices[1:]:
            torch.cuda.synchronize(device)

    def build(index, graph):
        library = libraries[index]
        if draft:
            attend = kernel(library, "project_draft_attention", 6, 2)
            with recording(library, graph):
                attend(queries[0], history, sinks, rotations, positions, results[0][index], batch, projected)
            return
        if uses_matrix:
            assert library.set_attention_matrices(0, index if matrix else 1) == 0
        append = library.append_history_attention
        append.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4
        for device in devices:
            with torch.cuda.device(0 if primary and index else device):
                chain = (ctypes.c_void_p * 2)(graph, None)
                sink = sinks[device].data_ptr()
                for layer in range(layers):
                    query = queries[device][layer].data_ptr()
                    table = local_addresses[device] if locality and (index or workload == "matrix_local") else histories[index]
                    addresses = table[layer].data_ptr()
                    result = results[device][index, layer].data_ptr()
                    assert append(chain, query, addresses, sink, rotations.data_ptr(), positions.data_ptr(),
                                  result, batch, heads, batch, groups[index]) == 0

    minimum_cosine = 1.0
    maximum_relative_error = 0.0
    with paired_replay(build, prepare) as (graphs, (baseline, candidate)):
        for changed in (False, True):
            if changed:
                previous = [output[0].clone() for output in results]
                rows.neg_()
                if locality:
                    for replica in replicas[1:]:
                        replica.neg_()
                if window is not None:
                    for cache in placements:
                        cache.neg_()
                history[:, :, 0] = (history[:, :, 0] + 1) // 2
                set_history(offsets.flip(1))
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
                assert torch.isfinite(output).all()
                if matrix:
                    for reference, actual in zip(*output):
                        difference = (reference - actual).norm() / reference.norm()
                        cosine = torch.nn.functional.cosine_similarity(reference.flatten(1), actual.flatten(1))
                        minimum_cosine = min(minimum_cosine, cosine.min().item())
                        maximum_relative_error = max(maximum_relative_error, difference.item())
                else:
                    assert torch.equal(*output.view(torch.int32)), (workload, batch, grouped, device)
                assert torch.equal(queries[device].view(torch.int32), original[device].view(torch.int32))
                if changed:
                    assert not torch.equal(output[0], previous[device])
    if uses_matrix:
        for library in libraries:
            assert library.set_attention_matrices(0, 0) == 0
    if matrix:
        print(f"minimum_cosine={minimum_cosine:.8f} maximum_relative_error={maximum_relative_error:.8f}", flush=True)
        assert minimum_cosine >= 0.9999 and maximum_relative_error <= 0.01
    print(f"workload={workload} devices={len(devices)} batch={batch} rows={max(lengths)} grouped={grouped} "
          f"sources={projected} heads={heads} layers={layers} heads_per_block={groups[1]} baseline_ms={baseline:.6f} candidate_ms={candidate:.6f} "
          f"speedup={baseline / candidate:.4f}", flush=True)
    return baseline, candidate


def compare_history_owners(library, devices, rotations, batch, owners, distributed=False, partitions=8, window_only=False):
    width = 64 // partitions
    ranks = [rank % len(devices) for rank in range(partitions)]
    queries = [torch.randn(batch, width, 512, device=device) for device in ranks]
    results = [torch.empty(2, batch, width, 512, device=device) for device in ranks]
    buffers = torch.tensor([[query[0, head].data_ptr(), output[1, 0, head].data_ptr()]
                            for query, output in zip(queries, results) for head in range(0, width, 8)],
                           dtype=torch.int64, device="cuda")
    sink = torch.linspace(-10, 10, 64, device="cuda")
    positions = torch.zeros(batch, 2, dtype=torch.int64, device="cuda")
    positions[:, 1] = torch.arange(batch, device="cuda") + 640
    history = torch.zeros(batch, 641, dtype=torch.int64, device="cuda")
    rows = (batch + owners - 1) // owners
    windows = [torch.randn(rows + 127, 512, device=device, dtype=torch.bfloat16) for device in ranks[:owners]]
    if not window_only:
        keys = [torch.randn(rows, 512, 512, device=device, dtype=torch.bfloat16) for device in ranks[:owners]]
        locations = torch.tensor([key.data_ptr() for key in keys], device="cuda")
    samples = torch.zeros(partitions, batch + 1, dtype=torch.int32, pin_memory=True)

    def assign(shift):
        samples[:, 0] = 0
        columns = torch.arange(512, device="cuda")
        for row in range(batch):
            slot, rank = divmod(row, owners)
            owner = (rank + shift) % owners
            samples[owner, 0] += 1
            samples[owner, samples[owner, 0].item()] = row
            window = windows[0 if distributed else owner]
            history[row, 1:129] = window.data_ptr() + (slot + columns[:128]) * 1024
            if window_only:
                history[row, 0] = 1 + row % 128 if shift else 128
                continue
            count = 512 if not shift else (row * 79 + 1) % 513
            history[row, 0] = 128 + count
            indices = (columns * 71 + shift) % 512
            base = locations[indices * owners // 512] if distributed else locations[owner]
            history[row, 129:] = base + (slot * 512 + indices) * 1024
        for device in devices:
            torch.cuda.synchronize(device)

    def build(index, graph):
        for rank, device in enumerate(ranks):
            with torch.cuda.device(device):
                chain = (ctypes.c_void_p * 2)(graph, None)
                if index:
                    append = library.append_owned_history_attention
                    append.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2
                    assert append(chain, buffers.data_ptr(), history.data_ptr(), positions.data_ptr(), rotations.data_ptr(),
                                  samples[rank].data_ptr(), sink.data_ptr(), batch, width) == 0
                else:
                    append = library.append_history_attention
                    append.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4
                    assert append(chain, queries[rank].data_ptr(), history.data_ptr(), sink[rank * width:].data_ptr(),
                                  rotations.data_ptr(), positions.data_ptr(), results[rank][0].data_ptr(), batch, width, batch, 8) == 0

    assign(0)
    assert library.set_attention_matrices(0, 1) == 0
    with paired_replay(build) as (graphs, (baseline, candidate)):
        for shift in (0, 1):
            for result in results:
                result.fill_(torch.nan)
            assign(shift)
            for replay in graphs:
                replay()
                torch.cuda.synchronize()
            for result in results:
                assert torch.isfinite(result).all()
                assert torch.equal(*result.view(torch.int32)), (batch, owners, shift, distributed, partitions)
    assert library.set_attention_matrices(0, 0) == 0
    print(f"workload=matrix_owners window_only={int(window_only)} devices={len(devices)} batch={batch} owners={owners} distributed={int(distributed)} partitions={partitions} "
          f"baseline_ms={baseline:.6f} candidate_ms={candidate:.6f} speedup={baseline / candidate:.4f}", flush=True)


def select_groups(libraries, devices, rotations, output):
    plan = []
    for batch in range(1, 9):
        control = 1 if batch < 4 else 8
        choices = {control: 1.0}
        for group in (1, 2, 4, 8):
            if group == control:
                continue
            rates = []
            for _ in range(3):
                timings = [compare(libraries, devices, rotations, [length] * batch, int(control == 8),
                                   "sharing", window=window, candidate_heads=group)
                           for window, length in history_lengths]
                costs = []
                for bucket in (timings[:3], timings[3:]):
                    before, after = [2 * window + 18 * half + 20 * full for window, half, full in zip(*bucket)]
                    costs.append(before / after)
                rates.append(costs)
            short, long = map(median, zip(*rates))
            print(f"sharing batch={batch} group={group} short_speedup={short:.6f} long_speedup={long:.6f}", flush=True)
            if short >= 0.98 and long >= 1.05:
                choices[group] = long
        plan.append(max(choices, key=choices.get))
    with output.open("x") as stream:
        print(*plan, sep=",", file=stream)
    print("heads_per_block_by_batch", plan, flush=True)


def compare_activation(libraries, batch, channels, engram=False):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    if engram:
        source = torch.randn(2, batch, channels, dtype=torch.bfloat16, pin_memory=True)
        inputs = [source.float().pin_memory(), source]
    else:
        inputs = [torch.randn(32, batch, channels, device="cuda")] * 2
    outputs = torch.empty(2, *inputs[0].shape, device="cuda")

    def build(index, graph):
        library = libraries[index]
        quantize = kernel(library, "quantize_engram" if index and engram else "quantize_vector", 2, 1)
        with recording(library, graph):
            for source, result in zip(inputs[index], outputs[index]):
                quantize(source, result, batch * channels)

    with paired_replay(build) as (graphs, (before, after)):
        for _ in range(2):
            inputs[0].neg_()
            if engram:
                inputs[1].neg_()
            outputs.fill_(torch.nan)
            for replay in graphs:
                replay()
            assert outputs.isfinite().all() and torch.equal(*outputs.view(torch.int32))
    print(f"workload=activation engram={int(engram)} batch={batch} channels={channels} baseline_ms={before:.6f} "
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


def compare_destinations(libraries, devices, batch, count, ordered):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    width = 8192 // count
    queries = torch.randn(batch, 1280, device="cuda")
    gain = torch.randn(1280, device="cuda")
    ranks = [devices[rank % len(devices)] for rank in range(count)]
    sources = [torch.randn(batch, width, device=device) for device in ranks]
    distributed = [torch.empty(2, batch, 1280, device=device) for device in ranks]
    gathered = [torch.empty(2, batch, 8192, device=device) for device in ranks]
    tables = torch.zeros(2, 2, 8, dtype=torch.int64, pin_memory=True)
    for index in range(2):
        for number, targets in enumerate((distributed, gathered)):
            tables[index, number, :count] = torch.tensor([rows[index].data_ptr() for rows in targets])

    def prepare():
        distributed[0][:] = queries

    def build(index, graph):
        library = libraries[index]
        distribute = kernel(library, ("distribute_queries", "distribute_attention_queries")[index], 3, 2)
        gather = getattr(library, ("append_gather", "append_attention_gather")[index])
        gather.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4
        with recording(library, graph):
            library.set_reduction_order(ordered)
            distribute(distributed[0][index], gain, tables[index, 0], batch, count)
        for rank, source in enumerate(sources):
            with torch.cuda.device(source.device):
                chain = (ctypes.c_void_p * 2)(graph, None)
                assert gather(chain, source.data_ptr(), tables[index, 1].data_ptr(), batch, count, rank, width) == 0

    for device in devices:
        torch.cuda.synchronize(device)
    with paired_replay(build, prepare) as (graphs, (before, after)):
        tables[1].zero_()
        for scale in (1., -1., 0.):
            queries.mul_(scale)
            for source in sources:
                source.mul_(scale)
            for values in distributed + gathered:
                values.fill_(torch.nan)
            for device in devices:
                torch.cuda.synchronize(device)
            prepare()
            for replay in graphs:
                replay()
            torch.cuda.synchronize()
            for values in distributed + gathered:
                assert torch.isfinite(values).all() and torch.equal(*values.view(torch.int32))
    print(f"workload=destinations devices={len(devices)} batch={batch} partitions={count} ordered={ordered} "
          f"baseline_ms={before:.6f} candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare_pair_projection(libraries, batch):
    from deepseek_indexer import kernel
    from deepseek_mixing import recording

    inputs = torch.randn(batch, 5120, device="cuda")
    weights = torch.randn(3, 2, 512, 5120, device="cuda")
    positions = torch.arange(batch, device="cuda") + 1_000_001
    records = torch.stack((torch.zeros_like(positions), positions), dim=1)
    outputs = torch.zeros(2, batch // 2 + 1, 2, 3, 2, 512, device="cuda")
    addresses = torch.tensor([[row.data_ptr() for row in pairs] for pairs in outputs], device="cuda")
    pairs = addresses[:, positions // 2 % addresses.shape[1]]

    def build(index, graph):
        project = kernel(libraries[index], "project_pair", 5, 2)
        with recording(libraries[index], graph):
            for source, (weight, gate) in enumerate(weights):
                project(inputs, weight, gate, pairs[index], records, batch, source)

    with paired_replay(build) as (graphs, (before, after)):
        assert torch.equal(*outputs.view(torch.int32)) and outputs[0].count_nonzero()
        inputs.neg_()
        outputs.zero_()
        for replay in graphs:
            replay()
        assert torch.equal(*outputs.view(torch.int32)) and outputs[0].count_nonzero()
    print(f"workload=pair_projection batch={batch} baseline_ms={before:.6f} "
          f"candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)


def compare_inputs(libraries, batch, indexed, ordered):
    from deepseek_indexer import kernel, rotate
    from deepseek_mixing import recording

    layers = 40
    limit = layout.context_tokens if indexed else 512
    page_count = layout.window_pages if indexed else 4
    page_rows = (40 if indexed else 44) * 128
    segment_rows = layout.segment_rows if indexed else 0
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
    tables = torch.zeros(2, layout.table_size, dtype=torch.int64, device="cuda")
    caches = torch.empty(2, window_rows + 4 * segment_rows, 512, dtype=torch.bfloat16, device="cuda")
    for index, cache in enumerate(caches):
        tables[index, :page_count] = torch.tensor([cache[i * page_rows].data_ptr() for i in range(page_count)], device="cuda")
        if indexed:
            for source in range(4):
                start = layout.window_pages + source * layout.segments
                tables[index, start:start + layout.segments] = cache[window_rows + source * segment_rows].data_ptr()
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
                    kernel(library, "normalize_compressed_projection", 4, 2)(
                        pairs, records[index], gains[slot], output, batch, slot)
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
            assert torch.equal(*compressed.view(torch.int32)), (batch, ordered, scale, "pool")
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
    modes.add_argument("--head-plan", type=Path)
    modes.add_argument("--inputs", action="store_true")
    modes.add_argument("--destinations", action="store_true")
    modes.add_argument("--projections", action="store_true")
    modes.add_argument("--placement", action="store_true")
    modes.add_argument("--matrix", action="store_true")
    modes.add_argument("--matrix-owners", action="store_true")
    modes.add_argument("--matrix-baseline", action="store_true")
    modes.add_argument("--history-execution", choices=("scalar", "matrix"))
    modes.add_argument("--history-locality", action="store_true")
    modes.add_argument("--draft", action="store_true")
    arguments = parser.parse_args()
    torch.manual_seed(9261)
    devices = range(arguments.devices)
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in devices:
        with torch.cuda.device(device):
            for peer in devices:
                if peer != device and (arguments.destinations or arguments.placement or arguments.matrix_owners or arguments.head_plan or not device or not peer):
                    assert torch.cuda.can_device_access_peer(device, peer)
                    assert runtime.cudaDeviceEnablePeerAccess(peer, 0) == 0
    baseline = indexed_library(arguments.baseline) if arguments.inputs else ctypes.CDLL(str(arguments.baseline.resolve()))
    libraries = [baseline, indexed_library(kernel_library())]
    if arguments.destinations:
        for count in (1, 2, 4, 8):
            for size in (1, 8, 32, 128, 256, 512, 1024):
                compare_destinations(libraries, devices, size, count, 0)
            compare_destinations(libraries, devices, 32, count, 1)
        raise SystemExit
    if arguments.projections:
        assert arguments.devices == 1
        for count in (1, 2, 4, 8, 9, 15, 16, 17, 32, 63, 128, 255, 512, 1024):
            compare_pair_projection(libraries, count)
        for count in (1, 8, 32, 128, 256, 512, 1024, 1920):
            compare_activation(libraries, count, 6144, engram=True)
        for count in (1, 2, 8, 16, 32, 64, 160):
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
    angles = torch.randn(layout.rotation_rows, 32, device="cuda")
    rotations = torch.stack((angles.sin(), angles.cos()), -1)
    if arguments.matrix or arguments.matrix_baseline or arguments.matrix_owners or arguments.history_execution == "matrix":
        assert arguments.baseline.samefile(kernel_library()) == (not arguments.matrix_baseline)
        for device in devices:
            with torch.cuda.device(device):
                for library in libraries[int(arguments.matrix):]:
                    assert library.prepare_history_matrix() == 0
    if arguments.matrix_owners:
        for count in (3, 17, 128, 256, 512, 1024):
            for owners in (1, 2, 8):
                compare_history_owners(libraries[1], devices, rotations, count, owners)
                if count in (128, 1024):
                    compare_history_owners(libraries[1], devices, rotations, count, owners, window_only=True)
            compare_history_owners(libraries[1], devices, rotations, count, 8, distributed=True)
        for partitions in (2, 4):
            compare_history_owners(libraries[1], devices, rotations, 129, partitions, distributed=True, partitions=partitions)
        raise SystemExit
    if arguments.history_execution:
        assert arguments.baseline.samefile(kernel_library())
        comparison = "matrix_primary_execution" if arguments.history_execution == "matrix" else "primary_execution"
        for count in (32, 128, 256, 512, 1024):
            for length in (128, 640):
                compare(libraries, devices, rotations, [length] * count, 1, comparison)
        raise SystemExit
    if arguments.matrix or arguments.matrix_baseline:
        comparison = "matrix" if arguments.matrix else "matrix_primary"
        boundary = [1, 2, 31, 32, 33, 63, 64, 65, 127, 129, 511, 639, 640]
        compare(libraries, devices, rotations, boundary, 1, comparison)
        for count in (1, 32, 128, 256, 512, 1024):
            for length in (128, 640):
                compare(libraries, devices, rotations, [length] * count, int(arguments.matrix_baseline or count >= 4), comparison, candidate_heads=8)
        comparison = "matrix_locality" if arguments.matrix else "matrix_local"
        for count in (128, 256, 512, 1024):
            for length in (128, 640):
                compare(libraries, devices, rotations, [length] * count, 1, comparison)
        raise SystemExit
    if arguments.head_plan:
        assert arguments.baseline.samefile(kernel_library())
        select_groups(libraries, devices, rotations, arguments.head_plan)
        raise SystemExit
    if arguments.history_locality:
        assert arguments.baseline.samefile(kernel_library())
        for count in (1, 32, 128, 256, 512):
            for length in (128, 640):
                compare(libraries, devices, rotations, [length] * count, int(count >= 4), "locality")
        raise SystemExit
    if arguments.placement:
        assert arguments.baseline.samefile(kernel_library())
        for count in (1, 8, 32):
            for window, length in history_lengths:
                compare(libraries, devices, rotations, [length] * count, int(count >= 4), "placement", window=window)
        raise SystemExit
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
        for length in (32, 100, 128, 150, 200, 628, 640):
            compare(libraries, devices, rotations, [length] * count, int(count >= 4), "decode")
    for count in (32, 127, 128, 129, 256, 512, 1024):
        for length in (128, 640):
            compare(libraries, devices, rotations, [length] * count, 1, "prefill")
    compare(libraries, devices, rotations, range(1, 641), 1, "mixed")
    compare(libraries, devices, rotations, [640, *range(98, 129)], 1, "mixed")
