from kernel_library import indexed_library, kernel_library, layout
import argparse
import ctypes
from pathlib import Path

import torch

from cuda_graph import paired_replay
from deepseek_indexer import kernel, quantize


def compare_inputs(libraries, rotations, batch, ordered):
    from deepseek_mixing import recording

    gains = torch.randn(4, 128, device="cuda").bfloat16().float()
    packed = torch.empty(2, 4, 2, layout.segment_rows, 68, dtype=torch.uint8, device="cuda")
    tables = torch.zeros(2, layout.table_size, dtype=torch.int64, device="cuda")
    records = torch.empty(2, batch, 2, dtype=torch.int64, pin_memory=True)
    for index, table in enumerate(tables):
        records[index, :, 0] = table.data_ptr()
        for source in range(4):
            pages = [page.data_ptr() for page in packed[index, source]]
            start = layout.index_offset + source * layout.segments
            table[start:start + layout.segments] = torch.tensor(pages * (layout.segments // 2))
    original = (torch.randn(4, batch, 128, device="cuda"), torch.randn(8, batch, 32, 128, device="cuda"),
                torch.randn(8, batch, 32, device="cuda"))
    keys, queries, weights = (torch.empty(2, *tensor.shape, device="cuda") for tensor in original)

    def prepare():
        for data, reference in zip((keys, queries, weights), original, strict=True):
            data.copy_(reference)
        packed.fill_(255)

    def build(index, graph):
        library = libraries[index]
        store = kernel(library, "store_index_keys", 4, 2)
        encode = kernel(library, "prepare_index_queries", 4, 1)
        with recording(library, graph):
            library.set_reduction_order(ordered)
            for layer in range(8):
                if layer < 4:
                    store(keys[index, layer], gains[layer], rotations, records[index], batch, layer)
                encode(queries[index, layer], weights[index, layer], rotations, records[index], batch)

    positions = torch.arange(batch)
    records[:, :, 1] = positions + layout.context_tokens - batch
    with paired_replay(build, prepare) as (graphs, (before, after)):
        for start in (layout.context_tokens - batch, 655360 - batch // 2, 65536 - batch // 2, 32768 - batch // 2, 0, 1):
            records[:, :, 1] = positions + start
            prepare()
            for replay in graphs:
                replay()
            assert torch.equal(*packed) and all(torch.equal(tensor, original[0]) for tensor in keys)
            for data in (queries, weights):
                assert torch.equal(*data.view(torch.int32)), (batch, ordered, start)
            for tensor in original:
                tensor.neg_()
    print(f"index inputs batch={batch} ordered={ordered} baseline_ms={before:.6f} candidate_ms={after:.6f} "
          f"speedup={before / after:.4f}", flush=True)


def segment_owner(source, number, devices):
    group = number if source == 3 else number * 2
    return (group // 2 * 5 + source + group % 2) % devices


def scan_segments(library, graph, devices, previous, records, queries, weights, scores, candidates,
                  batch, ratio, source, length):
    count = (length // ratio + layout.segment_rows - 1) // layout.segment_rows
    dependencies = (ctypes.c_void_p * count)()
    append = library.append_index_segment
    append.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
    for number in range(count):
        reader = segment_owner(source, number, devices) if number else 0
        with torch.cuda.device(reader):
            chain = (ctypes.c_void_p * 2)(graph, previous)
            assert append(chain, records.data_ptr(), queries.data_ptr(), weights.data_ptr(),
                          scores.data_ptr(), candidates.data_ptr(), batch, ratio, source, number) == 0
            dependencies[number] = chain[1]
    return dependencies


def verify_cancellation(library):
    keys = torch.zeros(513, 128, device="cuda")
    keys[:, [1, 33, 65, 97]] = 0.5
    keys[:, 40] = 1.0
    keys[0, [0, 64]] = 16384.0
    keys[0, 40] = 0.125
    keys[-1, 40] = 0.0625
    packed = quantize(keys)[1]
    table = torch.zeros(layout.table_size, dtype=torch.int64, device="cuda")
    table[layout.index_offset + 3 * layout.segments] = packed.data_ptr()
    query = torch.zeros(32, 128, device="cuda")
    query[0, 0], query[0, 40], query[0, 64] = 256, 1, -256
    weights = torch.ones(32, device="cuda")
    records = torch.tensor([table.data_ptr(), 512], dtype=torch.int64, device="cuda")
    scores = torch.full((520,), torch.nan, device="cuda")
    candidates = torch.full((2048,), -1, dtype=torch.int32, device="cuda")
    selected = torch.full((512,), -1, dtype=torch.int32, device="cuda")
    select = kernel(library, "select_index_history", 6, 5)
    for matrix in (0, 1):
        assert library.set_attention_matrices(matrix, 0) == 0
        scores.fill_(torch.nan)
        selected.fill_(-1)
        select(records, query, weights, scores, candidates, selected, 1, 1, 3, 1, 513)
        assert torch.equal(scores[:513], keys[:, 40])
        assert torch.equal(selected, torch.arange(512, device="cuda"))
        assert scores[513:].isnan().all()


def compare(libraries, table, lengths, baseline_stride, rescore=False, devices=0, matrix=()):
    batch = len(lengths)
    length = max(lengths)
    records = torch.tensor([[table.data_ptr(), size - 1] for size in lengths], dtype=torch.int64, pin_memory=True)
    queries = quantize(torch.randn(8, batch, 32, 128, device="cuda"))[0]
    weights = torch.randn(8, batch, 32, device="cuda").bfloat16().float() / 64
    stride = libraries[1].index_score_stride(length)
    reference = baseline_stride or libraries[0].index_score_stride(length)
    scores = [torch.zeros(batch, width, device="cuda") for width in (reference, stride)]

    def verify_scores():
        assert torch.equal(scores[0][:, :stride].view(torch.int32), scores[1].view(torch.int32))
        assert not scores[0][:, stride:].count_nonzero()

    candidates = torch.full((2, 4, batch, 2048), -1, device="cuda", dtype=torch.int32)
    selected = torch.full((2, 8, batch, 512), -1, device="cuda", dtype=torch.int32)
    calls = [[], []]
    for layer, source in enumerate((0, 1, 2, 3, 3, 3, 3, 3)):
        for index, library in enumerate(libraries):
            select = kernel(library, "select_index_history", 6, 5)
            arguments = (records, queries[layer], weights[layer], scores[index], candidates[index, source],
                         selected[index, layer], batch, 1 if source == 3 else 2, source, int(layer < 4), length)
            if matrix:
                assert library.set_attention_matrices(matrix[index], 0) == 0
            select(*arguments)
            if rescore:
                arguments = (*arguments[:-2], 0, length)
            calls[index].append(arguments)
        verify_scores()
        for data in (candidates, selected[:, layer]):
            assert torch.equal(*data.view(torch.int32)), (length, batch, layer, data.shape, (data[0] != data[1]).sum().item())

    expected = selected[0].clone()
    selected.fill_(-1)
    if not rescore:
        candidates.fill_(-1)
    for score in scores:
        score.zero_()

    def build(index, graph):
        from deepseek_mixing import recording

        library = libraries[index]
        library.last_kernel.restype = ctypes.c_void_p
        select = kernel(library, "select_index_history", 6, 5)
        choose = kernel(library, "select_index_groups", 4, 4)
        with recording(library, graph):
            if matrix:
                assert library.set_attention_matrices(matrix[index], 0) == 0
            for arguments in calls[index]:
                ratio, source, write_candidates, extent = arguments[-4:]
                if devices and write_candidates and extent // ratio > layout.segment_rows:
                    dependencies = scan_segments(library, graph, devices, library.last_kernel(),
                                                 *arguments[:5], batch, ratio, source, extent)
                    barrier = ctypes.c_void_p()
                    assert runtime.cudaGraphAddEmptyNode(ctypes.byref(barrier), graph, dependencies,
                                                         ctypes.c_size_t(len(dependencies))) == 0
                    library.record_kernels(graph, barrier)
                    choose(records, scores[index], candidates[index, source], arguments[5], batch, ratio, source, 1)
                    arguments = (*arguments[:-2], 0, extent)
                select(*arguments)

    runtime = ctypes.CDLL("libcudart.so.12")
    with paired_replay(build) as (graphs, (before, after)):
        for actual in selected:
            assert torch.equal(actual, expected), (length, batch, "graph replay")
        if not rescore:
            records[:, 1] -= 1
        weights.neg_()
        selected.fill_(-1)
        for replay in graphs:
            replay()
        verify_scores()
        for name, data in (("candidates", candidates), ("selected", selected)):
            if not torch.equal(*data.view(torch.int32)):
                difference = data[0] != data[1]
                changed = difference.any(dim=-1)
                missing = sum((~torch.isin(actual, expected)).sum().item()
                              for expected, actual in zip(data[0][changed], data[1][changed]))
                raise AssertionError((length, batch, "new inputs", name, changed.sum().item(), missing))
        assert not torch.equal(selected[0], expected)
    prefix = f"segmented_layers devices={devices} " if devices else ""
    print(f"{prefix}context={length} minimum={min(lengths)} batch={batch} baseline_ms={before:.4f} candidate_ms={after:.4f} "
          f"speedup={before / after:.3f} selected_rows={selected[0].numel()}", flush=True)


def compare_segments(libraries, devices, matrix=()):
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in range(1, devices):
        for reader, owner in ((device, 0), (0, device)):
            with torch.cuda.device(reader):
                assert torch.cuda.can_device_access_peer(reader, owner)
                assert runtime.cudaDeviceEnablePeerAccess(owner, 0) == 0
    history = []
    for source in range(4):
        for number in range(layout.segments):
            owner = segment_owner(source, number, devices)
            keys = torch.randint(0, 256, (layout.segment_rows, 68), device=owner, dtype=torch.uint8)
            keys[:, 64:].random_(110, 136)
            history.append(keys)
    table = torch.zeros(layout.table_size, device="cuda", dtype=torch.int64)

    def publish():
        for device in range(devices):
            torch.cuda.synchronize(device)
        table[layout.index_offset:] = torch.tensor([keys.data_ptr() for keys in history], device="cuda")

    publish()
    if matrix:
        print("wide scales", flush=True)

    def measure(length, batch):
        records = torch.tensor([[table.data_ptr(), length - 1 - row] for row in range(batch)],
                               pin_memory=True, dtype=torch.int64)
        queries = quantize(torch.randn(batch, 32, 128, device="cuda"))[0]
        weights = torch.randn(batch, 32, device="cuda").bfloat16().float() / 64
        scores = torch.zeros(2, batch, layout.score_rows, device="cuda")
        candidates = torch.full((batch, 2048), -1, device="cuda", dtype=torch.int32)

        def build(index, graph):
            if matrix:
                assert libraries[index].set_attention_matrices(matrix[index], 0) == 0
            scan_segments(libraries[index], graph, devices, None, records, queries, weights, scores[index],
                          candidates, batch, 1, 3, length)

        with paired_replay(build) as (graphs, (before, after)):
            for change in (False, True):
                if change:
                    records[:, 1] -= 17
                    queries.neg_()
                scores.fill_(torch.nan)
                for replay in graphs:
                    replay()
                assert torch.equal(*scores.view(torch.int32)), (length, batch, change)
                written = torch.arange(layout.score_rows, device="cuda") * 8 <= records[:, 1:].cuda()
                assert torch.equal(~scores[0].isnan(), written), (length, batch, change)
        print(f"segments devices={devices} context={length} batch={batch} baseline_ms={before:.6f} "
              f"candidate_ms={after:.6f} speedup={before / after:.4f}", flush=True)

    for count in (1, 3, 8, 32, 64):
        for length in (32769, 100_000, 1_000_000):
            measure(length, count)
    for count in (1, 32, 64):
        for length in (100_000, 1_000_000):
            compare(libraries, table, range(length - count + 1, length + 1), None, devices=devices, matrix=matrix)
    if matrix:
        def prefill():
            for count in (1, 32, 128, 256, 512, 1024):
                compare(libraries, table, range(10_001 - count, 10_001), None, matrix=matrix)

        prefill()
        print("quantized normal inputs", flush=True)
        for number, previous in enumerate(history):
            with torch.cuda.device(previous.device):
                values = torch.randn(layout.segment_rows, 128, device="cuda")
                history[number] = quantize(values)[1]
        publish()
        prefill()
        for count in (1, 32, 64):
            for length in (100_000, 1_000_000):
                measure(length, count)
                compare(libraries, table, range(length - count + 1, length + 1), None, devices=devices, matrix=matrix)
        print("mixed scales", flush=True)
        keys = history[3 * layout.segments]
        keys[512:1024, 64] = 115
        keys[512:1024, 67] = 135
        torch.cuda.synchronize(keys.device)
        compare(libraries, table, range(1409, 1537), None, matrix=matrix)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--baseline-full-scores", dest="baseline_score_stride", action="store_const", const=layout.score_rows)
    matrices = parser.add_mutually_exclusive_group()
    matrices.add_argument("--matrix", action="store_const", const=(0, 1))
    matrices.add_argument("--matrix-baseline", dest="matrix", action="store_const", const=(1, 1))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rescore", action="store_true")
    modes.add_argument("--inputs", action="store_true")
    modes.add_argument("--segments", type=int, choices=(1, 8))
    arguments = parser.parse_args()
    torch.manual_seed(33451)
    libraries = [indexed_library(path) for path in (arguments.baseline, kernel_library())]
    if arguments.matrix:
        from deepseek_attention import verify_index
        from deepseek_indexer import segments

        assert arguments.segments and arguments.baseline.samefile(kernel_library()) == (arguments.matrix[0] == 0)
        verify_cancellation(libraries[1])
        verify_index(libraries[1])
        segments(libraries[1])
        assert libraries[1].set_attention_matrices(0, 0) == 0
        torch.manual_seed(33451)
    if arguments.segments:
        compare_segments(libraries, arguments.segments, arguments.matrix)
        raise SystemExit
    if arguments.inputs:
        rotations = torch.randn(layout.context_tokens, 32, 2, device="cuda")
        for ordered in (0, 1):
            for count in (1, 8, 32, 64, 160):
                compare_inputs(libraries, rotations, count, ordered)
        raise SystemExit
    packed = torch.randint(0, 256, (4, layout.context_tokens, 68), dtype=torch.uint8, device="cuda")
    packed[:, :, 64:].random_(110, 136)
    addresses = [segment.data_ptr() for segment in packed.flatten(0, 1).split(layout.segment_rows)]
    table = torch.tensor([0] * layout.index_offset + addresses, device="cuda", dtype=torch.int64)
    if arguments.rescore:
        for context in (65_536, 100_000, 1_000_000):
            for count in (32, 33, 128, 256, 512):
                compare(libraries, table, range(context - count + 1, context + 1), arguments.baseline_score_stride, True)
        raise SystemExit
    for count in (256, 512, 1024):
        compare(libraries, table, [1000] * count, arguments.baseline_score_stride)
    for count in (1, 8, 32):
        for context in (1_000, 4096, 10_000, 65536, 100_000, 131072, 262144, 524288, 655360, 1_000_000, layout.context_tokens):
            compare(libraries, table, range(context - count + 1, context + 1), arguments.baseline_score_stride)
    for context in (65_536, 100_000, 1_000_000):
        compare(libraries, table, range(context - 63, context + 1), arguments.baseline_score_stride)
    compare(libraries, table, [layout.context_tokens, *range(8192, 8223)], arguments.baseline_score_stride)
