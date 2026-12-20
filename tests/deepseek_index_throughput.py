from kernel_library import kernel_library
import argparse
import ctypes
from functools import partial
from pathlib import Path

import torch

from cuda_graph import paired_replay
from deepseek_indexer import kernel, quantize


def compare(libraries, table, lengths):
    batch = len(lengths)
    length = max(lengths)
    records = torch.tensor([[table.data_ptr(), size - 1] for size in lengths], dtype=torch.int64, pin_memory=True)
    queries = quantize(torch.randn(8, batch, 32, 128, device="cuda"))[0]
    weights = torch.randn(8, batch, 32, device="cuda").bfloat16().float() / 64
    scores = torch.zeros(2, batch, 131072, device="cuda")
    candidates = torch.full((2, batch, 2048), -1, device="cuda", dtype=torch.int32)
    selected = torch.full((2, 8, batch, 512), -1, device="cuda", dtype=torch.int32)
    calls = [[], []]
    for layer, source in enumerate((0, 1, 2, 3, 3, 3, 3, 3)):
        for index, library in enumerate(libraries):
            select = kernel(library, "select_index_history", 6, 5)
            arguments = (records, queries[layer], weights[layer], scores[index], candidates[index],
                         selected[index, layer], batch, 1 if source == 3 else 2, source, int(layer < 4), length)
            select(*arguments)
            calls[index].append(partial(select, *arguments))
        for data in (scores, candidates, selected[:, layer]):
            assert torch.equal(*data), (length, batch, layer, data.shape, (data[0] != data[1]).sum().item())

    expected = selected[0].clone()
    selected.fill_(-1)
    candidates.fill_(-1)
    scores.zero_()

    def build(index, graph):
        record = libraries[index].record_kernels
        record.restype = None
        record(graph, None)
        try:
            for invoke in calls[index]:
                invoke()
        finally:
            record(None, None)

    with paired_replay(build) as (graphs, (before, after)):
        for actual in selected:
            assert torch.equal(actual, expected), (length, batch, "graph replay")
        records[:, 1] -= 1
        weights.neg_()
        selected.fill_(-1)
        for replay in graphs:
            replay()
        assert torch.equal(*selected) and not torch.equal(selected[0], expected), (length, batch, "new inputs")
    print(f"context={length} minimum={min(lengths)} batch={batch} baseline_ms={before:.4f} candidate_ms={after:.4f} "
          f"speedup={before / after:.3f} selected_rows={selected[0].numel()}", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(33451)
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    packed = torch.randint(0, 256, (4, 1048576, 68), dtype=torch.uint8, device="cuda")
    packed[:, :, 64:].random_(110, 136)
    addresses = [segment.data_ptr() for segment in packed.flatten(0, 1).split(32768)]
    table = torch.tensor([0] * 130 + addresses, device="cuda", dtype=torch.int64)
    for count in (1, 32):
        for context in (4096, 65536, 131072, 262144, 524288, 1048576):
            compare(libraries, table, range(context - count + 1, context + 1))
    compare(libraries, table, [1048576, *range(8192, 8223)])
