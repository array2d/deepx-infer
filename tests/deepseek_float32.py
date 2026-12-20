import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from cuda_graph import paired_replay
from deepseek_float8 import measure
from deepseek_indexer import kernel
from deepseek_mixing import recording
from kernel_library import kernel_library


def compare_vocabulary(baseline, library, devices):
    runtime = ctypes.CDLL("libcudart.so.12")
    for device in range(1, devices):
        with torch.cuda.device(device):
            assert torch.cuda.can_device_access_peer(device, 0)
            assert runtime.cudaDeviceEnablePeerAccess(0, 0) == 0
    full = kernel(baseline, "project_vocabulary", 3, 1)
    partition = kernel(library, "project_vocabulary_partition", 3, 2)
    distribute = kernel(library, "distribute_vocabulary_input", 2, 1)
    rows = 129280
    columns = 5120
    weight = torch.randn(rows, columns, device="cuda")
    shards = [shard.to(rank % devices) for rank, shard in enumerate(weight.chunk(8))]
    for device in range(devices):
        torch.cuda.synchronize(device)
    for batch in (1, 3, 5, 8, 9, 13, 14, 15, 24, 25, 32, 33, 40, 65, 96, 160):
        vector = torch.randn(batch, columns, device="cuda")
        inputs = [vector] + [torch.empty_like(vector, device=shard.device) for shard in shards[1:]]
        buffers = torch.full((3, batch + 2, rows), torch.nan, device="cuda")
        reference, draft, greedy = buffers[:, 1:-1]

        def build(index, graph):
            if index == 0:
                with recording(baseline, graph):
                    full(weight, vector, reference, batch)
                return
            for rank, (shard, local) in enumerate(zip(shards, inputs)):
                with torch.cuda.device(shard.device), recording(library, graph):
                    if rank:
                        distribute(vector, local, vector.numel())
                    partition(shard, local, draft[:, rank * len(shard):], batch, rows)

        with paired_replay(build) as (graphs, (before, after)):
            for turn in range(2):
                vector.normal_()
                buffers.fill_(torch.nan)
                for replay in graphs:
                    replay()
                for shard, compact in zip(weight.chunk(8), greedy.view(8, batch, -1)):
                    partition(shard, vector, compact, batch, len(shard))
                assert buffers[:, [0, -1]].isnan().all() and buffers[:, 1:-1].isfinite().all()
                expected = reference.view(torch.int32)
                assert torch.equal(expected, draft.view(torch.int32)), (batch, turn, "draft")
                compact = greedy.view(8, batch, -1).transpose(0, 1)
                assert torch.equal(expected.view(batch, 8, -1), compact.view(torch.int32)), (batch, turn, "greedy")
        print(json.dumps(dict(matrix="draft_vocabulary", devices=devices, rows=batch, baseline_ms=before,
                              candidate_ms=after, speedup=before / after)), flush=True)


def compare(baseline, library, name, rows, columns):
    reference = baseline.project_vocabulary if name == "vocabulary" else baseline.project
    candidate = getattr(library, f"project_{name}")
    dimensions = () if name == "vocabulary" else (rows, columns)
    reference.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * (1 + len(dimensions))
    candidate.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    weight = torch.empty(rows, columns, device="cuda").normal_()
    for batch in (*range(1, 34), 64, 65):
        vector = torch.randn(batch, columns, device="cuda")
        buffers = torch.full((2, batch + 2, rows), torch.nan, device="cuda")
        outputs = buffers[:, 1:-1]

        def launch(index):
            arguments = weight.data_ptr(), vector.data_ptr(), outputs[index].data_ptr()
            status = candidate(*arguments, batch) if index else reference(*arguments, *dimensions, batch)
            assert status == 0, (batch, index, status)

        launch(0)
        launch(1)
        assert buffers[:, [0, -1]].isnan().all() and outputs.isfinite().all()
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        samples = [[], []]
        for turn in range(4):
            for index in (turn % 2, 1 - turn % 2):
                samples[index].append(measure(lambda: launch(index), 32 if dimensions else 3))
        before, after = map(median, samples)
        print(json.dumps(dict(matrix=name, batch=batch, baseline_ms=before, candidate_ms=after,
                              speedup=before / after)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--vocabulary-devices", type=int, choices=(1, 8))
    arguments = parser.parse_args()
    torch.manual_seed(1320)
    baseline = ctypes.CDLL(str(arguments.baseline.resolve()))
    library = ctypes.CDLL(str(kernel_library().resolve()))
    if arguments.vocabulary_devices:
        compare_vocabulary(baseline, library, arguments.vocabulary_devices)
    else:
        for shape in [("mixing", 24, 20480), ("router", 384, 5120), ("vocabulary", 129280, 5120)]:
            compare(baseline, library, *shape)
