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
    libraries = baseline, library
    full = [kernel(source, "project_vocabulary", 3, 1) for source in libraries]
    partition = [kernel(source, "project_vocabulary_partition", 3, 2) for source in libraries]
    distribute = [kernel(source, "distribute_vocabulary_input", 2, 1) for source in libraries]
    rows = 129280
    columns = 5120
    weight = torch.randn(rows, columns, device="cuda")
    shards = [shard.to(rank % devices) for rank, shard in enumerate(weight.chunk(8))]
    for device in range(devices):
        torch.cuda.synchronize(device)
    for batch in (*range(1, 34), 40, 65, 96, 160):
        vector = torch.randn(batch, columns, device="cuda")
        inputs = [[vector] + [torch.empty_like(vector, device=shard.device) for shard in shards[1:]]
                  for _ in libraries]
        buffers = torch.full((5, batch + 2, rows), torch.nan, device="cuda")
        reference, current, previous, draft, greedy = buffers[:, 1:-1]

        def build(index, graph):
            output = (previous, draft)[index]
            for rank, (shard, local) in enumerate(zip(shards, inputs[index])):
                with torch.cuda.device(shard.device), recording(libraries[index], graph):
                    if rank:
                        distribute[index](vector, local, vector.numel())
                    partition[index](shard, local, output[:, rank * len(shard):], batch, rows)

        with paired_replay(build) as (graphs, (before, after)):
            for turn in range(2):
                vector.normal_()
                buffers.fill_(torch.nan)
                full[0](weight, vector, reference, batch)
                full[1](weight, vector, current, batch)
                for replay in graphs:
                    replay()
                for shard, compact in zip(weight.chunk(8), greedy.view(8, batch, -1)):
                    partition[1](shard, vector, compact, batch, len(shard))
                assert buffers[:, [0, -1]].isnan().all() and buffers[:, 1:-1].isfinite().all()
                expected = reference.view(torch.int32)
                for result, name in ((current, "full"), (previous, "baseline"), (draft, "draft")):
                    assert torch.equal(expected, result.view(torch.int32)), (batch, turn, name)
                compact = greedy.view(8, batch, -1).transpose(0, 1)
                assert torch.equal(expected.view(batch, 8, -1), compact.view(torch.int32)), (batch, turn, "greedy")
        print(json.dumps(dict(matrix="partitioned_vocabulary", devices=devices, rows=batch, baseline_ms=before,
                              candidate_ms=after, speedup=before / after)), flush=True)


def compare(baseline, library, name, rows, columns):
    projections = [kernel(source, f"project_{name}", 3, 1) for source in (baseline, library)]
    weight = torch.empty(rows, columns, device="cuda").normal_()
    for batch in (*range(1, 34), 64, 65):
        vector = torch.randn(batch, columns, device="cuda")
        buffers = torch.full((2, batch + 2, rows), torch.nan, device="cuda")
        outputs = buffers[:, 1:-1]

        def launch(index):
            projections[index](weight, vector, outputs[index], batch)

        launch(0)
        launch(1)
        assert buffers[:, [0, -1]].isnan().all() and outputs.isfinite().all()
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        samples = [[], []]
        for turn in range(4):
            for index in (turn % 2, 1 - turn % 2):
                samples[index].append(measure(lambda: launch(index), 3 if name == "vocabulary" else 32))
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
