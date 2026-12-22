import argparse
import ctypes
import json
from pathlib import Path

import torch
from cuda_graph import paired_replay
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
    for batch in (*range(1, 34), 40, 48, 63, 64, 65, 96, 160):
        vector = torch.randn(batch, columns, device="cuda")
        inputs = [vector] + [torch.empty_like(vector, device=shard.device) for shard in shards[1:]]
        buffers = torch.full((3, batch + 2, rows), torch.nan, device="cuda")
        reference, sampled, greedy = buffers[:, 1:-1]

        def build(index, graph):
            if index == 0:
                with recording(baseline, graph):
                    full(weight, vector, reference, batch)
                return
            for rank, (shard, local) in enumerate(zip(shards, inputs)):
                with torch.cuda.device(shard.device), recording(library, graph):
                    if rank:
                        distribute(vector, local, vector.numel())
                    partition(shard, local, sampled[:, rank * len(shard):], batch, rows)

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
                assert torch.equal(expected, sampled.view(torch.int32)), (batch, turn, "sampling")
                compact = greedy.view(8, batch, -1).transpose(0, 1)
                assert torch.equal(expected.view(batch, 8, -1), compact.view(torch.int32)), (batch, turn, "greedy")
        print(json.dumps(dict(matrix="sampling_vocabulary", devices=devices, rows=batch, baseline_ms=before,
                              candidate_ms=after, speedup=before / after)), flush=True)


def compare(baseline, library, name, rows, columns, batches):
    projections = [kernel(source, f"project_{name}", 3, 1) for source in (baseline, library)]
    weight = torch.empty(rows, columns, device="cuda").normal_()
    for batch in batches:
        vector = torch.randn(batch, columns, device="cuda")
        buffers = torch.full((2, batch + 2, rows), torch.nan, device="cuda")
        outputs = buffers[:, 1:-1]

        def build(index, graph):
            with recording((baseline, library)[index], graph):
                projections[index](weight, vector, outputs[index], batch)

        def verify():
            assert buffers[:, [0, -1]].isnan().all() and outputs.isfinite().all()
            assert torch.equal(*outputs.view(torch.int32)), (name, batch)

        with paired_replay(build) as (graphs, (before, after)):
            verify()
            vector.normal_()
            outputs.fill_(torch.nan)
            for replay in graphs:
                replay()
            verify()
        print(json.dumps(dict(matrix=name, batch=batch, baseline_ms=before, candidate_ms=after,
                              speedup=before / after)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vocabulary-devices", type=int, choices=(1, 8))
    modes.add_argument("--prefill", action="store_true")
    arguments = parser.parse_args()
    torch.manual_seed(1320)
    baseline = ctypes.CDLL(str(arguments.baseline.resolve()))
    library = ctypes.CDLL(str(kernel_library().resolve()))
    if arguments.vocabulary_devices:
        compare_vocabulary(baseline, library, arguments.vocabulary_devices)
    else:
        batches = [*range(1, 34), 64, 65]
        if arguments.prefill:
            boundaries = (64, 96, 128, 192, 256, 384, 512, 1024)
            tails = {threshold + offset for threshold in boundaries for offset in (-1, 0, 1, 7, 15)}
            batches = sorted(tails.union(batches, (1920, 4096)))
        for shape in [("mixing", 24, 20480), ("router", 384, 5120)]:
            compare(baseline, library, *shape, batches)
        if not arguments.prefill:
            compare(baseline, library, "vocabulary", 129280, 5120, batches)
