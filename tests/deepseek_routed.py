from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path

import torch
from cuda_graph import paired_replay
from deepseek_indexer import kernel
from deepseek_mixing import recording


def verify(libraries, batch, count, pairs, routes=6):
    assignments = batch * routes
    elements = 5120 * 2304
    experts = count - pairs
    weights = torch.randint(0, 256, (max(1, experts), 3, elements * 17 // 32),
                            device="cuda", dtype=torch.uint8)
    weights[:, :, elements // 2:].random_(115, 130)
    records = torch.zeros((assignments + 1, 3), device="cuda", dtype=torch.int64)
    records[0, 0] = count
    for item in range(count):
        expert = item % experts
        records[item + 1, 0] = weights[expert].data_ptr()
        records[item + 1, 1] = item % batch
        if expert < pairs:
            records[item + 1, 2] = (expert + experts + 1) << 32

    records[1:count + 1, 2] |= torch.arange(count, device="cuda").remainder(7).float().div(8).view(torch.int32).long()
    vector = torch.randn(batch, 5120, device="cuda", dtype=torch.bfloat16)
    storage = [torch.full((2, assignments + 2, columns), torch.nan, device="cuda")
               for columns in (2304, 2304, 2304, 5120)]
    baseline = kernel(libraries[0], "project_routed", 3, 3)
    project = kernel(libraries[1], "project_routed_gate_up", 4, 1)
    down = kernel(libraries[1], "project_routed_down", 3, 1)

    def build(index, graph):
        gate, up, activated, partial = (tensor[index, 1:-1] for tensor in storage)
        library = libraries[index]
        activate = kernel(library, "gate_expert", 4, 2)
        with recording(library, graph):
            if index:
                project(records, vector, gate, up, assignments)
            else:
                baseline(records, vector, gate, 0, assignments, batch)
                baseline(records, vector, up, 2, assignments, batch)
            activate(gate, up, records, activated, assignments, 0)
            if index:
                down(records, activated, partial, assignments)
            else:
                baseline(records, activated, partial, 1, assignments, assignments)

    def check(valid):
        for tensor in storage:
            assert tensor[:, 0].isnan().all() and tensor[:, valid + 1:].isnan().all()
            output = tensor[:, 1:valid + 1]
            assert output.isfinite().all()
            assert torch.equal(*output.view(torch.int32)), (batch, count, pairs, valid)
        if valid > 1:
            assert storage[-1][1, 1:valid + 1].count_nonzero()

    with paired_replay(build) as (graphs, (before, after)):
        check(count)
        for valid in (0, count):
            vector.neg_()
            records[0, 0] = valid
            for tensor in storage:
                tensor.fill_(torch.nan)
            for replay in graphs:
                replay()
            check(valid)
    print(json.dumps(dict(batch=batch, routes=routes, count=count, pairs=pairs, baseline_ms=before,
                          candidate_ms=after, speedup=before / after)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(221)
    libraries = [ctypes.CDLL(str(path.resolve())) for path in (arguments.baseline, kernel_library())]
    for shape in [(1, 0, 0), (1, 1, 0), (1, 6, 0), (8, 6, 0), (16, 14, 7), (32, 0, 0), (32, 24, 0),
                  (32, 24, 12), (32, 32, 0), (32, 33, 8), (32, 39, 9), (32, 96, 0, 3), (32, 192, 0),
                  (5, 5, 2, 3), (40, 40, 8, 3), (160, 160, 32, 3)]:
        verify(libraries, *shape)
