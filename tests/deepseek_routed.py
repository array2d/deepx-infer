from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path

import torch
from cuda_graph import paired_replay
from deepseek_mixing import recording


def project(path):
    library = ctypes.CDLL(str(path.resolve()))
    library.project_routed.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    return library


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

    for part in (0, 2, 1):
        down = part == 1
        rows = assignments if down else batch
        vector = torch.randn(rows, 2304 if down else 5120, device="cuda",
                             dtype=torch.float32 if down else torch.bfloat16)
        storage = torch.full((2, assignments + 2, 5120 if down else 2304), torch.nan, device="cuda")
        outputs = storage[:, 1:-1]

        def build(index, graph):
            library = libraries[index]
            with recording(library, graph):
                status = library.project_routed(records.data_ptr(), vector.data_ptr(), outputs[index].data_ptr(),
                                                part, assignments, rows)
                assert status == 0, (batch, count, pairs, part, index, status)

        def check():
            assert storage[:, 0].isnan().all() and storage[:, count + 1:].isnan().all()
            assert outputs[:, :count].isfinite().all()
            assert torch.equal(*outputs[:, :count].view(torch.int32)), (batch, count, pairs, part)

        with paired_replay(build) as (graphs, (baseline, candidate)):
            check()
            vector.neg_()
            storage.fill_(torch.nan)
            for replay in graphs:
                replay()
            check()
            records[0, 0] = 0
            storage.fill_(torch.nan)
            for replay in graphs:
                replay()
            assert storage.isnan().all()
            records[0, 0] = count
        print(json.dumps(dict(batch=batch, routes=routes, count=count, pairs=pairs, part=part, baseline_ms=baseline,
                              candidate_ms=candidate, speedup=baseline / candidate)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(221)
    libraries = [project(path) for path in (arguments.baseline, kernel_library())]
    for shape in [(1, 0, 0), (1, 1, 0), (1, 6, 0), (8, 6, 0), (16, 14, 7), (32, 0, 0), (32, 24, 0),
                  (32, 24, 12), (32, 32, 0), (32, 33, 8), (32, 39, 9), (32, 96, 0, 3), (32, 192, 0),
                  (5, 5, 2, 3), (40, 40, 8, 3), (160, 160, 32, 3)]:
        verify(libraries, *shape)
