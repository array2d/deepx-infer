from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from deepseek_float8 import measure


def project(path):
    function = ctypes.CDLL(str(path.resolve())).project_routed
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    return function


def verify(functions, batch, count, pairs, routes=6):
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
        outputs = torch.full((2, assignments + 1, 5120 if down else 2304), torch.nan, device="cuda")

        def launch(index):
            status = functions[index](records.data_ptr(), vector.data_ptr(), outputs[index].data_ptr(),
                                      part, assignments, rows)
            assert status == 0, (batch, count, pairs, part, index, status)

        launch(0)
        launch(1)
        assert outputs[:, :count].isfinite().all() and outputs[:, count:].isnan().all()
        torch.testing.assert_close(outputs[0, :count], outputs[1, :count], rtol=0, atol=0)
        samples = [[], []]
        for rotation in range(6):
            for index in (rotation % 2, 1 - rotation % 2):
                samples[index].append(measure(lambda: launch(index), max(4, 48 // max(1, count))))
        baseline, candidate = map(median, samples)
        print(json.dumps(dict(batch=batch, routes=routes, count=count, pairs=pairs, part=part, baseline_ms=baseline,
                              candidate_ms=candidate, speedup=baseline / candidate)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(221)
    functions = [project(path) for path in (arguments.baseline, kernel_library())]
    for shape in [(1, 0, 0), (1, 1, 0), (1, 6, 0), (8, 6, 0), (16, 14, 7), (32, 0, 0), (32, 24, 0),
                  (32, 24, 12), (32, 32, 0), (32, 33, 8), (32, 39, 9), (32, 96, 0, 3), (32, 192, 0)]:
        verify(functions, *shape)
