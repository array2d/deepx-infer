import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from deepseek_float8 import measure
from kernel_library import kernel_library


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
    arguments = parser.parse_args()
    torch.manual_seed(1320)
    baseline = ctypes.CDLL(str(arguments.baseline.resolve()))
    library = ctypes.CDLL(str(kernel_library().resolve()))
    for shape in [("mixing", 24, 20480), ("router", 384, 5120), ("vocabulary", 129280, 5120)]:
        compare(baseline, library, *shape)
