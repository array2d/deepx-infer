import argparse
import ctypes
from pathlib import Path
from statistics import median

import torch


dimensions = [
    ("wq_a", 1280, 5120, 1, 40),
    ("wq_b", 32768, 1280, 1, 40),
    ("wkv", 512, 5120, 1, 40),
    ("wo_a", 8192, 4096, 8, 40),
    ("wo_b", 5120, 8192, 1, 40),
    ("engram", 25600, 6144, 1, 2),
    ("shared_input", 2304, 5120, 1, 80),
    ("shared_output", 5120, 2304, 1, 40),
]


def load(path, minimum):
    project = ctypes.CDLL(str(path.resolve())).project_grouped_float8
    project.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
    return lambda *arguments: project(*arguments, minimum)


def measure(launch, count):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        launch()
    start.record()
    for _ in range(count):
        launch()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / count


def compare(libraries, batch):
    totals = [0.0, 0.0]
    for name, rows, columns, groups, calls in dimensions:
        weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
        weight[(weight & 127) == 127] = 126
        scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
        vector = torch.randn(batch, columns * groups, device="cuda").bfloat16().float()
        outputs = [torch.full((batch, rows), torch.nan, device="cuda") for _ in libraries]

        def launch(index):
            assert libraries[index](weight.data_ptr(), scale.data_ptr(), vector.data_ptr(), outputs[index].data_ptr(),
                                    rows, columns, groups, batch) == 0

        launch(0)
        launch(1)
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        samples = [[], []]
        for rotation in range(6):
            for index in (rotation % 2, 1 - rotation % 2):
                samples[index].append(measure(lambda: launch(index), max(5, 240000000 // (rows * columns))))
        elapsed = list(map(median, samples))
        for index, milliseconds in enumerate(elapsed):
            totals[index] += milliseconds * calls
        print(dict(batch=batch, matrix=name, milliseconds=elapsed), flush=True)
    print(dict(batch=batch, weighted_milliseconds=totals, speedup=totals[0] / totals[1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(1320)
    baseline = ctypes.CDLL(str(arguments.baseline.resolve())).project_grouped
    baseline.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    libraries = [baseline, load(Path("target/libinference.so"), 0)]
    for batch in (1, 3, 4, 5, 8, 9):
        compare(libraries, batch)
