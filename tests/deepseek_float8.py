from kernel_library import kernel_library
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
    for name, rows, columns, groups, calls in dimensions + [("wq_b_rank", 4096, 1280, 1, 40),
                                                           ("wo_a_rank", 1024, 4096, 1, 40),
                                                           ("wo_b_rank", 640, 8192, 1, 40)]:
        weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
        weight[(weight & 127) == 127] = 126
        scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
        vector = torch.randn(batch, columns * groups, device="cuda").bfloat16().float()
        buffers = torch.full((2, batch + 2, rows), torch.nan, device="cuda")
        outputs = buffers[:, 1:-1]

        def launch(index):
            assert libraries[index](weight.data_ptr(), scale.data_ptr(), vector.data_ptr(), outputs[index].data_ptr(),
                                    rows, columns, groups, batch) == 0

        launch(0)
        launch(1)
        assert buffers[:, [0, -1]].isnan().all() and outputs.isfinite().all()
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        samples = [[], []]
        for rotation in range(6):
            for index in (rotation % 2, 1 - rotation % 2):
                samples[index].append(measure(lambda: launch(index), max(5, 64000000 // (rows * columns))))
        elapsed = list(map(median, samples))
        if name not in ("wq_b", "wo_a", "wo_b"):
            for index, milliseconds in enumerate(elapsed):
                totals[index] += milliseconds * calls
        print(dict(batch=batch, matrix=name, milliseconds=elapsed), flush=True)
    print(dict(batch=batch, weighted_milliseconds=totals, speedup=totals[0] / totals[1]), flush=True)


def compare_vocabulary(baseline, library):
    original = ctypes.CDLL(str(baseline.resolve())).project
    original.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    candidate = ctypes.CDLL(str(library.resolve())).project_vocabulary
    candidate.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    rows, columns = 129280, 5120
    weight = torch.empty(rows, columns, device="cuda").normal_()
    for batch in (1, 4, 8, 9, 10, 15, 16, 17, 24, 25, 32):
        vector = torch.randn(batch, columns, device="cuda")
        buffers = torch.full((2, batch + 2, rows), torch.nan, device="cuda")
        outputs = buffers[:, 1:-1]

        def launch(index):
            parameters = (weight.data_ptr(), vector.data_ptr(), outputs[index].data_ptr())
            status = original(*parameters, rows, columns, batch) if index == 0 else candidate(*parameters, batch)
            assert status == 0, (batch, index, status)

        launch(0)
        launch(1)
        assert buffers[:, [0, -1]].isnan().all() and outputs.isfinite().all()
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        samples = [[], []]
        for turn in range(4):
            for index in (turn % 2, 1 - turn % 2):
                samples[index].append(measure(lambda: launch(index), 3))
        before, after = map(median, samples)
        print(dict(batch=batch, vocabulary_milliseconds=[before, after], speedup=before / after), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    arguments = parser.parse_args()
    torch.manual_seed(1320)
    library = kernel_library()
    libraries = [load(path, 0) for path in (arguments.baseline, library)]
    for batch in (1, 4, 8, 9, 10, 16, 17, 24, 25, 32):
        compare(libraries, batch)
    compare_vocabulary(arguments.baseline, library)
