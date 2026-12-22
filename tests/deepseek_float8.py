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


def verify_partitions(paths):
    from cuda_graph import paired_replay
    kernels = [ctypes.CDLL(str(path.resolve())).append_grouped for path in paths]
    for kernel in kernels:
        kernel.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7
    cases = 0
    for rows, columns, groups in [(512, 5120, 1), (640, 8192, 1), (1024, 4096, 1), (4096, 1280, 1), (8192, 4096, 8)]:
        weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
        weight[(weight & 127) == 127] = 126
        scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
        for batch in [*range(1, 11), 15, 16, 17, 23, 24, 25, 31, 32, 33, 64, 127, 128, 129, 135, 136, 137, 143, 144, 145, 160, 255, 256, 512, 1024]:
            inputs = torch.randn(batch, columns * groups, device="cuda").bfloat16().float()
            storage = torch.full((2, batch, 8, rows), torch.nan, device="cuda")
            output = storage[:, :, 7]

            def build(index, graph):
                chain = (ctypes.c_void_p * 2)(graph, None)
                assert kernels[index](chain, weight.data_ptr(), scale.data_ptr(), inputs.data_ptr(),
                                      output[index].data_ptr(), rows, columns, groups, batch, 8, 0, 0) == 0

            def verify():
                assert storage[:, :, :7].isnan().all() and output.isfinite().all()
                assert torch.equal(*output.view(torch.int32)), (rows, columns, groups, batch)

            with paired_replay(build) as (graphs, _):
                verify()
                inputs.neg_()
                output.fill_(torch.nan)
                for launch in graphs:
                    launch()
                verify()
            cases += 1
    print("partitioned graph checks passed", cases, flush=True)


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
        assert torch.equal(*outputs.view(torch.int32)), (name, batch)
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


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 9, 10, 16, 17, 24, 25, 32])
    arguments = parser.parse_args()
    paths = (arguments.baseline, kernel_library())
    torch.manual_seed(1320)
    verify_partitions(paths)
    torch.manual_seed(1320)
    libraries = [load(path, 0) for path in paths]
    for batch in arguments.batches:
        compare(libraries, batch)
