from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from deepseek_float8 import dimensions, load, measure


def compare(name, rows, columns, groups, calls, kernels, thresholds, batches):
    weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
    weight[(weight & 127) == 127] = 126
    scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
    matrix = weight.view(torch.float8_e4m3fn).float()
    matrix.view(rows // 32, 32, columns // 32, 32).mul_(torch.exp2(scale.float() - 127)[:, None, :, None])
    matrix = matrix.view(groups, rows // groups, columns)
    for batch in batches:
        vector = torch.randn(batch, groups, columns, device="cuda").bfloat16().float()
        reference = torch.bmm(vector.transpose(0, 1), matrix.transpose(1, 2))
        reference = reference.transpose(0, 1).reshape(batch, rows).bfloat16().float()
        buffers = [torch.full((batch + 2, rows), torch.nan, device="cuda") for _ in kernels]
        outputs = [buffer[1:-1] for buffer in buffers]

        def launch(index):
            status = kernels[index](weight.data_ptr(), scale.data_ptr(), vector.data_ptr(),
                                    outputs[index].data_ptr(), rows, columns, groups, batch)
            assert status == 0, (name, batch, index, status)

        errors = []
        for index, buffer in enumerate(buffers):
            launch(index)
            difference = outputs[index] - reference
            assert buffer[[0, -1]].isnan().all() and difference.isfinite().all()
            relative = (difference.norm() / reference.norm()).item()
            maximum = difference.abs().max().item()
            errors.append(dict(relative_norm=relative, maximum_absolute=maximum,
                               differences=int(difference.count_nonzero())))
            assert relative <= 0.006 and maximum <= reference.abs().max().item() * 0.01, (name, batch, errors)
        unequal = int((outputs[0] != outputs[1]).count_nonzero())
        if batch < 8:
            assert unequal == 0
        if name == "wo_b_rank":
            for minimum, project in thresholds.items():
                candidate = torch.full_like(outputs[0], torch.nan)
                status = project(weight.data_ptr(), scale.data_ptr(), vector.data_ptr(), candidate.data_ptr(),
                                 rows, columns, groups, batch)
                assert status == 0
                split = batch // minimum * minimum
                torch.testing.assert_close(candidate[:split], outputs[1][:split], rtol=0, atol=0)
                torch.testing.assert_close(candidate[split:], outputs[0][split:], rtol=0, atol=0)
        samples = [[], []]
        for rotation in range(6):
            for index in (rotation % 2, 1 - rotation % 2):
                samples[index].append(measure(lambda: launch(index), max(5, 64000000 // (rows * columns))))
        baseline, tensor = map(median, samples)
        print(json.dumps(dict(matrix=name, rows=rows, columns=columns, groups=groups, narrow_tile=0,
                              batch=batch, calls=calls, baseline_ms=baseline, tensor_ms=tensor,
                              speedup=baseline / tensor, different_elements=unequal, elements=batch * rows,
                              baseline_error=errors[0], tensor_error=errors[1])), flush=True)


def narrow(library, rows, columns, batch, tile):
    launch = library.append_grouped
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7
    chain = (ctypes.c_void_p * 2)()
    weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
    weight[(weight & 127) == 127] = 126
    scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
    vector = torch.randn(batch, columns, device="cuda").bfloat16().float()
    partitions = 8 if rows == 640 else 1
    output = torch.full((2, batch, partitions, rows), torch.nan, device="cuda")
    rank = partitions - 1

    def run(index):
        status = launch(chain, weight.data_ptr(), scale.data_ptr(), vector.data_ptr(), output[index, 0, rank].data_ptr(),
                        rows, columns, 1, batch, partitions, 0, tile if index else 0)
        assert status == 0, (rows, batch, tile, status)

    run(0)
    run(1)
    assert output[:, :, :rank].isnan().all() and output[:, :, rank].isfinite().all()
    torch.testing.assert_close(output[0], output[1], rtol=0, atol=0, equal_nan=True)
    samples = [[], []]
    for turn in range(6):
        for index in (turn % 2, 1 - turn % 2):
            samples[index].append(measure(lambda: run(index), 31))
    baseline, candidate = map(median, samples)
    print(json.dumps(dict(matrix="wo_b_rank" if rows == 640 else "wo_a_rank", rows=rows, columns=columns,
                          groups=1, batch=batch, narrow_tile=tile, baseline_ms=baseline, candidate_ms=candidate,
                          speedup=baseline / candidate, different_elements=0)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--narrow", action="store_true")
    parser.add_argument("--calibrate", nargs="+")
    options = parser.parse_args()
    torch.manual_seed(1320)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = kernel_library()
    library = ctypes.CDLL(str(path.resolve()))
    devices = {}
    for index in range(torch.cuda.device_count()):
        identity = ctypes.create_string_buffer(32)
        assert library.cudaDeviceGetPCIBusId(identity, len(identity), index) == 0
        devices[identity.value.decode()] = index
    targets = options.calibrate or [next(iter(devices))]
    shards = [("wq_b_rank", 4096, 1280, 1, 40), ("wo_a_rank", 1024, 4096, 1, 40),
              ("wo_b_rank", 640, 8192, 1, 40)]
    for identity in targets:
        torch.cuda.set_device(devices[identity])
        print(json.dumps(dict(device=identity)), flush=True)
        if options.narrow or options.calibrate:
            for shape in [(640, 8192, 1, 1), (640, 8192, 8, 4), (1024, 4096, 1, 1), (1024, 4096, 16, 8)]:
                narrow(library, *shape)
        if not options.narrow:
            assert torch.cuda.get_device_capability()[0] >= 8
            kernels = [load(path, minimum) for minimum in (0, 8)]
            thresholds = {minimum: load(path, minimum) for minimum in (16, 32)}
            shapes = dimensions + shards if identity == targets[0] else shards
            batches = (8, 9, 16, 24, 32) if options.calibrate else (1, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32)
            for shape in shapes:
                compare(*shape, kernels, thresholds, batches)
