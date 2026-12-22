from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from cuda_graph import paired_replay
from deepseek_batch_throughput import batches as decode_batches, prefill_rows, prefill_tiles
from deepseek_float8 import dimensions, measure


def compare(name, rows, columns, groups, calls, library, batches, calibrate, prefill):
    project = library.append_grouped
    project.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7
    chain = (ctypes.c_void_p * 2)()
    partitions = 8 if name == "wo_b_rank" else 1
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
        minima = [0, 8]
        if prefill or batch in prefill_rows:
            minima = [0, *(tile for tile in prefill_tiles if tile <= batch)]
        if calibrate and batch in (24, 31):
            minima.append(16)
        if not (calibrate or prefill) and name == "wo_b_rank":
            minima.extend((16, 32))
        buffers = torch.full((len(minima), batch + 2, partitions, rows), torch.nan, device="cuda")
        outputs = buffers[:, 1:-1, -1]

        def launch(index, start=0, end=batch, recording=chain):
            status = project(recording, weight.data_ptr(), scale.data_ptr(), vector[start].data_ptr(),
                             outputs[index, start].data_ptr(), rows, columns, groups, end - start, partitions, minima[index], 0)
            assert status == 0, (name, batch, index, status)

        errors = []
        tails = {}
        for index, minimum in enumerate(minima):
            launch(index)
            difference = outputs[index] - reference
            assert buffers[index, [0, -1]].isnan().all() and buffers[index, :, :-1].isnan().all()
            assert difference.isfinite().all()
            relative = (difference.norm() / reference.norm()).item()
            maximum = difference.abs().max().item()
            ratio = maximum / reference.abs().max().item()
            errors.append(dict(relative_norm=relative, maximum_absolute=maximum, maximum_ratio=ratio,
                               differences=int(difference.count_nonzero())))
            assert relative <= 0.006 and ratio <= 0.01, (name, batch, errors)
            if not minimum:
                continue
            expected = outputs[int(batch >= minimum)]
            torch.testing.assert_close(outputs[index], expected, rtol=0, atol=0)
            if batch >= minimum and batch % minimum:
                shift = batch // 2
                rotated = vector.roll(shift, 0)
                shifted = torch.empty((batch, rows), device="cuda")
                assert project(chain, weight.data_ptr(), scale.data_ptr(), rotated.data_ptr(),
                               shifted.data_ptr(), rows, columns, groups, batch, 1, minimum, 0) == 0
                assert torch.equal(shifted.view(torch.int32), outputs[index].roll(shift, 0).view(torch.int32))
                aligned = torch.empty((minimum, rows), device="cuda")
                assert project(chain, weight.data_ptr(), scale.data_ptr(), vector[-minimum:].data_ptr(),
                               aligned.data_ptr(), rows, columns, groups, minimum, 1, minimum, 0) == 0
                torch.testing.assert_close(outputs[index][-minimum:], aligned, rtol=0, atol=0)
                if prefill:
                    split = batch // minimum * minimum

                    def build(candidate, graph):
                        recording = (ctypes.c_void_p * 2)(graph, None)
                        if candidate:
                            launch(index, recording=recording)
                        else:
                            launch(index, 0, split, recording)
                            launch(index, split, batch, recording)

                    with paired_replay(build) as ((original, partial), (before, after)):
                        original()
                        torch.testing.assert_close(outputs[index][split:], outputs[0][split:], rtol=0, atol=0)
                        partial()
                        torch.testing.assert_close(outputs[index][-minimum:], aligned, rtol=0, atol=0)
                    tails[index] = dict(split_ms=before, partial_ms=after, tail_speedup=before / after)
        if not calls:
            continue
        count = len(minima) if calibrate or prefill else 2
        samples = [[] for _ in range(count)]
        for rotation in range(6):
            for offset in range(count):
                index = (offset + rotation) % count
                samples[index].append(measure(lambda: launch(index), max(5, 64000000 // (rows * columns))))
        baseline = median(samples[0])
        for index in range(1, count):
            tensor = median(samples[index])
            unequal = int((outputs[0] != outputs[index]).count_nonzero())
            print(json.dumps(dict(matrix=name, rows=rows, columns=columns, groups=groups, narrow_tile=0,
                                  batch=batch, minimum=minima[index], partitions=partitions, calls=calls,
                                  baseline_ms=baseline, tensor_ms=tensor, speedup=baseline / tensor,
                                  different_elements=unequal, elements=batch * rows,
                                  baseline_error=errors[0], tensor_error=errors[index], **tails.get(index, {}))), flush=True)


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--narrow", action="store_true")
    modes.add_argument("--calibrate", nargs="+")
    modes.add_argument("--prefill", action="store_true")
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
    batches = decode_batches
    primary = dimensions
    if options.prefill:
        batches = (32, 63, 64, 95, 100, 127, 128, 129, 200, 256, 512, 976, 1000, 1024)
    if options.calibrate:
        batches += prefill_rows
        assert len(set(targets)) == len(targets) == 8
    if options.calibrate or options.prefill:
        primary = [shape for shape in dimensions if shape[0] not in {"wq_b", "wo_a", "wo_b"}]
        batches = tuple(batch for batch in batches if batch >= 8)
    for identity in targets:
        torch.cuda.set_device(devices[identity])
        print(json.dumps(dict(device=identity)), flush=True)
        if options.narrow:
            for shape in [(640, 8192, 1, 1), (640, 8192, 8, 4), (1024, 4096, 1, 1), (1024, 4096, 16, 8)]:
                narrow(library, *shape)
        else:
            assert torch.cuda.get_device_capability()[0] >= 8
            shapes = primary + shards if identity == targets[0] else shards
            for shape in shapes:
                compare(*shape, library, batches, options.calibrate, options.prefill)
            if options.prefill:
                for channels in (32, 64, 96, 160):
                    compare("grouped", 3 * channels, 256, 3, 0, library,
                            (47, 48, 79, 80, 129, 159, 160, 255), False, True)
