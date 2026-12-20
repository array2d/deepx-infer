from kernel_library import kernel_library
import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from deepseek_float8 import measure


def compare(libraries, batch, width, ordered):
    mixing = width == 20480
    name = "mix_coefficients" if mixing else "normalize_projection"
    source = torch.randn(batch, width, device="cuda").bfloat16().float()
    initial = torch.randn(batch, 24, device="cuda") if mixing else source
    parameters = torch.randn(27 if mixing else width, device="cuda")
    outputs = [initial.clone() for _ in libraries]
    launches = []
    norms = torch.empty(batch, device="cuda")
    for index, (library, output) in enumerate(zip(libraries, outputs)):
        split = mixing and index == 1
        function = getattr(library, name)
        tensors = [norms if split else source, output, parameters] if mixing else [output, parameters]
        numbers = [batch] if mixing else [batch, width]
        function.argtypes = [ctypes.c_void_p] * len(tensors) + [ctypes.c_int] * len(numbers)
        arguments = [tensor.data_ptr() for tensor in tensors] + numbers

        def launch(function=function, arguments=arguments, split=split):
            if split:
                assert libraries[1].mixing_squared_norm(source.data_ptr(), norms.data_ptr(), batch) == 0
            assert function(*arguments) == 0

        launch()
        launches.append(launch)
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    if mixing and ordered:
        squares = source.square().cpu().numpy()
        expected = torch.from_numpy(squares.cumsum(axis=1)[:, -1]).cuda()
        torch.testing.assert_close(norms, expected, rtol=0, atol=0)
    difference = outputs[1] - outputs[0]
    relative = (difference.norm() / outputs[0].norm()).item()
    samples = [[], []]
    for turn in range(6):
        for index in (turn % 2, 1 - turn % 2):
            outputs[index].copy_(initial)
            samples[index].append(measure(launches[index], 60))
    before, after = map(median, samples)
    print(json.dumps(dict(kernel=name, batch=batch, width=width, baseline_ms=before, candidate_ms=after, ordered=ordered,
                          speedup=before / after, different_elements=int(difference.count_nonzero()),
                          maximum_absolute=difference.abs().max().item(), relative_norm=relative)), flush=True)
    assert relative < 0.001


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.manual_seed(142)
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--ordered", action="store_true")
    arguments = parser.parse_args()
    binaries = [ctypes.CDLL(str(file.resolve())) for file in [arguments.baseline, kernel_library()]]
    binaries[1].mixing_squared_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    for binary in binaries:
        binary.set_reduction_order.restype = None
        binary.set_reduction_order(int(arguments.ordered))
    for count in [1, 4, 8, 16, 32]:
        for columns in [512, 1280, 5120, 20480]:
            compare(binaries, count, columns, arguments.ordered)
