import json
from pathlib import Path
from statistics import median

import torch
from deepseek_float8 import dimensions, load, measure


def compare(name, rows, columns, groups, calls, kernels, thresholds):
    weight = torch.randint(0, 256, (rows, columns), device="cuda", dtype=torch.uint8)
    weight[(weight & 127) == 127] = 126
    scale = torch.randint(115, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
    matrix = weight.view(torch.float8_e4m3fn).float()
    matrix.view(rows // 32, 32, columns // 32, 32).mul_(torch.exp2(scale.float() - 127)[:, None, :, None])
    matrix = matrix.view(groups, rows // groups, columns)
    for batch in (1, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32):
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
        print(json.dumps(dict(matrix=name, batch=batch, calls=calls, baseline_ms=baseline, tensor_ms=tensor,
                              speedup=baseline / tensor, different_elements=unequal, elements=batch * rows,
                              baseline_error=errors[0], tensor_error=errors[1])), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.manual_seed(1320)
    torch.backends.cuda.matmul.allow_tf32 = False
    library = Path("target/libinference.so")
    kernels = [load(library, minimum) for minimum in (0, 8)]
    thresholds = {minimum: load(library, minimum) for minimum in (16, 32)}
    for shape in dimensions + [("wq_b_rank", 4096, 1280, 1, 40), ("wo_a_rank", 1024, 4096, 1, 40),
                                ("wo_b_rank", 640, 8192, 1, 40)]:
        compare(*shape, kernels, thresholds)
