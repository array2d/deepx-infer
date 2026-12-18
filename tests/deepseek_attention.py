import ctypes
from pathlib import Path

import torch


def reference(query, history, sink):
    maximum = torch.full_like(sink, -1e30)
    denominator = torch.zeros_like(sink)
    result = torch.zeros_like(query)
    for block in history.split(64):
        scores = query @ block.T / (512 ** 0.5)
        peak = torch.maximum(maximum, scores.amax(-1))
        previous = (maximum - peak).exp()
        probability = (scores - peak[:, None]).exp()
        denominator = previous * denominator + probability.sum(-1)
        result = result * previous[:, None] + probability.bfloat16().float() @ block
        maximum = peak
    return (result / (denominator + (sink - maximum).exp())[:, None]).bfloat16().float()


def verify_projections(library):
    project = library.project_grouped
    project.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    quantize = library.quantize_vector
    quantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    for groups in (1, 8):
        rows, columns = groups * 64, 256
        weight = torch.randn(rows, columns, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.randint(123, 130, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
        matrix = weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
        for batch in range(1, 10):
            source = torch.randn(batch, groups, columns, device="cuda")
            inputs = torch.empty_like(source)
            assert quantize(source.data_ptr(), inputs.data_ptr(), source.numel()) == 0
            output = torch.empty(batch, rows, device="cuda")
            assert project(weight.data_ptr(), scale.data_ptr(), inputs.data_ptr(), output.data_ptr(),
                           rows, columns, groups, batch) == 0
            individual = torch.empty_like(output)
            for row in range(batch):
                assert project(weight.data_ptr(), scale.data_ptr(), inputs[row].data_ptr(), individual[row].data_ptr(),
                               rows, columns, groups, 1) == 0
            torch.testing.assert_close(output, individual, rtol=0, atol=0)
            expected = torch.einsum("bgc,grc->bgr", inputs, matrix.view(groups, -1, columns)).reshape(batch, rows)
            torch.testing.assert_close(output, expected.bfloat16().float(), rtol=0.008, atol=0.001)
    print("18 grouped projection cases passed")


def main():
    torch.manual_seed(257)
    torch.backends.cuda.matmul.allow_tf32 = False
    library = ctypes.CDLL(str(Path("target/libinference.so").resolve()))
    attention = library.attend_shared
    attention.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
    query = torch.randn(64, 512, device="cuda").bfloat16().float()
    window, compressed = torch.randn(2, 512, 512, device="cuda").bfloat16().float()
    sink = torch.linspace(-12, 12, 64, device="cuda")
    result = torch.empty_like(query)
    maximum_error = 0.0
    for length in (1, 2, 127, 128, 129, 511, 512):
        for ratio in (0, 1, 2):
            rows = list(window[max(0, length - 128):length])
            if ratio:
                rows.extend(compressed[ratio - 1:length:ratio])
            addresses = torch.tensor([row.data_ptr() for row in rows], device="cuda", dtype=torch.int64)
            assert attention(query.data_ptr(), addresses.data_ptr(), sink.data_ptr(), result.data_ptr(), len(rows)) == 0
            expected = reference(query, torch.stack(rows), sink)
            error = ((result - expected).norm() / expected.norm()).item()
            assert error < 0.002, (length, ratio, error)
            maximum_error = max(maximum_error, error)
    print(dict(cases=21, maximum_relative_error=maximum_error))
    verify_projections(library)


if __name__ == "__main__":
    main()
