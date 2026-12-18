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


def main():
    torch.manual_seed(257)
    torch.backends.cuda.matmul.allow_tf32 = False
    attention = ctypes.CDLL(str(Path("target/libinference.so").resolve())).attend_shared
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


if __name__ == "__main__":
    main()
