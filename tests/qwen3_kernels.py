import ctypes
from pathlib import Path

import torch


library = ctypes.CDLL(str(Path("target/libinference.so").resolve()))
pointer = ctypes.c_void_p
integer = ctypes.c_int


def projection():
    for rows, columns in [(64, 96), (192, 512), (73, 160), (256, 2560), (128, 4096)]:
        scales = (torch.randn(rows, columns // 32, 1, device="cuda") / 1024).half()
        codes = torch.randint(-128, 128, (rows, columns // 32, 32), dtype=torch.int8, device="cuda")
        packed = torch.cat((scales.view(torch.uint8), codes.view(torch.uint8)), dim=2)
        weights = (codes.float() * scales).flatten(1)
        for batch in (1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32):
            activation = torch.randn(batch, columns, device="cuda").half()
            decoded = weights.half().float() if batch >= 8 and rows % 64 == 0 else weights
            expected = activation.double() @ decoded.double().T
            for precision in (torch.float16, torch.float32):
                multiply = getattr(library, f"project_quantized8_{str(precision).split('.')[-1]}")
                multiply.argtypes = [pointer] * 3 + [integer] * 3 + [pointer]
                result = torch.empty((batch, rows), device="cuda", dtype=precision)
                assert multiply(packed.data_ptr(), activation.data_ptr(), result.data_ptr(), rows, columns, batch, None) == 0
                tolerance = 1e-3 if precision == torch.float16 else 1e-5
                error = torch.linalg.vector_norm(result.double() - expected)
                assert error <= tolerance * torch.linalg.vector_norm(expected)
                accumulation = columns // 32 if batch >= 8 and rows % 64 == 0 else 1
                absolute = max(2e-5, accumulation * torch.finfo(torch.float32).eps * expected.abs().max().item())
                torch.testing.assert_close(result, expected.to(precision), atol=absolute, rtol=tolerance)


def attention():
    attend = library.flash_attention
    attend.argtypes = [pointer] * 4 + [integer] * 5 + [pointer]
    groups = 2
    heads = 8
    layer = 1
    for lengths in [[(0, 8)], [(0, 32)], [(126, 9), (257, 1), (63, 17)], [(4091, 19), (127, 13)]]:
        resident = []
        records = []
        spans = []
        reference = []
        batch = sum(count for _, count in lengths)
        query = torch.randn(batch, heads, 128, device="cuda").half()
        for start, count in lengths:
            length = start + count
            pages = [torch.randn(2, 128, 2, groups, 128, device="cuda").half() for _ in range((length + 127) // 128)]
            pages[-1][layer, (length - 1) % 128 + 1:].fill_(float("nan"))
            table = torch.tensor([page.data_ptr() for page in pages], device="cuda", dtype=torch.int64)
            resident.extend([pages, table])
            first = len(records)
            records.extend((table.data_ptr(), start + row, 0) for row in range(count))
            spans.extend((first + row, min(16, count - row)) for row in range(0, count, 16))
            history = torch.cat([page[layer] for page in pages])[:length].float()
            keys, values = history.repeat_interleave(heads // groups, dim=2).unbind(1)
            scores = torch.einsum("qhd,khd->qhk", query[first:first + count].float(), keys) / 128**0.5
            mask = torch.ones(count, length, device="cuda", dtype=torch.bool).triu(start + 1)
            scores.masked_fill_(mask[:, None], -torch.inf)
            reference.append(torch.einsum("qhk,khd->qhd", scores.softmax(-1), values))
        records = torch.tensor(records, dtype=torch.int64, device="cuda")
        spans = torch.tensor(spans, dtype=torch.int32, device="cuda")
        result = torch.empty_like(query)
        assert attend(query.data_ptr(), records.data_ptr(), result.data_ptr(), spans.data_ptr(),
                      batch, groups, heads, layer, len(spans), None) == 0
        torch.testing.assert_close(result.float(), torch.cat(reference), atol=1.5e-3, rtol=2e-3)


def greedy():
    select = library.select_greedy_tokens
    select.argtypes = [pointer, pointer, integer, integer]
    for vocabulary in (1, 255, 257, 129280, 151936):
        logits = torch.randn(8, vocabulary, device="cuda")
        logits[0, -1] = 20
        logits[1].fill_(-1)
        logits[2, -1] = torch.nan
        expected = logits.argmax(1).int()
        expected[2] = vocabulary
        tokens = torch.empty_like(expected)
        assert select(logits.data_ptr(), tokens.data_ptr(), len(tokens), vocabulary) == 0
        torch.testing.assert_close(tokens, expected)


if __name__ == "__main__":
    torch.manual_seed(117)
    torch.backends.cuda.matmul.allow_tf32 = False
    for test in (projection, attention, greedy):
        test()
        print(test.__name__, "passed", flush=True)
