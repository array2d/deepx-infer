from kernel_library import kernel_library
import ctypes
from pathlib import Path

import torch


library = ctypes.CDLL(str(kernel_library().resolve()))
pointer = ctypes.c_void_p
integer = ctypes.c_int


def projection():
    execute = ctypes.CFUNCTYPE(integer, pointer, pointer, pointer, integer, integer, integer, pointer)
    resolve = library.resolve_projection
    resolve.argtypes = [integer, integer, integer, ctypes.POINTER(ctypes.c_size_t)]
    resolve.restype = ctypes.POINTER(execute * 3)
    for rows, columns in [(64, 96), (192, 512), (73, 160), (256, 2560), (128, 4096)]:
        count = ctypes.c_size_t()
        plan = resolve(1, rows, columns, ctypes.byref(count))
        scales = (torch.randn(rows, columns // 32, 1, device="cuda") / 1024).half()
        codes = torch.randint(-128, 128, (rows, columns // 32, 32), dtype=torch.int8, device="cuda")
        packed = torch.cat((scales.view(torch.uint8), codes.view(torch.uint8)), dim=2)
        weights = (codes.float() * scales).flatten(1)
        for batch in (1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128):
            activation = torch.randn(batch, columns, device="cuda").half()
            decoded = weights.half().float() if batch >= 8 and rows % 64 == 0 else weights
            expected = activation.double() @ decoded.double().T
            for precision in (torch.float16, torch.float32):
                multiply = plan[min(batch, count.value) - 1][2 if precision == torch.float16 else 1]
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


def decode_attention():
    library.resolve_paged_attention.argtypes = [integer] * 3
    library.resolve_paged_attention.restype = ctypes.CFUNCTYPE(integer, *([pointer] * 3 + [integer] * 4 + [pointer]))
    attend = library.resolve_paged_attention(128, 128, 1)
    heads, groups = 8, 2
    lengths = [1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 2000, 4099]
    query = torch.randn(len(lengths), heads, 128, device="cuda").half()
    pages = torch.randn(33, 2, 128, 2, groups, 128, device="cuda").half()
    table = torch.tensor([pages[index].data_ptr() for index in reversed(range(len(pages)))], device="cuda", dtype=torch.int64)
    records = torch.tensor([[table.data_ptr(), length - 1, 0] for length in lengths], device="cuda", dtype=torch.int64)
    result = torch.empty_like(query)
    assert attend(query.data_ptr(), records.data_ptr(), result.data_ptr(), heads, groups, 1, len(lengths), None) == 0
    single = torch.empty_like(query[0])
    cache = pages.flip(0)[:, 1].flatten(0, 1)
    for row, length in enumerate(lengths):
        assert attend(query[row].data_ptr(), records[row].data_ptr(), single.data_ptr(), heads, groups, 1, 1, None) == 0
        assert torch.equal(single, result[row])
        history = cache[:length].float().repeat_interleave(heads // groups, dim=2)
        keys, values = history.unbind(1)
        scores = torch.einsum("hd,khd->hk", query[row].float(), keys) / 128**0.5
        expected = torch.einsum("hk,khd->hd", scores.softmax(-1), values)
        torch.testing.assert_close(result[row].float(), expected, atol=8e-4, rtol=1e-3)


def normalization():
    normalize = library.residual_normalization
    normalize.argtypes = [pointer] * 5 + [integer, integer, ctypes.c_float, integer, integer, integer, pointer, integer, pointer]
    for columns in (128, 1024, 2560, 4096):
        hidden = torch.randn(4, columns, device="cuda")
        residual = torch.randn_like(hidden)
        weight = torch.randn(columns, device="cuda")
        output = torch.empty_like(hidden, dtype=torch.float16)
        records = torch.tensor([[0, 0, row] for row in [-1, 1, 0, -1]], device="cuda", dtype=torch.int64)
        original = hidden.clone()
        for accumulate, select in [(0, 0), (1, 1)]:
            source = (original + residual * accumulate)[[2, 1]] if select else original
            expected = source * torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-6) * weight
            assert normalize(hidden.data_ptr(), residual.data_ptr(), weight.data_ptr(), records.data_ptr(), output.data_ptr(),
                             4, columns, 1e-6, accumulate, select, 1, None, 0, None) == 0
            torch.testing.assert_close(output[:len(source)].float(), expected, atol=1e-5, rtol=6e-4)
        features = torch.zeros(4, 5, columns, device="cuda")
        assert normalize(hidden.data_ptr(), residual.data_ptr(), weight.data_ptr(), records.data_ptr(), output.data_ptr(),
                         4, columns, 1e-6, 1, 0, 1, features.data_ptr(), 3, None) == 0
        torch.testing.assert_close(features[:, 3], hidden, rtol=0, atol=0)
        assert features[:, [0, 1, 2, 4]].count_nonzero() == 0


def greedy():
    select = library.select_greedy_tokens
    select.argtypes = [pointer, pointer, integer, integer]
    predict = library.select_greedy_stream
    predict.argtypes = [pointer, pointer, pointer, integer, integer, pointer]
    candidate = library.select_vocabulary_candidate
    candidate.argtypes = [pointer, pointer, integer, integer, integer]
    merge = library.merge_vocabulary_candidates
    merge.argtypes = [pointer, pointer, integer, integer]
    for vocabulary in (1, 31, 32, 33, 255, 257, 1023, 1024, 1025, 8191, 8192, 8193, 129280, 151936):
        logits = torch.randn(9, vocabulary, device="cuda")
        logits[0, -1] = 20
        logits[1].fill_(-1)
        logits[2, -1] = torch.nan
        logits[3, 0] = torch.inf
        logits[4, vocabulary // 2] = -torch.inf
        logits[5].fill_(-0.0)
        logits[5, -1] = 0.0
        logits[6, 0] = logits[6, -1] = 20
        expected = logits.argmax(1).int()
        expected[2:5] = vocabulary
        expected[5] = vocabulary - 1
        tokens = torch.empty_like(expected)
        selected = torch.empty_like(expected)
        count = len(tokens)
        assert select(logits.data_ptr(), tokens.data_ptr(), count, vocabulary) == 0
        torch.testing.assert_close(tokens, expected)
        tokens.fill_(-1)
        assert predict(logits.data_ptr(), selected.data_ptr(), tokens.data_ptr(), count, vocabulary,
                       torch.cuda.current_stream().cuda_stream) == 0
        torch.testing.assert_close(tokens, expected)
        torch.testing.assert_close(selected, expected)
        if vocabulary % 8 == 0:
            columns = vocabulary // 8
            candidates = torch.empty(8, count, dtype=torch.int64, device="cuda")
            for rank, shard in enumerate(logits.chunk(8, dim=1)):
                values = shard.contiguous()
                assert candidate(values.data_ptr(), candidates[rank].data_ptr(), count, columns,
                                 vocabulary - rank * columns) == 0
            tokens.fill_(-1)
            assert merge(candidates.data_ptr(), tokens.data_ptr(), count, vocabulary) == 0
            torch.testing.assert_close(tokens, expected)


if __name__ == "__main__":
    torch.manual_seed(117)
    torch.backends.cuda.matmul.allow_tf32 = False
    for test in (projection, attention, decode_attention, normalization, greedy):
        test()
        print(test.__name__, "passed", flush=True)
