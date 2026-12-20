from kernel_library import kernel_library
import argparse
import ctypes
import json
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch


def kernels():
    torch.manual_seed(127)
    library = ctypes.CDLL(str(kernel_library().resolve()))
    project = library.project_float16_e8m7
    project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    convolution = library.draft_convolution
    convolution.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
    attention = library.attend_draft
    attention.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    source = torch.randn(8, 4096, device="cuda")
    projection = torch.randn(1024, 4096, device="cuda").bfloat16()
    delta = torch.empty(8, 2, 2, 256, device="cuda")
    assert project(projection.data_ptr(), source.data_ptr(), delta.data_ptr(), 1024, 4096, 8) == 0
    expected = source @ projection.float().T
    torch.testing.assert_close(delta.view_as(expected), expected, atol=0.0003, rtol=0.0001)
    kernel = torch.randn(2, 2, 4096, device="cuda")
    result = torch.empty_like(source)
    for side in range(2):
        assert convolution(source.data_ptr(), delta.data_ptr(), kernel.data_ptr(), result.data_ptr(), side) == 0
        coefficients = kernel[side] + delta[:, side].repeat_interleave(16, -1)
        expected = source * coefficients[:, 0]
        expected[1:] += source[:-1] * coefficients[1:, 1]
        torch.testing.assert_close(result, expected)
    pages = torch.randn(17, 5, 128, 2, 8, 128, device="cuda")
    table = torch.tensor([page.data_ptr() for page in pages], device="cuda", dtype=torch.int64)
    for start, end in [(0, 8), (125, 133), (130, 2186), (4096, 4128)]:
        records = torch.tensor([[table.data_ptr(), end - 1, start]] * 8, device="cuda", dtype=torch.int64)
        assert attention(source.data_ptr(), records.data_ptr(), result.data_ptr(), 4) == 0
        rows = torch.arange(start, end, device="cuda") % 2176
        keys, values = pages[rows // 128, 4, rows % 128].unbind(1)
        scores = torch.einsum("sghd,tgd->sght", source.view(8, 8, 4, 128), keys) / 128 ** 0.5
        expected = torch.einsum("sght,tgd->sghd", scores.softmax(-1), values)
        torch.testing.assert_close(result.view_as(expected), expected, atol=0.00002, rtol=0.0001)
    select = library.select_draft_tokens
    select.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2
    vocabulary = 151936
    logits = torch.zeros(7, vocabulary, device="cuda")
    projected = torch.randint(-2, 3, (7, 256), device="cuda").float()
    predecessor, successor = [torch.randint(-2, 3, (vocabulary, 256), dtype=torch.int8,
                                            device="cuda").bfloat16() for _ in range(2)]
    keys = torch.empty(7 * 153 * 16, device="cuda", dtype=torch.int64)
    tokens = torch.empty(7, device="cuda", dtype=torch.int32)
    for count in (1, 3, 7):
        logits.random_(-128, 128)
        logits[0].fill_(1.)
        logits[-1, -16:] = 500.
        anchor = vocabulary - 1
        tokens.fill_(-1)
        assert select(logits.data_ptr(), projected.data_ptr(), predecessor.data_ptr(), successor.data_ptr(),
                      keys.data_ptr(), tokens.data_ptr(), count, anchor) == 0
        previous = anchor
        selected = []
        for row in range(count):
            candidates = torch.argsort(logits[row], stable=True, descending=True)[:16].sort().values
            context = predecessor[previous].float() * projected[row]
            scores = logits[row, candidates] + (successor[candidates].float() * context).sum(1)
            previous = candidates[scores.argmax()].item()
            selected.append(previous)
        assert tokens.tolist() == selected + [-1] * (7 - count)
    print("DFlash2 projection, convolution, attention and draft selection passed", flush=True)


def verify(store):
    binary = "target/release/deepx-infer"
    prompt = "<|im_start|>user\n用中文简要解释为什么月亮有圆缺。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    def configure(name, value):
        subprocess.run([binary, "configure", store, "/inference/decoding/" + name, str(value)], check=True)

    def generate(name, window):
        configure("speculative_tokens", window)
        result = json.loads(subprocess.check_output([binary, "generate", store, name, "64", prompt]))
        print(name, result["decoding"], result["decode_tokens_per_second"], flush=True)
        return result

    subprocess.run([binary, "configure", store, "/inference/device/transfers/reject_inference_downloads", "true"], check=True)
    baseline = generate("baseline", 0)
    draft = generate("draft", 7)
    replay = generate("draft", 7)
    assert baseline["tokens"] == draft["tokens"] == replay["tokens"]
    assert baseline["stopped"] == draft["stopped"] == replay["stopped"]
    assert draft["cached"] == 0 and draft["decoding"]["model_proposals"] > 0
    assert 0 < draft["decoding"]["model_accepted_tokens"] < draft["decoding"]["model_proposals"]
    assert replay["decoding"]["session_proposals"] > 0
    pattern = "春[0-9]{5}秋"
    for key, value in dict(grammar=pattern, seed=3701, temperature=0.7, top_p=0.92, min_p=0.03,
                           frequency_penalty=0.3, presence_penalty=0.25).items():
        configure(key, value)
    sampled = generate("sampled", 0)
    constrained = generate("constrained", 8)
    assert re.fullmatch(pattern, sampled["text"])
    assert sampled["tokens"] == constrained["tokens"] and sampled["stopped"] == constrained["stopped"]
    assert constrained["decoding"]["model_proposals"] > constrained["decoding"]["model_accepted_tokens"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    arguments = parser.parse_args()
    kernels()
    with TemporaryDirectory(dir="target") as directory:
        subprocess.run([sys.executable, "-m", "model.dflash2", directory, arguments.model, arguments.draft], check=True)
        verify(directory)
