import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def fixture(source, directory):
    (directory / "config.json").write_bytes((source / "config.json").read_bytes())
    for layer in range(3):
        name = f"model-{44 + layer:05}-of-00048.safetensors"
        with (source / name).open("rb") as file:
            length = file.read(8)
            header = file.read(int.from_bytes(length, "little"))
        tensors = json.loads(header)
        begin = len(header) + 8
        with (directory / name).open("wb") as file:
            file.write(length + header)
            file.truncate(begin + max(tensor["data_offsets"][1] for tensor in tensors.values()))
            for key, tensor in tensors.items():
                start, end = tensor["data_offsets"]
                file.seek(begin + start)
                if "_norm." in key or ".norm." in key:
                    file.write(b"\x80\x3f" * ((end - start) // 2))
                if key.endswith(".scale"):
                    file.write(bytes([127]) * (end - start))
                if key.endswith((".main_proj.weight", ".wkv.weight")):
                    file.write(b"\x38")
                if "markov_head." in key:
                    for token in range(8):
                        file.seek(begin + start + token * 512 + (token + int(".embed." in key)) * 2)
                        file.write(b"\x80\x3f")
                if "confidence_head." in key:
                    file.seek(begin + start + 10240)
                    file.write(b"\x80\x3f" * 256)


def kernels(checkpoint):
    import torch
    from deepseek_indexer import kernel
    torch.manual_seed(408)
    library = ctypes.CDLL(str(Path("target/libinference.so").resolve()))
    dispatch = kernel(library, "dispatch_draft", 9, 0)
    inputs = torch.randn((5, 5120), device="cuda")
    scores = torch.randn((5, 128), device="cuda")
    bias = torch.randn(128, device="cuda")
    routes = torch.empty((5, 3, 2), device="cuda")
    records = torch.empty((16, 3), dtype=torch.int64, device="cuda")
    indices = torch.empty((5, 6), dtype=torch.int32, device="cuda")
    shared = torch.empty_like(inputs)
    routed = torch.empty_like(inputs, dtype=torch.bfloat16)
    dispatch(inputs, scores, bias, inputs, routes, records, indices, routed, shared)
    probabilities = torch.nn.functional.softplus(scores).sqrt()
    selected = (probabilities + bias).topk(3, dim=1).indices.sort().values
    values = probabilities.gather(1, selected)
    assert torch.equal(routes[:, :, 0].long(), selected)
    torch.testing.assert_close(routes[:, :, 1], values / values.sum(1, keepdim=True) * 1.5)
    assert torch.equal(shared, routed.float())
    assert records[0, 0] == 15 and (indices[:, 3:] == -1).all()
    assert torch.equal(indices[:, :3].flatten(), torch.arange(15, device="cuda"))
    assert torch.equal(records[1:, 0], inputs.data_ptr() + selected.flatten() * (3 * 2304 * 5120 * 17 // 32))
    assert torch.equal(records[1:, 1], torch.arange(15, device="cuda") // 3)
    assert torch.equal(records[1:, 2], routes[:, :, 1].contiguous().view(torch.int32).flatten())
    if checkpoint:
        path = checkpoint / "model-00046-of-00048.safetensors"
        with path.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            tensors = json.loads(file.read(length))
        source = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)

        def weight(name):
            tensor = tensors[f"mtp.2.{name}.weight"]
            assert tensor["dtype"] == "BF16"
            start, end = tensor["data_offsets"]
            return source[8+length+start:8+length+end].view(torch.bfloat16).view(tensor["shape"]).cuda().float()

        embedding = weight("markov_head.embed")
        head = weight("markov_head.head")
        projection = weight("confidence_head.proj").flatten()
    else:
        embedding = torch.randn((129280, 256), device="cuda").bfloat16().float()
        head = (torch.randn_like(embedding) / 16).bfloat16().float()
        projection = (torch.randn(5376, device="cuda") / 64).bfloat16().float()
    markov = kernel(library, "markov_bias", 4, 0)
    greedy = kernel(library, "select_greedy_tokens", 2, 1)
    confidence = kernel(library, "draft_confidence", 5, 0)
    tokens = torch.zeros(6, device="cuda", dtype=torch.int32)
    tokens[0] = 128799
    logits = torch.randn((5, 129280), device="cuda")
    expected = logits.clone()
    for index in range(5):
        previous = tokens[index]
        expected[index] += head @ embedding[previous]
        markov(embedding, head, logits[index], previous)
        greedy(logits[index], tokens[index + 1], 1)
        assert tokens[index + 1] == expected[index].argmax()
    torch.testing.assert_close(logits, expected, atol=2e-4, rtol=2e-5)
    output = torch.empty(5, device="cuda")
    confidence(embedding, inputs, tokens, projection, output)
    reference = torch.sigmoid(torch.cat((inputs, embedding[tokens[:-1]]), 1) @ projection)
    torch.testing.assert_close(output, reference, atol=2e-5, rtol=2e-5)
    print("DSpark routing, Markov and confidence passed", tokens.tolist(),
          (logits - expected).abs().max().item(), (output - reference).abs().max().item())


def verify(source):
    with tempfile.TemporaryDirectory(dir="target") as directory:
        root = Path(directory).resolve()
        store = root / "store"
        fixture(source, root)
        command = [sys.executable, "-m", "model.deepseek_v41", "dspark", str(store), str(root)]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as owner:
            try:
                report = json.loads(owner.stdout.readline())
                assert report["tensors"] == 2401 and report["device_bytes"] == 8069292936, report
                duplicate = subprocess.run(command, capture_output=True, text=True, timeout=60)
                assert duplicate.returncode != 0 and "already resident" in duplicate.stderr, duplicate
                for file in root.glob("*.safetensors"):
                    file.unlink()
                subprocess.run(["cargo", "test", "--release", "--locked", "--lib",
                                "nn::modules::transformer::deepseek::dspark::history::synthetic_checkpoint",
                                "--", "--ignored", "--exact", "--nocapture"],
                               env=dict(os.environ, INKSTONE_BENCHMARK_STORE=str(store)), check=True)
            finally:
                owner.terminate()
                owner.wait(timeout=30)
            assert owner.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    arguments = parser.parse_args()
    if arguments.fixture:
        verify(arguments.fixture)
    kernels(arguments.checkpoint)
