import argparse
import json
import mmap
from pathlib import Path
import subprocess
import sys

import torch


def quantize(vector):
    blocks = vector.bfloat16().float().view(-1, 32)
    peak = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(peak / 448)))
    return ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten()


def reference(shard, layer, vector):
    prefix = f"layers.{layer}.ffn."
    length = int.from_bytes(shard[:8], "little")
    metadata = json.loads(shard[8:8 + length])

    def tensor(name, dtype):
        entry = metadata[prefix + name]
        start, end = entry["data_offsets"]
        return torch.frombuffer(shard, dtype=dtype, count=(end - start) // dtype.itemsize,
                                offset=8 + length + start).view(entry["shape"])

    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])

    def expert(name, coefficient, packed):
        def project(part, activation):
            path = name + "." + part
            exponent = tensor(path + ".scale", torch.uint8)
            assert not (exponent == 255).any()
            scale = torch.exp2(exponent.float() - 127)
            if packed:
                pairs = tensor(path + ".weight", torch.uint8)
                codes = torch.stack([pairs & 15, pairs >> 4], dim=-1).flatten(1)
                matrix = levels[codes.long()]
            else:
                matrix = tensor(path + ".weight", torch.float8_e4m3fn).float()
                scale = scale.repeat_interleave(32, 0)
            weight = matrix * scale.repeat_interleave(32, 1)
            return torch.mv(weight, activation).bfloat16().float()

        activation = quantize(vector)
        gate = project("w1", activation).clamp_max(10)
        up = project("w3", activation).clamp(-10, 10)
        hidden = torch.nn.functional.silu(gate) * up * coefficient
        return project("w2", quantize(hidden))

    router = tensor("gate.weight", torch.bfloat16).float()
    scores = torch.nn.functional.softplus(router @ vector).sqrt()
    selected = (scores + tensor("gate.bias", torch.float32)).topk(6).indices.sort().values
    coefficients = scores[selected] / (scores[selected].sum() + 1e-20) * 1.5
    total = torch.zeros_like(vector)
    for index, coefficient in zip(selected.tolist(), coefficients, strict=True):
        total += expert(f"experts.{index}", coefficient, True)
    total += expert("shared_experts", 1.0, False)
    return selected.tolist(), coefficients, total.bfloat16().float()


def start(command):
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    ready = json.loads(process.stdout.readline())
    print(ready, flush=True)
    return process, ready


def stop(process):
    process.stdin.close()
    assert process.wait(timeout=120) == 0


def evaluate(process, layer, vector):
    print(json.dumps(dict(layer=layer, input=vector.tolist())), file=process.stdin, flush=True)
    return json.loads(process.stdout.readline())


def verify():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0])
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--share", action="store_true")
    arguments = parser.parse_args()
    index = json.loads((arguments.model / "model.safetensors.index.json").read_text())["weight_map"]
    command = ["target/release/inkstone", "deepseek-experts", arguments.store]
    if not arguments.resident:
        assert len(arguments.layers) == 1
        command.append(str(arguments.layers[0]))
    owner, ready = start([sys.executable, "-m", "model.deepseek_v41", "resident", *command[2:]])
    runtime = reader = None
    try:
        assert sum(item["experts"] for item in ready["devices"]) == 384
        runtime, opened = start(command)
        assert all(item["imported_layers"] == item["layers"] for item in opened["devices"])
        frame = [command[0], "expert-frame", arguments.store, opened["frame"]]
        assert json.loads(subprocess.check_output(frame)) == {"instruction": "waiting"}
        if arguments.share:
            reader, imported = start(command)
            assert all(item["imported_layers"] == item["layers"] for item in imported["devices"])
        for layer in arguments.layers:
            generator = torch.Generator().manual_seed(51 + layer)
            vector = torch.randn(5120, generator=generator).bfloat16().float()
            result = evaluate(runtime, layer, vector)
            state = json.loads(subprocess.check_output(frame))
            assert state == dict(instruction="return", layer=layer, input_elements=5120,
                                 output_elements=5120, routes=result["routes"]), (state, result["routes"])
            if reader:
                assert opened["frame"] != imported["frame"]
                assert evaluate(reader, layer, vector) == result
            path = arguments.model / index[f"layers.{layer}.ffn.gate.weight"]
            with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as shard:
                selected, coefficients, expected = reference(shard, layer, vector)
            actual = torch.tensor(result["output"])
            observed = [item["expert"] for item in result["routes"]]
            difference = (actual - expected).abs()
            relative = difference.norm() / expected.norm()
            print(dict(layer=layer, expected=selected, observed=observed,
                       relative_error=relative.item(), maximum_error=difference.max().item()), flush=True)
            assert observed == selected
            torch.testing.assert_close(torch.tensor([item["coefficient"] for item in result["routes"]]),
                                       coefficients, rtol=1e-5, atol=1e-6)
            assert actual.shape == (5120,) and relative < 0.01
        stop(owner)
        assert evaluate(runtime, layer, vector) == result
        if reader:
            assert evaluate(reader, layer, vector) == result
    finally:
        for process in (reader, runtime, owner):
            if process and process.poll() is None:
                stop(process)


if __name__ == "__main__":
    verify()
