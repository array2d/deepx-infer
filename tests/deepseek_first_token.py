import argparse
import json
import mmap
from pathlib import Path
import subprocess
import sys

import torch
from safetensors import safe_open

from deepseek_experts import quantize, reference


def rounded(values):
    return values.bfloat16().float()


def partition(mixes, scale, base):
    before = torch.sigmoid(mixes[:4] * scale[0] + base[:4]) + 1e-6
    after = 2 * torch.sigmoid(mixes[4:8] * scale[1] + base[4:8])
    residual = (mixes[8:] * scale[2] + base[8:]).view(4, 4).softmax(-1) + 1e-6
    residual /= residual.sum(0) + 1e-6
    for _ in range(19):
        residual /= residual.sum(1, keepdim=True) + 1e-6
        residual /= residual.sum(0) + 1e-6
    return before, after, residual


def compressed_row(values):
    blocks = values.view(-1, 16)
    scale = (blocks.abs().amax(1, keepdim=True) / 6).clamp_min(2 ** -9).to(torch.float8_e4m3fn).float()
    normalized = (blocks / scale).clamp(-6, 6)
    step = torch.where(normalized.abs() < 2, 0.5, torch.where(normalized.abs() < 4, 1.0, 2.0))
    return rounded((normalized / step).round() * step * scale).flatten()


@torch.inference_mode()
def first_token(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name, rows=None):
        with safe_open(directory / index[name], framework="pt", device="cpu") as archive:
            data = archive.get_slice(name)
            if rows is not None:
                return torch.cat([data[row:row + 1].float() for row in rows])
            return archive.get_tensor(name).float()

    def normalize(name, values):
        return rounded(torch.nn.functional.rms_norm(values, values.shape, tensor(name + ".weight"), 1e-20))

    def project(name, values, groups=1):
        weight = tensor(name + ".weight")
        scales = tensor(name + ".scale")
        weight.view(scales.size(0), 32, scales.size(1), 32).mul_(scales[:, None, :, None])
        product = torch.bmm(weight.view(groups, -1, weight.size(1)), quantize(values).view(groups, -1, 1))
        return rounded(product.flatten())

    positions, = json.loads(subprocess.check_output([
        sys.executable, "-m", "model.deepseek_v41", "engram-rows", directory / "tokenizer.json", "[0]"
    ]))
    hidden = tensor("embed.weight", [0]).repeat(4, 1)
    previous = torch.tensor([1., 0., 0., 0.])
    for layer in range(40):
        prefix = f"layers.{layer}."
        if layer in (1, 14):
            path = prefix + "engram."
            rows = positions[(1, 14).index(layer)]
            values = tensor(path + "embed.weight", rows).view(24, 8, 32)
            factors = tensor(path + "embed.scale", rows)
            projected = project(path + "wkv", rounded(values * factors[:, :, None]).flatten()).view(5, -1)
            keys, value = projected[:4], projected[4]
            weight = tensor(path + "q_weight") * tensor(path + "k_weight")
            scale = (keys.square().mean(-1) + 1e-20).rsqrt() * (hidden.square().mean(-1) + 1e-20).rsqrt()
            dot = (hidden * weight * keys).sum(-1) * scale / (5120 ** 0.5)
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
            hidden = rounded(hidden + gate[:, None] * value)
        for name in ("attn", "ffn"):
            path = prefix + "hc_" + name
            mixes = (tensor(path + "_fn") @ hidden.flatten()) * (hidden.square().mean() + 1e-20).rsqrt()
            inputs = normalize(prefix + name + "_norm", rounded(previous @ hidden))
            previous, after, residual = partition(mixes, tensor(path + "_scale"), tensor(path + "_base"))
            if name == "attn":
                path = prefix + "attn."
                latent = normalize(path + "q_norm", project(path + "wq_a", inputs))
                query = project(path + "wq_b", latent).view(64, 512)
                window = quantize(normalize(path + "kv_norm", project(path + "wkv", inputs)))
                if layer == 20:
                    pooled = rounded(tensor(path + "compressor.wkv.weight") @ inputs)
                    compressed = compressed_row(normalize(path + "compressor.norm", pooled))
                history = torch.stack([window, compressed] if layer >= 20 else [window])
                scores = query @ history.T / (512 ** 0.5)
                peak = scores.amax(-1, keepdim=True)
                probability = (scores - peak).exp()
                divisor = probability.sum(-1, keepdim=True) + (tensor(path + "attn_sink")[:, None] - peak).exp()
                attended = rounded(rounded(probability) @ history / divisor)
                output = project(path + "wo_b", project(path + "wo_a", attended.flatten(), 8))
            else:
                with (directory / index[prefix + "ffn.gate.weight"]).open("rb") as file:
                    with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as shard:
                        _, _, output = reference(shard, layer, inputs)
            hidden = rounded(after[:, None] * output + residual.T @ hidden)
        print(json.dumps(dict(layer=layer, norm=hidden.norm().item())), flush=True)
    logits = tensor("head.weight") @ normalize("norm", rounded(previous @ hidden))
    assert torch.isfinite(logits).all()
    return logits.topk(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("store", type=Path)
    arguments = parser.parse_args()
    result = json.loads(subprocess.check_output([
        "target/release/deepx-infer", "generate", arguments.store, "first-token", "1", "<｜begin▁of▁sentence｜>"
    ]))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    assert result["prompt_tokens"] == 1 and result["cached"] == 0
    scores, candidates = first_token(arguments.model)
    print(json.dumps(dict(candidates=candidates.tolist(), scores=scores.tolist())), flush=True)
    assert result["tokens"] == [candidates[0].item()]
