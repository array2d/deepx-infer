import argparse
import json
from pathlib import Path
import subprocess
import sys


reference = """import torch


def parameters():
    return []


def inputs(rows, columns, batch):
    vector = torch.randint(-8, 9, (batch, columns), device="cuda").float()
    weight = torch.randint(-8, 9, (rows, columns), device="cuda").float().to(torch.float8_e4m3fn).view(torch.uint8)
    scale = torch.randint(124, 128, (rows // 32, columns // 32), device="cuda", dtype=torch.uint8)
    return vector, weight, scale


class Projection:
    def __call__(self, vector, weight, scale):
        matrix = weight.view(torch.float8_e4m3fn).float()
        matrix.view(scale.size(0), 32, scale.size(1), 32).mul_(torch.exp2(scale.float() - 127)[:, None, :, None])
        return (vector @ matrix.T).bfloat16().float()
"""


def candidate(tile, warps, unroll):
    source = Path("tilelang_kernels/float8.py").read_text().split("def tensor_core_projection")[0]
    source = source.replace('"pragma_unroll_factor": 8', f'"pragma_unroll_factor": {unroll}')
    return source + f"""import tilelang
import torch
from functools import cache


@cache
def compiled():
    return tilelang.compile(projection_float8({tile}, {warps}))


def forward(vector, weight, scale):
    batch, columns = vector.shape
    rows = weight.size(0)
    result = torch.empty((batch, rows), dtype=torch.float32, device=vector.device)
    compiled()(vector.view(batch // {tile}, {tile}, 1, columns // 32, 32),
               result.view(batch // {tile}, {tile}, 1, 1, rows // 32, 32),
               weight.view(1, rows // 32, 32, columns // 32, 32),
               scale.view(1, rows // 32, columns // 32))
    return result
"""


def tensor(name, shape, dtype="float32"):
    return dict(name=name, shape=shape, ndim=len(shape), dtype=dtype, contiguous=True)


def task(directory, rows, columns, batch):
    directory.mkdir(parents=True)
    specification = dict(
        name="deepseek_attention_output", inputs=[tensor("vector", [batch, columns]),
            tensor("weight", [rows, columns], "uint8"), tensor("scale", [rows // 32, columns // 32], "uint8")],
        outputs=[tensor("result", [batch, rows])],
        reference=dict(module="reference.py", model="Projection", init_factory="parameters", input_factory="inputs"),
        candidate=dict(module="projection.py"), evaluation=dict(device="cuda", iterations=51, warmup=10),
        computation=dict(forward=[dict(defines="result", uses=["vector", "weight", "scale"],
                                        expr="round_float16_e8m7(vector @ decode_float8_e4m3(weight, scale).T)")]),
        validation=dict(seed=357, determinism=dict(mode="bitwise", repeats=2),
                        forward=dict(atol=0, rtol=0), backward=dict(required=False),
                        cases=[dict(factory_kwargs=dict(rows=rows, columns=columns, batch=batch))]))
    (directory / "operator.json").write_text(json.dumps(specification, indent=2))
    (directory / "reference.py").write_text(reference)
    tile = min(batch, 8)
    choices = {"seed": (tile, 4, 8), "narrow": (tile, 1, 32), "paired": (min(tile, 4), 1, 16)}
    for name, parameters in choices.items():
        (directory / name).mkdir()
        (directory / name / "projection.py").write_text(candidate(*parameters))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kernelagent", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batch", type=int, choices=[1, 8, 16, 32], default=8)
    options = parser.parse_args()
    operator = options.directory / "operator"
    task(operator, 640, 8192, options.batch)
    command = [sys.executable, options.kernelagent / "optimize.py"]
    subprocess.run([*command, "check", operator], check=True)
    subprocess.run([*command, "run", operator, "--candidate", operator / "narrow", "--candidate", operator / "paired",
                    "--runs", options.directory / "runs", "--seconds", "1200", "--final-seconds", "180"], check=True)
