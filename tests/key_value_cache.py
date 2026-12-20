import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--loader", default="qwen3")
arguments = parser.parse_args()
binary = Path("target/release/deepx-infer")
parameters = json.loads((arguments.model / "config.json").read_text())
layers = parameters["num_hidden_layers"]
head_width = parameters["head_dim"]
row_bytes = 2 * parameters["num_key_value_heads"] * head_width * (2 if parameters["model_type"] == "qwen3" else 4)
prompt = " hello" * 130 + " world"
divergence = " hello" * 128 + " there world"


def generate(session, text, cached):
    run = subprocess.run([binary, "generate", store, session, "12", text], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    activity = result["key_value_cache"]
    consumed = result["prompt_tokens"] + len(result["tokens"]) - 1
    assert result["cached"] == cached, result
    assert activity == {
        "shared_tokens": cached // 128 * 128,
        "device_page_hits": 0,
        "published_pages": consumed // 128 - cached // 128,
        "restored_pages": layers * ((cached + 127) // 128),
        "restored_bytes": layers * cached * row_bytes,
        "written_rows": layers * (consumed - cached),
        "page_allocation_calls": layers * ((consumed + 127) // 128 - (cached + 127) // 128),
    }, result
    if parameters["model_type"] == "qwen3":
        transfers = [dict(field.split("=", 1) for field in line.split()[3:])
                     for line in run.stderr.splitlines() if line.startswith("warning CUDA D2H ")]
        assert all(item["phase"] == "Checkpoint" and "key_value_cache.rs:" in item["caller"]
                   for item in transfers), transfers
        assert sum(int(item["bytes"]) for item in transfers) == activity["written_rows"] * row_bytes, transfers
    print(session, cached, result["first_token_seconds"], activity, flush=True)
    return result


def release(session):
    subprocess.run([binary, "release-session", store, session], check=True)


with TemporaryDirectory(dir="target") as store:
    subprocess.run([sys.executable, "-m", f"model.{arguments.loader}", store, arguments.model], check=True)
    cold, shared, restored = [], [], []
    for trial in range(3):
        original = f"original-{trial}"
        independent = f"independent-{trial}"
        first = generate(original, prompt, 0)
        assert first["prompt_tokens"] == 131
        second = generate(independent, prompt, 128)
        release(original)
        repeat = generate(independent, prompt, 130)
        assert first["tokens"] == second["tokens"] == repeat["tokens"]
        cold.append(first["first_token_seconds"])
        shared.append(second["first_token_seconds"])
        restored.append(repeat["first_token_seconds"])
        if trial < 2:
            release(independent)
    subprocess.run([binary, "fork-session", store, independent, "branch"], check=True)
    rejected = subprocess.run([binary, "fork-session", store, independent, "branch"], capture_output=True)
    assert rejected.returncode and b"already exists" in rejected.stderr
    branch = generate("branch", divergence, 128)
    assert generate(independent, prompt, 130)["tokens"] == first["tokens"]
    release(independent)
    assert generate("branch", divergence, branch["prompt_tokens"] - 1)["tokens"] == branch["tokens"]
    release("branch")
    assert generate("fresh", divergence, 0)["tokens"] == branch["tokens"]
    print(json.dumps(dict(model=arguments.model.name, cold_seconds=median(cold),
                          shared_seconds=median(shared), restored_seconds=median(restored),
                          shared_speedup=median(cold)/median(shared))))
