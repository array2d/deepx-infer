import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
arguments = parser.parse_args()
binary = Path("target/release/inkstone")
parameters = json.loads((arguments.model / "config.json").read_text())
layers = parameters["num_hidden_layers"]
head_width = parameters["hidden_size"] // parameters["num_attention_heads"]
row_bytes = 2 * parameters["num_key_value_heads"] * head_width * 4
prompt = " hello" * 130 + " world"
divergence = " hello" * 128 + " there world"


def generate(session, text, cached):
    result = json.loads(subprocess.check_output([binary, "generate", store, session, "12", text]))
    activity = result["key_value_cache"]
    consumed = result["prompt_tokens"] + len(result["tokens"]) - 1
    assert result["cached"] == cached, result
    assert activity == {
        "restored_pages": layers * ((cached + 127) // 128),
        "restored_bytes": layers * cached * row_bytes,
        "written_rows": layers * (consumed - cached),
        "page_allocation_calls": layers * ((consumed + 127) // 128 - (cached + 127) // 128),
    }, result
    print(session, cached, result["first_token_seconds"], activity, flush=True)
    return result


with TemporaryDirectory(dir="target") as store:
    subprocess.run([binary, "publish", store, arguments.model], check=True)
    cold, restored = [], []
    for trial in range(3):
        session = f"original-{trial}"
        first = generate(session, prompt, 0)
        assert first["prompt_tokens"] == 131
        repeat = generate(session, prompt, 130)
        assert first["tokens"] == repeat["tokens"]
        cold.append(first["first_token_seconds"])
        restored.append(repeat["first_token_seconds"])
    subprocess.run([binary, "fork-session", store, session, "branch"], check=True)
    rejected = subprocess.run([binary, "fork-session", store, session, "branch"], capture_output=True)
    assert rejected.returncode and b"already exists" in rejected.stderr
    branch = generate("branch", divergence, 128)
    assert generate(session, prompt, 130)["tokens"] == first["tokens"]
    subprocess.run([binary, "release-session", store, session], check=True)
    assert generate(session, divergence, 0)["tokens"] == branch["tokens"]
    assert generate("branch", divergence, branch["prompt_tokens"] - 1)["tokens"] == branch["tokens"]
    print(json.dumps(dict(model=arguments.model.name, cold_seconds=median(cold),
                          restored_seconds=median(restored), speedup=median(cold)/median(restored))))
