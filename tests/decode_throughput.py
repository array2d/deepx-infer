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
prompt = ", ".join(str(number) for number in range(1, 44)) + ","
rates = []

with TemporaryDirectory(dir="target") as store:
    subprocess.run([sys.executable, "-m", f"model.{arguments.loader}", store, arguments.model], check=True)
    for trial in range(3):
        result = json.loads(subprocess.check_output([
            binary, "generate", store, str(trial), "128", prompt
        ]))
        assert result["cached"] == 0 and len(result["tokens"]) == 128
        subprocess.run([binary, "release-session", store, str(trial)], check=True)
        rates.append(result["decode_tokens_per_second"])
        print(arguments.model.name, result["prompt_tokens"], rates[-1], flush=True)
print(arguments.model.name, "median", median(rates), "tokens/s")
