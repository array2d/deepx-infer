import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("tokenizer", type=Path)
parser.add_argument("first_header", type=Path)
parser.add_argument("second_header", type=Path)
arguments = parser.parse_args()
binary = Path("target/release/deepx-infer")
shards = [
    (arguments.first_header, 11_006_560, 24_719_106_144),
    (arguments.second_header, 192, 11_520_258_240),
]

with TemporaryDirectory(dir="target") as folder:
    root = Path(folder)
    for number, (source, header_length, size) in enumerate(shards, 1):
        with source.open("rb") as original, (root / str(number)).open("wb") as output:
            header = original.read(header_length)
            assert len(header) == header_length and header.startswith(b"GGUF")
            output.write(header)
            output.truncate(size)
    store = root / "store"
    subprocess.run([
        sys.executable, "-m", "model.qwen4", store, arguments.tokenizer, root / "1", root / "2"
    ], check=True)
    for session, prompt, cached in [("original", "Hello", 0), ("branch", "Hello world", 1)]:
        if cached:
            subprocess.run([binary, "fork-session", store, "original", session], check=True)
            subprocess.run([binary, "release-session", store, "original"], check=True)
        result = json.loads(subprocess.check_output([
            binary, "generate", store, session, "1", prompt
        ]))
        assert result["tokens"] == [0] and result["cached"] == cached
        assert result["key_value_cache"]["restored_bytes"] == cached * 10 * 1024 * 4
        print("Zero-filled Qwen4 layout", result, flush=True)
