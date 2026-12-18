import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("tokenizer", type=Path)
parser.add_argument("first_header", type=Path)
parser.add_argument("second_header", type=Path)
arguments = parser.parse_args()
binary = Path("target/release/inkstone")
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
        binary, "publish-jade", store, arguments.tokenizer, root / "1", root / "2"
    ], check=True)
    for prompt, cached in [("Hello", 0), ("Hello world", 1)]:
        result = json.loads(subprocess.check_output([
            binary, "generate", store, "synthetic", "1", prompt
        ]))
        assert result["tokens"] == [0] and result["cached"] == cached
        print("Zero-filled Qwen4 layout", result, flush=True)
