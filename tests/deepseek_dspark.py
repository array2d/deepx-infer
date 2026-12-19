import argparse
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
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
