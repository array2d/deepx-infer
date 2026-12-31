import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--loader", default="qwen3")
arguments = parser.parse_args()
binary = Path("target/release/deepx-infer")


def free_memory():
    value = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ])
    return int(value)


@contextmanager
def server(store, expected):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([binary, "serve", store, str(port)], stderr=log)
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(address + "/health", timeout=2) as response:
                        assert json.load(response)["status"] == "ok"
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                log.seek(0)
                raise RuntimeError(log.read().decode())
            log.seek(0)
            evidence = log.read().decode()
            assert expected + " shared projection weights" in evidence, evidence
            print(process.pid, evidence.strip(), flush=True)
            yield process, address
        finally:
            if process.poll() is None:
                process.terminate()
            status = process.wait(timeout=15)
            log.seek(0)
            evidence = log.read().decode()
            assert status == 0, evidence
            assert "close device" not in evidence and "close CUDA" not in evidence, evidence


def generate(address, session):
    body = dict(model="qwen", session=session, max_tokens=8, temperature=0.0,
                messages=[dict(role="user", content=" hello" * 260 + " world")])
    request = urllib.request.Request(address + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    cache = result["usage"]["prompt_tokens_details"]["key_value_cache"]
    print(session, cache, flush=True)
    return result["choices"][0]["message"]["content"], cache


with tempfile.TemporaryDirectory(dir="target") as store:
    subprocess.run([sys.executable, "-m", f"model.{arguments.loader}", store, arguments.model], check=True)
    before = free_memory()
    with server(store, "published") as (owner, first):
        reference, cold = generate(first, "first")
        assert cold["published_pages"] >= 2 and cold["device_page_hits"] == 0
        single = free_memory()
        with server(store, "opened") as (_, second):
            output, shared = generate(second, "second")
            assert output == reference and shared["device_page_hits"] >= 2
            assert shared["shared_tokens"] == shared["device_page_hits"] * 128
            double = free_memory()
            for name in ["first", "second"]:
                subprocess.run([binary, "release-session", store, name], check=True)
            output, released = generate(second, "released")
            assert output == reference and released["shared_tokens"] == released["device_page_hits"] == 0
            owner.terminate()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    urllib.request.urlopen(first + "/health", timeout=2).close()
                except urllib.error.HTTPError as error:
                    assert error.code == 503
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("publisher did not stop accepting requests")
            output, live = generate(second, "live")
            assert output == reference and live["device_page_hits"] == shared["device_page_hits"]
            assert owner.poll() is None
        assert owner.wait(timeout=15) == 0
    with server(store, "published") as (_, replacement):
        output, restored = generate(replacement, "restored")
        assert output == reference and restored["device_page_hits"] == 0
        assert restored["shared_tokens"] == shared["shared_tokens"]
        for name in ["released", "live", "restored"]:
            subprocess.run([binary, "release-session", store, name], check=True)
    print(dict(free_before=before, free_one=single, free_two=double, free_after=free_memory()))
