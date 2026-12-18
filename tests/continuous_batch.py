import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import urllib.error
import urllib.request


binary = Path("target/release/inkstone")
questions = [
    "Write the numbers 1 to 100, separated by commas.",
    "请用三句话解释为什么月亮有圆缺。",
    "Write a Python function to sort a list of integers.",
    "Give a detailed explanation of the water cycle.",
]


def configure(path, value):
    subprocess.run([binary, "configure", store, "/inference/" + path, str(value)], check=True)


def generate(name, prompt, count):
    return json.loads(subprocess.check_output([binary, "generate", store, name, str(count), prompt]))


def verify_candidates():
    prompt = " hello" * 126
    configure("batch/prefill_tokens", 1)
    baseline = generate("baseline", prompt, 24)
    configure("batch/prefill_tokens", 8)
    initial = generate("history", prompt, 24)
    assert initial["tokens"] == baseline["tokens"]
    configure("decoding/speculative_tokens", 4)
    replay = generate("history", prompt, 24)
    assert replay["tokens"] == baseline["tokens"]
    assert replay["decoding"]["session_proposals"] > 0
    assert replay["decoding"]["accepted_tokens"] > 0
    assert replay["decoding"]["iterations"] < len(replay["tokens"])
    assert replay["key_value_cache"]["written_rows"] == layers * len(replay["tokens"])
    generate("mismatch", prompt + " wrong wrong wrong wrong", 1)
    rejected = generate("mismatch", prompt, 24)
    assert rejected["tokens"] == baseline["tokens"]
    assert rejected["decoding"]["proposed_tokens"] > rejected["decoding"]["accepted_tokens"]
    assert rejected["key_value_cache"]["written_rows"] == layers * len(rejected["tokens"])
    assert generate("mismatch", prompt, 24)["tokens"] == baseline["tokens"]
    for name, result in [("baseline", baseline), ("replay", replay), ("mismatch", rejected)]:
        print(name, result["decoding"], result["decode_tokens_per_second"], flush=True)
    configure("decoding/speculative_tokens", 0)


def request(index, session, count=24, stream=False, speculative=0):
    body = dict(model=model_name, messages=[dict(role="user", content=questions[index])],
                session=session, max_tokens=count, stream=stream, speculative_tokens=speculative)
    return urllib.request.urlopen(urllib.request.Request(
        address + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    ), timeout=180)


def complete(index, session, count=24, speculative=0):
    with request(index, session, count, speculative=speculative) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"], result["usage"]


def trial(workers):
    configure("batch/maximum_requests", workers)
    start = monotonic()
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(complete, index, f"trial-{workers}-{index}") for index in range(4)]
        results = [job.result() for job in jobs]
    seconds = monotonic() - start
    tokens = sum(usage["completion_tokens"] for _, usage in results)
    peak = max(usage["decoding"]["peak_batch_requests"] for _, usage in results)
    assert peak == workers, results
    print(dict(peak=peak, generated=tokens, elapsed=seconds, tokens_per_second=tokens/seconds), flush=True)
    return [text for text, _ in results]


def verify_service():
    configure("cache/reuse_prompt", "false")
    complete(0, "warm", 1)
    serial = trial(1)
    assert trial(4) == serial
    with request(0, "stream", 64, True) as response:
        events = (line[6:].strip() for line in response if line.startswith(b"data: "))
        assert json.loads(next(events))["choices"][0]["delta"]["role"] == "assistant"
        first = json.loads(next(events))["choices"][0]["delta"]["content"]
        try:
            complete(0, "stream", 1)
            raise AssertionError("duplicate active session")
        except urllib.error.HTTPError as error:
            assert error.code == 409
        _, usage = complete(1, "late", 2)
        assert usage["decoding"]["peak_batch_requests"] == 2
        rest = list(events)
        assert rest[-1] == b"[DONE]"
        text = first + "".join(json.loads(item)["choices"][0]["delta"].get("content", "") for item in rest[:-1])
        assert text.startswith(serial[0])
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(complete, index, None, 24, 3) for index in range(4)]
        assert [job.result()[0] for job in jobs] == serial
    configure("cache/reuse_prompt", "true")
    configure("decoding/temperature", 0.7)
    configure("decoding/top_k", 20)
    configure("decoding/top_p", 0.9)
    configure("decoding/seed", 3701)
    configure("decoding/repetition_penalty", 1.1)
    first = complete(2, "sample")
    second = complete(2, "sample", speculative=4)
    assert second[0] == first[0] and second[1]["decoding"]["accepted_tokens"] > 0
    print("sampled replay", second[1]["decoding"], flush=True)
    print("streaming, late arrival, duplicate exclusion, anonymous sessions and replay passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--loader", default="qwen3")
    parser.add_argument("--service-only", action="store_true")
    arguments = parser.parse_args()
    if bool(arguments.store) == bool(arguments.model):
        parser.error("supply a Qwen3 model or a dedicated initialized test store")
    with (nullcontext(arguments.store) if arguments.store else TemporaryDirectory(dir="target")) as store:
        if arguments.model:
            layers = json.loads((arguments.model / "config.json").read_text())["num_hidden_layers"]
            subprocess.run([sys.executable, "-m", "model." + arguments.loader, store, arguments.model], check=True)
            if not arguments.service_only:
                verify_candidates()
        original = json.loads(subprocess.check_output([binary, "configuration", store]))
        model_name = original["/inference/service/model_name"]
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        address = f"http://127.0.0.1:{port}"
        process = subprocess.Popen([binary, "serve", store, str(port)])
        try:
            deadline = monotonic() + 90
            while process.poll() is None and monotonic() < deadline:
                try:
                    with urllib.request.urlopen(address + "/health", timeout=2) as health:
                        assert json.load(health)["status"] == "ok"
                    break
                except OSError:
                    sleep(0.1)
            else:
                raise RuntimeError("service unavailable")
            verify_service()
        finally:
            process.terminate()
            process.wait(timeout=15)
            if arguments.store:
                for name in ("batch/maximum_requests", "cache/reuse_prompt", "decoding/temperature",
                             "decoding/top_k", "decoding/top_p", "decoding/seed", "decoding/repetition_penalty"):
                    value = original["/inference/" + name]
                    configure(name, json.dumps(value))
