import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import urllib.error
import urllib.request
from uuid import uuid4

from deepseek_batch_profile import verify_transfers


binary = Path("target/release/deepx-infer")
questions = [
    "Write the numbers 1 to 100, separated by commas.",
    "请用三句话解释为什么月亮有圆缺。",
    "Write a Python function to sort a list of integers.",
    "Give a detailed explanation of the water cycle.",
    " hello" * 160,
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
    initial = json.loads(subprocess.check_output(
        [binary, "generate", store, "history", "24", "--stdin"], input=prompt.encode()
    ))
    assert initial["prompt_tokens"] == baseline["prompt_tokens"]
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


def request(index, session, count=24, stream=False, speculative=0, **sampling):
    if session:
        session = experiment + session
        sessions.add(session)
    body = dict(model=model_name, messages=[dict(role="user", content=questions[index])],
                session=session, max_tokens=count, stream=stream, speculative_tokens=speculative, **sampling)
    return urllib.request.urlopen(urllib.request.Request(
        address + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    ), timeout=180)


def complete(index, session, count=24, speculative=0, **sampling):
    with request(index, session, count, speculative=speculative, **sampling) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"], result["usage"]


def trial(workers, expected_peak=None):
    configure("batch/maximum_requests", workers)
    start = monotonic()
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(complete, index, f"trial-{workers}-{index}") for index in range(4)]
        results = [job.result() for job in jobs]
    seconds = monotonic() - start
    tokens = sum(usage["completion_tokens"] for _, usage in results)
    peak = max(usage["decoding"]["peak_batch_requests"] for _, usage in results)
    assert peak == (workers if expected_peak is None else expected_peak), results
    print(dict(peak=peak, generated=tokens, elapsed=seconds, tokens_per_second=tokens/seconds), flush=True)
    return [text for text, _ in results]


def verify_page_budget():
    context = original["/inference/generation/maximum_context_tokens"]
    indexed = model_name == "DeepSeek-V4.1-Flash" and context > 512
    serial = trial(1)
    with request(0, "interrupted", 64, True) as stream:
        assert stream.readline().startswith(b"data: ")
    try:
        complete(1, "excess", min(context - 64, 32768) if indexed else 257)
    except urllib.error.HTTPError as error:
        assert error.code == 400 and b"page budget" in error.read()
    else:
        raise AssertionError("request exceeds the configured cache budget")
    assert trial(4, 1 if indexed else 2) == serial
    assert complete(0, "interrupted", 1)[1]["completion_tokens"] == 1
    print("admission, interrupted stream, queue progress and oversized request rejection passed", flush=True)


def verify_mixed(profile):
    configure("cache/reuse_prompt", "false")
    configure("batch/maximum_requests", 4)
    configure("batch/maximum_tokens", 8)
    configure("batch/prefill_tokens", 8)
    counts = [24, 5, 11, 17]
    serial = [complete(index, f"reference-{index}", count) for index, count in enumerate(counts)]
    start = profile.stat().st_size
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(complete, index, f"mixed-{index}", count) for index, count in enumerate(counts)]
        results = [job.result() for job in jobs]
    with profile.open("rb") as stream:
        stream.seek(start)
        steps = [json.loads(line[len(b"inference-profile "):]) for line in stream if line.startswith(b"inference-profile ")]
    for (text, usage), (reference, expected) in zip(results, serial):
        assert text == reference
        for key in ("prompt_tokens", "completion_tokens"):
            assert usage[key] == expected[key]
        details = usage["prompt_tokens_details"]
        assert details["cached_tokens"] == 0
        assert details["key_value_cache"]["written_rows"] == expected["prompt_tokens_details"]["key_value_cache"]["written_rows"]
    assert max(step["requests"] for step in steps) == 4
    assert max(step["positions"] for step in steps) == 8
    assert sum(step["prefill_positions"] for step in steps) == sum(usage["prompt_tokens"] for _, usage in results)
    assert sum(step["decode_positions"] for step in steps) == sum(usage["completion_tokens"] - 1 for _, usage in results)
    assert sum(step["scores"] for step in steps) == sum(usage["completion_tokens"] for _, usage in results)
    activities = [usage["decoding"] for _, usage in results]
    assert sum(item["iterations"] for item in activities) == sum(step["requests"] for step in steps)
    assert sum(item["prefill_iterations"] for item in activities) == sum(step["requests"] - step["decode_positions"] for step in steps)
    assert sum(item["mixed_decode_iterations"] for item in activities) == sum(step["decode_positions"] for step in steps if step["prefill_positions"])
    assert sorted((item["first_sample_batch_requests"], item["first_sample_batch_positions"]) for item in activities) == sorted(
        (step["requests"], step["positions"]) for step in steps for _ in range(step["scores"] - step["decode_positions"])
    )
    mixed = 0
    for step in steps:
        assert step["verification_positions"] == 0
        assert step["positions"] == step["prefill_positions"] + step["decode_positions"]
        assert step["requests"] <= step["positions"] <= 8
        assert step["inclusive"]["schedule"]["calls"] == step["inclusive"]["forward"]["calls"] == 1
        if model_name == "DeepSeek-V4.1-Flash":
            verify_transfers(step)
        mixed += int(step["prefill_positions"] > 0 and step["decode_positions"] > 0)
    assert mixed > 0
    print(dict(steps=len(steps), mixed=mixed, tokens=sum(step["scores"] for step in steps),
               milliseconds=sum(step["nanoseconds"] for step in steps) / 1e6), flush=True)


def verify_sampling():
    pattern = "(?:北京|上海)[0-9]{4}"
    configure("decoding/min_p", 0.05)
    configure("decoding/presence_penalty", 0.25)
    configure("decoding/frequency_penalty", 0.5)
    configure("decoding/grammar", pattern)
    first, _ = complete(1, "grammar", 10)
    assert re.fullmatch(pattern, first), first
    second, usage = complete(1, "grammar", 10, 4)
    assert first == second and usage["decoding"]["accepted_tokens"] > 0
    for settings in (dict(min_p=1.1), dict(frequency_penalty=-2.1), dict(presence_penalty=3),
                     dict(grammar="["), dict(grammar="[0-9]{64}")):
        try:
            complete(1, "grammar", 1, **settings)
            raise AssertionError(settings)
        except urllib.error.HTTPError as error:
            assert error.code == 400
    replay, after = complete(1, "grammar", 10, 4)
    assert replay == first and after["decoding"]["accepted_tokens"] > 0
    with request(1, "unicode", 12, stream=True, grammar="中🪐�") as response:
        events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        assert events[-1] == b"[DONE]"
        assert "".join(json.loads(item)["choices"][0]["delta"].get("content", "") for item in events[:-1]) == "中🪐�"
    choices = [
        {},
        dict(grammar="A|B", temperature=0, presence_penalty=0, frequency_penalty=0, repetition_penalty=1),
        dict(grammar="[0-9]{6}", min_p=0.25, top_k=5, seed=7, frequency_penalty=-0.5),
        dict(grammar="", temperature=0, presence_penalty=0, frequency_penalty=0, repetition_penalty=1),
    ]
    serial = [complete(1, f"sampling-{index}", 10, **options)[0] for index, options in enumerate(choices)]
    assert serial[0] == first and serial[1] in ("A", "B") and re.fullmatch("[0-9]{6}", serial[2])
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(complete, 1, f"concurrent-{index}", 10, **options)
                for index, options in enumerate(choices)]
        results = [job.result() for job in jobs]
    assert [text for text, _ in results] == serial
    assert max(activity["decoding"]["peak_batch_requests"] for _, activity in results) > 1
    print("constrained replay and mixed sampling", serial, usage["decoding"], flush=True)


def verify_service():
    configure("cache/reuse_prompt", "false")
    complete(0, "warm", 1)
    anonymous, usage = complete(4, None, 2)
    activity = usage["prompt_tokens_details"]["key_value_cache"]
    assert usage["prompt_tokens"] > 128
    assert activity["written_rows"] == activity["published_pages"] == 0
    named, _ = complete(4, "retained", 2)
    assert named == anonymous
    branch = experiment + "branch"
    subprocess.run([binary, "fork-session", store, experiment + "retained", branch], check=True)
    sessions.add(branch)
    serial = trial(1)
    assert trial(4) == serial
    with request(0, "stream", 64, True) as response:
        events = (line[6:].strip() for line in response if line.startswith(b"data: "))
        assert json.loads(next(events))["choices"][0]["delta"]["role"] == "assistant"
        first = json.loads(next(events))["choices"][0]["delta"]["content"]
        for session, options, status in [("stream", {}, 409), ("late", {"grammar": "["}, 400)]:
            try:
                complete(0, session, 1, **options)
            except urllib.error.HTTPError as error:
                assert error.code == status
            else:
                raise AssertionError((session, status))
        _, usage = complete(1, "late", 2)
        assert usage["decoding"]["peak_batch_requests"] == 2
        rest = list(events)
        assert rest[-1] == b"[DONE]"
        choices = [json.loads(item)["choices"][0] for item in rest[:-1]]
        assert choices[-1]["finish_reason"] in ("length", "stop")
        assert all(choice["finish_reason"] is None for choice in choices[:-1])
        text = first + "".join(choice["delta"].get("content", "") for choice in choices)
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
    verify_sampling()
    print("streaming, late arrival, duplicate exclusion, anonymous sessions and replay passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--loader", default="qwen3")
    parser.add_argument("--service-only", action="store_true")
    parser.add_argument("--page-budget", action="store_true")
    parser.add_argument("--mixed-profile", type=Path)
    arguments = parser.parse_args()
    if bool(arguments.store) == bool(arguments.model):
        parser.error("supply a Qwen3 model or a dedicated initialized test store")
    with ExitStack() as cleanup:
        store = arguments.store or cleanup.enter_context(TemporaryDirectory(dir="target"))
        if arguments.model:
            layers = json.loads((arguments.model / "config.json").read_text())["num_hidden_layers"]
            subprocess.run([sys.executable, "-m", "model." + arguments.loader, store, arguments.model], check=True)
            if not arguments.page_budget and not arguments.service_only and not arguments.mixed_profile:
                verify_candidates()
        experiment = uuid4().hex + "-"
        sessions = set()
        original = json.loads(subprocess.check_output([binary, "configuration", store]))
        model_name = original["/inference/service/model_name"]
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        address = f"http://127.0.0.1:{port}"
        server = Path("target/profiled") if arguments.mixed_profile else binary
        with (arguments.mixed_profile.open("xb") if arguments.mixed_profile else nullcontext()) as diagnostics:
            if arguments.page_budget:
                configure("cache/maximum_device_pages", 3 if model_name == "DeepSeek-V4.1-Flash" else 2)
                if arguments.store:
                    cleanup.callback(configure, "cache/maximum_device_pages",
                                     original.get("/inference/cache/maximum_device_pages", "auto"))
            process = subprocess.Popen([server, "serve", store, str(port)], stderr=diagnostics)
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
            if arguments.page_budget:
                verify_page_budget()
            elif arguments.mixed_profile:
                verify_mixed(arguments.mixed_profile)
            else:
                verify_service()
        finally:
            process.terminate()
            process.wait(timeout=15)
            if arguments.store:
                configure("batch/maximum_requests", 1)
                for name in ("batch/maximum_tokens", "batch/maximum_requests", "batch/prefill_tokens",
                             "cache/reuse_prompt", "decoding/temperature",
                             "decoding/top_k", "decoding/top_p", "decoding/seed", "decoding/repetition_penalty",
                             "decoding/min_p", "decoding/presence_penalty", "decoding/frequency_penalty", "decoding/grammar"):
                    value = original["/inference/" + name]
                    configure(name, value if isinstance(value, str) else json.dumps(value))
                for session in sessions:
                    subprocess.run([binary, "release-session", store, session], check=True)
