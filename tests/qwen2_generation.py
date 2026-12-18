import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
from urllib.error import HTTPError

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--port", type=int, default=18087)
arguments = parser.parse_args()
binary = Path("target/release/inkstone")
tokenizer = AutoTokenizer.from_pretrained(arguments.model, local_files_only=True)
reference = AutoModelForCausalLM.from_pretrained(
    arguments.model, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager"
).eval().cuda()


def chat(question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )


def expected(prompt, count, penalty=1.0):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    settings = GenerationConfig(do_sample=False, max_new_tokens=count, eos_token_id=reference.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    output = reference.generate(**inputs, generation_config=settings, repetition_penalty=penalty)
    return output[0, inputs.input_ids.shape[1]:].tolist()


def configure(key, value):
    subprocess.run([binary, "configure", store, "/inference/" + key, str(value)], check=True)


def run(session, prompt, count):
    output = subprocess.check_output([binary, "generate", store, session, str(count), prompt])
    result = json.loads(output)
    print(session, result, flush=True)
    return result


def request(body):
    return urllib.request.urlopen(urllib.request.Request(
        address + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"}
    ), timeout=60)


with tempfile.TemporaryDirectory(dir="target") as store:
    with tempfile.TemporaryDirectory(dir="target") as invalid:
        directory = Path(invalid)
        config = json.loads((arguments.model / "config.json").read_text())
        config["vocab_size"] += 1
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "model.safetensors").symlink_to((arguments.model / "model.safetensors").resolve())
        rejected = subprocess.run([binary.with_name("modelloader"), "qwen2", store, directory], capture_output=True)
        assert rejected.returncode and b"invalid shape" in rejected.stderr
    subprocess.run([binary.with_name("modelloader"), "qwen2", store, arguments.model], check=True)
    repeated = subprocess.run([binary.with_name("modelloader"), "qwen2", store, arguments.model], capture_output=True)
    assert repeated.returncode and b"immutable" in repeated.stderr
    question = "What is the capital of France? Answer in one word."
    first = chat(question)
    second = chat("中国的首都是哪里？请只回答城市名。")
    for prompt in [first, second, " hello" * 130 + " world"]:
        expected_tokens = expected(prompt, 12)
        result = run("shared", prompt, 12)
        assert result["tokens"] == expected_tokens, expected_tokens
        resumed = run("shared", prompt, 12)
        assert resumed["tokens"] == expected_tokens
        assert resumed["cached"] == result["prompt_tokens"] - 1
    repeated_prompt = " hello" * 130 + " world"
    configure("decoding/repetition_penalty", 1.1)
    penalized = run("shared", repeated_prompt, 12)
    assert penalized["cached"] == 130
    assert penalized["tokens"] == expected(repeated_prompt, 12, 1.1)
    configure("cache/reuse_prompt", "false")
    fresh = run("shared", repeated_prompt, 12)
    assert fresh["cached"] == 0 and fresh["tokens"] == penalized["tokens"]
    configure("cache/reuse_prompt", "true")
    configure("decoding/repetition_penalty", 1.0)
    isolated = run("isolated", first, 12)
    assert isolated["cached"] == 0
    assert isolated["tokens"] == expected(first, 12)
    subprocess.run([binary, "release-session", store, "isolated"], check=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        parallel = list(workers.map(lambda _: run("isolated", first, 12), range(2)))
    assert sorted(item["cached"] for item in parallel) == [0, isolated["prompt_tokens"] - 1]
    assert all(item["tokens"] == isolated["tokens"] for item in parallel)
    address = f"http://127.0.0.1:{arguments.port}"
    configure("service/port", arguments.port)
    server = subprocess.Popen([binary, "serve", store])
    try:
        for attempt in range(100):
            assert server.poll() is None
            try:
                with urllib.request.urlopen(address + "/health", timeout=1) as response:
                    assert json.load(response)["status"] == "ok"
                break
            except OSError:
                time.sleep(0.1)
        body = dict(model="qwen", messages=[dict(role="user", content=question)], max_tokens=12)
        with request(body) as response:
            completion = json.load(response)
            assert completion["choices"][0]["message"]["content"] == isolated["text"]
        try:
            request(dict(body, stream=True, temperature=-1))
            raise AssertionError("accepted negative temperature")
        except HTTPError as failure:
            assert failure.code == 400
        with request(body) as response:
            usage = json.load(response)["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1
            assert usage["prompt_tokens_details"]["key_value_cache"]["restored_bytes"] > 0
        with request(dict(body, stream=True)) as response:
            events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
            assert events.pop() == b"[DONE]"
            pieces = [json.loads(event)["choices"][0]["delta"].get("content", "") for event in events]
            assert pieces[0] == pieces[-1] == "" and all(pieces[1:-1])
            assert "".join(pieces) == isolated["text"]
        document = dict(body, messages=[dict(role="user", content=" topic" * 140)])
        with request(dict(document, session="reader-a")) as response:
            original = json.load(response)
        with request(dict(document, session="reader-b")) as response:
            independent = json.load(response)
        assert independent["choices"] == original["choices"]
        details = independent["usage"]["prompt_tokens_details"]
        assert details["cached_tokens"] == details["key_value_cache"]["shared_tokens"] == 128
        configure("generation/maximum_new_tokens", 1)
        configure("service/model_name", "live-test")
        with urllib.request.urlopen(address + "/v1/models") as response:
            assert json.load(response)["data"][0]["id"] == "live-test"
        with request(dict(model="live-test", messages=body["messages"])) as response:
            assert json.load(response)["usage"]["completion_tokens"] == 1
        with request(dict(body, model="live-test")) as response:
            assert json.load(response)["choices"][0]["message"]["content"] == isolated["text"]
        configure("service/model_name", "qwen")
        sampled = dict(body, temperature=0.8, top_k=20, top_p=0.95, seed=42)
        with request(sampled) as left, request(sampled) as right:
            assert json.load(left)["choices"] == json.load(right)["choices"]
    finally:
        server.terminate()
        server.wait()
print("Qwen reference, shared prefix, session isolation and chat passed")
