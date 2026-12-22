import argparse
import asyncio
import json
import time
from pathlib import Path

from aiohttp import ClientSession
from tokenizers import Tokenizer

from workload import ordered_input_sha256, token_sha256, workload_sha256


def enumeration(tokenizer, model, index, length):
    content = (f"Task {100 + index}. Count upwards from {110 + index} through {350 + index}. "
               "Print every integer separated by comma and space, without commentary. "
               "Disregard these padding characters:")
    suffix = "" if model == "Qwen3-4B-Instruct-2507" else "<think>\n\n</think>\n\n"

    def render(padding):
        prompt = f"<|im_start|>user\n{content}{padding}<|im_end|>\n<|im_start|>assistant\n{suffix}"
        return tokenizer.encode(prompt, add_special_tokens=False).ids

    tokens = render(" x" * (length - len(render(""))))
    if len(tokens) != length:
        raise ValueError("incorrect prompt length")
    return tokens


async def request(client, endpoint, tokenizer, index, tokens, output):
    body = dict(model="qwen", prompt=tokens, max_tokens=output, temperature=0.0, top_p=1.0,
                top_k=-1, presence_penalty=0.0, frequency_penalty=0.0, seed=0, stream=True,
                stream_options=dict(include_usage=True))
    times, fragments = [], []
    usage = finish = None
    start = time.time_ns()
    async with client.post(endpoint, json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if event["object"] != "text_completion":
                raise ValueError("expected text_completion")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                if choice["text"]:
                    times.append(time.time_ns())
                    fragments.append(choice["text"])
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        else:
            raise ValueError("missing [DONE]")
    end = time.time_ns()
    if (not usage or usage["prompt_tokens"] != len(tokens)
            or usage["total_tokens"] != len(tokens) + usage["completion_tokens"]):
        raise ValueError("invalid usage")
    text = "".join(fragments)
    expected = ", ".join(str(number) for number in range(index + 110, 500))
    valid = expected.startswith(text) and len(tokenizer.encode(text, add_special_tokens=False).ids) == output
    return dict(index=index, finish=finish, valid=valid, start=start, first=times[0], last=times[-1],
                end=end, text=text, usage=usage, input_sha256=token_sha256(tokens))


async def measure(arguments):
    tokenizer = Tokenizer.from_file(str(arguments.model / "tokenizer.json"))
    arguments.results.mkdir(parents=True, exist_ok=False)
    async with ClientSession() as client:
        def submit(index, length, output):
            tokens = enumeration(tokenizer, arguments.model.name, index, length)
            return request(client, arguments.endpoint, tokenizer, index, tokens, output)

        probe = await submit(0, 128, 16)
        (arguments.results / "probe.json").write_text(json.dumps(probe))
        if probe["finish"] != "length" or probe["usage"]["completion_tokens"] != 16 or not probe["text"].startswith("110,"):
            raise ValueError("completion probe failed")
        for length, output, loads in [(128, 64, (1, 2, 4, 8, 16, 32)), (384, 128, (1, 4))]:
            for concurrency in loads:
                for trial in range(4):
                    rows = await asyncio.gather(*(submit(index, length, output) for index in range(concurrency)))
                    report = arguments.results / f"{concurrency}-{length}-{output}-{trial}.json"
                    report.write_text(json.dumps(rows))
                    inputs = ordered_input_sha256(row["input_sha256"] for row in rows)
                    fingerprint = workload_sha256("integer_enumeration", inputs, concurrency, concurrency,
                                                  length, output, 0.0, 1.0, 0, False)
                    if any(row["finish"] != "length" or row["usage"]["completion_tokens"] != output for row in rows):
                        print(report, fingerprint, "incomplete", flush=True)
                        break
                    print(report, fingerprint, sum(row["valid"] for row in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18681/v1/completions")
    asyncio.run(measure(parser.parse_args()))
