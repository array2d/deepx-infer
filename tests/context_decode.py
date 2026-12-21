import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from deepseek_expert_balance import combined_plan, histogram


lengths = (100, 1_000, 10_000, 100_000, 1_000_000)


def measurements(log, length, batches, widths):
    lines = log.read_text().splitlines()
    assert sum(line.startswith("test result: ok. 1 passed; 0 failed;") for line in lines) == 1
    rows = [json.loads(line.removeprefix("batch-throughput ")) for line in lines if line.startswith("batch-throughput ")]
    assert [(row["batch"], row["width"], row["trial"]) for row in rows] == [
        (batch, width, trial) for batch in batches for width in widths for trial in range(4)]
    reference = {}
    samples = {}
    for row in rows:
        batch, width = row["batch"], row["width"]
        assert row["prompt_tokens"] == length and row["cached"] == max(0, length - 128)
        assert row["readback"] == "RejectInference" and row["decoding"] == "greedy" and row["workload"] == "context"
        assert row["decode_budget"] == max(32, batch * 2) and row["prefill_chunk"] == 32 // batch
        assert len(row["tokens"]) == batch and all(len(tokens) == 16 for tokens in row["tokens"])
        assert row["tokens"] == reference.setdefault(batch, row["tokens"]), (length, batch, width, row["trial"])
        assert row["accepted"] + row["request_steps"] == 15 * batch
        assert 0 <= row["accepted"] <= row["proposed"] <= row["request_steps"] * width
        assert bool(row["proposed"]) == bool(width)
        speed = row["decode_tokens_per_second"]
        assert math.isfinite(speed) and speed > 0 and math.isclose(speed * row["decode_seconds"], 15 * batch)
        if row["trial"]:
            samples.setdefault((batch, width), []).append(speed)
    return {key: median(values) for key, values in samples.items()}


def benchmark(measure):
    previous = {}
    for index, length in enumerate(lengths):
        current = measure(length)
        assert current and (index == 0 or current.keys() == previous.keys())
        stop = []
        for (batch, width), speed in current.items():
            prior = previous.get((batch, width))
            row = dict(prompt_tokens=length, batch=batch, speculative_tokens=width,
                       decode_tokens_per_second=speed, previous_decode_tokens_per_second=prior)
            print(json.dumps(row), flush=True)
            if prior is not None and 5 * speed <= 4 * prior:
                stop.append(row)
        if stop:
            print(json.dumps(dict(stop="decode_drop_at_least_20_percent", triggers=stop,
                                  untested=lengths[index + 1:])), flush=True)
            return
        previous = current


def run(directory, calibration, batches, widths):
    directory.mkdir(parents=True, exist_ok=False)
    store = os.environ["DEEPX_INFER_BENCHMARK_STORE"]
    assert store and not os.environ.get("DEEPX_INFER_PROJECTION_STORE")

    def measure(length):
        log = directory / f"{length}.log"
        with combined_plan(log, calibration) if calibration else nullcontext() as private:
            environment = dict(os.environ, DEEPX_INFER_BENCHMARK_PROMPT_TOKENS=str(length),
                               DEEPX_INFER_BENCHMARK_BATCHES=",".join(map(str, batches)),
                               DEEPX_INFER_BENCHMARK_DRAFT_WIDTHS=",".join(map(str, widths)))
            if private:
                environment["DEEPX_INFER_PROJECTION_STORE"] = private
            with log.open("x") as output:
                subprocess.run(["cargo", "test", "--release", "--locked", "--lib", "inference::context::decode",
                                "--", "--ignored", "--exact", "--nocapture"],
                               env=environment, stdout=output, stderr=subprocess.STDOUT, check=True)
        return measurements(log, length, batches, widths)

    benchmark(measure)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--batches", type=int, choices=[1, 8, 32], nargs="+", default=[1, 8, 32])
    parser.add_argument("--draft-widths", type=int, choices=range(6), nargs="+", default=[0, 5])
    arguments = parser.parse_args()
    run(arguments.directory, histogram(arguments.calibration) if arguments.calibration else None,
        arguments.batches, arguments.draft_widths)
