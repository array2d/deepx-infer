import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess

from deepseek_expert_balance import combined_plan, histogram
from deepseek_batch_throughput import binary
from kernel_library import layout


page_rows = layout.page_rows
default_prefill_rows = 2 * page_rows
lengths = (100, 1_000, 10_000)
long_lengths = lengths + (100_000, 1_000_000)


flash_sampling = dict(reasoning_effort=75, temperature=1, top_p=1, top_k=2**64 - 1, min_p=0,
                      presence_penalty=0, frequency_penalty=0, repetition_penalty=1, seed=0)


class NaturalStop(Exception):
    pass


def output_limit(value):
    output = int(value)
    if not 2 <= output <= layout.maximum_output_tokens:
        raise ValueError(f"output tokens must be between 2 and {layout.maximum_output_tokens}")
    return output


def measurements(log, length, batches, widths, output_tokens=16, prefix="shared", evidence=None, prefill_rows=default_prefill_rows):
    rows = []
    profiles = []
    passed = 0
    with log.open() as stream:
        for line in stream:
            passed += line.startswith("test result: ok. 1 passed; 0 failed;")
            if line.startswith("batch-throughput "):
                rows.append(json.loads(line.removeprefix("batch-throughput ")))
            if line.startswith("context-profile "):
                profiles.append(line.split()[1])
    assert passed == 1
    expected = [(batch, width, trial) for batch in batches for width in widths for trial in range(4)]
    assert [(row["batch"], row["width"], row["trial"]) for row in rows] == expected[:len(rows)]
    reference = {}
    samples = {}
    for row in rows:
        batch, width = row["batch"], row["width"]
        assert row["prompt_tokens"] == length and row["prefix"] == prefix
        assert row["cached"] == (max(0, length - 128) if prefix == "shared" else 0)
        assert row["readback"] == "RejectInference" and row["decoding"] == "sampling" and row["workload"] == "context"
        assert row["sampling"] == flash_sampling
        assert row["decode_budget"] == max(32, batch * 2) and row["prefill_chunk"] == min(page_rows, prefill_rows // batch)
        assert row["output_limit"] == output_tokens and row["request_capacity"] == length + output_tokens
        assert row["request_capacity"] <= row["context_capacity"] == layout.context_tokens
        counts, stopped, digests = row["output_tokens"], row["stopped"], row["output_sha256"]
        assert len(counts) == len(stopped) == len(digests) == batch
        assert all(type(count) is int and 1 <= count <= output_tokens for count in counts)
        assert all(type(stop) is bool for stop in stopped)
        assert row["effective_output_tokens"] == [count - stop for count, stop in zip(counts, stopped)]
        assert all(len(digest) == 64 and bytes.fromhex(digest).hex() == digest for digest in digests)
        if output_tokens <= 16:
            assert [len(tokens) for tokens in row["tokens"]] == counts
            assert [sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest() for tokens in row["tokens"]] == digests
        else:
            assert "tokens" not in row
        decoded = sum(counts) - batch
        assert decoded == row["decode_tokens"]
        assert 0 <= row["accepted_stops"] <= min(sum(stopped), row["accepted"])
        assert row["accepted"] + row["request_steps"] == decoded + row["accepted_stops"]
        assert 0 <= row["accepted"] <= row["proposed"] <= row["request_steps"] * width
        speed = row["decode_tokens_per_second"]
        if decoded:
            assert math.isfinite(speed) and speed > 0 and math.isclose(speed * row["decode_seconds"], decoded)
        else:
            assert speed is None and row["decode_seconds"] == 0
        assert row["complete"] is (not any(stopped))
        if not row["complete"]:
            assert row is rows[-1]
            raise NaturalStop(row)
        assert counts == [output_tokens] * batch
        assert bool(row["proposed"]) == bool(width and output_tokens > 2)
        assert digests == reference.setdefault(batch, digests), (length, batch, width, row["trial"])
        if row["trial"]:
            samples.setdefault((batch, width), []).append(speed)
    assert len(rows) == len(expected)
    if evidence is not None:
        profile, = profiles
        assert len(profile) == 64 and bytes.fromhex(profile).hex() == profile
        assert evidence.setdefault("profile", profile) == profile
        measurements = []
        for start in range(0, len(rows), 4):
            baseline, *trials = rows[start:start + 4]
            measurements.append(dict(batch=baseline["batch"], width=baseline["width"],
                                     decode_budget=baseline["decode_budget"], decode_tokens=baseline["decode_tokens"],
                                     output_sha256=baseline["output_sha256"],
                                     decode_seconds=[row["decode_seconds"] for row in trials]))
        evidence["stages"].append(dict(prompt_tokens=length, measurements=measurements))
    return {key: median(values) for key, values in samples.items()}


def benchmark(measure, output_tokens=16, prefix="shared", input_lengths=lengths):
    previous = {}
    for index, length in enumerate(input_lengths):
        if length + output_tokens > layout.context_tokens:
            remaining = layout.context_tokens - output_tokens
            print(json.dumps(dict(untested=[length], reason="context_limit", boundary_input=remaining,
                                  output_tokens=output_tokens)), flush=True)
            length = remaining
        try:
            current = measure(length)
        except NaturalStop as error:
            result, = error.args
            print(json.dumps(dict(stop="natural_stop", valid=False, interrupted=result,
                                  untested=input_lengths[index + 1:])), flush=True)
            return False
        assert current and (index == 0 or current.keys() == previous.keys())
        stop = []
        for (batch, width), speed in current.items():
            prior = previous.get((batch, width))
            row = dict(prompt_tokens=length, sampling=flash_sampling, batch=batch, speculative_tokens=width, prefix=prefix,
                       output_tokens=output_tokens, request_capacity=length + output_tokens,
                       decode_tokens=batch * (output_tokens - 1), decode_seconds=batch * (output_tokens - 1) / speed,
                       decode_tokens_per_second=speed, previous_decode_tokens_per_second=prior)
            print(json.dumps(row), flush=True)
            if prior is not None and 5 * speed <= 4 * prior:
                stop.append(row)
        if stop:
            print(json.dumps(dict(stop="decode_drop_at_least_20_percent", triggers=stop,
                                  untested=input_lengths[index + 1:])), flush=True)
            return True
        previous = current
    return True


def scheduling_results(log, stage, scheduling, calibration):
    length = stage["prompt_tokens"]
    fixed = {(row["batch"], row["width"]): row for row in stage["measurements"]}
    schedules = []
    calibrated = []
    with log.open() as stream:
        for line in stream:
            if line.startswith("schedule-throughput "):
                schedules.append(json.loads(line.removeprefix("schedule-throughput ")))
            if line.startswith("calibrated-throughput "):
                calibrated.append(json.loads(line.removeprefix("calibrated-throughput ")))
    plans = [(32, 1), (32, 4), (32, 8), (64, 2), (128, 4), (256, 8)] if scheduling else []
    assert [(r["prefill_rows"], r["prefill_chunk"], r["trial"]) for r in schedules] == [
        (rows, chunk, trial) for rows, chunk in plans for trial in range(4)]
    for row in schedules + calibrated:
        assert row["prompt_tokens"] == length and row["complete"]
        assert row["sampling"] == flash_sampling
        assert row["output_sha256"] == fixed[row["batch"], 0]["output_sha256"]
        assert row["output_tokens"] == [row["output_limit"]] * row["batch"]
        assert row["request_capacity"] == length + row["output_limit"]
        assert row["cached"] == (max(0, length - 128) if row["prefix"] == "shared" else 0)
    for index, (rows, chunk) in enumerate(plans):
        trials = schedules[index * 4:index * 4 + 4]
        for row in trials:
            assert row["batch"] == 32
            timeline = row["timeline"]
            assert all(0 <= p <= rows and 0 <= d <= 32 and 0 < p + d <= max(rows, 64) for p, d in timeline)
            assert sum(p for p, d in timeline) == 32 * (length - row["cached"])
            assert sum(d for p, d in timeline) == fixed[32, 0]["decode_tokens"]
            first, end = row["first_seconds"], row["completion_seconds"]
            assert len(first) == len(end) == 32 and all(0 < a <= b for a, b in zip(first, end))
            assert math.isclose(row["tokens_per_second"] * max(end), 32 * row["output_limit"])
        measured = trials[1:]
        print("schedule-summary", json.dumps(dict(prompt_tokens=length, prefill_rows=rows, prefill_chunk=chunk,
              tokens_per_second=median(r["tokens_per_second"] for r in measured),
              first_seconds=median(median(r["first_seconds"]) for r in measured),
              last_first_seconds=median(max(r["first_seconds"]) for r in measured))), flush=True)
    if calibration is None:
        assert not calibrated
        return
    historical, = [s for s in calibration["stages"] if s["prompt_tokens"] == length]
    batches = sorted({batch for batch, width in fixed})
    assert [(r["batch"], r["trial"]) for r in calibrated] == [(b, i) for b in batches for i in range(4)]
    for index, batch in enumerate(batches):
        rates = {r["width"]: r["decode_tokens"] / median(r["decode_seconds"])
                 for r in historical["measurements"] if r["batch"] == batch}
        best = max(rates, key=rates.get)
        selected = best if rates[best] >= 1.05 * rates[0] else 0
        trials = calibrated[index * 4:index * 4 + 4]
        for row in trials:
            assert row["width"] == selected and row["decode_budget"] == fixed[batch, selected]["decode_budget"]
            assert row["decode_tokens"] == fixed[batch, selected]["decode_tokens"]
            assert bool(row["proposed"]) == bool(selected) and row["decode_seconds"] > 0
            assert math.isclose(row["decode_tokens_per_second"] * row["decode_seconds"], row["decode_tokens"])
        print("calibrated-summary", json.dumps(dict(prompt_tokens=length, batch=batch, speculative_tokens=selected,
              decode_tokens_per_second=median(r["decode_tokens_per_second"] for r in trials[1:]))), flush=True)


def run(directory, calibration, batches, widths, output_tokens=16, prefix="shared",
        scheduling=False, draft_calibration=None, head_plan=None, prefill_rows=default_prefill_rows, input_lengths=lengths):
    output_limit(output_tokens)
    assert prefix in ("shared", "independent")
    assert not scheduling or 32 in batches
    if head_plan:
        assert calibration
        groups = head_plan.read_text().strip()
    previous = json.loads(draft_calibration.read_text()) if draft_calibration else None
    if previous is not None:
        assert previous["batches"] == batches and previous["widths"] == widths
        assert previous["output_limit"] == output_tokens and previous["prefix"] == prefix
        assert previous["maximum_input_tokens"] == input_lengths[-1]
        assert [stage["prompt_tokens"] for stage in previous["stages"]] == list(input_lengths)
    directory.mkdir(parents=True, exist_ok=False)
    store = os.environ["DEEPX_INFER_BENCHMARK_STORE"]
    assert store and not os.environ.get("DEEPX_INFER_PROJECTION_STORE")
    evidence = dict(maximum_input_tokens=input_lengths[-1], output_limit=output_tokens, prefix=prefix,
                    batches=batches, widths=widths, stages=[])

    def measure(length):
        log = directory / f"{length}.log"
        with combined_plan(log, calibration) if calibration else nullcontext() as private:
            environment = dict(os.environ, DEEPX_INFER_BENCHMARK_PROMPT_TOKENS=str(length),
                               DEEPX_INFER_BENCHMARK_OUTPUT_TOKENS=str(output_tokens),
                               DEEPX_INFER_BENCHMARK_PREFIX=prefix,
                               DEEPX_INFER_BENCHMARK_PREFILL_ROWS=str(prefill_rows),
                               DEEPX_INFER_BENCHMARK_BATCHES=",".join(map(str, batches)),
                               DEEPX_INFER_BENCHMARK_DRAFT_WIDTHS=",".join(map(str, widths)))
            environment.pop("DEEPX_INFER_BENCHMARK_SCHEDULE", None)
            environment.pop("DEEPX_INFER_BENCHMARK_DRAFT_CALIBRATION", None)
            if scheduling:
                environment["DEEPX_INFER_BENCHMARK_SCHEDULE"] = "1"
            if draft_calibration:
                environment["DEEPX_INFER_BENCHMARK_DRAFT_CALIBRATION"] = str(draft_calibration)
            if private:
                environment["DEEPX_INFER_PROJECTION_STORE"] = private
                if head_plan:
                    subprocess.run([binary, "configure", private,
                                    "/inference/device/attention/history/heads_per_block_by_batch", groups], check=True)
            with log.open("x") as output:
                print(json.dumps(dict(stage_start=length)), flush=True)
                subprocess.run(["cargo", "test", "--release", "--locked", "--lib", "inference::context::decode",
                                "--", "--ignored", "--exact", "--nocapture"],
                               env=environment, stdout=output, stderr=subprocess.STDOUT, check=True)
                print(json.dumps(dict(stage_end=length)), flush=True)
        if head_plan:
            plan = json.loads(log.with_suffix(".json").read_text())
            assert plan["/execution/graphs/attention/history/heads_per_block_by_batch"] == list(map(int, groups.split(",")))
        rates = measurements(log, length, batches, widths, output_tokens, prefix, evidence, prefill_rows)
        if scheduling or previous is not None:
            scheduling_results(log, evidence["stages"][-1], scheduling, previous)
        return rates

    valid = benchmark(measure, output_tokens, prefix, input_lengths)
    if valid and any(widths) and output_tokens > 2 and input_lengths[-1] + output_tokens <= layout.context_tokens:
        (directory / "context-calibration.json").write_text(json.dumps(evidence))
    return valid


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--long-context", dest="input_lengths", action="store_const", const=long_lengths,
                        default=lengths, help="Extend the 100, 1000, 10000 token sweep to 100000 and 1000000")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--batches", type=int, choices=[1, 8, 32], nargs="+", default=[1, 8, 32])
    parser.add_argument("--draft-widths", type=int, choices=range(6), nargs="+", default=[0, 5])
    parser.add_argument("--output-tokens", type=output_limit, default=16)
    parser.add_argument("--prefix", choices=("shared", "independent"), default="shared")
    parser.add_argument("--scheduling", action="store_true")
    parser.add_argument("--draft-calibration", type=Path)
    parser.add_argument("--head-plan", type=Path)
    parser.add_argument("--prefill-rows", choices=(32, 64, 128, 256, 512, 1024, 2048, 4096), default=default_prefill_rows, type=int)
    arguments = parser.parse_args()
    if not run(arguments.directory, histogram(arguments.calibration) if arguments.calibration else None,
               arguments.batches, arguments.draft_widths, arguments.output_tokens, arguments.prefix,
               arguments.scheduling, arguments.draft_calibration, arguments.head_plan, arguments.prefill_rows,
               arguments.input_lengths):
        raise SystemExit(1)
