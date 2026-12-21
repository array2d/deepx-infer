import argparse
import gzip
import json
import os
from contextlib import contextmanager
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from deepseek_batch_throughput import binary, compare, read_trials, threshold
from deepseek_batch_profile import fixed_batch_profile


replicas = "/inference/device/experts/replicas_per_device"
interval = "/inference/device/experts/rebalance_steps"
shared = "/inference/device/experts/shared_minimum_batch"
vocabulary = "/inference/device/projections/vocabulary/parallel"
placement = "/execution/experts/placement/"
cases = {
    "baseline": {},
    "top_one": {},
    "control": {replicas: 1},
    "replicas": {replicas: 1},
    "relocate": {replicas: 1, "/inference/device/experts/relocate": "true"},
    "shared": {shared: 8},
    "vocabulary": {vocabulary: "true"},
    "combined": {replicas: 1, shared: 8, vocabulary: "true"},
    "adaptive": {replicas: 1, interval: 32},
}


def histogram(path):
    steps = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            if line.startswith("diagnostic-routing "):
                steps.append(json.loads(line.removeprefix("diagnostic-routing ")))
            if line.startswith("batch-throughput "):
                first = json.loads(line.removeprefix("batch-throughput "))
                assert (first["batch"], first["trial"], first["prompt_tokens"]) == (32, 0, 21)
                break
        else:
            raise ValueError("missing calibration trial")
    assert len(steps) == 36
    counts = [0] * (40 * 384)
    for step in steps[-15:]:
        assert len(step) == 40 * 32 * 6
        for position, expert in enumerate(step):
            assert 0 <= expert < 384
            counts[position // (32 * 6) * 384 + expert] += 1
    return struct.pack("<15360I", *counts)


@contextmanager
def combined_plan(log, calibration):
    with tempfile.TemporaryDirectory() as store:
        settings = cases["combined"]
        for key, value in {threshold: 0, **settings}.items():
            subprocess.run([binary, "configure", store, key, str(value)], check=True)
        subprocess.run([binary, "record-expert-load", store], input=calibration, check=True)
        yield store
        plan = json.loads(subprocess.check_output([binary, "kernel-plan", store]))
        log.with_suffix(".json").write_text(json.dumps(plan))
        assert all(plan[key] == (True if value == "true" else value) for key, value in settings.items())
        assert any(expert < 384 for expert in plan[placement + "replica_experts"])
        assert plan[placement + "updates"] == 1


def run(name, directory, calibration, batches, workload, width, budget, profile):
    settings = cases[name]
    label = f"{name}-draft-{width}" if width else name
    features = []
    if profile:
        normal = read_trials(directory / f"{label}.log", batches)
        plan_reference = json.loads((directory / f"{label}.json").read_text())
        features = ["--features", "inference-profile"]
        label = "profile-" + label
    with tempfile.TemporaryDirectory() as store:
        for key, value in {threshold: 0, **settings}.items():
            subprocess.run([binary, "configure", store, key, str(value)], check=True)
        if replicas in settings:
            subprocess.run([binary, "record-expert-load", store], input=bytes(len(calibration)) if name == "control" else calibration, check=True)
        decoding = "top_one" if name == "top_one" else "greedy"
        environment = dict(os.environ, DEEPX_INFER_PROJECTION_STORE=store, DEEPX_INFER_BENCHMARK_WORKLOAD=workload,
                           DEEPX_INFER_BENCHMARK_DECODING=decoding,
                           DEEPX_INFER_BENCHMARK_BATCHES=",".join(map(str, batches)))
        environment["DEEPX_INFER_BENCHMARK_DRAFT_WIDTH"] = str(width)
        environment.pop("DEEPX_INFER_BENCHMARK_TOKEN_BUDGET", None)
        if budget:
            environment["DEEPX_INFER_BENCHMARK_TOKEN_BUDGET"] = str(budget)
        log = directory / f"{label}.log"
        with log.open("x") as output:
            start = time.monotonic()
            subprocess.run(["cargo", "test", "--release", "--locked", "--lib", *features,
                            "inference::tests::fixed_batch_throughput", "--", "--ignored", "--exact", "--nocapture"],
                           env=environment, stdout=output, stderr=subprocess.STDOUT, check=True)
            elapsed = time.monotonic() - start
        plan = json.loads(subprocess.check_output([binary, "kernel-plan", store]))
        log.with_suffix(".json").write_text(json.dumps(plan))
        assert all(plan[key] == (True if value == "true" else value) for key, value in settings.items())
        if replicas in settings:
            assert any(expert < 384 for expert in plan[placement + "replica_experts"]) == (name != "control")
            assert plan[placement + "updates"] == 1 + len(batches) * 2 * int(interval in settings)
        print(json.dumps(dict(case=label, wall_seconds=elapsed)), flush=True)
        trials = read_trials(log, batches)
        for batch, rows in trials.items():
            for row in rows:
                assert row["workload"] == workload and row["decoding"] == decoding
                assert row["readback"] == "RejectInference" and row["width"] == width
                assert row["decode_budget"] == (budget or batch)
                assert row["accepted"] + row["request_steps"] == 15 * batch
                assert 0 <= row["accepted"] <= row["proposed"] <= row["request_steps"] * width
                assert bool(row["proposed"]) == bool(width)
        if profile:
            assert plan == plan_reference
            fixed_batch_profile(log, normal, settings.get(shared, 0))
        return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("cases", nargs="+", choices=cases)
    parser.add_argument("--workload", choices=["numbers", "articles", "mixed"], default="numbers")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 16, 32])
    parser.add_argument("--draft-widths", nargs="+", type=int, choices=range(6), default=[0])
    parser.add_argument("--token-budget", type=int, choices=range(1, 65))
    parser.add_argument("--profile", action="store_true", help="Replay and verify existing trials with separate stage timings")
    arguments = parser.parse_args()
    if any(arguments.draft_widths):
        assert arguments.token_budget and arguments.token_budget > max(arguments.batches)
        assert set(arguments.cases) <= {"baseline", "combined", "replicas", "vocabulary", "shared"}
    assert os.environ["DEEPX_INFER_BENCHMARK_STORE"]
    arguments.directory.mkdir(parents=True, exist_ok=True)
    load = histogram(arguments.calibration)
    differences = 0
    for width in arguments.draft_widths:
        for case in arguments.cases:
            trials = run(case, arguments.directory, load, arguments.batches, arguments.workload,
                         width, arguments.token_budget, arguments.profile)
            if arguments.profile or (case == "baseline" and not width):
                continue
            baseline = read_trials(arguments.directory / "baseline.log", arguments.batches)
            assert all(row["workload"] == arguments.workload and not row["width"]
                       and row["decode_budget"] == (arguments.token_budget or batch)
                       for batch, rows in baseline.items() for row in rows)
            results = compare(baseline, trials)
            print(json.dumps(dict(case=case, width=width, results=results)), flush=True)
            differences += sum(row["token_differences"] for row in results)
    assert differences == 0, differences
