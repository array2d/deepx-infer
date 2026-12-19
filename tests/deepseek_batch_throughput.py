import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


threshold = "/inference/device/projections/float8/e4m3/tensor_core/minimum_batch"
batches = (1, 4, 8, 9, 16, 24, 32)
binary = Path("target/release/deepx-infer")


def read_trials(path):
    trials = [json.loads(line.removeprefix("batch-throughput ")) for line in path.read_text().splitlines()
              if line.startswith("batch-throughput ")]
    assert [(row["batch"], row["trial"]) for row in trials] == [(batch, trial) for batch in batches for trial in range(4)]
    for row in trials:
        assert len(row["tokens"]) == row["batch"] and all(len(tokens) == 16 for tokens in row["tokens"])
        assert row["tokens"] == trials[4 * batches.index(row["batch"])]["tokens"]
    return {batch: [row for row in trials if row["batch"] == batch and row["trial"]] for batch in batches}


def compare(baseline, tensor):
    def speed(rows):
        return {key: median(row[key] for row in rows) for key in
                ("first_seconds", "decode_tokens_per_second", "tokens_per_second")}

    results = []
    for batch in batches:
        before = baseline[batch]
        after = tensor[batch]
        assert all(row["prompt_tokens"] == before[0]["prompt_tokens"] for row in before + after)
        differences = [(index, position, expected, actual)
                       for index, (left, right) in enumerate(zip(before[0]["tokens"], after[0]["tokens"]))
                       for position, (expected, actual) in enumerate(zip(left, right), 1) if expected != actual]
        reference, candidate = speed(before), speed(after)
        results.append(dict(batch=batch, baseline=reference, tensor=candidate, token_differences=len(differences),
                            first_difference=next(iter(differences), None),
                            decode_speedup=candidate["decode_tokens_per_second"] / reference["decode_tokens_per_second"],
                            speedup=candidate["tokens_per_second"] / reference["tokens_per_second"]))
    return results


def measurements(path, devices):
    samples = {}
    measured = []
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if "device" in row:
            measured.append(row["device"])
            continue
        key = tuple(row[name] for name in ("rows", "columns", "groups", "batch", "narrow_tile"))
        group = samples.setdefault(key, {})
        assert measured[-1] not in group
        group[measured[-1]] = row
    assert measured == devices and len(samples) == 59
    results = []
    for group in samples.values():
        row = group[devices[0]]
        assert list(group) == (devices if row["matrix"].endswith("_rank") else devices[:1])
        record = {name: row[name] for name in ("rows", "columns", "groups", "batch", "narrow_tile")}
        record["speedup"] = min(sample["speedup"] for sample in group.values())
        record["different_elements"] = sum(sample["different_elements"] for sample in group.values())
        results.append(record)
    return results


def run(store, directory, calibrate, trial):
    directory.mkdir()
    evaluate = trial or calibrate

    def record(result):
        subprocess.run([binary, "record-projection-benchmark", store], check=True, input=json.dumps(result), text=True)

    def configuration():
        return json.loads(subprocess.check_output([binary, "configuration", store]))

    def configure(minimum):
        subprocess.run([binary, "configure", store, threshold, str(minimum)], check=True)
        assert configuration() == {**original, threshold: minimum}

    original = configuration()
    assert original[threshold] == "auto"
    command = ["cargo", "test", "--release", "--locked", "--lib", "inference::tests::fixed_batch_throughput",
               "--", "--ignored", "--exact", "--nocapture"]
    runs = []
    placements = []
    try:
        for minimum in (0, "trial" if evaluate else 8):
            configure(minimum)
            output = directory / f"minimum-{minimum}.log"
            with output.open("xb") as stream:
                result = subprocess.run(command, env={**os.environ, "DEEPX_INFER_BENCHMARK_STORE": str(store)},
                                        stdout=stream, stderr=subprocess.STDOUT)
            output.with_suffix(".exit").write_text(str(result.returncode))
            result.check_returncode()
            plan = json.loads(subprocess.check_output([binary, "kernel-plan", store]))
            output.with_suffix(".json").write_text(json.dumps(plan, indent=2))
            devices = plan["/execution/devices"]
            placements.append(devices)
            assert len(set(devices)) == len(devices) == 8 and devices == placements[0]
            for identity in devices:
                root = f"/device/cuda/{identity}"
                assert plan[f"{root}/compute/capability"] == 80
                assert plan[f"{root}/kernels/projections/float8/e4m3/float16/e8m7"] == [8, 16, 32]
            graph = "/execution/graphs/projections/float8/e4m3"
            assert plan[f"{graph}/accumulator"] == "float32/e8m23"
            runs.append(read_trials(output))
            selected = plan[f"{graph}/shapes/selection"]
            if minimum == "trial":
                assert not plan[f"{graph}/shapes/qualified"]
                assert all(row["different_elements"] == 0 and row["speedup"] > 1 for row in selected)
            else:
                assert not selected
                assert plan[f"{graph}/multiply/float16/e8m7"] == ([8, 16, 32] if minimum == 8 else [])
            if evaluate and minimum == 0:
                evidence = directory / "projections.jsonl"
                with evidence.open("xb") as stream:
                    subprocess.run([sys.executable, Path(__file__).with_name("deepseek_tensor_core.py"),
                                    "--calibrate", *devices], stdout=stream, check=True)
                record(dict(devices=devices, measurements=measurements(evidence, devices), trials=[]))
        summary = compare(*runs)
        (directory / "summary.json").write_text(json.dumps(summary, indent=2))
        if calibrate:
            record(summary)
    finally:
        configure(original[threshold])
    for row in summary:
        print(json.dumps(row), flush=True)
    assert not any(row["token_differences"] for row in summary), "generated token mismatch"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("directory", type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--trial", action="store_true")
    policy.add_argument("--calibrate", action="store_true")
    arguments = parser.parse_args()
    run(arguments.store, arguments.directory, arguments.calibrate, arguments.trial)
