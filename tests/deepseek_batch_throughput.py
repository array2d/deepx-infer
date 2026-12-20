import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


threshold = "/inference/device/projections/float8/e4m3/tensor_core/minimum_batch"
batches = (1, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32)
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
    dimensions = ("rows", "columns", "groups", "batch", "minimum", "narrow_tile")
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if "device" in row:
            measured.append(row["device"])
            continue
        key = tuple(row[name] for name in dimensions)
        group = samples.setdefault(key, {})
        assert measured[-1] not in group
        assert row["partitions"] == (8 if row["matrix"] == "wo_b_rank" else 1)
        group[measured[-1]] = row
    assert measured == devices
    choices = {(batch, minimum) for batch in batches if batch >= 8
               for minimum in ((8, 16) if batch in (24, 31) else (8,))}
    shapes = {key[:3] for key in samples}
    assert len(shapes) == 8 and set(samples) == {(*shape, *choice, 0) for shape in shapes for choice in choices}
    results = []
    for key, group in samples.items():
        row = group[devices[0]]
        assert list(group) == (devices if row["matrix"].endswith("_rank") else devices[:1])
        record = dict(zip(dimensions, key))
        record["speedup"] = min(sample["speedup"] for sample in group.values())
        record["different_elements"] = max(sample["different_elements"] for sample in group.values())
        record["relative_error"] = max(sample["tensor_error"]["relative_norm"] for sample in group.values())
        record["maximum_error_ratio"] = max(sample["tensor_error"]["maximum_ratio"] for sample in group.values())
        results.append(record)
    return results


def run(store, directory, calibrate, trial):
    directory.mkdir()
    private = directory / "projection-store"
    graph = "/execution/graphs/projections/float8/e4m3"
    command = ["cargo", "test", "--release", "--locked", "--lib", "inference::tests::fixed_batch_throughput",
               "--", "--ignored", "--exact", "--nocapture"]
    environment = {**os.environ, "DEEPX_INFER_BENCHMARK_STORE": str(store.resolve()),
                   "DEEPX_INFER_PROJECTION_STORE": str(private.resolve())}

    def record(name, result):
        data = json.dumps(result, indent=2)
        (directory / name).write_text(data)
        subprocess.run([binary, "record-projection-benchmark", private], check=True, input=data, text=True)

    def configuration():
        return json.loads(subprocess.check_output([binary, "configuration", store]))

    def sweep(minimum):
        subprocess.run([binary, "configure", private, threshold, str(minimum)], check=True)
        output = directory / f"minimum-{minimum}.log"
        with output.open("xb") as stream:
            result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        output.with_suffix(".exit").write_text(str(result.returncode))
        result.check_returncode()
        plan = json.loads(subprocess.check_output([binary, "kernel-plan", private]))
        output.with_suffix(".json").write_text(json.dumps(plan, indent=2))
        devices = plan["/execution/devices"]
        assert len(set(devices)) == len(devices) == 8
        for identity in devices:
            root = f"/device/cuda/{identity}"
            assert plan[f"{root}/compute/capability"] == 80
            assert plan[f"{root}/kernels/projections/float8/e4m3/float16/e8m7"] == [8, 16, 32]
            assert plan[f"{root}/kernels/plan/family"] == "deepseek_v41"
            assert plan[f"{root}/kernels/plan/image"] == "sm80"
            assert plan[f"{root}/kernels/plan/execution"] == "native"
        assert plan[f"{graph}/accumulator"] == "float32/e8m23"
        selection = plan[f"{graph}/shapes/selection"]
        used = [json.loads(line.removeprefix("projection-selection ")) for line in output.read_text().splitlines()
                if line.startswith("projection-selection ")]
        assert used == [selection], (minimum, used, selection)
        assert plan[f"{graph}/shapes/qualified"] == (minimum == "auto" and bool(selection))
        if isinstance(minimum, int):
            assert not selection
            assert plan[f"{graph}/multiply/float16/e8m7"] == ([8, 16, 32] if minimum == 8 else [])
        return read_trials(output), devices, selection

    original = configuration()
    assert original[threshold] == "auto"
    baseline, devices, _ = sweep(0)
    evaluate = trial or calibrate
    if evaluate:
        evidence = directory / "projections.jsonl"
        with evidence.open("xb") as stream:
            subprocess.run([sys.executable, Path(__file__).with_name("deepseek_tensor_core.py"),
                            "--calibrate", *devices], stdout=stream, check=True)
        samples = measurements(evidence, devices)
        record("measurements.json", dict(devices=devices, measurements=samples))
    candidate, placement, selection = sweep("trial" if evaluate else 8)
    assert placement == devices
    if evaluate:
        assert selection and any(row["minimum"] for row in selection), "no Tensor Core candidates measured"
    summary = compare(baseline, candidate)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    for row in summary:
        print(json.dumps(row), flush=True)
    if calibrate:
        record("validation.json", dict(devices=devices, selection=selection, trials=summary))
        verified, placement, active = sweep("auto")
        assert placement == devices
        passed = {row["batch"] for row in summary if row["token_differences"] == 0
                  and row["decode_speedup"] > 1 and row["speedup"] > 1}
        assert active == [row for row in selection if row["batch"] in passed]
        replay = compare(baseline, verified)
        (directory / "replay.json").write_text(json.dumps(replay, indent=2))
        assert not any(row["token_differences"] for row in replay), "auto replay token mismatch"
    assert configuration() == original
    assert not any(row["token_differences"] for row in summary), "trial token mismatch"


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
