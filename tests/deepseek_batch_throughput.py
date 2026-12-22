import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


threshold = "/inference/device/projections/float8/e4m3/tensor_core/minimum_batch"
batches = (1, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32)
prefill_rows = (64, 100, 128, 256, 512, 1000, 1024)
prefill_tiles = (32, 64, 128)
binary = Path("target/release/deepx-infer")


def read_trials(path, requested=batches):
    trials = [json.loads(line.removeprefix("batch-throughput ")) for line in path.read_text().splitlines()
              if line.startswith("batch-throughput ")]
    assert len(trials) == 4 * len(requested)
    measured = {}
    for index, rows in enumerate(requested):
        group = trials[4 * index:4 * index + 4]
        requests, chunk = (1, rows) if rows in prefill_rows else (rows, 1)
        for trial, row in enumerate(group):
            assert (row["batch"], row["prefill_chunk"], row["trial"]) == (requests, chunk, trial)
            assert chunk == 1 or row["prompt_tokens"] == chunk
            assert len(row["tokens"]) == requests and all(len(tokens) == 16 for tokens in row["tokens"])
            assert row["tokens"] == group[0]["tokens"]
        measured[rows] = group[1:]
    return measured


def compare(baseline, tensor):
    def speed(rows):
        return {key: median(row[key] for row in rows) for key in
                ("first_seconds", "decode_tokens_per_second", "tokens_per_second")}

    results = []
    for batch in tensor:
        before = baseline[batch]
        after = tensor[batch]
        assert all(row["prompt_tokens"] == before[0]["prompt_tokens"] for row in before + after)
        differences = [(index, position, expected, actual)
                       for index, (left, right) in enumerate(zip(before[0]["tokens"], after[0]["tokens"]))
                       for position, (expected, actual) in enumerate(zip(left, right), 1) if expected != actual]
        reference, candidate = speed(before), speed(after)
        results.append(dict(batch=batch, baseline=reference, tensor=candidate, token_differences=len(differences),
                            first_difference=next(iter(differences), None),
                            first_token_speedup=reference["first_seconds"] / candidate["first_seconds"],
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
    choices.update((rows, tile) for rows in prefill_rows for tile in prefill_tiles if tile <= rows)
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


def speedup(row):
    metric = "first_token_speedup" if row["batch"] in prefill_rows else "decode_speedup"
    return min(row["speedup"], row[metric])


def improves(row):
    return row["token_differences"] == 0 and speedup(row) > 1


def isolate(selection, summary, evaluate):
    by_batch = {row["batch"]: [] for row in summary}
    for choice in selection:
        by_batch[choice["batch"]].append(choice)
    keep = []
    probes = {}
    for row in summary:
        choices = by_batch[row["batch"]]
        if improves(row):
            keep.extend(choices)
        elif len(choices) > 1:
            for choice in choices:
                shape = (choice["rows"], choice["columns"], choice["groups"])
                probes.setdefault(shape, []).append(choice)
    exact = {batch: [] for batch in by_batch}
    for shape, choices in probes.items():
        results = evaluate("isolate-" + "x".join(map(str, shape)), choices)
        for choice, row in zip(choices, results, strict=True):
            assert choice["batch"] == row["batch"]
            if row["token_differences"] == 0:
                exact[row["batch"]].append((choice, row))
    for batch, matches in exact.items():
        if len(matches) == len(by_batch[batch]) and matches:
            choice, row = max(matches, key=lambda item: speedup(item[1]))
            if improves(row):
                keep.append(choice)
        else:
            keep.extend(choice for choice, row in matches)
    return [choice for choice in selection if choice in keep]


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

    def configure(policy):
        subprocess.run([binary, "configure", private, threshold, str(policy)], check=True)

    evaluate = trial or calibrate
    sweep_rows = batches + prefill_rows if evaluate else batches

    def sweep(minimum, label, requested=sweep_rows):
        configure(minimum)
        environment["DEEPX_INFER_BENCHMARK_BATCHES"] = ",".join(map(str, requested))
        output = directory / f"{label}.log"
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
            assert plan[f"{root}/kernels/projections/float8/e4m3/float16/e8m7"] == [8, 16, *prefill_tiles]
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
        return read_trials(output, requested), devices, selection

    original = configuration()
    assert original[threshold] == "auto"
    baseline, devices, _ = sweep(0, "minimum-0")
    if evaluate:
        evidence = directory / "projections.jsonl"
        with evidence.open("xb") as stream:
            subprocess.run([sys.executable, Path(__file__).with_name("deepseek_tensor_core.py"),
                            "--calibrate", *devices], stdout=stream, check=True)
        samples = measurements(evidence, devices)
        record("measurements.json", dict(devices=devices, measurements=samples))
    candidate, placement, selection = sweep("trial", "minimum-trial") if evaluate else sweep(8, "minimum-8")
    assert placement == devices
    if evaluate:
        assert selection and any(row["minimum"] for row in selection), "no Tensor Core candidates measured"
    summary = compare(baseline, candidate)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    for row in summary:
        print(json.dumps(row), flush=True)
    if not calibrate:
        assert configuration() == original
        assert not any(row["token_differences"] for row in summary), "trial token mismatch"
        return

    def probe(label, choices, requested=None):
        configure(0)
        subset = [sample for sample in samples if any(choice.items() <= sample.items() for choice in choices)]
        assert len(subset) == len(choices)
        record(f"{label}-measurements.json", dict(devices=devices, measurements=subset))
        runs, placement, selected = sweep("trial", label, requested or sorted({item["batch"] for item in choices}))
        assert placement == devices and selected == choices
        results = compare(baseline, runs)
        (directory / f"{label}-comparison.json").write_text(json.dumps(results, indent=2))
        return results

    combined = isolate(selection, summary, probe)
    if not combined:
        raise RuntimeError("no candidate survived projection isolation")
    checked = probe("combined", combined, sweep_rows)
    record("validation.json", dict(devices=devices, selection=combined, trials=checked))
    verified, placement, active = sweep("auto", "minimum-auto")
    assert placement == devices
    passed = {row["batch"] for row in checked if improves(row)}
    assert active == [row for row in combined if row["batch"] in passed]
    replay = compare(baseline, verified)
    (directory / "replay.json").write_text(json.dumps(replay, indent=2))
    assert configuration() == original
    assert not any(row["token_differences"] for row in replay), "auto replay token mismatch"
    assert active, "no validated Tensor Core selection"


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
