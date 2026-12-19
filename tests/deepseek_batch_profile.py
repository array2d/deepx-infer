import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import subprocess
from uuid import uuid4


prompt = "<｜begin▁of▁sentence｜><｜User｜>用中文简要解释为什么月亮有圆缺。<｜Assistant｜></think>"
prefill = "/inference/batch/prefill_tokens"
speculation = "/inference/decoding/speculative_tokens"


def summarize(steps):
    positions = sum(step["positions"] for step in steps)
    times = Counter()
    calls = Counter()
    transfers = Counter()
    for step in steps:
        for name, measurement in step["inclusive"].items():
            times[name] += measurement["nanoseconds"]
            calls[name] += measurement["calls"]
            if measurement["bytes"]:
                transfers[name] += measurement["bytes"]
    elapsed = sum(step["nanoseconds"] for step in steps)
    stages = {name: times[name] for name in ("experts", "attention", "engram", "head", "mix_input", "mix_output")}
    stages["other_forward"] = times["forward"] - sum(stages.values())
    stages["outside_forward"] = elapsed - times["forward"]
    assert min(stages.values()) >= 0
    return dict(steps=len(steps), positions=positions, milliseconds=elapsed / 1e6,
                stage_microseconds_per_position={key: value / positions / 1000 for key, value in stages.items()},
                inclusive_milliseconds={key: value / 1e6 for key, value in times.items()},
                calls=calls, transfer_bytes=transfers)


def verify_transfers(step):
    positions = step["positions"]
    scored = step["scores"]
    measurements = step["inclusive"]
    calls = Counter({name: record["calls"] for name, record in measurements.items()})
    assert measurements.keys().isdisjoint({"peer_copy", "upload", "download"})
    assert calls["expert_schedule"] == calls["route"] == 40
    assert calls["peer_dispatch"] == calls["peer_merge"]
    assert calls["combine_channels"] == 40
    assert calls["routed_experts"] == calls["peer_dispatch"] + 40
    assert measurements["expert_schedule"]["bytes"] == calls["routed_experts"] * 2 * 4
    assert measurements["position_records"]["bytes"] == positions * 3 * 8
    assert measurements["embedding_input"]["bytes"] == positions * 5120 * 4
    assert measurements["engram_input"]["bytes"] == positions * 2 * 6144 * 4
    assert measurements["score_indices"]["bytes"] == scored * 4
    assert measurements.get("logits_output", {}).get("bytes", 0) == scored * 129280 * 4
    partitions = calls["routed_experts"] // 40
    assert partitions in (1, 2, 4, 8)
    stripe = 5120 * 4 // partitions
    for name in ("source_stripe_read", "shared_stripe_read", "result_stripe_write"):
        assert measurements[name]["bytes"] == stripe * positions * calls["peer_dispatch"]
    routed = measurements["combine_stripe_read"]["bytes"]
    assert routed == 2 * measurements["dispatch_stripe_write"]["bytes"]
    assert routed <= stripe * positions * calls["peer_dispatch"] * min(6, partitions - 1)
    if partitions > 1:
        assert routed % ((partitions - 1) * stripe) == 0
        assert measurements["dispatch_metadata_write"]["bytes"] > 0


def attention_logical_bytes(positions, partitions):
    remote = partitions - 1
    remote_heads = 64 * remote // partitions
    layers = 40 * positions
    rows = sum(40 * min(length, 128) + 18 * (length // 2) + 20 * length
               for length in range(1, positions + 1))
    return dict(latent_read=layers * remote * 1280 * 4,
                history_read=rows * remote_heads * 2 * 512 * 4,
                rotation_read=layers * remote_heads * 2 * 64 * 4,
                sink_read=layers * remote_heads * 4,
                gather_write=layers * remote * 8192 * 4,
                output_write=layers * remote * 5120 * 4 // partitions)


def communication(steps):
    transfers = summarize(steps)["transfer_bytes"]
    partitions = steps[0]["inclusive"]["routed_experts"]["calls"] // 40
    stripes = sum(transfers[key] for key in ("source_stripe_read", "shared_stripe_read", "result_stripe_write"))
    mesh = transfers["dispatch_stripe_write"] + transfers["combine_stripe_read"]
    per_owner = transfers["combine_stripe_read"] // (partitions - 1) if partitions > 1 else 0
    primary = stripes + per_owner + per_owner // 2
    return dict(attention_logical_bytes=attention_logical_bytes(sum(step["positions"] for step in steps), partitions),
                primary_tensor_bytes=primary, other_peer_tensor_bytes=stripes + mesh - primary,
                all_tensor_bytes=stripes + mesh, previous_primary_tensor_bytes=2 * per_owner * partitions,
                primary_metadata_bytes=transfers["dispatch_metadata_write"])


def analyze(result, steps):
    assert len(steps) == result["decoding"]["iterations"]
    assert all(step["requests"] == 1 for step in steps)
    assert sum(step["scores"] for step in steps) == len(result["tokens"])
    assert sum(step["prefill_positions"] for step in steps) == result["prompt_tokens"]
    assert sum(step["verification_positions"] for step in steps) == result["decoding"]["proposed_tokens"]
    for step in steps:
        verify_transfers(step)
    total = summarize(steps)
    assert total["positions"] == result["prompt_tokens"] + len(result["tokens"]) - 1
    calls = total["calls"]
    assert calls["sample"] == len(result["tokens"])
    assert calls["cache_batch"] == calls["attention_batch"] == 40 * len(steps)
    assert calls["route"] == calls["shared_expert"] == 40 * len(steps)
    scored = [step for step in steps if step["scores"]]
    widths = sorted({step["positions"] for step in scored})
    return dict(total=total, communication=communication(steps), first_scored=summarize(scored[:1]),
                scored_by_width={width: summarize([step for step in scored if step["positions"] == width])
                                 for width in widths})


def benchmark(store, directory):
    directory.mkdir()
    session = "batch-" + uuid4().hex
    normal = Path("target/normal")
    original = json.loads(subprocess.check_output([normal, "configuration", store]))
    assert original["/inference/cache/reuse_prompt"] and original["/inference/decoding/temperature"] == 0
    results = {}

    def configure(key, value):
        subprocess.run([normal, "configure", store, key, str(value)], check=True)

    def run(name, window, profiled):
        configure(speculation, window)
        binary = Path("target/profiled") if profiled else normal
        command = [binary, "generate", store, session, "64", prompt]
        output = directory / (name + ".stdout")
        errors = directory / (name + ".stderr")
        with output.open("xb") as stream, errors.open("xb") as diagnostics:
            process = subprocess.run(command, stdout=stream, stderr=diagnostics)
        (directory / (name + ".exit")).write_text(str(process.returncode))
        process.check_returncode()
        result = json.loads(output.read_text())
        activity = result["decoding"]
        assert result["cached"] == 0 and len(result["tokens"]) == 64 and not result["stopped"]
        assert result["key_value_cache"]["written_rows"] == 44 * (result["prompt_tokens"] + 63)
        assert activity["proposed_tokens"] == activity["accepted_tokens"] == activity["session_proposals"]
        assert bool(activity["accepted_tokens"]) == bool(window)
        seconds = result["first_token_seconds"] + 63 / result["decode_tokens_per_second"]
        summary = dict(window=window, seconds=seconds, decoding=activity, tokens_per_second=result["decode_tokens_per_second"])
        steps = [json.loads(line.removeprefix("inference-profile ")) for line in errors.read_text().splitlines()
                 if line.startswith("inference-profile ")]
        assert bool(steps) == profiled
        if profiled:
            summary["profile"] = analyze(result, steps)
        results[name] = summary
        print(name, seconds, activity, flush=True)
        return result["tokens"]

    try:
        configure(prefill, 4)
        reference = run("seed", 0, False)
        for index, windows in enumerate(((0, 3, 4), (3, 4, 0), (4, 0, 3))):
            for window in windows:
                tokens = run(f"normal-{index}-{window}", window, False)
                assert tokens == reference
        for window in (0, 1, 3, 4, 7):
            tokens = run(f"profile-{window}", window, True)
            assert tokens == reference
        medians = {window: median(results[f"normal-{index}-{window}"]["seconds"] for index in range(3))
                   for window in (0, 3, 4)}
        (directory / "summary.json").write_text(json.dumps(dict(median_seconds=medians, runs=results), indent=2))
        print(medians)
    finally:
        for key in (prefill, speculation):
            configure(key, original[key])
        subprocess.run([normal, "release-session", store, session], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    benchmark(arguments.store, arguments.directory)
