import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import subprocess
from uuid import uuid4

from speculative_decoding import draft_predictions, reports


prompt = "<｜begin▁of▁sentence｜><｜User｜>用中文简要解释为什么月亮有圆缺。<｜Assistant｜></think>"
prefill = "/inference/batch/prefill_tokens"
speculation = "/inference/decoding/speculative_tokens"


def stage_times(step):
    times = Counter({name: record["nanoseconds"] for name, record in step["inclusive"].items()})
    stages = {name: times[name] for name in ("graph_definition", "graph_execution")}
    stages["other_forward"] = times["forward"] - sum(stages.values())
    stages["dspark_definition"] = times["dspark_definition"]
    stages["dspark_graph"] = times["dspark_graph"]
    stages["other_draft"] = times["draft"] - times["dspark_definition"] - times["dspark_graph"]
    stages["schedule"] = times["schedule"] - times["draft"]
    stages["outside_forward_and_schedule"] = step["nanoseconds"] - times["forward"] - times["schedule"]
    assert min(stages.values()) >= 0 and sum(stages.values()) == step["nanoseconds"]
    return stages


def graphics_intervals(step):
    stages = step["inclusive"]
    layers = stages["gpu_attention_block"]["calls"]
    assert layers in (20, 40) and stages["gpu_feed_forward_block"]["calls"] == layers
    assert stages.get("gpu_attention_owned_history", {}).get("calls", 0) in (0, layers - 2)
    intervals = {}
    for block, prefix, required, optional, remainder in (
        ("gpu_attention_block", "gpu_attention_", ("prepare", "projections", "cache_path", "heads_and_gather"),
         ("index_query_and_wait", "index_segments", "index_candidates", "index_selection", "owned_history"),
         "output_and_mix"),
        ("gpu_feed_forward_block", "gpu_expert_",
         ("prepare", "router_projection", "selection", "dispatch", "distribute", "compute", "combine"), (), "mix"),
    ):
        residual = stages[block]["nanoseconds"]
        for name in required + optional:
            key = prefix + name
            if name in optional and key not in stages:
                continue
            record = stages[key]
            assert 0 < record["calls"] <= layers and (name in optional or record["calls"] == layers)
            intervals[key] = record["nanoseconds"]
            residual -= record["nanoseconds"]
        assert residual >= 0
        intervals[prefix + remainder] = residual
    for name, count in (("gpu_engram", 2), ("gpu_replay_source", int(layers == 20)), ("gpu_output_head", int(step["scores"] > 0))):
        assert stages.get(name, {}).get("calls", 0) == count
        if count:
            intervals[name] = stages[name]["nanoseconds"]
    return intervals


def summarize(steps):
    intervals = Counter()
    positions = sum(step["positions"] for step in steps)
    times = Counter()
    calls = Counter()
    transfers = Counter()
    stages = Counter()
    for step in steps:
        stages.update(stage_times(step))
        intervals.update(graphics_intervals(step))
        for name, measurement in step["inclusive"].items():
            times[name] += measurement["nanoseconds"]
            calls[name] += measurement["calls"]
            if measurement["bytes"]:
                transfers[name] += measurement["bytes"]
    elapsed = sum(step["nanoseconds"] for step in steps)
    return dict(steps=len(steps), positions=positions, milliseconds=elapsed / 1e6,
                stage_milliseconds_per_step={key: value / len(steps) / 1e6 for key, value in stages.items()},
                stage_microseconds_per_position={key: value / positions / 1000 for key, value in stages.items()},
                graphics_milliseconds={key: value / 1e6 for key, value in intervals.most_common()},
                inclusive_milliseconds={key: value / 1e6 for key, value in times.items()},
                calls=calls, transfer_bytes=transfers)


def verify_transfers(step, shared_minimum=0):
    positions = step["positions"]
    scored = step["scores"]
    measurements = step["inclusive"]
    calls = Counter({name: record["calls"] for name, record in measurements.items()})
    assert measurements.keys().isdisjoint({"peer_copy", "upload", "download"})
    assert calls["schedule"] == calls["forward"] == calls["expert_schedule"] == calls["graph_execution"] == 1
    graphics_intervals(step)
    layers = calls["gpu_attention_block"]
    assert calls["layer_definition"] <= calls["graph_definition"] <= 1 + int(0 < scored < positions)
    for name in ("attention", "cache_batch", "experts"):
        assert calls[name] == layers * calls["layer_definition"]
    partitions, remainder = divmod(measurements["expert_schedule"]["bytes"], layers * 2 * 4)
    assert remainder == 0 and partitions in (1, 2, 4, 8)
    distributed = 0 < shared_minimum <= positions and positions % partitions == 0
    workers = partitions if distributed else 1
    assert calls["shared_expert"] == layers * calls["layer_definition"] * workers + 3 * calls["dspark_definition"]
    assert measurements["position_records"]["bytes"] == (1 + 6 * step["requests"]) * 8
    assert measurements["embedding_input"]["bytes"] == positions * 5120 * 4
    assert measurements["engram_input"]["bytes"] == positions * 2 * 6144 * 2
    assert measurements["score_indices"]["bytes"] == scored * 4
    assert measurements.get("logits_output", {}).get("bytes", 0) == scored * 4
    stripe = 5120 * 4 // partitions
    for name in ("source_stripe_read", "shared_stripe_read", "result_stripe_write"):
        assert measurements[name]["bytes"] == stripe * positions * layers * (partitions - 1)
    routed = measurements["combine_stripe_read"]["bytes"]
    assert routed == 2 * measurements["dispatch_stripe_write"]["bytes"]
    assert routed <= stripe * positions * layers * (partitions - 1) * min(6, partitions - 1)
    if partitions > 1:
        assert routed % ((partitions - 1) * stripe) == 0
        assert measurements["dispatch_metadata_write"]["bytes"] > 0


def fixed_batch_profile(path, normal, shared_minimum):
    expected = (row for batch in normal.values() for row in batch)
    trials = ((row, steps) for row, steps in reports(path, "batch-throughput ") if row["trial"])
    for (row, steps), reference in zip(trials, expected, strict=True):
        for key in ("batch", "trial", "workload", "decoding", "readback", "width", "decode_budget",
                    "prompt_tokens", "tokens", "steps", "request_steps", "proposed", "accepted"):
            assert row[key] == reference[key], (path, key)
        predictions = 0
        for step in steps:
            verify_transfers(step, shared_minimum)
            assert step["requests"] == step["decode_positions"] and not step["prefill_positions"]
            assert step["positions"] == step["requests"] + step["verification_positions"]
            assert step["scores"] == step["positions"] <= row["decode_budget"]
            count = draft_predictions(step)
            assert count <= step["requests"] * row["width"]
            predictions += count
        total = summarize(steps)
        assert total["positions"] == row["request_steps"] + row["proposed"]
        times = total["inclusive_milliseconds"]
        print("batch-profile", json.dumps(dict(
            batch=row["batch"], trial=row["trial"], width=row["width"], steps=row["steps"],
            normal_decode_tokens_per_second=reference["decode_tokens_per_second"],
            normal_step_p95_ms=reference["step_p95_ms"],
            request_steps=row["request_steps"], predictions=predictions, proposed=row["proposed"],
            accepted=row["accepted"], target_positions=total["positions"],
            graph_definitions=total["calls"]["graph_definition"],
            dspark_definitions=total["calls"]["dspark_definition"],
            draft_ms_per_request_step=times.get("draft", 0) / row["request_steps"],
            forward_ms_per_position=times["forward"] / total["positions"],
            profile_ms_per_step=total["milliseconds"] / row["steps"],
            graphics_milliseconds=total["graphics_milliseconds"],
            stages_ms_per_step=total["stage_milliseconds_per_step"])), flush=True)


def attention_logical_bytes(layer_positions, partitions, transfers):
    remote = partitions - 1
    query = transfers["remote_history_query_read"]
    sinks = transfers["remote_history_sink_read"]
    return dict(latent_read=layer_positions * remote * 1280 * 4,
                history_read=transfers["remote_history_read"],
                distributed_history_read_limit=transfers["distributed_history_read_limit"],
                query_read=query, attention_write=query,
                rotation_read=sinks * 2 * 64,
                sink_read=sinks,
                gather_write=layer_positions * remote * 8192 * 4,
                output_write=layer_positions * remote * 5120 * 4 // partitions)


def communication(steps):
    transfers = summarize(steps)["transfer_bytes"]
    layer_positions = sum(step["positions"] * step["inclusive"]["gpu_attention_block"]["calls"] for step in steps)
    first = steps[0]["inclusive"]
    partitions = first["expert_schedule"]["bytes"] // (first["gpu_attention_block"]["calls"] * 2 * 4)
    stripes = sum(transfers[key] for key in ("source_stripe_read", "shared_stripe_read", "result_stripe_write"))
    mesh = transfers["dispatch_stripe_write"] + transfers["combine_stripe_read"]
    per_owner = transfers["combine_stripe_read"] // (partitions - 1) if partitions > 1 else 0
    primary = stripes + per_owner + per_owner // 2
    return dict(attention_logical_bytes=attention_logical_bytes(layer_positions, partitions, transfers),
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
    assert calls["graph_execution"] == len(steps)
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
