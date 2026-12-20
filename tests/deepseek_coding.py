import argparse
import json
import os
import subprocess
import tempfile
from itertools import zip_longest
from pathlib import Path
from statistics import median

from deepseek_expert_balance import binary, cases, histogram, placement, threshold


def run(directory, calibration, width):
    with tempfile.TemporaryDirectory() as store:
        settings = cases["combined"]
        for key, value in {threshold: 0, **settings}.items():
            subprocess.run([binary, "configure", store, key, str(value)], check=True)
        subprocess.run([binary, "record-expert-load", store], input=calibration, check=True)
        environment = dict(os.environ, DEEPX_INFER_PROJECTION_STORE=store,
                           DEEPX_INFER_BENCHMARK_DRAFT_WIDTH=str(width))
        log = directory / f"draft-{width}.log"
        with log.open("x") as output:
            subprocess.run(["cargo", "test", "--release", "--locked", "--lib", "inference::coding::multi_turn",
                            "--", "--ignored", "--exact", "--nocapture"],
                           env=environment, stdout=output, stderr=subprocess.STDOUT, check=True)
        plan = json.loads(subprocess.check_output([binary, "kernel-plan", store]))
        log.with_suffix(".json").write_text(json.dumps(plan))
        assert all(plan[key] == (True if value == "true" else value) for key, value in settings.items())
        assert any(expert < 384 for expert in plan[placement + "replica_experts"])
        assert plan[placement + "updates"] == 1


def read_turns(directory, width):
    lines = (directory / f"draft-{width}.log").read_text().splitlines()
    assert sum(line.startswith("test result: ok. 1 passed; 0 failed;") for line in lines) == 1
    rows = [json.loads(line.removeprefix("coding-turn ")) for line in lines if line.startswith("coding-turn ")]
    assert [(row["width"], row["trial"], row["turn"]) for row in rows] == [
        (width, trial, turn) for trial in range(4) for turn in range(1, 5)]
    for row in rows:
        result = row["generation"]
        assert len(bytes.fromhex(row["input_sha256"])) == 32
        assert 0 < len(result["tokens"]) <= row["limit"]
        assert result["stopped"] or len(result["tokens"]) == row["limit"]
        assert 0 <= result["cached"] < result["prompt_tokens"]
        activity = result["decoding"]
        assert activity["model_proposals"] == activity["proposed_tokens"]
        assert 0 <= activity["accepted_tokens"] <= activity["proposed_tokens"] <= row["decode_steps"] * width
    return rows


def differences(reference, rows):
    failures = []
    for row in rows:
        original = reference[row["turn"] - 1]
        before, after = original["generation"], row["generation"]
        same_input = (row["input_sha256"] == original["input_sha256"] and row["limit"] == original["limit"]
                      and before["prompt_tokens"] == after["prompt_tokens"] and before["cached"] == after["cached"])
        difference = next((index for index, pair in enumerate(zip_longest(before["tokens"], after["tokens"]))
                           if pair[0] != pair[1]), None)
        if not same_input or difference is not None or before["stopped"] != after["stopped"]:
            failures.append(dict(trial=row["trial"], turn=row["turn"], same_input=same_input,
                                 first_different_token=difference if same_input else None))
    return failures


def report(reference, rows):
    failures = differences(reference, rows)
    turns = []
    for position in range(4):
        trials = rows[4 + position::4]
        generations = [row["generation"] for row in trials]
        speeds = [row["decode_tokens_per_second"] for row in generations]
        turns.append(dict(turn=position + 1,
                          prompt_tokens=median(row["prompt_tokens"] for row in generations),
                          cached=median(row["cached"] for row in generations),
                          output_tokens=median(len(row["tokens"]) for row in generations),
                          truncated=sum(not row["stopped"] for row in generations),
                          first_token_seconds=median(row["first_token_seconds"] for row in generations),
                          decode_tokens_per_second=median(speeds) if None not in speeds else None,
                          checkpoint_seconds=median(row["checkpoint_seconds"] for row in trials),
                          wall_seconds=median(row["wall_seconds"] for row in trials)))
    chains = [rows[index:index + 4] for index in (4, 8, 12)]
    speeds = [sum(len(row["generation"]["tokens"]) for row in chain)
              / sum(row["wall_seconds"] for row in chain) for chain in chains]
    activities = [row["generation"]["decoding"] for row in rows[4:]]
    proposed = sum(row["model_proposals"] for row in activities)
    accepted = sum(row["model_accepted_tokens"] for row in activities)
    width = rows[0]["width"]
    print(json.dumps(dict(width=width, turns=turns, differences=failures, proposed=proposed, accepted=accepted,
                          chain_tokens_per_second=median(speeds))), flush=True)
    return not failures and bool(width) == bool(proposed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--draft-widths", nargs="+", type=int, choices=[0, 3, 5], default=[0, 3, 5])
    parser.add_argument("--reference-directory", type=Path, help="Verified greedy coding logs for token comparison only")
    arguments = parser.parse_args()
    if len(set(arguments.draft_widths)) != len(arguments.draft_widths):
        parser.error("duplicate draft widths")
    reference = None
    if arguments.reference_directory:
        reference = read_turns(arguments.reference_directory, 0)
        assert not differences(reference, reference), "inconsistent greedy reference"
    elif arguments.draft_widths[0] != 0:
        parser.error("start with greedy decoding or supply --reference-directory")
    assert os.environ["DEEPX_INFER_BENCHMARK_STORE"]
    arguments.directory.mkdir(parents=True, exist_ok=True)
    calibration = histogram(arguments.calibration)
    for width in arguments.draft_widths:
        run(arguments.directory, calibration, width)
        rows = read_turns(arguments.directory, width)
        reference = reference or rows
        assert report(reference, rows), "coding token or proposal mismatch"
