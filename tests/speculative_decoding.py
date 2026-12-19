import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def reports(path):
    steps = []
    for line in path.read_text().splitlines():
        if "inference-profile {" in line:
            step = json.loads(line.split("inference-profile ", 1)[1])
            if step["decode_positions"]:
                steps.append(step)
        elif "draft-comparison {" in line:
            result = json.loads(line.split("draft-comparison ", 1)[1])
            assert len(steps) == result["steps"]
            assert sum(step["requests"] for step in steps) == result["request_steps"]
            assert sum(step["verification_positions"] for step in steps) == result["proposed"]
            yield result, steps
            steps = []
    assert not steps


def normal_trials(path):
    if not path:
        return {}
    trials = {}
    for line in path.read_text().splitlines():
        if "draft-comparison {" in line:
            result = json.loads(line.split("draft-comparison ", 1)[1])
            key = result["batch"], result["width"], result["trial"]
            assert key not in trials
            trials[key] = result
    assert len(trials) == 48
    return trials


def summarize(paths, normal):
    by_shape = defaultdict(list)
    by_run = defaultdict(list)
    trials = normal_trials(normal)
    for path in paths:
        for result, steps in reports(path):
            batch, width = result["batch"], result["width"]
            run = (batch, width, result["temperature"], result["grammar"])
            measurement = trials.pop((batch, width, result["trial"])) if normal else result
            for field in ("output", "proposed", "accepted", "steps", "prompt_tokens"):
                assert measurement[field] == result[field], (batch, width, field)
            if result["trial"] == 0:
                continue
            by_run[run].append(measurement)
            for step in steps:
                stages = step["inclusive"]
                draft = stages.get("draft", {}).get("nanoseconds", 0)
                schedule = stages["schedule"]["nanoseconds"] - draft
                verify = stages["forward"]["nanoseconds"]
                total = step["nanoseconds"]
                assert schedule >= 0 and total >= draft + schedule + verify
                shape = (*run, max(result["prompt_tokens"]), step["requests"], step["positions"])
                by_shape[shape].append((draft, schedule, verify, total))
    assert not trials, "missing profile trials"
    assert by_run, "no measured trials"
    for (batch, width, temperature, grammar), runs in sorted(by_run.items()):
        proposed = sum(row["proposed"] for row in runs)
        accepted = sum(row["accepted"] for row in runs)
        assert len({json.dumps(row["output"]) for row in runs}) == 1
        print("draft-throughput", json.dumps(dict(
            batch=batch, width=width, temperature=temperature, grammar=grammar, trials=len(runs),
            profiled=not normal,
            accepted=accepted, proposed=proposed, acceptance=accepted / proposed if proposed else None,
            tokens_per_request_step=median(row["tokens_per_request_step"] for row in runs),
            step_p95_ms=median(row["step_p95_ms"] for row in runs),
            tokens_per_second=median(row["tokens_per_second"] for row in runs))))
    for key, samples in sorted(by_shape.items()):
        batch, width, temperature, grammar, prompt, requests, positions = key
        data = dict(batch=batch, width=width, temperature=temperature, grammar=grammar,
                    prompt_max=prompt, requests=requests, positions=positions, samples=len(samples))
        for index, stage in enumerate(("draft", "schedule", "verify", "total")):
            data[stage + "_ms"] = median(row[index] for row in samples) / 1e6
        print("draft-cost", json.dumps(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--normal", type=Path)
    arguments = parser.parse_args()
    summarize(arguments.logs, arguments.normal)
