import argparse
from itertools import zip_longest
import json
from math import ceil
from pathlib import Path
from statistics import median


def summarize(log):
    trials = [json.loads(line.partition("chunked-prefill ")[2]) for line in log.splitlines()
              if "chunked-prefill {" in line]
    chunks = (1, 4, 8, 16, 32)
    lengths = (129, 496)
    assert [(row["prompt_tokens"], row["chunk"], row["trial"]) for row in trials] == [
        (length, chunk, trial) for length in lengths for chunk in chunks for trial in range(4)]
    for length in lengths:
        samples = [row for row in trials if row["prompt_tokens"] == length]
        reference = samples[0]["tokens"]
        baseline = median(row["prefill_tokens_per_second"] for row in samples[1:4])
        for chunk in chunks:
            rows = [row for row in samples if row["chunk"] == chunk]
            for row in rows:
                assert row["warmup"] == (row["trial"] == 0)
                assert row["prefill_steps"] == ceil(length / chunk)
                assert len(row["tokens"]) == 16 and len(row["inter_token_seconds"]) == 15, row
                assert row["matches"] == (row["tokens"] == reference)
            difference = next(((row["trial"], position, expected, actual)
                               for row in rows
                               for position, (expected, actual) in enumerate(zip_longest(reference, row["tokens"]), 1)
                               if expected != actual), None)
            measured = rows[1:]
            intervals = sorted(value for row in measured for value in row["inter_token_seconds"])
            rates = {key: median(row[key] for row in measured) for key in (
                "prefill_tokens_per_second", "first_token_seconds", "decode_tokens_per_second", "tokens_per_second")}
            yield dict(prompt_tokens=length, chunk=chunk, **rates,
                       inter_token_seconds_p95=intervals[ceil(len(intervals) * 0.95) - 1],
                       prefill_speedup=rates["prefill_tokens_per_second"] / baseline,
                       matches=all(row["matches"] for row in rows), first_difference=difference)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    log = parser.parse_args().log.read_text()
    summaries = list(summarize(log))
    for summary in summaries:
        print(json.dumps(summary))
    assert all(summary["matches"] for summary in summaries)
    assert "test result: ok. 1 passed" in log, "missing mixed batch verification"
