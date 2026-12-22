from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from context_decode import benchmark, lengths, long_lengths, measurements, output_limit, run, scheduling_results


class ContextDecode(TestCase):
    def run_stages(self, speeds, input_lengths=lengths):
        calls = []
        stream = StringIO()

        def measure(length):
            calls.append(length)
            return {(1, 0): 100, (32, 5): speeds[len(calls) - 1]}

        with redirect_stdout(stream):
            benchmark(measure, input_lengths=input_lengths)
        self.assertEqual(calls, list(input_lengths[:len(speeds)]))
        return json.loads(stream.getvalue().splitlines()[-1])

    def test_one_configuration_stops_all_longer_inputs_at_twenty_percent(self):
        result = self.run_stages([500, 400])
        self.assertEqual(result["untested"], [10_000])
        trigger, = result["triggers"]
        self.assertEqual((trigger["batch"], trigger["speculative_tokens"]), (32, 5))

    def test_compare_only_adjacent_lengths(self):
        self.assertEqual(lengths, (100, 1_000, 10_000))
        result = self.run_stages([500, 401, 322])
        self.assertEqual(result["prompt_tokens"], 10_000)
        self.assertNotIn("stop", result)
        result = self.run_stages([500, 401, 322, 258, 207], long_lengths)
        self.assertEqual(result["prompt_tokens"], 1_000_000)

    def test_decline_after_recovery(self):
        result = self.run_stages([500, 450, 550, 430], long_lengths)
        self.assertEqual(result["untested"], [1_000_000])

    def test_full_output_skips_impossible_stage_and_labels_window_boundary(self):
        measured = []
        def measure(length):
            measured.append(length)
            return {(1, 0): 90}
        stream = StringIO()
        with redirect_stdout(stream):
            self.assertTrue(benchmark(measure, 393_216, input_lengths=long_lengths))
        self.assertEqual(measured, [100, 1000, 10_000, 100_000, 655_360])
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(records[-2]["untested"], [1_000_000])
        self.assertEqual(records[-2]["reason"], "context_limit")
        self.assertEqual(records[-1]["request_capacity"], 1_048_576)
        self.assertEqual(records[-1]["prompt_tokens"], 655_360)

    def test_short_run_ignores_stale_long_output_environment(self):
        environment = dict(DEEPX_INFER_BENCHMARK_STORE="model", DEEPX_INFER_BENCHMARK_OUTPUT_TOKENS="393216",
                           DEEPX_INFER_BENCHMARK_PREFIX="independent", DEEPX_INFER_PROJECTION_STORE="",
                           DEEPX_INFER_BENCHMARK_SCHEDULE="1", DEEPX_INFER_BENCHMARK_DRAFT_CALIBRATION="stale",
                           DEEPX_INFER_BENCHMARK_PREFILL_ROWS="32")
        with TemporaryDirectory() as directory, patch.dict(os.environ, environment), redirect_stdout(StringIO()) as events, \
                patch("context_decode.subprocess.run") as command, \
                patch("context_decode.measurements", return_value={(1, 0): 100}):
            self.assertTrue(run(Path(directory) / "logs", None, [1], [0]))
        records = [json.loads(line) for line in events.getvalue().splitlines()]
        self.assertEqual(records[::3], [{"stage_start": length} for length in lengths])
        self.assertEqual(records[1::3], [{"stage_end": length} for length in lengths])
        self.assertEqual([row["prompt_tokens"] for row in records[2::3]], list(lengths))
        stages = [call.kwargs["env"] for call in command.call_args_list]
        self.assertEqual([int(stage["DEEPX_INFER_BENCHMARK_PROMPT_TOKENS"]) for stage in stages], list(lengths))
        for stage in stages:
            self.assertEqual(stage["DEEPX_INFER_BENCHMARK_OUTPUT_TOKENS"], "16")
            self.assertEqual(stage["DEEPX_INFER_BENCHMARK_PREFIX"], "shared")
            self.assertEqual(stage["DEEPX_INFER_BENCHMARK_PREFILL_ROWS"], "256")
            self.assertNotIn("DEEPX_INFER_BENCHMARK_SCHEDULE", stage)
            self.assertNotIn("DEEPX_INFER_BENCHMARK_DRAFT_CALIBRATION", stage)

    def test_every_stage_uses_the_same_private_history_plan(self):
        groups = [1, 2, 2, 2, 4, 4, 8, 8]

        @contextmanager
        def private_plan(log, calibration):
            yield str(log)
            log.with_suffix(".json").write_text(json.dumps({
                "/execution/graphs/attention/history/heads_per_block_by_batch": groups
            }))

        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
                patch.dict(os.environ, DEEPX_INFER_BENCHMARK_STORE="resident", DEEPX_INFER_PROJECTION_STORE=""), \
                patch("context_decode.combined_plan", private_plan), patch("context_decode.subprocess.run") as command, \
                patch("context_decode.measurements", return_value={(1, 0): 100}):
            plan = Path(directory) / "heads.txt"
            plan.write_text(",".join(map(str, groups)))
            logs = Path(directory) / "logs"
            self.assertTrue(run(logs, b"calibration", [1], [0], head_plan=plan, prefill_rows=64))
            for length, configure, measure in zip(lengths, command.call_args_list[::2], command.call_args_list[1::2], strict=True):
                private = str(logs / f"{length}.log")
                self.assertEqual(configure.args[0][1:], ["configure", private,
                                 "/inference/device/attention/history/heads_per_block_by_batch", plan.read_text()])
                self.assertEqual(measure.kwargs["env"]["DEEPX_INFER_PROJECTION_STORE"], private)
                self.assertEqual(measure.kwargs["env"]["DEEPX_INFER_BENCHMARK_PREFILL_ROWS"], "64")
            groups[0] = 8
            with self.assertRaises(AssertionError):
                run(Path(directory) / "drift", b"calibration", [1], [0], head_plan=plan)

    def test_selected_candidates_require_measured_speedup_and_same_output(self):
        rows = self.trials(16, "shared")
        evidence = dict(stages=[])
        self.measure(rows, evidence)
        stage, = evidence["stages"]
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            log = Path(directory) / "stage.log"
            log.write_text("".join("calibrated-throughput " + json.dumps(r) + "\n" for r in rows[:4]))
            scheduling_results(log, stage, False, evidence)
            stage["measurements"][1]["decode_seconds"] = [1, 1, 1]
            with self.assertRaises(AssertionError):
                scheduling_results(log, stage, False, evidence)
            log.write_text("".join("calibrated-throughput " + json.dumps(r) + "\n" for r in rows[4:]))
            scheduling_results(log, stage, False, evidence)
            stage["measurements"][0]["output_sha256"] = ["f" * 64]
            with self.assertRaises(AssertionError):
                scheduling_results(log, stage, False, evidence)

    def trials(self, output=393_216, prefix="independent"):
        rows = []
        length = min(1_000_000, 1_048_576 - output)
        for width in (0, 5):
            for trial, speed in enumerate((1000, 11, 9, 7)):
                accepted = int(bool(width))
                row = dict(batch=1, width=width, trial=trial, prompt_tokens=length,
                           prefix=prefix, cached=length - 128 if prefix == "shared" else 0, readback="RejectInference",
                           decoding="sampling", sampling=dict(reasoning_effort=75, temperature=1, top_p=1, top_k=2**64 - 1, min_p=0,
                           presence_penalty=0, frequency_penalty=0, repetition_penalty=1, seed=0), workload="context", decode_budget=32, prefill_chunk=32,
                           output_limit=output, request_capacity=length + output,
                           context_capacity=1_048_576,
                           output_tokens=[output], effective_output_tokens=[output], output_sha256=["a" * 64],
                           stopped=[False], complete=True, accepted=accepted, proposed=accepted, accepted_stops=0,
                           request_steps=output - 1 - accepted, decode_tokens=output - 1,
                           decode_tokens_per_second=speed, decode_seconds=(output - 1) / speed)
                if output == 16:
                    row["tokens"] = [list(range(16))]
                    row["output_sha256"] = [sha256(struct.pack("<16I", *range(16))).hexdigest()]
                rows.append(row)
        return rows

    def measure(self, rows, evidence=None, prefill_rows=32):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "stage.log"
            lines = ["context-profile " + "c" * 64]
            lines.extend("batch-throughput " + json.dumps(row) for row in rows)
            log.write_text("\n".join(lines + ["test result: ok. 1 passed; 0 failed;"]))
            return measurements(log, rows[0]["prompt_tokens"], [1], [0, 5], rows[0]["output_limit"], rows[0]["prefix"], evidence, prefill_rows)

    def test_larger_prefill_preserves_the_decode_budget(self):
        rows = self.trials()
        for size in (64, 128, 256, 512, 1024, 2048, 4096):
            for row in rows:
                row["prefill_chunk"] = min(128, size)
            self.measure(rows, prefill_rows=size)
            with self.assertRaises(AssertionError):
                self.measure(rows)
        rows[0]["decode_budget"] = 128
        with self.assertRaises(AssertionError):
            self.measure(rows, prefill_rows=128)

    def test_calibration_uses_only_three_checked_trials_on_one_profile(self):
        evidence = dict(stages=[])
        rows = self.trials()
        self.measure(rows, evidence)
        stage, = evidence["stages"]
        self.assertEqual([sample["width"] for sample in stage["measurements"]], [0, 5])
        for sample in stage["measurements"]:
            self.assertEqual(sample["decode_seconds"], [393_215 / speed for speed in (11, 9, 7)])
        evidence["profile"] = "b" * 64
        with self.assertRaises(AssertionError):
            self.measure(rows, evidence)
        self.assertEqual(len(evidence["stages"]), 1)

    def test_short_and_long_medians_exclude_warmup(self):
        self.assertEqual(output_limit("393216"), 393_216)
        for invalid in (1, 393_217):
            with self.assertRaises(ValueError):
                output_limit(invalid)
        for rows in (self.trials(), self.trials(16, "shared")):
            self.assertEqual(self.measure(rows), {(1, 0): 9, (1, 5): 9})

    def test_reject_changed_tokens_invalid_capacity_or_accounting(self):
        for field, value in (("decoding", "greedy"), ("sampling", {"top_p": 0.95}), ("output_sha256", ["b" * 64]), ("decode_seconds", 1),
                             ("context_capacity", 1_048_577), ("request_steps", 1),
                             ("tokens", [[1]]), ("cached", 999_872)):
            rows = self.trials()
            rows[-1][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                self.measure(rows)
        rows = self.trials(16, "shared")
        rows[-1]["tokens"][0][-1] = 0
        with self.assertRaises(AssertionError):
            self.measure(rows)
        with self.assertRaises(AssertionError):
            self.measure(self.trials()[:-1])

    def test_natural_stop_on_first_token_or_accepted_draft_invalidates_stage(self):
        for decoded in (0, 1):
            rows = self.trials()[:1 + 4 * decoded]
            rows[-1].update(output_tokens=[1 + decoded], effective_output_tokens=[decoded], stopped=[True],
                            complete=False, request_steps=decoded, accepted_stops=decoded,
                            decode_tokens=decoded, decode_tokens_per_second=10 if decoded else None,
                            decode_seconds=decoded / 10)
            stream = StringIO()
            with redirect_stdout(stream):
                self.assertFalse(benchmark(lambda _: self.measure(rows), 393_216, "independent"))
            stop = json.loads(stream.getvalue())
            self.assertFalse(stop["valid"])
            self.assertEqual(stop["stop"], "natural_stop")
            self.assertEqual(stop["untested"], list(lengths[1:]))
