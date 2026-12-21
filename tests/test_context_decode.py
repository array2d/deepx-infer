from contextlib import redirect_stdout
from io import StringIO
import json
from unittest import TestCase

from context_decode import benchmark, lengths


class ContextDecode(TestCase):
    def run_stages(self, speeds):
        calls = []
        stream = StringIO()

        def measure(length):
            calls.append(length)
            return {(1, 0): 100, (32, 5): speeds[len(calls) - 1]}

        with redirect_stdout(stream):
            benchmark(measure)
        self.assertEqual(calls, list(lengths[:len(speeds)]))
        return json.loads(stream.getvalue().splitlines()[-1])

    def test_one_configuration_stops_all_longer_inputs_at_twenty_percent(self):
        result = self.run_stages([500, 400])
        self.assertEqual(result["untested"], [10_000, 100_000, 1_000_000])
        trigger, = result["triggers"]
        self.assertEqual((trigger["batch"], trigger["speculative_tokens"]), (32, 5))

    def test_compare_only_adjacent_lengths(self):
        self.assertEqual(lengths, (100, 1_000, 10_000, 100_000, 1_000_000))
        result = self.run_stages([500, 401, 322, 258, 207])
        self.assertNotIn("stop", result)

    def test_decline_after_recovery(self):
        result = self.run_stages([500, 450, 550, 430])
        self.assertEqual(result["untested"], [1_000_000])
