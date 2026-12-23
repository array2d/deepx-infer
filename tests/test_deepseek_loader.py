import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from model import deepseek_v41 as loader


class RoutedPrecision(unittest.TestCase):
    def run_cli(self, *args):
        with patch("sys.argv", ["model.deepseek_v41", *args]), contextlib.redirect_stdout(io.StringIO()):
            loader.main()

    def test_full_names_and_short_aliases(self):
        for command in ("text", "experts"):
            for bits in (("--weightbit=4", "--activitebit=16"), ("--w", "4", "--a", "16")):
                with patch.object(loader, "load", return_value={}) as load:
                    self.run_cli(command, "store", "directory", *bits)
                    kwargs = load.call_args.kwargs
                    self.assertEqual((kwargs["weightbit"], kwargs["activitebit"]), (4, 16))
                    self.assertEqual(kwargs["complete"], command == "text")

    def test_invalid_pairs_fail_before_loading(self):
        for bits in (("--weightbit=4",), ("--activitebit=16",), ("--w=8", "--a=16"),
                     ("--w=4", "--a=8"), ("--w4a16",)):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_cli("experts", "store", "directory", *bits)

    def test_default_preserves_legacy_request_and_rejects_non_fp4(self):
        config = dict(model_type="deepseek_v41", text_config={}, quantization_config=dict(expert_dtype="fp4"))
        with tempfile.TemporaryDirectory() as path, patch.object(loader, "publish") as publish:
            folder = Path(path)
            (folder / "config.json").write_text(json.dumps(config))
            loader.load("store", folder, False)
            publish.assert_called_once_with("deepseek_v41", store="store", directory=folder, parameters={}, limits=None)
            loader.load("store", folder, False, weightbit=4, activitebit=16)
            publish.assert_called_with("deepseek_v41", store="store", directory=folder, parameters={}, limits=None,
                                       weightbit=4, activitebit=16)
            with self.assertRaises(ValueError):
                loader.load("store", folder, False, weightbit=4)
            config["quantization_config"]["expert_dtype"] = "fp8"
            (folder / "config.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                loader.load("store", folder, False, weightbit=4, activitebit=16)
