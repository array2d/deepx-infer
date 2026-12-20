from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rwkernel.resolve import source


class KernelResolution(TestCase):
    def test_family_then_architecture_then_shared(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            choices = ["sm80/dense_qwen", "sm80/common", "common"]
            for folder in reversed(choices):
                path = root / folder / "projection.py"
                path.parent.mkdir(parents=True)
                path.touch()
                self.assertEqual(source(root, "sm80", "dense_qwen", "projection"), path)
            self.assertEqual(source(root, "sm80", "qwen4", "projection"), root / "sm80/common/projection.py")
            self.assertEqual(source(root, "sm90", "dense_qwen", "projection"), root / "common/projection.py")
            with self.assertRaises(FileNotFoundError):
                source(root, "sm80", "dense_qwen", "missing")

    def test_family_fallback_stays_in_its_namespace(self):
        root = Path("rwkernel")
        self.assertEqual(source(root, "sm80", "deepseek_v41", "deepseek_v41/float32"),
                         root / "sm80/deepseek_v41/float32.py")
        self.assertEqual(source(root, "sm75", "deepseek_v41", "deepseek_v41/float32"),
                         root / "common/deepseek_v41/float32.py")
        self.assertEqual(source(root, "sm80", "deepseek_v41", "narrow"), root / "sm80/deepseek_v41/narrow.py")
        self.assertEqual(source(root, "sm80", "deepseek_v41", "float8"), root / "sm80/common/float8.py")
        self.assertEqual(source(root, "sm90", "deepseek_v41", "deepseek_v41/attention"),
                         root / "common/deepseek_v41/attention.py")
