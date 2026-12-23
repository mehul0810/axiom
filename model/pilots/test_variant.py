"""No MLX import or training needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import variant


class VariantTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        context = patch.object(variant, "REPO", Path(tmp.name))
        context.start()
        self.addCleanup(context.stop)

    def test_layout(self):
        for size, count in [("65m", 65389057), ("156m", 156526849)]:
            self.assertEqual(variant.parameter_count(size), count)
            runtime = variant.prepare(size)
            self.assertEqual(runtime, variant.prepare(size))
            self.assertEqual((runtime/"model.py").read_bytes(),
                             (variant.ARCHIVE/"model.py").read_bytes())
            self.assertEqual((runtime/"config.json").read_bytes(), variant.config_bytes(size))

    def test_contamination(self):
        target = variant.prepare("65m")
        with self.assertRaises(ValueError):
            variant.verify(target, "156m")
        (target/"config.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            variant.prepare("65m")
        self.assertEqual((target/"config.json").read_bytes(), b"[]")

    def test_symlink(self):
        (variant.REPO/"local").symlink_to(variant.ARCHIVE, target_is_directory=True)
        with self.assertRaises(ValueError):
            variant.prepare("65m")


if __name__ == "__main__":
    unittest.main()
