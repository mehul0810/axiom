"""Preflight tests. These never import MLX or train weights."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import dialogue


class Preflight(unittest.TestCase):
    def test_steps_and_mix(self):
        for invalid in (0, 19, 21, 201, 220):
            with self.assertRaises(ValueError):
                dialogue.schedule(invalid)
        self.assertEqual(dialogue.schedule(20), dialogue.schedule(200)[:20])
        self.assertEqual(Counter(dialogue.schedule(200)),
                         dict(human=80, curated=50, code=50, paired=20))

    def test_refuse_unsafe_destination(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            for name in ("../run", "/root", "", "name/child"):
                with self.assertRaises(ValueError):
                    dialogue.destination(repo, name)
            local = repo / "local"
            local.symlink_to(repo, target_is_directory=True)
            with self.assertRaises(ValueError):
                dialogue.destination(repo, "new")

    def test_fresh_output_only(self):
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            target = dialogue.destination(repo, "demo")
            self.assertEqual(target, repo / "local/demo")
            target.mkdir(parents=True)
            with self.assertRaises(ValueError):
                dialogue.destination(repo, "demo")

    def test_bridge_checksum_before_loading(self):
        with patch("dialogue.ctypes.CDLL") as loader:
            with self.assertRaises(ValueError):
                dialogue.bridge_sample(Path(__file__))
            loader.assert_not_called()

    def test_pinned_support(self):
        for name, sha in dialogue.SUPPORT.items():
            dialogue.verify(dialogue.ARCHIVE / name, sha)
        self.assertTrue({"checkpoint.py", "governor.py", "train24.py"} <= dialogue.SUPPORT.keys())

    def test_bridge_loaded_by_absolute_path(self):
        with patch("dialogue.verify") as verify, patch("dialogue.ctypes.CDLL") as loader:
            dialogue.bridge_sample(Path("."))
            verify.assert_called_once_with(Path.cwd(), dialogue.BRIDGE)
            loader.assert_called_once_with(str(Path.cwd()))

    def test_requires_explicit_opt_in(self):
        args = ["dialogue.py", "--checkpoint", "baseline", "--data", "data",
                "--bridge", "bridge", "--run", "test"]
        with patch("sys.argv", args), patch("dialogue.train") as train, \
                patch("dialogue.destination"), patch("dialogue.inputs", return_value=({"sha256": "ok"}, {})):
            dialogue.main()
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
