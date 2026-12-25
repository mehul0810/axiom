"""Offline controls for the Python public benchmark adapters."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import public_code as pilot


class PublicCodeTests(unittest.TestCase):
    def test_bad_cache_never_falls_back_to_download(self):
        with TemporaryDirectory() as tmp, patch.object(pilot, "urlopen") as fetch:
            cache = Path(tmp)
            (cache / "HumanEvalPlus.jsonl.gz").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                pilot.prepare(cache)
            fetch.assert_not_called()

    def test_early_exit_is_not_a_pass(self):
        with patch.object(pilot, "_runner", return_value=("candidate", "pass")), \
                patch.object(pilot, "run_isolated", return_value=SimpleNamespace(returncode=0, stdout="")):
            self.assertFalse(pilot.grade({}, "raise SystemExit(0)"))

    def test_sandbox_failure_is_not_a_bad_answer(self):
        with patch.object(pilot, "_runner", return_value=("candidate", "pass")), \
                patch.object(pilot, "run_isolated", return_value=SimpleNamespace(returncode=1, stdout="sandbox-exec: denied")):
            with self.assertRaises(RuntimeError):
                pilot.grade({}, "pass")

    def test_excess_output_is_a_failed_answer(self):
        with patch.object(pilot, "_runner", return_value=("candidate", "pass")), \
                patch.object(pilot, "run_isolated", side_effect=RuntimeError("Stopped after 256 KiB of output.")):
            self.assertFalse(pilot.grade({}, "print('x'*300000)"))

    def test_reference_solutions(self):
        cache = Path(__file__).resolve().parent / "local/public"
        if not all((cache / name).is_file() for name, _, _ in pilot._FILES.values()):
            self.skipTest("Prepare the public Python data to run sandbox controls")
        cases = pilot.cases(cache, expanded=True)
        self.assertEqual(len(cases), 30)
        for case in cases:
            key = case["id"]
            with self.subTest(key=key):
                if case["suite"] == "polyglot":
                    code = pilot._exercise(cache, key.split("/")[-1])[-1]
                else:
                    row = pilot._evalplus(cache, case["suite"])[key]
                    code = row["prompt"] + row["canonical_solution"]
                self.assertTrue(pilot.grade(case, "```python\n" + code + "\n```"))
                self.assertFalse(pilot.grade(case, "raise SystemExit(0)"))
