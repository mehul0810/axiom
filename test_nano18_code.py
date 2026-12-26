"""Offline integrity and sandboxed positive/negative controls for the Python holdout."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import holdout18_code as holdout

_CACHED = all((holdout.CACHE / holdout.public_code._FILES[s][0]).is_file() for s in holdout.SUITES)


class CodeHoldoutTests(unittest.TestCase):
    def test_manifest_is_frozen_and_disjoint(self):
        picks = holdout._manifest()
        self.assertEqual(tuple(picks), holdout.SUITES)
        keys = {key for suite in picks.values() for key in suite}
        self.assertEqual(len(keys), 16)
        self.assertTrue(keys.isdisjoint(holdout.public_code._ORACLES))
        for suite in picks.values():
            self.assertEqual(len(suite), 8)
            for digest in suite.values():
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        data = holdout.PACKET.read_bytes()
        with patch.object(holdout, "PACKET") as packet:
            packet.read_bytes.return_value = data + b" "
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                holdout.cases()

    def test_failed_sandbox_is_distinct_from_wrong_solution(self):
        row = dict(entry_point="example", base_input=[[0]], plus_input=[[1]])
        failed = SimpleNamespace(returncode=1, stdout="sandbox-exec: denied")
        with patch.object(holdout, "run_isolated", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "sandbox"):
                holdout._digest(row, "pass")
        with patch.object(holdout, "run_isolated", return_value=SimpleNamespace(returncode=0, stdout="")):
            self.assertIsNone(holdout._digest(row, "raise SystemExit(0)"))

    @unittest.skipUnless(_CACHED, "Prepare public Python data for holdout controls")
    def test_cases_match_sources(self):
        from model.nano.tokenizer import Tokenizer

        rows = holdout.cases()
        self.assertEqual(Counter(c["suite"] for c in rows), dict(humanevalplus=8, mbppplus=8))
        tokenizer = Tokenizer()
        old = {holdout.public_code._PREFIX + r["prompt"].strip()
               for suite in holdout.SUITES
               for r in holdout.public_code._evalplus(holdout.CACHE, suite).values()}
        self.assertEqual(len({c["prompt"] for c in rows} | old), 36)
        for suite, counts in zip(holdout.SUITES, [(50, 4645), (24, 848)]):
            picks = holdout._select(suite)
            for field, count in zip(("base_input", "plus_input"), counts):
                self.assertEqual(sum(len(r[field]) for r in picks.values()), count)
            for case in (c for c in rows if c["suite"] == suite):
                row = picks[case["id"]]
                self.assertEqual(set(case), {"id", "prompt", "suite", "tests", "source"})
                self.assertEqual(case["prompt"], holdout.public_code._PREFIX + row["prompt"].strip())
                self.assertEqual(case["tests"], len(row["base_input"]) + len(row["plus_input"]))
                self.assertLessEqual(len(tokenizer.encode(case["prompt"])), 1661)

    @unittest.skipUnless(_CACHED, "Prepare public Python data for sandbox checks")
    def test_official_references_and_negative_controls(self):
        picks = {suite: holdout._select(suite) for suite in holdout.SUITES}
        for case in holdout.cases():
            with self.subTest(task=case["id"]):
                row = picks[case["suite"]][case["id"]]
                code = row["prompt"] + row["canonical_solution"]
                self.assertTrue(holdout.grade(case, "```python\n" + code + "\n```"))
                self.assertFalse(holdout.grade(case, ""))
                self.assertFalse(holdout.grade(case, "pass"))
                # Still returns a supported type, but with an incorrect value.
                wrong = f"def {row['entry_point']}(*args): return 'incorrect'"
                self.assertFalse(holdout.grade(case, wrong))


if __name__ == "__main__":
    unittest.main()
