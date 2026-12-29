"""The timing harness must fail closed on drift or missing work."""
import json
from pathlib import Path
import unittest

from evals import runtime_bench as bench


class RuntimeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        baseline = json.loads(Path(bench.__file__).with_name("runtime_eb57082.json").read_text())
        self.reference = next(iter(baseline["models"].values()))
        self.rows = [dict(record, engine=engine, repeat=0, case=case, turn=index,
                          correct=True, reused=1371 if engine != "native" and index else 0)
                     for case, turns in self.reference.items()
                     for index, record in enumerate(turns) for engine in bench.ENGINES]
        self.report = dict(rows=self.rows, repeats=1)

    def test_detect_drift_and_missing_trials(self):
        bench.validate(self.report, self.reference)
        for field, value in (("tokens", []), ("prompt_hash", "changed"),
                             ("correct", False), ("finish", "length"), ("repeat", 2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.validate(dict(self.report, rows=[dict(self.rows[0], **{field: value}), *self.rows[1:]]))
        with self.assertRaises(ValueError):
            bench.validate(dict(self.report, rows=self.rows[1:]))

    def test_matching_engines_can_still_regress(self):
        for row in self.rows:
            row["reused"] = 0
        with self.assertRaisesRegex(ValueError, "reuse"):
            bench.validate(self.report)
        for row in self.rows:
            row["tokens"] = [0]
        with self.assertRaisesRegex(ValueError, "Previous Axiom"):
            bench.validate(self.report, self.reference)
