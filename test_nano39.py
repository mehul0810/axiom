from unittest import TestCase
from model.nano39 import defer, gate


class Checks(TestCase):
    def test_conflict(self):
        self.assertTrue(defer("blue red", "red", "blue"))
        for word in ("", "unknown", "reddish", "re", "blue"):
            self.assertFalse(defer("blue red unknown", word, "blue"))
        self.assertFalse(defer("red", "red", "def process(values): pass"))

    def test_gain_cannot_hide_losses(self):
        self.assertFalse(gate({1,2}, {2,3,4})["advance"])
        self.assertTrue(gate({1}, {1,2})["advance"])
        self.assertRaises(ValueError, gate, set(), set())

    def test_recorded_rejection_and_frozen_controls(self):
        import json
        from pathlib import Path
        from model.nano11.sources import digest
        from evals import nano38_report
        pilot = Path("model/nano39/pilot.json")
        fit = json.loads(pilot.read_text())
        scores = json.loads(Path("evals/nano39.json").read_text())
        code = json.loads(Path("evals/nano39_code.json").read_text())
        self.assertEqual(scores["pilot"], digest(pilot))
        self.assertEqual(scores["identity"], code["identity"])
        self.assertEqual(code["identity"]["weights"], fit["weights"])
        old = nano38_report.verified()
        self.assertEqual(old["weights"], fit["parent"])
        self.assertEqual(old["matrix"], scores["controls"])
        checks = [fit["base"], *fit["integrated"].values()]
        for check in checks:
            self.assertEqual(check["advance"], not check["lost"])
            self.assertTrue(set(check["lost"]).isdisjoint(check["gained"]))
        self.assertFalse(fit["advance"])
        self.assertFalse(all(c["advance"] for c in checks))
        self.assertEqual(sum(scores["scores"].values()),1)
        self.assertEqual(sum(scores["skills"].values()),14)
        self.assertLessEqual(code["both"],min(code["specification"],code["email"]))
