"""CPU-only guardrails using synthetic IDs and development rows."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano22_retention as report


class Nano22RetentionTests(unittest.TestCase):
    def test_gains_cannot_hide_losses_or_a_changed_baseline(self):
        correct = {key:dict(familiar=set(range(787)), earlier=set(range(271)))
                   for key in (report.BASE, "repeat", "diverse")}
        correct["repeat"]["earlier"].remove(0)
        correct["repeat"]["earlier"].add(300)
        correct["diverse"]["familiar"].remove(1)
        changes = report.compare(correct)
        self.assertEqual(changes["repeat"]["earlier"], dict(before=271, after=271, losses=1, gains=1))
        self.assertEqual(changes["diverse"]["familiar"], dict(before=787, after=786, losses=1, gains=0))
        for kind in ("familiar", "earlier"):
            correct[report.BASE][kind].remove(0)
            with self.assertRaisesRegex(ValueError, "raw 2.1"):
                report.compare(correct)
            correct[report.BASE][kind].add(0)

    def test_incomplete_or_duplicate_retention_rows_are_rejected(self):
        familiar = [(i,) for i in range(1792)]
        earlier = [(i,) for i in range(384)]
        with patch.object(report.language, "familiar", return_value=familiar), \
             patch.object(report.prepare, "parent_data", return_value={"dev":[]}), \
             patch.object(report, "earlier", return_value=earlier):
            self.assertEqual(report.retention_rows(None)["earlier"], earlier)
            earlier[-1] = (0,)
            with self.assertRaisesRegex(ValueError, "earlier"):
                report.retention_rows(None)
            familiar.pop()
            with self.assertRaisesRegex(ValueError, "familiar"):
                report.retention_rows(None)

    def test_teacher_forcing_excludes_probes_and_rejects_invalid_loss(self):
        dev = dict(instruction=[("edit","q","a")], program=[("sort","p","f",object())])
        metrics = [dict(total={k:1}, loss=1.2, tokens=2) for k in ("edit","sort")]
        with patch.object(report, "validation", side_effect=metrics) as validate:
            result = report.development(None, None, None, dev, None, Mock())
            self.assertEqual(validate.call_args.args[3], [("sort","p","f")])
            self.assertEqual(result, dict(instruction=metrics[0], program=metrics[1]))
        with patch.object(report, "validation", return_value=dict(total={"edit":1}, loss=float("nan"), tokens=2)):
            with self.assertRaisesRegex(ValueError, "instruction"):
                report.development(None, None, None, dev, None, Mock())

    def test_existing_report_stops_before_audit(self):
        with patch.object(report, "REPORT", Path(__file__)), patch.object(report.train, "audit") as audit:
            with self.assertRaises(FileExistsError):
                report.main()
            audit.assert_not_called()
