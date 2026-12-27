"""The aggregate decision must refuse a net gain that hides a regression."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from evals import nano31_report as report, nano31_confirm, nano31_activity
from evals.nano31_report import KEY, MODELS


def example():
    def row(n,inc=1):
        counts = {key: inc if key==KEY else 0 for key in MODELS}
        return dict(total=n,counts=counts,raw=dict(gains=inc,losses=0))

    def reading(n):
        results = {k:dict(total=n,exact=dict(correct=10,both=2),ranked=dict(correct=12)) for k in MODELS}
        results[KEY]["exact"] = dict(correct=18,both=3)
        return dict(results=results,changes=dict(exact=dict(gains=8,losses=0,ci95_pp=[1.,19.]),
                                                ranked=dict(gains=0,losses=0)))

    words = dict(fresh=reading(80),structured=reading(48),previous=reading(80),
                 previous_original=reading(80),retention=reading(120))
    exercises = dict(positive_controls=24,retention_controls=24,
                     scores=dict(code=row(24),one=row(12),two=row(12),arithmetic=row(24,2)),
                     retention=dict(code=row(24),reason=row(24)))
    scores = {k:row(n) for k,n in zip(report.history.SETS,(143,80,80,160,80,120,80),strict=True)}
    past = dict(scores=scores,retention=dict(total=2176,before=1000,after=1010,gains=10,losses=0,
                                           prose=dict(rows=331,targets=36217,before=5.,after=5.)))
    return words,exercises,past


class Report(unittest.TestCase):
    def test_checked_in_evidence_and_separate_diagnostics(self):
        with redirect_stdout(StringIO()):
            result = report.read()
        self.assertFalse(result["eligible"])
        self.assertEqual(result["weights"],report.load(report.runtime.PIN)["weights"])
        confirmed = report.load(nano31_confirm.REPORT)
        self.assertEqual(confirmed["primary"],report.digest(report.tasks.REPORT))
        self.assertEqual(confirmed["first"],report.digest(report.tasks.PIN))
        self.assertEqual(confirmed["source"],report.digest(Path(nano31_confirm.__file__)))
        for key,model in confirmed["results"].items():
            self.assertEqual(model["both"]+model["lost"],result["matrix"][key]["python"])
        activation = report.load(nano31_activity.REPORT)
        for path,sha in activation["files"].items():
            self.assertEqual(report.digest(report.prepare.ROOT/path),sha)
        for row in activation["results"].values():
            self.assertLessEqual(row["high"],row["active"])
            self.assertLessEqual(row["changed_first_token"],row["active"])
            self.assertLessEqual(row["active"],row["total"])

    def test_every_loss_blocks_acceptance(self):
        self.assertTrue(report.summary(*example())["eligible"])
        for source in (*report.GROUPS,"code","reason",*report.history.SETS,"sequences"):
            with self.subTest(source=source):
                words,exercises,past = example()
                if source in report.GROUPS:
                    changes = words[source]["changes"]["ranked"]
                elif source in ("code","reason"):
                    changes = exercises["retention"][source]["raw"]
                elif source=="sequences":
                    changes = past["retention"]
                else:
                    changes = past["scores"][source]["raw"]
                changes["gains"] += 1
                changes["losses"] += 1
                self.assertFalse(report.summary(words,exercises,past)["eligible"])

    def test_distinct_arithmetic_and_reading_requirements(self):
        w,e,p = example()
        w["fresh"]["changes"]["exact"]["ci95_pp"][0] = 0.
        w["fresh"]["results"][KEY]["exact"]["both"] = 2
        p["retention"]["prose"]["after"] += .001
        for name in ("arithmetic","two"):
            e["scores"][name]["counts"][KEY] -= 1
            e["scores"][name]["raw"]["gains"] -= 1
        out = report.summary(w,e,p)
        self.assertEqual({k for k,v in out["checks"].items() if not v},
                         {"reading","complete_pairs","two_step","prose"})

    def test_wrong_size_and_mismatched_transitions_refused(self):
        for key,value in (("total",23),("raw",dict(gains=0,losses=1))):
            w,e,p = example()
            e["scores"]["code"][key] = value
            with self.assertRaises(ValueError):
                report.summary(w,e,p)
        w,e,p = example()
        e["retention_controls"] = 0
        with self.assertRaises(ValueError):
            report.summary(w,e,p)
