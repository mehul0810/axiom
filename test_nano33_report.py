"""The adoption decision must fail closed even when a headline improves."""
import unittest

from evals import nano33_report as report
from evals.nano33_report import BASE, KEY, MODELS, PAIRED, STYLES


def comparison(n, models=PAIRED, gain=0):
    def outcome(k):
        correct = gain if k == KEY else 0
        return dict(correct=correct, both=correct//2)

    def change():
        return dict(gains=gain, losses=0, ci95_pp=[0, 100] if not gain else [1, 100],
                    pairs=dict(gains=gain//2, losses=0, ci95_pp=[0, 100]))

    rows = {k: dict(total=n, exact=outcome(k), ranked=outcome(k), no_passage=outcome(k)) for k in models}
    return dict(results=rows, changes=dict(exact=change(), ranked=change()))


def example():
    def row(n, models=PAIRED, gain=0):
        return dict(total=n, counts={k: gain if k == KEY else 0 for k in models}, raw=dict(gains=gain, losses=0))

    words = {name: comparison(80, MODELS, 4) for name in ("fresh", "crossover", "both")}
    words.update(styles={name: comparison(80, MODELS, 4) for name in report.reading.STYLES},
                 original_boundary=comparison(80, gain=4), crossover_original=comparison(80, gain=4),
                 phrasing=comparison(80), retained=comparison(408),
                 history={field: comparison(n) for name, n, other in report.reading.HISTORY
                          for field in (name, other) if field})
    code = {k: row(24, MODELS, 2) for k in (*STYLES, "both")}
    code["code"] = row(48, MODELS, 4)
    exercises = dict(scores=code, positive_controls=48, retention_controls=168,
                     retention={k: row(n) for k, n in report.SIZES.items()})
    scores = {k: row(n, PAIRED if k.startswith("old_") else MODELS)
              for k, n in zip(report.history.SETS, (143, 80, 80, 160, 80, 120, 80), strict=True)}
    scores["categories"] = {k: row(n, MODELS) for k, n in report.PUBLIC.items()}
    past = dict(scores=scores, retention=dict(total=2176, before=10, after=10, gains=0, losses=0,
                                              prose=dict(rows=331, targets=36217, before=1., after=1.)))
    return words, exercises, past


class AcceptanceTests(unittest.TestCase):
    def test_confidence_and_shared_success_are_strict(self):
        args = example()
        self.assertTrue(report.summary(*args)["eligible"])
        args[0]["fresh"]["changes"]["exact"]["ci95_pp"][0] = 0
        self.assertFalse(report.summary(*args)["eligible"])
        args = example()
        args[0]["both"] = comparison(80, MODELS)
        self.assertFalse(report.summary(*args)["eligible"])
        args = example()
        code = args[1]["scores"]["both"]
        code["counts"][KEY] = code["raw"]["gains"] = 0
        self.assertFalse(report.summary(*args)["eligible"])

    def test_gains_cannot_offset_a_prior_loss(self):
        for field in ("phrasing", "confirm32_original"):
            args = example()
            group = args[0]["phrasing"] if field == "phrasing" else args[0]["history"][field]
            group["results"][BASE]["exact"]["correct"] = group["changes"]["exact"]["losses"] = 1
            self.assertFalse(report.summary(*args)["checks"]["no_losses"])
        args = example()
        args[2]["retention"].update(gains=1, losses=1)
        self.assertFalse(report.summary(*args)["eligible"])
        args = example()
        args[2]["retention"]["prose"]["after"] += 1e-8
        self.assertFalse(report.summary(*args)["eligible"])

    def test_reject_incomplete_evidence(self):
        args = example()
        del args[2]["scores"]["public"]["counts"][MODELS[-1]]
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[0]["crossover"] = comparison(80, MODELS, 2)
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[0]["both"] = comparison(80, MODELS, 6)
        with self.assertRaises(ValueError):
            report.summary(*args)
        args = example()
        args[2]["scores"]["categories"]["repoqa"]["total"] -= 1
        with self.assertRaises(ValueError):
            report.summary(*args)
