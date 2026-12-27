"""A net gain alone must never override lost prior skills."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest

from evals import nano30_report as report
from evals import nano30_confirm as confirm
from evals.nano30_report import KEY, BASE
from model.nano11.sources import digest


def candidate():
    run = dict(curve=[dict(ranked=128,both=64)], development={"exact":[1,2]},
               counts=dict(trained=10), schedule=[1,2])
    fit = dict(arms=dict(frozen=run,last_two=dict(run,counts=dict(trained=20))),selected="frozen")
    def results(n):
        return {k: dict(total=n,exact=dict(correct=9 if k==KEY else 1,both=int(k==KEY)),
                        ranked=dict(correct=10)) for k in report.MODELS}
    no_loss = dict(losses=0)
    words = dict(fresh=dict(results=results(80),changes=dict(exact=dict(ci95_pp=[1.,15.]))),
                 retention=dict(results=results(120),changes=dict(ranked=no_loss.copy(), exact=no_loss.copy())))
    def row(n):
        return dict(total=n,counts={k:int(k==KEY) for k in report.MODELS},raw=dict(gains=1,losses=0))
    past = dict(scores={k:row(n) for k,n in zip(report.REPEATED,[143,80,80,160,80,120,80],strict=True)},
                retention=dict(total=2176,losses=0,prose=dict(before=6.,after=6.)))
    general = dict(positive_controls=24,scores=dict(code=row(24),reason=row(24)))
    return fit, words, past, general


class Decision(unittest.TestCase):
    def test_sealed_report_and_separate_confirmation_without_private_weights(self):
        with redirect_stdout(StringIO()):
            result = report.read()
        self.assertFalse(result["eligible"])
        check = json.loads(confirm.REPORT.read_text())
        self.assertEqual(check["primary"], digest(confirm.tasks.REPORT))
        self.assertEqual(check["source"], digest(Path(confirm.__file__)))
        self.assertEqual(set(check["results"]), set(report.MODELS))
        for key, row in check["results"].items():
            with self.subTest(model=key):
                self.assertEqual(row["changed"], 0)
                self.assertEqual(sum(row["code"].values()), 24)
                self.assertEqual(sum(row["per_composition"]), result["matrix"][key][4])

    def test_new_oracle_distinguishes_all_compositions(self):
        rows = confirm.tasks.packet()[:24]
        inputs = confirm.lists()
        self.assertEqual(len({tuple(s) for s in inputs}), 64)
        self.assertEqual(len({repr([confirm.oracle(r["prompt"], s) for s in inputs])
                              for r in rows}), 24)
        self.assertEqual(confirm.oracle(rows[0]["prompt"], [1,0,-2,3]), [2,4])
        with self.assertRaises(ValueError):
            confirm.oracle("unrecognized operation", [1])

    def test_all_gates_apply_independently(self):
        baseline = candidate()
        self.assertTrue(report.summary(*baseline)["eligible"])
        edits = {
            "learning": (0, ["arms","frozen","curve",0,"both"],31),
            "fresh_reading": (1, ["fresh","changes","exact","ci95_pp",0],0.),
            "complete_pairs": (1, ["fresh","results",KEY,"exact","both"],0),
            "previous_ranked": (1, ["retention","changes","ranked","losses"],1),
            "previous_exact": (1, ["retention","changes","exact","losses"],1),
            "prose": (2, ["retention","prose","after"],6.001),
            "sequences": (2, ["retention","losses"],1),
            "executable_gain": (3, ["scores","code","counts",KEY],0),
            "reasoning_gain": (3, ["scores","reason","counts",KEY],0),
        }
        for check,(i,keys,value) in edits.items():
            case = deepcopy(baseline)
            d = case[i]
            for key in keys[:-1]:
                d = d[key]
            d[keys[-1]] = value
            with self.subTest(check=check):
                decision = report.summary(*case)
                self.assertFalse(decision["eligible"])
                self.assertFalse(decision["checks"][check])

    def test_nominal_gain_cannot_hide_lost_answers_or_bad_counts(self):
        case = candidate()
        case[2]["scores"]["public"]["raw"] = dict(gains=2,losses=1)
        self.assertFalse(report.summary(*case)["checks"]["historical"])
        case[2]["scores"]["public"]["raw"]["losses"] = 0
        with self.assertRaises(ValueError):
            report.summary(*case)
        case = candidate()
        case[3]["positive_controls"] = 23
        with self.assertRaises(ValueError):
            report.summary(*case)
