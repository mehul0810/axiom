"""Matched comparison checks without executing model submissions or reading test packets."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano20 as report
from evals.nano12_controls import protocol
from model.nano11.sources import digest


class Nano20EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=str(i),suite="instruction",prompt=f"Item {i}") for i in range(4)]
        self.arms = []
        for key in report.ARMS:
            passes = [True,key==report.worker.KEY,False,True]
            rows = [dict(id=c["id"],prompt_tokens=10,suite=c["suite"],route="instruction",
                         prompt_sha256=report.public.digest(c["prompt"]),answer=str(ok),passed=ok,
                         finish_reason="stop",generation_tokens=2) for c,ok in zip(self.cases,passes,strict=True)]
            self.arms.append(dict(model=key,cases=rows,passed=sum(passes),scores=dict(instruction=sum(passes))))

    def test_comparison(self):
        result = report.summarize("fresh",self.cases,self.arms)
        self.assertEqual(result["pair_delta"]["wins"],1)
        self.assertEqual(result["integrated"]["wins"],1)
        self.assertNotIn("p",result["integrated"])
        self.assertEqual(result["pairs"][report.worker.KEY],1)
        self.assertIn("p",result["pair_delta"])
        self.assertEqual(result["pair_delta"]["p"],1.)

    def test_reject_changed_replay_or_grade(self):
        row = self.arms[1]["cases"][1]
        for update in (dict(prompt_tokens=6),dict(id="another"),dict(route="fallback"),
                       dict(answer="False"),dict(passed=False),dict(prompt_sha256="different")):
            with self.subTest(update=update):
                old = row.copy()
                row.update(update)
                with self.assertRaises(ValueError):
                    report.summarize("holdout",self.cases,self.arms)
                row.update(old)
        with self.assertRaises(ValueError):
            report.summarize("holdout",self.cases,self.arms[:-1])

    def test_no_missing_arm_or_overwritten_answer(self):
        worker = report.worker
        data = dict(packet=protocol(self.cases),pin={},mode="both",rows=[])
        for c in self.cases:
            row = dict(id=c["id"],prompt_tokens=3)
            for k in (worker.KEY,worker.BASE):
                row[k] = dict(route="language",answer="first",finish_reason="stop",generation_tokens=2)
            data["rows"].append(row)
        self.assertEqual(report.collect.validate("fresh",self.cases,data,{}),data["rows"])
        data["rows"][0][worker.KEY]["answer"] = "second"
        with self.assertRaises(ValueError):
            report.collect.validate("fresh",self.cases,data,{})
        del data["rows"][0][worker.BASE]
        with self.assertRaises(ValueError):
            report.collect.validate("fresh",self.cases,data,{})

    def test_frozen_public_report(self):
        result = json.loads(report.RESULTS.read_text())
        files = result["files"]
        for f in (report.collect.PINS,report.controls.PINS,report.worker.runtime.PIN,report.CODE_PIN,
                  Path(report.__file__),Path(report.collect.__file__),Path(report.unseen20.__file__)):
            self.assertEqual(digest(f),files[f.name])
        self.assertEqual([result[k]["total"] for k in ("holdout","code","expanded","unseen","fresh")],
                         [57,16,70,48,60])
        table = report.public_table(result)
        self.assertIn("Nano 1.9 | Nano 2.0 | Raw Qwen3.5-4B",table)
        self.assertNotIn("/48",table)
        self.assertNotIn("/60",table)
        self.assertEqual(len(table.splitlines()),5)
        published = (report.worker.runtime.HERE/"RESULTS.md").read_text()
        self.assertIn(table,published)
        self.assertEqual(result["retention_totals"]["total"],4183)
