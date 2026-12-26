"""Matched comparison checks without executing model submissions or reading test packets."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano21 as report
from evals.nano12_controls import protocol
from model.nano11.sources import digest


class Nano21EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=str(i),suite="instruction",prompt=f"Item {i}") for i in range(4)]
        self.arms = []
        for key in report.ARMS:
            passes = [True,key==report.worker.KEY,False,True]
            rows = [dict(id=c["id"],prompt_tokens=10,suite=c["suite"],route="instruction",
                         prompt_sha256=report.public.digest(c["prompt"]),answer=str(ok),passed=ok,
                         finish_reason="stop",generation_tokens=2) for c,ok in zip(self.cases,passes,strict=True)]
            self.arms.append(dict(model=key,cases=rows,passed=sum(passes),scores=dict(instruction=sum(passes))))

    def test_rephrase_fixture_bound_to_review_and_original_answers(self):
        from unittest.mock import patch
        from evals import nano21_rephrase as probe
        data = [("program",f"Define f{i}(x). Increment the number.",f"def f{i}(x): return x+1")
                for i in range(29)]
        with self.assertRaises(ValueError):
            probe.pairs(data)
        with patch.object(probe.reserve,"reviewed",return_value=True):
            pairs = probe.pairs(data)
            self.assertEqual(pairs[0],(data[0][1],"I need a Python implementation of f0(x). Increment the number.",
                                       data[0][2]))
            with self.assertRaises(ValueError):
                probe.pairs(data[:-1])
            with self.assertRaises(ValueError):
                probe.pairs(data[:-1]+data[:1])

    def test_comparison(self):
        result = report.summarize("new",self.cases,self.arms)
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
                row[k] = dict(route="language" if k==worker.BASE else "instruction",answer="first",finish_reason="stop",generation_tokens=2)
            data["rows"].append(row)
        self.assertEqual(report.collect.validate("new",self.cases,data,{}),data["rows"])
        first = report.collect.route_record(data["rows"],"new")
        data["rows"][0][worker.KEY]["answer"] = "second"
        self.assertNotEqual(first,report.collect.route_record(data["rows"],"new"))
        data["rows"][0][worker.BASE]["route"] = "instruction"
        with self.assertRaises(ValueError):
            report.collect.validate("new",self.cases,data,{})
        del data["rows"][0][worker.BASE]
        with self.assertRaises(ValueError):
            report.collect.validate("new",self.cases,data,{})

    def test_measurements_belong_to_this_candidate(self):
        from model.nano21 import measure
        from evals import nano21_rephrase as rephrase
        pin = json.loads(report.worker.runtime.PIN.read_text())
        report.validate_sources(pin)
        speed = json.loads(measure.OUTPUT.read_text())
        self.assertEqual(speed["sha256"],pin["weights"])
        self.assertEqual(speed["sources"]["model/nano21/measure.py"],digest(Path(measure.__file__)))
        self.assertEqual(speed["generation"]["input_sizes"],list(measure.SIZES))
        for trial in speed["generation"]["results"]:
            self.assertEqual(len(trial["greedy_ids"]),measure.STEPS)
            for key in ("full","compact"):
                self.assertEqual(len(trial["samples"][key]),measure.REPEATS)
        hashes = speed["loading"]["warmup_hashes"]["scoped"]
        self.assertEqual(len(hashes["tensors"]),5)
        self.assertEqual(set(hashes["tensors"].values()),{2})
        retest = json.loads(rephrase.OUTPUT.read_text())
        self.assertEqual(retest["pairs"],29)
        self.assertEqual(retest["source"],digest(Path(rephrase.__file__)))
        self.assertEqual(retest["candidate"],digest(report.worker.runtime.PIN))

    def test_frozen_public_report(self):
        result = json.loads(report.RESULTS.read_text())
        files = result["files"]
        for f in (report.collect.PINS,report.controls.PINS,report.worker.runtime.PIN,report.CODE_PIN,
                  Path(report.__file__),Path(report.collect.__file__),Path(report.unseen21.__file__)):
            self.assertEqual(digest(f),files[f.name])
        self.assertEqual([result[k]["total"] for k in ("holdout","code","expanded","unseen","fresh","new")],
                         [57,16,70,48,60,40])
        table = report.public_table(result)
        self.assertIn("Nano 2.0 | Nano 2.1 | Raw Qwen3.5-4B",table)
        self.assertNotIn("/40",table)
        self.assertNotIn("/48",table)
        self.assertNotIn("/60",table)
        self.assertEqual(len(table.splitlines()),5)
        published = (report.worker.runtime.HERE/"RESULTS.md").read_text()
        self.assertIn(table,published)
        self.assertEqual(result["decision"]["integrated_retention"]["total"],4243)

        self.assertEqual(result["decision"],report.decision(result, json.loads(
            (report.HERE/"nano21_language.json").read_text())))

    def test_route_replay_detects_omitted_decisions(self):
        row = dict(id="x",prompt_tokens=10)
        with self.assertRaises(ValueError):
            report.collect.route_record([row],"new")
        recorded = report.collect.route_record([row],"retention")
        self.assertEqual(recorded,[dict(row,route="fallback")])
        row[report.worker.KEY] = dict(route="header",answer="def f(x): pass")
        self.assertNotEqual(recorded,report.collect.route_record([row],"retention"))

    def test_holdout_unchanged(self):
        sha = digest(Path(report.unseen21.__file__))
        pin = dict(arms={k:dict(source={"evals/unseen21.py":sha}) for k in ("control","revised")},
                   assessment={"nano21.py":digest(Path(report.__file__))})
        report.validate_sources(pin)
        pin["arms"]["control"]["source"]["evals/unseen21.py"] = "edited"
        with self.assertRaises(ValueError):
            report.validate_sources(pin)

    def test_no_scaling_on_regression_or_partial_transfer(self):
        totals = dict(holdout=57,code=16,expanded=70,unseen=48,fresh=60)
        record = {k:dict(total=n,integrated=dict(losses=0,wins=0),language=dict(losses=0))
                  for k,n in totals.items()}
        record["retention"] = dict(history=dict(total=3992,wins=2,losses=0))
        a,b,_,x,y = report.ARMS
        record["new"] = dict(total=40,pairs={a:1,b:2,x:1,y:2},suites={
            k:dict(instruction=n,implementation=n) for k,n in ((a,3),(b,4),(x,1),(y,2))})
        dev = dict(vs_installed=dict(losses=0),vs_installed_dev=dict(losses=0),protected_total=384,
                   familiar_total=1792,integrated=dict(earlier=dict(total=384,losses=0)))

        def passed():
            return report.decision(record,dev)["eligible_for_replication"]

        self.assertTrue(passed())
        for group in (record["code"]["integrated"],record["unseen"]["language"],
                      record["retention"]["history"],dev["vs_installed"],dev["vs_installed_dev"],
                      dev["integrated"]["earlier"]):
            group["losses"] = 1
            self.assertFalse(passed())
            group["losses"] = 0
        record["new"]["suites"][b]["instruction"] = 3
        self.assertFalse(passed())
        record["new"]["suites"][b]["instruction"] = 4
        record["new"]["pairs"][y] = 1
        self.assertFalse(passed())
        record["fresh"]["total"] -= 1
        with self.assertRaises(ValueError):
            passed()
