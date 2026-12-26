"""Synthetic checks only. No live models, held-out data or code execution."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano24_grades as grades


def row(i,answer,route="fallback"):
    return dict(id=str(i),route=route,prompt_tokens=9,answer=answer,generation_tokens=3,finish_reason="stop")


def inherit(i):
    return dict(id=str(i),route="inherit",prompt_tokens=9)


def arm(key,rows):
    return dict(model=key,cases=rows)


class TestGrades(unittest.TestCase):
    def setUp(self):
        self.groups = {name:[dict(id=str(i),suite=suite,form="literal",prompt=f"item {i}",expected="ok")
                             for i in range(2)]
                       for name,suite in (("broad","implementation"),("reading","instruction"))}
        self.parents = {name:[arm(grades.BASE,[row(0,"ok"),row(1,"bad")]),
                              arm(grades.QWEN,[row(0,"ok"),row(1,"ok")]),
                              arm(grades.OLD_RAW,[row(0,"bad","language"),row(1,"ok","language")])]
                        for name in self.groups}
        self.actions = {name:[inherit(0),row(1,"ok","span")] for name in self.groups}
        self.raw = {name:[row(0,"ok","language"),row(1,"bad","language")] for name in self.groups}
        self.packets = self.groups,self.actions,self.raw,self.parents
        self.enterContext(patch.object(grades,"SIZES",dict(broad=2,reading=2)))

    def test_no_direct_overrides(self):
        grades.validate(*self.packets)
        for route in ("program","phrases","instruction","writing","transform","reading","header"):
            self.parents["reading"][0]["cases"][1]["route"] = route
            with self.assertRaisesRegex(ValueError,"direct"):
                grades.validate(*self.packets)

    def test_inherited_answer_cannot_be_substituted(self):
        self.actions["reading"][0]["answer"] = "wrong"
        with self.assertRaisesRegex(ValueError,"inherited"):
            grades.validate(*self.packets)

    def test_mismatched_raw_route_length_and_tokens(self):
        for field,bad in (("route","fallback"),("prompt_tokens",7),("generation_tokens",385)):
            first = self.raw["broad"][0]
            with patch.dict(first,{field:bad}),self.assertRaises(ValueError):
                grades.validate(*self.packets)
        self.raw["broad"].pop()
        with self.assertRaises(ValueError):
            grades.validate(*self.packets)

    def test_recount_uses_frozen_verdicts_and_counts_lost_answers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.enterContext(patch.multiple(grades,GRADES=root/"g",VERDICTS=root/"v",REPORT=root/"r"))
            self.enterContext(patch.object(grades,"evidence",return_value={"source":"fixture"}))
            self.enterContext(patch.object(grades.collect,"read",return_value=self.packets[:3]))
            self.enterContext(patch.object(grades,"baselines",return_value=self.parents))
            submitted = []
            def verdict(c,answer):
                if c["suite"]=="implementation":
                    submitted.append(c["id"])
                return answer==c["expected"]
            self.enterContext(patch.object(grades.unseen22,"grade",side_effect=verdict))
            result = grades.assess(grade=True)
            self.assertEqual(result["sandbox"],9)
            self.assertEqual(len(submitted),9)
            for name in self.groups:
                report = result[name]
                self.assertEqual(report["counts"],{grades.BASE:1,grades.KEY:2,grades.QWEN:2,
                                                   grades.RAW:1,grades.OLD_RAW:1})
                self.assertEqual(report["vs_parent"],dict(gains=1,losses=0))
                self.assertEqual(report["paired_vs_parent"],dict(gains=1,losses=0))
                self.assertEqual(report["raw_vs_parent"],dict(gains=1,losses=1))
                self.assertEqual(report["raw_paired_vs_parent"],dict(gains=0,losses=0))
                self.assertEqual(report["correct_by_route"],dict(inherit=1,span=1))
            self.assertEqual(result,grades.assess())
            with self.assertRaises(FileExistsError):
                grades.assess(grade=True)
            self.assertEqual(len(submitted),9)
            with patch.dict(self.raw["broad"][0],answer="different"):
                with self.assertRaisesRegex(ValueError,"verdicts"):
                    grades.assess()
            pin = json.loads(grades.GRADES.read_text())
            pin["files"] = {}
            grades.GRADES.write_text(json.dumps(pin))
            with self.assertRaisesRegex(ValueError,"verdicts"):
                grades.assess()

    def test_historical_inheritance_restores_actual_direct_route(self):
        old = grades.previous
        cases = self.groups["reading"]
        original = arm(old.BASE,[row(0,"ok","program"),row(1,"bad","header")])
        other = arm(old.QWEN,[row(0,"ok"),row(1,"bad")])
        actions = [inherit(0),inherit(1)]
        groups = {"independent":cases}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.enterContext(patch.multiple(old,GRADES=root/"g",VERDICTS=root/"v",REPORT=root/"r",
                                             SIZES={"independent":2}))
            self.enterContext(patch.object(old,"evidence",return_value={"test":"abc"}))
            self.enterContext(patch.object(old.collect,"read",return_value=(groups,{"independent":actions})))
            self.enterContext(patch.object(old,"baselines",return_value={"independent":[original,other]}))
            old.VERDICTS.write_text("{}")
            old.GRADES.write_text(json.dumps(dict(files=old.evidence(),count=0,sha256=grades.digest(old.VERDICTS))))
            old.REPORT.write_text(json.dumps(old.assess()))
            history = grades.historical(groups)
            self.assertEqual(history["independent"][0]["model"],grades.BASE)
            self.assertEqual([r["route"] for r in history["independent"][0]["cases"]],["program","header"])
            actions[1] = row(1,"ok","reading")
            with self.assertRaisesRegex(ValueError,"Cannot reuse"):
                grades.historical(groups)
