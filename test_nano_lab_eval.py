"""Study controls, grading, fairness and timing checks without inference."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import grounding_cases, nano_lab, public, public_worker
from model.nano_lab.measure import paired


class EvaluationTests(unittest.TestCase):
    def test_all_seven_arms_in_order(self):
        cases = grounding_cases.cases()
        seen = []

        def fake(name, prompts, nano=None):
            self.assertTrue(all(set(p)=={"id","prompt"} for p in prompts))
            seen.append(name)
            rows = [dict(id=p["id"],answer="",finish_reason="stop",prompt_tokens=42,
                         generation_tokens=1) for p in prompts]
            sha = public_worker.CHECKPOINTS[name][1] if name in public_worker.CHECKPOINTS else nano
            if name=="qwen35-4b":
                return dict(model=name,cases=rows,provenance=dict(revision=nano_lab.pinned_snapshot(name)[0]))
            return dict(model=name,cases=rows,provenance=dict(weights=sha))

        weights = dict(zip(public_worker.LAB,("a"*64,"b"*64)))
        kwargs = dict(study=weights,grounding=True,nano11=nano_lab.PARENT_SHA)
        with patch.object(public,"infer",side_effect=fake), patch("sys.stderr",io.StringIO()):
            with self.assertRaises(ValueError):
                public.compare(cases,pins=nano_lab.PINS,**kwargs)
            with self.assertRaises(ValueError):
                public.compare(cases,**dict(kwargs,study=dict.fromkeys(weights,"a"*64)))
            report = public.compare(cases,**kwargs)
        expected = (*public_worker.MODELS,public_worker.NANO,public_worker.NANO11,*public_worker.LAB)
        self.assertEqual(tuple(seen),expected)
        self.assertEqual([arm["passed"] for arm in report["models"]],[0]*7)
        self.assertNotIn("reused",report)
        self.assertEqual(report["protocol"],"axiom-grounding-v1")
        for arm in report["models"]:
            arm["pairs"] = 0
        counts = nano_lab.check("grounding",cases,report,weights)
        self.assertEqual(counts,dict.fromkeys(expected,0))
        with patch.dict(report["models"][2]["provenance"],revision="stale"), self.assertRaises(ValueError):
            nano_lab.check("grounding",cases,report,weights)
        last = report["models"][-1]
        for field, value in (("pairs",1),("passed",1),("provenance",dict(weights="a"*64))):
            changed = dict(report,models=[*report["models"][:-1],dict(last,**{field:value})])
            with self.assertRaises(ValueError):
                nano_lab.check("grounding",cases,changed,weights)
        for field,value in (("passed",True),("generation_tokens",385),("prompt_sha256","changed")):
            with patch.dict(last["cases"][0],{field:value}), self.assertRaises(ValueError):
                nano_lab.check("grounding",cases,report,weights)

    def test_supervised_gate(self):
        control = dict(passed=20,pairs=9)
        self.assertTrue(nano_lab.eligible(1.01,control,dict(passed=18,pairs=7)))
        self.assertFalse(nano_lab.eligible(1,control,control))
        self.assertFalse(nano_lab.eligible(1.5,control,dict(passed=17,pairs=8)))
        self.assertFalse(nano_lab.eligible(1.5,control,dict(passed=21,pairs=6)))

    def test_complete_pairs(self):
        rows = [dict(id=c["id"],passed=i%2==0) for i,c in enumerate(grounding_cases.cases())]
        self.assertEqual(nano_lab.pairs(rows),0)
        rows[1]["passed"]=True
        self.assertEqual(nano_lab.pairs(rows),1)
        with self.assertRaises(ValueError):
            nano_lab.pairs(rows[::-1])

    def test_matched_times(self):
        b = dict(step=1,targets=100,answers=20,seconds=2)
        spec = dict(parent="a",study="s",batch=8,total=1,files={},trainer="t",update="u",mlx="v")
        a = dict(spec=dict(spec,arm="dense"),blocks=[b],step=1,targets=100,answers=20)
        p = dict(a,spec=dict(spec,arm="projected"),blocks=[dict(b,seconds=1)])
        self.assertEqual(paired(a,p)["speedup"],2)
        for bad in (a,dict(p,blocks=[]),dict(p,answers=21),dict(p,blocks=[dict(b,step=2)]),
                    dict(p,spec=dict(p["spec"],parent="b")),dict(p,spec={}),
                    *(dict(p,blocks=[dict(b,seconds=v)]) for v in (0,-1,float("nan"),float("inf")))):
            with self.assertRaises(ValueError):
                paired(a,bad)
        with self.assertRaises(ValueError):
            paired(p,a)
