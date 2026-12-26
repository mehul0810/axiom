"""Synthetic evidence only. No model, benchmark or live sandbox is needed."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import nano23_grades as grades


def row(index, text, route="header"):
    return dict(id=str(index), prompt_tokens=8, answer=text, finish_reason="stop",
                generation_tokens=5, route=route)


def arm(model, cases, rows, labels):
    scores = {}
    entries = []
    for c,r,ok in zip(cases,rows,labels,strict=True):
        entries.append(dict(r,suite=c["suite"],passed=ok,prompt_sha256=grades.public.digest(c["prompt"])))
        scores[c["suite"]] = scores.get(c["suite"],0) + ok
    return dict(model=model,cases=entries,passed=sum(labels),scores=scores)


class Replay(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=str(i),prompt=f"sample {i}",suite="implementation") for i in range(2)]
        self.parents = [arm(grades.prior.collect.PARENT,self.cases,[row(0,"a"), row(1,"b")],[True,False]),
                        arm(grades.prior.collect.KEY,self.cases,
                            [row(0,"a","phrases"),row(1,"c","phrases")],[True,True])]

    def proof(self, changed):
        chosen = self.parents[changed]
        rows = [dict(answer=r["answer"],generation_tokens=5,finish_reason="stop",
                     route="program" if r["route"]=="phrases" else "header") for r in chosen["cases"]]
        return dict(total=2, specialist=sum(r["route"]=="program" for r in rows), headers=2,
                    digest=grades.public.digest(rows), matches=chosen["model"],
                    passed=chosen["passed"],gains=changed,losses=0)

    def test_preserved_baseline_uses_whole_arm_and_exact_digest(self):
        old, updated = self.proof(0), self.proof(1)
        for i,proof in enumerate((old,updated)):
            actual = grades.protected_arm(self.parents,proof)
            self.assertEqual(actual["model"],grades.BASE)
            self.assertEqual(actual["cases"],self.parents[i]["cases"])
        self.parents[1]["cases"][1]["answer"] = "other"
        with self.assertRaisesRegex(ValueError,"Unverified"):
            grades.protected_arm(self.parents,updated)
        self.parents[1]["cases"][1]["route"] = "header"
        with self.assertRaisesRegex(ValueError,"Unverified"):
            grades.protected_arm(self.parents,self.proof(1))

    def test_unmatched_inherited_path_is_invalid(self):
        self.parents[0]["cases"][1]["route"] = "fallback"
        with self.assertRaisesRegex(ValueError,"Changed inherited"):
            grades.protected_arm(self.parents,self.proof(1))

    def test_equal_total_does_not_hide_exact_regression(self):
        old = arm(grades.BASE,self.cases,[row(0,"a"),row(1,"b")],[True,False])
        new = arm(grades.KEY,self.cases,[row(0,"d"),row(1,"c")],[False,True])
        result = grades.compare("independent",self.cases,[old,new])
        self.assertEqual(result["vs_parent"],dict(gains=1,losses=1))
        self.assertEqual(result["complete"],{grades.BASE:0,grades.KEY:0})
        new["cases"][0]["answer"] = "a"
        with self.assertRaisesRegex(ValueError,"Inconsistent"):
            grades.compare("independent",self.cases,[old,new])

    def test_clean_inheritance_preserves_answer_and_verdict(self):
        cases = {"independent": self.cases}
        rows = [dict(id="0",route="inherit",prompt_tokens=8),row(1,"c","program")]
        base = dict(self.parents[0],model=grades.BASE)
        other = dict(self.parents[1],model=grades.QWEN)
        inputs = (cases, {"independent":rows}, {"independent":[base,other]})
        with patch.object(grades,"SIZES",{"independent":2}):
            grades.validate(*inputs)
            for route in ("phrases","program","instruction"):
                base["cases"][1]["route"] = route
                with self.assertRaisesRegex(ValueError,"Direct 2.2"):
                    grades.validate(*inputs)
            base["cases"][1]["route"] = "header"
            rows[0]["answer"] = "try replacing"
            with self.assertRaisesRegex(ValueError,"Inheritance"):
                grades.validate(*inputs)
            del rows[0]["answer"]
            rows[1]["prompt_tokens"] += 1
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                grades.validate(*inputs)
            rows[1]["prompt_tokens"] -= 1
        key = grades.nano19.sandbox_key("independent",grades.KEY,self.cases[1],rows[1])
        saved = {key:True}
        result = grades.score("independent",self.cases,grades.KEY,rows,saved,base["cases"])
        self.assertEqual(result["passed"],2)
        self.assertEqual(result["cases"][0]["answer"],"a")
        self.assertEqual(result["cases"][0]["route"],"inherit")
        self.assertFalse(saved)
        self.assertEqual(grades.compare("independent", self.cases, [base,result])["paired_vs_parent"],
                         dict(gains=1,losses=0))

    def test_no_execution_on_recount_or_inheritance(self):
        groups = {"independent":self.cases}
        decisions = {"independent":[dict(id="0",route="inherit",prompt_tokens=8),row(1,"c","program")]}
        arms = {"independent":[dict(self.parents[0],model=grades.BASE),dict(self.parents[1],model=grades.QWEN)]}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (patch.multiple(grades,VERDICTS=folder/"v",GRADES=folder/"g",REPORT=folder/"r",
                                 SIZES={"independent":2}),
                  patch.object(grades,"evidence",return_value={"source":"fixed"}),
                  patch.object(grades.collect,"read",return_value=(groups,decisions)),
                  patch.object(grades,"baselines",return_value=arms),
                  patch.object(grades.PAIRED["independent"],"grade",side_effect=lambda c,a: a!="b") as run):
                result = grades.assess(grade=True)
                self.assertEqual(run.call_count,5)
                self.assertEqual(result["sandbox"],5)
                self.assertEqual(result["independent"]["routes"],{"inherit":1,"program":1})
                self.assertEqual(grades.assess(),result)
                with self.assertRaises(FileExistsError):
                    grades.assess(grade=True)
                self.assertEqual(run.call_count,5)
                decisions["independent"][1]["answer"] = "changed"
                with self.assertRaisesRegex(ValueError,"mismatched sandbox"):
                    grades.assess()
                pins = json.loads(grades.GRADES.read_text())
                pins["files"] = {}
                grades.GRADES.write_text(json.dumps(pins))
                with self.assertRaisesRegex(ValueError,"mismatched sandbox"):
                    grades.assess()
