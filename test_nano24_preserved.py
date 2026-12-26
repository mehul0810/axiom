"""Synthetic data only. Verify budgeting, matching, pair and retention rules."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano24_preserved as replay


def answer(text,route="fallback"):
    return dict(route=route,answer=text,finish_reason="stop",generation_tokens=len(replay.nano.Tokenizer().encode(text))+1)


class Protected(unittest.TestCase):
    def setUp(self):
        tok = replay.nano.Tokenizer()
        self.cases = [dict(id="confirmation-"+str(i),suite="instruction",form="literal",pair="sample",
                           prompt=f"The pen is red. The book is blue. Which color is item {i}?",expected=text)
                      for i,text in enumerate(("red","blue"))]
        self.rows = [dict(id=c["id"],prompt_tokens=len(replay.nano.prompt_ids(tok,c["prompt"],384)),
                          route="inherit",before=answer("red")) for c in self.cases]
        self.rows[1].update(route="grounded",after=answer("blue","grounded"))
        self.parents = [dict(model=k,cases=[dict(id=r["id"],prompt_tokens=r["prompt_tokens"],**answer(a))
                                            for r,a in zip(self.rows,answers,strict=True)])
                        for k,answers in ((replay.BASE,("red","red")),(replay.QWEN,("red","blue")))]

    def test_validate_budget_and_copy(self):
        replay.validate(self.cases,self.rows,confirmation=True)
        before = self.rows[1]["before"]
        after = self.rows[1]["after"]
        for row,kwargs in ((before,dict(generation_tokens=384)),(before,dict(finish_reason="length")),
                           (before,dict(route="header")),(after,dict(answer="black")),
                           (after,dict(generation_tokens=12))):
            with patch.dict(row,kwargs),self.assertRaises(ValueError):
                replay.validate(self.cases,self.rows,confirmation=True)
        with patch.dict(self.rows[0],after=after),self.assertRaises(ValueError):
            replay.validate(self.cases,self.rows,confirmation=True)
        with patch.dict(self.cases[1],suite="implementation"),self.assertRaises(ValueError):
            replay.validate(self.cases,self.rows,confirmation=True)

    def test_sealed_control_and_pair(self):
        with patch("evals.nano24_confirm_controls.read",return_value=self.parents):
            result = replay.confirmation(self.cases,self.rows)
            self.assertEqual(result["counts"],{replay.BASE:1,replay.KEY:2,replay.QWEN:2})
            self.assertEqual(result["complete"],{replay.BASE:0,replay.KEY:1,replay.QWEN:1})
            self.assertEqual(result["vs_parent"],dict(gains=1,losses=0))
            self.rows[0]["before"]["answer"] = "modified"
            with self.assertRaises(ValueError):
                replay.confirmation(self.cases,self.rows)

    def test_preservation_requires_every_success(self):
        result = dict(losses=0,pending=0,confirmation=dict(counts={replay.BASE:2,replay.KEY:4},
                                                         complete={replay.BASE:0,replay.KEY:1}))
        self.assertTrue(all(replay.criteria(result).values()))
        for key in ("losses","pending"):
            with patch.dict(result,{key:1}):
                self.assertFalse(all(replay.criteria(result).values()))
        result["confirmation"]["complete"][replay.KEY] = 0
        self.assertFalse(all(replay.criteria(result).values()))

    def test_preserve_blind_disagreement(self):
        c = dict(group="daily",previous="red",passed=True)
        rows = [self.rows[1]]
        key = replay.public.digest([c,rows[0]])
        public = {name:dict(total=2,gains=0,losses=0,counts=dict.fromkeys((replay.BASE,replay.QWEN,replay.KEY),1))
                  for name in replay.PUBLIC}
        with patch.object(replay.retention,"SIZES",dict(daily=1)):
            result = replay.summarize(public,[c],rows,{}, {key:dict(before=False,after=False)})
        self.assertEqual((result["losses"],result["pending"]),(1,1))

    def test_freeze_grade_and_recount(self):
        with TemporaryDirectory() as temp:
            paths = {k:Path(temp)/k for k in ("FIRST","PINS","VERDICTS","RATINGS","BLIND","REPORT")}
            self.enterContext(patch.multiple(replay,**paths))
            self.enterContext(patch("evals.nano24_confirm_controls.read",return_value=self.parents))
            self.enterContext(patch.object(replay,"inputs",return_value=({},[],self.cases)))
            self.enterContext(patch.object(replay,"identity",return_value={"proof":"ok"}))
            self.enterContext(patch.object(replay.retention,"SIZES",{}))
            self.enterContext(patch.object(replay,"PUBLIC",()))
            record = dict(groups={},retention=[],confirmation=deepcopy(self.rows),order=[])
            replay.save(replay.FIRST,record)
            replay.save(replay.PINS,dict(identity={"proof":"ok"},first=replay.digest(replay.FIRST),pending=0))
            with patch.object(replay,"primary",return_value={}) as scoring:
                result = replay.assess(grade=True)
                self.assertEqual(result,replay.read())
                with self.assertRaises(FileExistsError):
                    replay.assess(grade=True)
                scoring.assert_called_once()
            replay.FIRST.write_text("{}")
            with self.assertRaises((ValueError,RuntimeError)):
                replay.read()
