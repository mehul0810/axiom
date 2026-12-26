"""Synthetic only. Recount must never execute submissions a second time."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano24_raw as raw


class RawPublic(unittest.TestCase):
    def test_public_recount_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(raw,PINS=root/"pin",VERDICTS=root/"grades",REPORT=root/"report"):
                self.check_replay()

    def check_replay(self):
        cases = [dict(id=str(i),suite="mbppplus",prompt=f"example {i}") for i in range(46)]
        rows = [dict(id=c["id"],answer="old",route="language",prompt_tokens=5,
                     generation_tokens=3,finish_reason="stop") for c in cases]
        groups = {"code":cases}
        before = dict(model=raw.BASE,passed=0,scores={"mbppplus":0},
                      cases=[dict(r,suite="mbppplus",passed=False) for r in rows])
        rows[0]["answer"] = "new"
        raw.save(raw.PINS,dict(identity={"example":1}))
        with (patch.object(raw,"read",return_value=(groups,{"code":rows})),
              patch.object(raw,"baseline",return_value={"code":before}),
              patch.object(raw,"identity",return_value={"example":1}),
              patch.object(raw.holdout18_code,"grade",side_effect=lambda c,a:a=="new") as grader):
            result = raw.assess(grade=True)
            self.assertEqual(result["public"],{raw.BASE:0,raw.RAW:1})
            self.assertEqual(raw.assess(),result)
            with self.assertRaises(FileExistsError):
                raw.assess(grade=True)
            rows[-1]["answer"] = "replacement"
            with self.assertRaises(ValueError):
                raw.assess()
            self.assertEqual(grader.call_count,46)
