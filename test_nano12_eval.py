"""Check retention decisions and first-inference preservation without GPU or raw replies."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano12 as bench


class Nano12EvaluationTests(unittest.TestCase):
    def test_same_total_cannot_conceal_a_regression(self):
        a,b = [[dict(id=str(i),suite="s",passed=v) for i,v in enumerate(vals)]
               for vals in [[True,False],[False,True]]]
        self.assertEqual(bench.nano11_gate.paired(a,b)["losses"],1)
        self.assertFalse(bench.eligible(8,4,1))
        self.assertFalse(bench.eligible(7,4,0))
        self.assertFalse(bench.eligible(12,3,0))
        self.assertTrue(bench.eligible(8,4,0))

    def test_complete_pair_scoring(self):
        rows = [dict(passed=x) for x in [True,False,False,True,True,True]]
        self.assertEqual(bench.pairs(rows),[False,False,True])
        with self.assertRaises(ValueError):
            bench.pairs(rows[:3])

    def test_failed_grade_preserves_first_answers_and_prompt_identity(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(bench.public,"CACHE",cache))
        self.enterContext(redirect_stdout(io.StringIO()))
        cases = [dict(id="1",prompt="sample",expected="secret",grade="exact",suite="s")]
        self.enterContext(patch.dict(bench.PACKETS,sample=lambda:cases))
        self.enterContext(patch.object(bench,"historical",return_value=([],"pinned")))
        pin = dict(weights="original")
        self.enterContext(patch.object(bench.worker,"checked",return_value=pin))
        runner = self.enterContext(patch.object(bench.subprocess,"run"))
        runner.return_value.stdout = json.dumps(dict(model=bench.worker.KEY,parent_tensors=80,
            provenance=pin,cases=[dict(id="1",answer="first")]))
        with patch.object(bench,"grades",side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                bench.run("sample")
        self.assertEqual(json.loads(runner.call_args.kwargs["input"]),[dict(id="1",prompt="sample")])
        with self.assertRaises(ValueError):
            bench.raw("sample",[dict(cases[0],prompt="other")])
        with patch.object(bench,"check",return_value={}):
            bench.run("sample")
        self.assertFalse(json.loads(bench.output("sample").read_text())["models"][0]["cases"][0]["passed"])
        with self.assertRaises(FileExistsError):
            bench.run("sample")
        runner.assert_called_once()
        self.assertEqual(bench.output("sample").stat().st_mode & 0o777,0o600)
        pin["weights"] = "changed"
        with self.assertRaises(ValueError):
            bench.raw("sample",cases)
