"""Reject misaligned answers and treat paired transfer separately from retention."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano19 as report


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=str(i),suite="sequence",prompt="Task "+str(i)) for i in range(4)]
        self.arms = []
        for key in report.ARMS:
            passed = [True,key==report.worker.KEY,False,True]
            rows = [dict(id=c["id"],prompt_tokens=10,route="sequence",suite=c["suite"],
                         answer=str(ok),passed=ok,finish_reason="stop",generation_tokens=2)
                    for c,ok in zip(self.cases,passed,strict=True)]
            self.arms.append(dict(model=key,cases=rows,passed=sum(passed),scores={"sequence":sum(passed)}))

    def test_transfer_unit(self):
        result = report.summarize("unseen",self.cases,self.arms)
        self.assertEqual(result["pairs"][report.worker.KEY],1)
        self.assertEqual(result["pairs"][report.controls.OLD],0)
        self.assertEqual(result["pair_delta"]["wins"],1)
        self.assertNotIn("p",result["integrated"])

    def test_no_bad_replays(self):
        row = self.arms[1]["cases"][1]
        for change in (dict(route="fallback"),dict(prompt_tokens=5),dict(id="other"),dict(answer="False")):
            original = row.copy()
            row.update(change)
            with self.assertRaises(ValueError):
                report.summarize("unseen",self.cases,self.arms)
            row.update(original)
        with self.assertRaises(ValueError):
            report.summarize("unseen",self.cases,self.arms[:-1])

    def test_public_comparison_only(self):
        group = dict(counts=dict(zip(report.ARMS,(1,2,3,4,5))),total=10)
        text = report.public_table(dict.fromkeys(("unseen","retention","holdout","code","expanded"),group))
        self.assertEqual(text.count("| 1/10 | 2/10 | 3/10 |"),3)
        self.assertNotIn("4/10",text)
        self.assertIn("1.8-guarded",text)
        self.assertIn("Qwen3.5-4B",text)

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO_GPU")=="1","MLX and local first answers required")
    def test_replay_every_route(self):
        from axiom_resources import model_session
        from model.nano import __main__ as nano
        tok = nano.Tokenizer()
        pin = report.worker.checked()
        with model_session("benchmark",mode="eco"):
            net = report.worker.runtime.load()
            for name,cases in report.collect.packets():
                rows = report.collect.read(name,cases,pin)
                for case,row in zip(cases,rows,strict=True):
                    ids = nano.prompt_ids(tok,case["prompt"],pin["max_tokens"])
                    self.assertEqual(len(ids),row["prompt_tokens"])
                    route,value = net.decide(tok.decode(ids[2:-1]))
                    result = row.get(report.worker.KEY)
                    if result is None:
                        self.assertEqual(name,"retention")
                        self.assertEqual(route,"fallback")
                    else:
                        self.assertEqual(route,result["route"])
                        if value is not None:
                            self.assertEqual(result["answer"],tok.decode(tok.encode(value)[:pin["max_tokens"]]))

    def test_sandbox_binds_submission(self):
        row = self.arms[0]["cases"][0]
        key = report.sandbox_key("code","foo",self.cases[0],row)
        with self.assertRaises(ValueError):
            report.sandbox_key("code","foo",self.cases[1],row)
        self.assertNotEqual(key,report.sandbox_key("code","foo",self.cases[0],dict(row,answer="")))
