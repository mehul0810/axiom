"""Audit Nano 1.3 comparison and recovery paths with synthetic answers only."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano13 as bench
from evals import nano13_retention as familiar


class Selection(unittest.TestCase):
    def test_only_new_actions_need_familiar_replay(self):
        net = Mock()
        net.parent.span.side_effect = ["old",None,None,None]
        net.span.side_effect = [None,"bad","ok"]
        planner = Mock()
        planner.return_value.check.return_value.max_tokens = 384
        rows = [("sample",q,"ok") for q in ("copy","defer","lost","won")]
        with patch.object(familiar,"generate",side_effect=[("ok",True),("bad",True),
                                                          ("ok",False),("ok",True)]) as run:
            result = familiar.inspect(None,net,familiar.nano.Tokenizer(),rows,planner)
        self.assertEqual(run.call_count,4)
        self.assertEqual(result["sample"],dict(total=4,new_actions=2,changed=2,wins=1,losses=1))

    def test_pair_statistics_and_thresholds(self):
        def matched(wins,losses):
            old,new = [],[]
            for i in range(80):
                for j in range(2):
                    row = dict(id=str(i*2+j),suite=str(i%2))
                    old.append(dict(row,passed=wins<=i<wins+losses))
                    new.append(dict(row,passed=i<wins))
            return (bench.nano11_gate.paired(old,new),
                    bench.nano11_gate.paired(bench.pairs(old),bench.pairs(new)))

        cases,pairs = matched(8,0)
        self.assertEqual(pairs["p"],2/256)
        self.assertTrue(bench.eligible(cases,pairs,0))
        self.assertFalse(bench.eligible(cases,pairs,1))
        self.assertFalse(bench.eligible(dict(cases,losses=1),pairs,0))
        self.assertFalse(bench.eligible(cases,dict(pairs,improved_categories=1),0))
        self.assertFalse(bench.eligible(*matched(12,4),0))
        self.assertFalse(bench.eligible(cases,dict(pairs,wins=7),0))

    def test_pair_requires_both_answers_in_one_category(self):
        a = dict(id="1",suite="s",passed=True)
        b = dict(id="2",suite="s",passed=False)
        self.assertFalse(bench.pairs([a,b])[0]["passed"])
        for rows in ([a],[a,dict(b,suite="elsewhere")]):
            with self.assertRaises(ValueError):
                bench.pairs(rows)

    def test_protect_first_reply_even_after_failed_grading(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(bench.public,"CACHE",cache))
        self.enterContext(redirect_stdout(io.StringIO()))
        cases = [dict(id="1",prompt="task",expected="key",grade="exact",suite="s")]
        self.enterContext(patch.dict(bench.PACKETS,test=lambda:cases))
        self.enterContext(patch.object(bench,"baselines",return_value=[]))
        pin = dict(weights="first",spec=dict(mlx="test"))
        self.enterContext(patch.object(bench.worker,"checked",return_value=pin))
        runner = self.enterContext(patch.object(bench.controls.subprocess,"run"))
        runner.return_value.stdout = json.dumps(dict(model=bench.worker.KEY,parent_tensors=111,
            provenance=pin,mlx="test",cases=[dict(id="1",answer="first",prompt_tokens=1,
                                                     generation_tokens=4,finish_reason="stop")]))
        with patch.object(bench.nano12,"grades",side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                bench.run("test")
        self.assertEqual(json.loads(runner.call_args.kwargs["input"]),[dict(id="1",prompt="task")])
        with self.assertRaises(ValueError):
            bench.raw("test",[dict(cases[0],prompt="other")])
        bench.run("test")
        runner.assert_called_once()
        with self.assertRaises(FileExistsError):
            bench.run("test")
        report = json.loads(bench.output("test").read_text())
        self.assertEqual(report["models"][0]["passed"],0)
        report["models"][0]["cases"][0]["answer"] = "another"
        with self.assertRaisesRegex(ValueError,"first response"):
            bench.check("test",cases,report)
        pin["weights"] = "second"
        with self.assertRaises(ValueError):
            bench.raw("test",cases)

    def test_assessment_rejects_edited_public_score_before_recounting(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(bench.public,"CACHE",cache))
        self.enterContext(patch.object(bench,"PACKETS",{"expanded":lambda:[]}))
        self.enterContext(patch.object(bench,"RESULTS",cache/"pins.json"))
        path = bench.output("expanded")
        path.write_text('{"passed":0}')
        bench.RESULTS.write_text(json.dumps({"expanded":bench.digest(path)}))
        path.write_text('{"passed":1}')
        with self.assertRaisesRegex(ValueError,"file digest"):
            bench.assess()
