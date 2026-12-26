"""Do not let headline gains hide lost prior responses or weaker contrasts."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano23 as experiment
from model.nano23 import router, runtime


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.rows = {k:dict(total=n, counts={experiment.BASE:1,experiment.KEY:2,experiment.QWEN:3},
                            vs_parent=dict(gains=1,losses=0)) for k,n in experiment.grades.SIZES.items()}
        self.new = self.rows["independent"]
        self.new.update(complete={experiment.BASE:0,experiment.KEY:1},
                        suites={experiment.BASE:dict(instruction=1,implementation=0),
                                experiment.KEY:dict(instruction=1,implementation=1)})
        self.protected = dict(total=5058,gains=0,losses=0)

    def eligible(self):
        return experiment.decision(self.rows,self.protected)["eligible_for_confirmation"]

    def test_require_all_conditions(self):
        self.assertTrue(self.eligible())
        for item,name,value in ((self.new["counts"],experiment.KEY,1),
                                (self.new["complete"],experiment.KEY,0),
                                (self.new["suites"][experiment.KEY],"instruction",0),
                                (self.rows["code"]["vs_parent"],"losses",1),
                                (self.protected,"losses",1)):
            old = item[name]
            item[name] = value
            self.assertFalse(self.eligible())
            item[name] = old
        self.protected["total"] -= 1
        with self.assertRaises(ValueError):
            self.eligible()

    def test_reject_inconsistent_anonymous_ratings(self):
        responses = [dict(id=1,A="same",B="same",C="other")]
        grades = [dict(id=1,A=True,B=False,C=True)]
        review = experiment.supplement
        with self.assertRaises(ValueError):
            review.score([dict(suite="facts")],responses,[review.MODELS],grades)
        grades[0]["B"] = True
        report = review.score([dict(suite="facts")],responses,[review.MODELS],grades)
        self.assertEqual(set(report["passed"].values()),{1})

    @unittest.skipUnless(os.getenv("AXIOM_TEST_NANO23_MLX")=="1","requires the local Metal model")
    def test_frozen_states_and_real_routing(self):
        from axiom_resources import model_session
        import mlx.core as mx
        with model_session("benchmark",mode="eco"):
            mx.set_default_device(mx.gpu)
            net = runtime.load()
            rows = [runtime.nano.prompt_ids(net.tok,q,384) for q in experiment.prepare.REVIEW]
            together = router.features(mx,net.parent.language,rows)
            alone = mx.concatenate([router.features(mx,net.parent.language,[q]) for q in rows])
            self.assertLess(mx.mean(mx.abs(together-alone)).item(),0.01)
            self.assertTrue(mx.array_equal(mx.argmax(net.net(alone),axis=1),
                                           mx.argmax(net.net(together),axis=1)).item())
            self.assertEqual([net.propose(q)[0] for q in experiment.prepare.REVIEW],
                             ["writing","program","program","program"])
            for q in ("Ask James to send the report by four and do not mention the report.",
                      "Write a reminder: Please confirm the event is at noon."):
                self.assertEqual(net.propose(q),runtime.INHERIT)
