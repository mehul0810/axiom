"""Counterexamples for the shared token budget and matched evaluation."""
from unittest import TestCase
from unittest.mock import Mock
from evals import nano25 as grade
from evals.nano25_collect import KEY,RAW
from evals.nano25_parent import BASE,KEEP,OLD
from model.nano.tokenizer import Tokenizer
from model.nano25 import runtime


class Integration(TestCase):
    def test_correction(self):
        tok = Tokenizer()
        text = "The key was in the basket. Where was it?"
        before = ("noise",True,5,"fallback")
        cap = 5 + len(tok.encode("basket")) + 1
        self.assertIsNone(runtime.correction(tok,text,before,"basket",cap-1))
        self.assertEqual(runtime.correction(tok,text,before,"basket",cap)[0],"basket")
        self.assertIsNone(runtime.correction(tok,text,before,"pocket",100))
        for prior in (("key",True,3,"fallback"),("yes",True,2,"fallback"),
                      ("noise",False,5,"fallback"),("noise",True,5,"grounded")):
            self.assertIsNone(runtime.correction(tok,text,prior,"basket",100))
        problem = "I had 7 marbles. I gave away 3. How many remain?"
        self.assertIsNone(runtime.correction(tok,problem,("4",True,2,"fallback"),"3",100))

    def test_budget(self):
        net = runtime.Decoder(Mock(),{})
        net.attempt = Mock(return_value=(("x",True,4,"fallback"),("y",True,3,"grounded")))
        self.assertEqual(net.generate(None,None,None,7),("y",True,7,"grounded"))
        net.parent.generate.assert_not_called()

    def test_criteria(self):
        h = dict(losses=0,pending=0,public={KEY:3,BASE:3})
        base = {k:1 for k in (BASE,KEEP,KEY,OLD,RAW)}
        broad = dict(counts=base,complete=base)
        reading = dict(counts={**base,KEY:3,RAW:3},complete={**base,KEY:2})
        checks = grade.criteria(h,broad,reading)
        self.assertTrue(checks["integrated_reading"])
        self.assertFalse(checks["raw_reading"])
        h["losses"] = 1
        reading["complete"][KEEP] = 2
        checks = grade.criteria(h,broad,reading)
        self.assertFalse(checks["integrated_retention"])
        self.assertFalse(checks["integrated_reading"])

    def test_individual_losses(self):
        a = [dict(suite="instruction",id=k,passed=v) for k,v in zip("ab",(True,False))]
        b = [dict(r,passed=not r["passed"]) for r in a]
        self.assertEqual(grade.delta(a,b),dict(lost_ids=["a"],gains=1,losses=1))

    def test_independent_decisions(self):
        from evals.nano25_decision import decide
        history = dict(total=5869,losses=0,pending=0,public={BASE:1,KEY:1})
        tied = {k:1 for k in (BASE,KEEP,KEY,OLD,RAW)}
        better = {**tied,KEY:2,RAW:2}
        broad = dict(total=40,counts=tied,complete=tied)
        reading = dict(total=40,counts=better,complete=better)
        report = dict(history=history,criteria=grade.criteria(history,broad,reading),
                      integrated_pass=True,fresh={"new-reading":reading,"new-broad":broad})
        standalone = dict(retention={"selected":dict(total=2176,losses=1)},public=tied)
        result = decide(report,standalone)
        self.assertTrue(result["integrated_pass"])
        self.assertFalse(result["raw_pass"])
        history["total"] -= 1
        with self.assertRaises(ValueError):
            decide(report,standalone)
