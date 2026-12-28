from unittest import TestCase
from random import Random
from model.nano41.data import generated
from model.nano41.train import acceptable, protect
from evals.nano41 import shape
from evals.nano41_report import metrics


class PilotTests(TestCase):
    def test_development_veto(self):
        good = dict(article=0,tasks=0,guard=0)
        self.assertTrue(acceptable(dict(base=good,integrated=good)))
        self.assertFalse(acceptable(dict(base=good)))
        for k in good:
            self.assertFalse(acceptable(dict(base=good,integrated={**good,k:1})))
        self.assertEqual(protect({"a":{"x":[False,True]}},{"x":[1,2]}),{"a":{"x":[2]}})

    def test_call_and_answer(self):
        import ast
        pairs = list(generated(Random(12),100))
        self.assertGreater(len(pairs),180)
        for (question,call),(other,answer) in zip(pairs[::2],pairs[1::2],strict=True):
            self.assertEqual(question.splitlines()[0],other.splitlines()[0])
            self.assertEqual(shape(call),"call")
            a,b,c = [n.value.value for n in ast.parse(call.strip(),mode="eval").body.keywords]
            self.assertEqual(a*b-c,int(answer))
        self.assertEqual(shape("def f(): pass"),"definition")
        self.assertEqual(shape("f("),"invalid")

    def test_pair_totals(self):
        self.assertRaises(ValueError,metrics,dict(programs=dict(email=20,specification=20,both=4)))

    def test_frozen_training_rejects_changed_budget_and_veto(self):
        from copy import deepcopy
        from evals.nano41 import validate, read, REPORT
        fit = read(REPORT)
        validate(fit)
        for key in ("targets","weights"):
            self.assertRaises(ValueError,validate,{**fit,key:None})
        changed = deepcopy(fit)
        changed["stages"][0]["checks"][-1]["losses"]["integrated"]["guard"] = 1
        self.assertRaises(ValueError,validate,changed)
        changed = deepcopy(fit)
        changed["changes"]["base"]["guard"]["lost"] = [123]
        self.assertRaises(ValueError,validate,changed)

    def test_net_gain_cannot_hide_category_loss(self):
        from evals.nano41_report import verify_categories
        limits = dict(ifeval=26,repoqa=25)
        delta = dict(gains=1,lost=[])
        before = dict(ifeval=1,repoqa=0)
        verify_categories(before,dict(ifeval=1,repoqa=1),delta,limits)
        self.assertRaises(ValueError,verify_categories,before,dict(ifeval=0,repoqa=2),delta,limits)
