"""Retention covers every panel, including conditional programs and older missing facts."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from evals import nano38_report as r


def fixture():
    scores = dict(email=12,specification=8,coding=5,unknown=16,reading=28,reasoning=15,public=8)
    result = dict(matrix={r.KEY:scores},lost={},checks=dict(prose=True,compositions=False,passage=True))
    older = dict(older_abstention_both=0)
    base = {k:dict(reading=i+10,reasoning=i+3) for i,k in enumerate(r.reading.RAW)}
    programs = {k:dict(scores=dict(both=dict(losses=0),overall=dict(losses=0))) for k in r.coding.RETAINED}
    fit = dict(selected="full",arms=dict(full=dict(after=dict(lost=0))))
    cpu = dict(matched=True,unchanged=False,nonincreasing=True,
               runs=[dict(host=dict(loss=v)) for v in (6.5,6.,6.)])
    return result,base,older,programs,fit,cpu


class Evidence(TestCase):
    def test_minima_are_independent(self):
        self.assertTrue(r.decision(*fixture())["eligible"])
        for key in fixture()[0]["matrix"][r.KEY]:
            inputs = fixture()
            inputs[0]["matrix"][r.KEY][key] -= 1
            self.assertFalse(r.decision(*inputs)["eligible"],key)
        for key in ("reading","reasoning"):
            inputs = fixture()
            inputs[1][r.reading.RAW[1]][key] -= 1
            self.assertFalse(r.decision(*inputs)["eligible"],key)

    def test_losses_in_any_archived_panel_veto_adoption(self):
        for name in ("composition","predicate","conditional"):
            for k in ("both","overall"):
                args = fixture()
                args[3][name]["scores"][k]["losses"] = 1
                self.assertFalse(r.decision(*args)["eligible"])
        for index in (0,2,4):
            args = fixture()
            args[0]["lost"]["reading"] = int(index==0)
            args[2]["older_abstention_both"] = int(index==2)
            args[4]["arms"]["full"]["after"]["lost"] = int(index==4)
            self.assertFalse(r.decision(*args)["eligible"])

    def test_prose_reduction_must_be_strict_and_matched(self):
        for update in (dict(matched=False),dict(unchanged=True),dict(nonincreasing=False)):
            args = fixture()
            args[-1].update(update)
            self.assertFalse(r.decision(*args)["eligible"])
        args = fixture()
        args[-1]["runs"][1]["host"]["loss"] = 6.5
        self.assertFalse(r.decision(*args)["eligible"])

    def test_trace_records_missed_opportunities_and_rescues(self):
        items = [(True,"x","x","y","y"),(True,"y","y","x","y"),(False,"z","x","z","z")]
        self.assertEqual(r.trace.compare(items),dict(total=2,right=1,ceiling=2,rescued=1,overruled_correct=1))
        for row in ((True,"x","y","x","x"),(False,"y","y","x","x")):
            self.assertRaises(ValueError,r.trace.compare,[row])

    def test_changed_reference_is_detected(self):
        first = r.load(r.reference.old.REPORT)["runs"][1]
        new = dict(first,model=r.KEY)
        rows = [first,new,deepcopy(new)]
        self.assertTrue(r.reference.check(rows)["matched"])
        rows[2]["host"]["loss"] += 1e-10
        self.assertFalse(r.reference.check(rows)["matched"])
        rows[2]["host"]["targets"] -= 1
        self.assertRaises(ValueError,r.reference.check,rows)

    def test_change_to_development_selection_requires_new_proof(self):
        if not r.train.PROOF.exists():
            with patch.object(r.runtime,"digest",return_value="x"):
                self.assertRaises(ValueError,r.runtime.validate,dict(arms={}),{}, {})
            return
        fit,proof,inputs = map(r.load,(r.train.PIN,r.train.PROOF,r.prepare.PIN))
        self.assertEqual(r.runtime.validate(fit,proof,inputs)["weights"],proof["weights"])
        for key in ("weights","order","losses","first"):
            self.assertRaises(ValueError,r.runtime.validate,fit,dict(proof,**{key:"x"}),inputs)
        arm = "full" if fit["selected"]=="last_two" else "last_two"
        self.assertRaises(ValueError,r.runtime.validate,dict(fit,selected=arm),proof,inputs)
