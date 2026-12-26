"""Check failure paths in the independent follow-up recount without model files."""
import unittest
from evals import nano29_followup as check


class FollowupTests(unittest.TestCase):
    def test_protect_sealed_outputs(self):
        a = dict(id="a",prompt_tokens=9,generation_tokens=4,finish_reason="stop",answer="red pen")
        b = dict(a,generation_tokens=2,answer="red")
        self.assertEqual(check.changes([a],[b]),dict(changed=1,malformed=0))
        self.assertEqual(check.changes([a],[dict(b,answer="")])["malformed"],1)
        for row in (dict(b,answer="xyz"),dict(b,finish_reason="length"),dict(b,prompt_tokens=8),
                    dict(b,generation_tokens=5),dict(b,id="b")):
            with self.assertRaises(ValueError):
                check.changes([a],[row])

    def test_no_fallback_to_failed_retention_or_text(self):
        original = dict(before={"a":[0]},after={"a":[]},lengths=[4],original=[19.],updated=[23.])
        new = dict(after={"a":[0]},lengths=[4],updated=[16.])
        combined = check.combine(original,new)
        self.assertEqual(combined["after"],new["after"])
        self.assertEqual(combined["updated"],[16.])
        for key in new:
            with self.assertRaises(ValueError):
                check.combine(original,{k:v for k,v in new.items() if k!=key})
        for bad in (dict(new,original=[100.]),dict(new,lengths=[5]),dict(new,before={})):
            with self.assertRaises(ValueError):
                check.combine(original,bad)

    def test_grade_reuse_requires_complete_identity(self):
        old = {"old":("code",dict(id=1,hidden=[3]),"solution")}
        new = {"a":old["old"],"b":("code",dict(id=1,hidden=[4]),"solution"),
               "c":("expanded",dict(id=1,hidden=[3]),"solution"),"d":("code",old["old"][1],"other")}
        good,pending = check.reuse(new,old,{"old":False})
        self.assertEqual(good,{"a":False})
        self.assertEqual(set(pending),{"b","c","d"})
        with self.assertRaises(ValueError):
            check.reuse(new,old,{"old":0})

    def test_model_counts_and_nested_pairs(self):
        a,b = check.BASE,check.trial.KEY
        report = {"public":{"counts":{a:0,b:1}},"tasks":{"paired":{"complete":{a:2,b:3}}}}
        update = check.scores_by_model(report)
        self.assertEqual(update["public"]["counts"],{a:0,check.KEY:1})
        self.assertEqual(update["tasks"]["paired"]["complete"],{a:2,check.KEY:3})
        self.assertEqual(report["public"]["counts"][b],1)


if __name__=="__main__":
    unittest.main()
