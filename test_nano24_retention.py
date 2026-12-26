"""Synthetic paired replays. No submissions, Metal or private evaluations are used."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from evals import nano24_retention as check


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.tok = check.nano.Tokenizer()
        self.item = dict(id="rephrased-0",prompt="A sample request")
        self.net = Mock()
        self.planner = Mock()
        self.planner.return_value.check.return_value.max_tokens = 384

    def decide(self, item):
        return check.decide(None,self.net,self.tok,item,self.planner)

    def test_inheritance_cannot_substitute_an_answer(self):
        with self.assertRaises(ValueError):
            self.decide(dict(self.item,expected="label"))
        self.net.propose.assert_not_called()
        self.net.propose.return_value = ("inherit",None)
        with patch.object(check.parent,"generate_counted") as generate:
            row = self.decide(self.item)
            generate.assert_not_called()
        check.validate([self.item],[row])
        with self.assertRaises(ValueError):
            check.validate([self.item],[dict(row,after={})])
        for choice in (("inherit","changed"),("span","not present"),("span",""),("writing","sample")):
            self.net.propose.return_value = choice
            with self.assertRaises(ValueError):
                self.decide(self.item)

    def test_spans_use_parent_budget_and_preserve_direct_actions(self):
        self.net.propose.return_value = ("span","sample")
        with patch.object(check.parent,"generate_counted",return_value=("old",True,2,"fallback")) as generate:
            row = self.decide(self.item)
        self.assertEqual(generate.call_args.args[-1],160)
        self.assertIs(generate.call_args.args[1],self.net.parent)
        check.validate([self.item],[row])
        with self.assertRaises(ValueError):
            check.validate([dict(self.item,previous="different")],[row])
        for route in ("header","program","instruction","reading","writing","transform"):
            row["before"]["route"] = route
            with self.assertRaises(ValueError):
                check.validate([self.item],[row])
        self.planner.return_value.check.return_value.max_tokens = 159
        with self.assertRaises(ValueError):
            self.decide(self.item)

    def test_raw_ids_protect_individual_successes(self):
        with patch.multiple(check.raw,TOTALS={"older":3},BASELINE={"older":2}):
            data = dict(before=dict(older=[0,1]),after=dict(older=[1,2]))
            self.assertEqual(check.raw_results(data)["older"],
                             dict(total=3,before=2,after=2,gains=1,losses=1))
            for bad in ([1],[0,0],[True,2],[1,3],[1,0]):
                with self.assertRaises(ValueError):
                    check.raw_results(dict(data,before=dict(older=bad)))
            with self.assertRaises(ValueError):
                check.raw_results(dict(data,after={}))

    def test_blind_rater_sees_only_prompt_criteria_and_two_answers(self):
        items = [("key",dict(prompt="request",criteria="goal",passed=True),
                  dict(before=dict(answer="prior"),after=dict(answer="new")))]
        order = [["after","before"]]
        self.assertEqual(check.anonymous(items,order),
                         [dict(id=1,prompt="request",criteria="goal",A="new",B="prior")])
        good = dict(id=1,A=False,B=True)
        self.assertEqual(check.blind_grades(items,order,[good]),dict(key=dict(before=True,after=False)))
        for bad in ([],[dict(good,id=2)],[dict(good,A=1)],[dict(good,extra="x")]):
            with self.assertRaises(ValueError):
                check.blind_grades(items,order,bad)
        with self.assertRaises(ValueError):
            check.anonymous(items,[["after","after"]])

    def test_program_uses_preexisting_sandbox_only_for_changed_routes(self):
        packet = [dict(group="previous_dev",kind="program"),dict(group="pilot_dev",kind="program")]
        actions = [dict(route="span",before="x",after="y"),dict(route="inherit")]
        with patch.object(check.prior.pilot,"parent_data",return_value=dict(dev=["dev"])), \
                patch.object(check.prior.nano21_language,"development",return_value={"checked":1}) as probes, \
                patch.object(check.prior,"grade",side_effect=[True,False]) as grade:
            answers = check.automatic(packet,actions)
            probes.assert_called_once_with(["dev"])
            self.assertEqual(grade.call_count,2)
            self.assertEqual(grade.call_args.args,(packet[0],"y",{"checked":1}))
            self.assertEqual(list(answers.values()),[dict(before=True,after=False)])

    def test_disagreement_cannot_erase_a_previous_success(self):
        packet = [dict(group="daily",previous="old",passed=True)]
        rows = [dict(route="span",after=dict(answer="new"))]
        key,_,_ = next(check.prior.changed(packet,rows))
        with patch.object(check,"SIZES",{"daily":1}), patch.object(check,"raw_results",return_value={}), \
                patch.object(check,"digest",return_value="fixed"):
            result = check.summarize(packet,dict(rows=rows,raw={}),{},
                                     {key:dict(before=False,after=False)},"test")
            self.assertEqual((result["pending"],result["losses"]),(1,1))
            rows[0]["after"]["answer"] = "old"
            self.assertFalse(list(check.review_items(packet,rows)))
            result = check.summarize(packet,dict(rows=rows,raw={}),{},{},None)
            self.assertEqual((result["pending"],result["losses"]),(0,0))

    def test_freeze_grade_and_recount(self):
        packet = [dict(id=f"retention-{i}",group="retention",prompt="first second",expected="first")
                  for i in range(3)]
        packet.append(dict(id="daily-0",group="daily",prompt="first second",
                           criteria="example",previous="old",passed=True))
        n = len(check.nano.prompt_ids(self.tok,packet[0]["prompt"],384))
        rows = [dict(id=r["id"],prompt_tokens=n,route="inherit") for r in packet]
        for index,old,new in ((0,"first","second"),(1,"second","first"),(3,"old","first")):
            rows[index].update(route="span",before=check.completion(old,True,2,"fallback"),
                               after=check.completion(new,True,2,"span"))
        measured = dict(before={"older":[0]},after={"older":[]})
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            files = {k:Path(tmp)/k for k in ("PINS","FIRST","VERDICTS","REPORT","RATINGS","BLIND")}
            stack.enter_context(patch.multiple(check,**files,SIZES=dict(retention=3,daily=1)))
            stack.enter_context(patch.multiple(check.raw,TOTALS={"older":2},BASELINE={"older":1}))
            stack.enter_context(patch.object(check.controls,"CACHE",Path(tmp)))
            stack.enter_context(patch.object(check,"inputs",return_value=(packet,{})))
            stack.enter_context(patch.object(check,"identity",return_value={"source":"fixed"}))
            stack.enter_context(patch.object(check.runner,"invoke",return_value=rows))
            stack.enter_context(patch.object(check,"measure_raw",return_value=measured))
            check.collect()
            self.assertEqual(json.loads(check.PINS.read_text())["pending"],1)
            with self.assertRaises(FileExistsError):
                check.collect()
            with self.assertRaisesRegex(ValueError,"Pending"):
                check.assess(grade=True)
            self.assertFalse(check.VERDICTS.exists())
            item, = json.loads(check.BLIND.read_text())
            check.save(check.RATINGS,[dict(id=1,A=item["A"]=="old",B=item["B"]=="old")])
            first = check.assess(grade=True)
            self.assertEqual([first[k] for k in ("total","rerouted","gains","losses","reviewed","pending")],
                             [4,3,1,2,1,0])
            self.assertEqual(first["raw"]["older"]["losses"],1)
            self.assertNotIn("first second",check.REPORT.read_text())
            with patch.object(check,"automatic",side_effect=AssertionError("unwanted regrading")):
                self.assertEqual(check.read(),first)
            with self.assertRaises(FileExistsError):
                check.assess(grade=True)
            check.RATINGS.write_text("[]")
            with self.assertRaises(ValueError):
                check.read()
