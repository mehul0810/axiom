"""Offline checks for complete, disjoint instruction and function families."""
import ast
from collections import Counter
import unittest
from unittest.mock import patch

from evals import nano31_wording, nano32_code_cases as cases
from evals.nano30_tasks import admissible
from model.nano11.sources import normal
from model.nano20 import verify_code
from model.nano21.prepare import Filter
from model.nano30 import exercises
from model.nano31 import coding as prior
from model.nano32 import coding


class Lessons(unittest.TestCase):
    def test_every_function_checked_once_and_no_missing_paraphrases(self):
        data = coding.training()
        self.assertEqual(len({normal(q) for _,q,_ in data}), 1728)
        self.assertEqual({s for s,_,_ in data}, {"code"})
        programs = Counter(a for _,_,a in data)
        self.assertEqual((len(programs), set(programs.values())), (216, {8}))
        with patch.object(verify_code, "check", return_value="ok") as gate:
            self.assertEqual(coding.verify(), "ok")
        records, = gate.call_args.args
        self.assertEqual(len(records), 240)
        self.assertEqual(len({repr(tests) for _,tests in records}), 240)
        self.assertEqual([a for a,_ in records], list(programs) + [r["expected"] for r in cases.held()[:24]])
        for source,tests in records:
            self.assertIsNotNone(admissible(source))
            self.assertEqual(len(tests),10)

    def test_paired_styles_and_reserved_operations(self):
        rows = cases.held()
        self.assertEqual(len({r["id"] for r in rows}), 48)
        self.assertEqual(len({normal(r["prompt"]) for r in rows}), 48)
        for a,b in zip(rows[:24],rows[24:],strict=True):
            self.assertEqual((a["style"],b["style"]), ("contract","request"))
            self.assertEqual((a["expected"],a["tests"]),(b["expected"],b["tests"]))
            self.assertEqual(sum(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(a["tests"]))),10)
        train = set(coding.compositions())
        for scale,offset in coding.RESERVED:
            self.assertNotIn((scale,offset),train)
            self.assertTrue(any(s==scale for s,d in train))
            self.assertTrue(any(d==offset for s,d in train))

    def test_cross_version_and_cross_split_contamination(self):
        older = exercises.held()+prior.held()
        for rows in nano31_wording.variants().values():
            older.extend(rows)
        def both(rows):
            return {normal(r[k]) for r in rows if r["suite"]=="code" for k in ("prompt","expected")}
        held = both(cases.held())
        train = {normal(s) for _,q,a in coding.training() for s in (q,a)}
        for blocked,rows in ((both(older),held|train),(held,train),(train,held)):
            screen = Filter(blocked)
            self.assertFalse(any(screen.matches(r) for r in rows))

    def test_sign_order_empty_and_held_behaviors(self):
        expected = [[-11,3,-3],[-7,14,5],[-17,11,-1],[-18,17,2],[-28,14,-4],[-27,22,1]]
        for (s,d),values in zip(coding.RESERVED,expected,strict=True):
            for mode,out in zip(coding.MODES,(values,values[::-1],sorted(values),sum(values)),strict=True):
                self.assertEqual(coding.oracle(s,d,mode,[-4,3,0]),out)
                self.assertEqual(coding.oracle(s,d,mode,[]),0 if mode=="sum" else [])

    def test_incomplete_and_denied_checks_fail_closed(self):
        with patch.object(coding,"_descriptions",return_value=["first"]*8):
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                coding.training()
        with patch.object(verify_code,"check",side_effect=RuntimeError("denied")):
            with self.assertRaisesRegex(RuntimeError,"denied"):
                coding.verify()
