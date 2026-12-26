"""Check supported declarations, separation and observable behavior without exec."""
import ast
from collections import Counter
import unittest

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano21 import coding
from model.nano22 import balanced_programs as lessons, prepare


class CompatiblePrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = lessons.training()
        cls.dev = lessons.development()

    def test_separate_names_parameters_and_bodies(self):
        def profile(rows):
            functions = [ast.parse(a).body[0] for _,_,a,_ in rows]
            names = {fn.name for fn in functions}
            self.assertEqual(len(names)*2, len(rows))
            return (names, {tuple(p.arg for p in fn.args.args) for fn in functions},
                    {prepare.structure(a) for _,_,a,_ in rows})

        for train,dev in zip(profile(self.training),profile(self.dev),strict=True):
            self.assertTrue(train.isdisjoint(dev))
        self.assertEqual(len(self.dev),120)
        self.assertEqual(Counter(r[0] for r in self.dev),{k:10 for k in lessons._FAMILIES})
        self.assertEqual(Counter(r[0] for r in self.training),{k:360 for k in lessons._FAMILIES})

    def test_only_supported_solutions_and_contrasts(self):
        tok = Tokenizer()
        seen = set()
        answers = set()
        targets = 0
        for rows in (self.training,self.dev):
            for left,right in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual(left[0],right[0])
                self.assertEqual(left[2].splitlines()[0],right[2].splitlines()[0])
                self.assertEqual([x for x,_ in left[3]], [x for x,_ in right[3]])
                self.assertGreaterEqual(sum(a!=b for a,b in zip(left[3],right[3],strict=True)),2)
                for _,q,a,probes in (left,right):
                    self.assertEqual(len(probes),10)
                    self.assertEqual(len({repr(x) for x,_ in probes}),10)
                    self.assertGreater(len({repr(y) for _,y in probes}),1)
                    self.assertNotIn(normal(q),seen)
                    self.assertNotIn(a,answers)
                    seen.add(normal(q))
                    answers.add(a)
                    header = a.splitlines()[0]
                    self.assertIn(header[4:-1],q)
                    self.assertTrue(coding.valid(a,header))
                    self.assertIn(coding.propose(q),(("header",header),("program",a)))
                    self.assertLessEqual(len(tok.encode(q))+len(tok.encode(a))+4,384)
                    if rows is self.training:
                        targets += len(tok.encode(a))+1
        self.assertGreater(targets,100000)

    def test_redundant_steps_are_rejected(self):
        # A sum is insensitive to reversal, even when it is sensitive to parity.
        redundant = [("reverse",op,"total") for op in ("evens","odds")]
        self.assertIsNone(lessons._pair("parity",redundant,"sample",lessons.Random(11),False))

    def test_reference_boundaries(self):
        # Manually worked cases independent of the templates and the interpreter.
        for chain,args,expected in (
            (("unique","at_least","squares"),([0,2,2,-3,1],1),[4,1]),
            (("unique","at_most","squares"),([0,2,2,-3,1],1),[0,9,1]),
            (("common","doubles"),([2,1,2,3],[2,3]),[4,4,6]),
            (("without","doubles"),([2,1,2,3],[2,3]),[2]),
            (("half","minus","square"),(-3,1),9),
            (("half","plus","square"),(-3,1),1),
            (("letters","upper","backwards"),("ß₁éA",),"AÉSS"),
        ):
            self.assertEqual(lessons.code_data._reference(chain,args),expected)
