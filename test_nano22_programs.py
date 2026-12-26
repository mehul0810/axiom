"""CPU-only split and oracle checks. Generated code runs only in the lesson gate."""
import ast
from collections import Counter
import json
import unittest

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano22 import programs


def _shape(source):
    """Erase names and literal values, preserving control flow and operations."""
    fn = ast.parse(source).body[0]
    name = fn.name
    params = tuple(arg.arg for arg in fn.args.args)
    fn.name = 'f'
    for node in ast.walk(fn):
        if isinstance(node,ast.arg):
            node.arg = 'x'
        if isinstance(node,ast.Name):
            node.id = 'x'
        if isinstance(node,ast.Constant):
            node.value = type(node.value).__name__
    return name, params, ast.dump(fn)


class ProgramLessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.dev = programs.build()

    def test_disjoint_shapes_and_names(self):
        def profile(rows):
            return tuple(map(set, zip(*(_shape(a) for _,_,a,_ in rows))))
        train,dev = profile(self.train),profile(self.dev)
        for a,b in zip(train,dev,strict=True):
            self.assertTrue(a.isdisjoint(b))
        self.assertEqual(len(train[0]),1728)
        self.assertEqual(len(dev[0]),60)
        self.assertEqual(Counter(k for k,_,_,_ in self.train),
                         {family.__name__[1:]:288 for family in programs._FAMILIES})
        self.assertEqual(len(self.dev),120)
        self.assertTrue(all(q.startswith(('Our project','Please implement')) for _,q,_,_ in self.dev))
        self.assertFalse(any(q.startswith(('Our project','Please implement')) for _,q,_,_ in self.train))

    def test_name_does_not_encode_threshold_or_operation(self):
        from collections import defaultdict
        thresholds,operations = defaultdict(set),defaultdict(set)
        for i,(_,_,answer,_) in enumerate(self.train[::2]):
            prefix,context,_ = ast.parse(answer).body[0].name.split("_")
            thresholds[prefix].add((i%144)//12)
            operations[context].add(i%12)
        self.assertTrue(all(len(group)>1 for group in [*thresholds.values(),*operations.values()]))

    def test_pairs_and_repairs(self):
        tokenizer = Tokenizer()
        tokens = repairs = 0
        seen = set()
        for split in self.train,self.dev:
            for left,right in zip(split[::2],split[1::2],strict=True):
                self.assertEqual(left[0],right[0])
                self.assertEqual(left[2].splitlines()[0],right[2].splitlines()[0])
                self.assertNotEqual(left[2],right[2])
                self.assertEqual([args for args,_ in left[3]],[args for args,_ in right[3]])
                self.assertNotEqual([v for _,v in left[3]],[v for _,v in right[3]])
                for (_,q,a,tests),other in ((left,right),(right,left)):
                    self.assertNotIn(normal(q),seen)
                    seen.add(normal(q))
                    self.assertEqual(len(tests),10)
                    self.assertEqual(len({json.dumps(args) for args,_ in tests}),10)
                    self.assertTrue(all(len(args)==1 and isinstance(v,list) for args,v in tests))
                    if q.startswith('Fix this'):
                        self.assertTrue(q.endswith(other[2]))
                        self.assertFalse(q.endswith(a))
                        repairs += 1
                    else:
                        self.assertIn(a.splitlines()[0][4:-1],q)
                    size = len(tokenizer.encode(a))
                    self.assertLessEqual(size+len(tokenizer.encode(q))+4,384)
                    if split is self.train:
                        tokens += size
        self.assertGreater(tokens,100_000)
        self.assertGreater(repairs,250)

    def test_boundary_expectations_for_both_members(self):
        # These are hand-computed independently of both the generated function
        # and the oracle, before applying the outer output-order transform.
        examples = (
            (programs._tags,2,[' ß ', 'aB', 'XYZ', ' '],['ab','xyz'],['ss','ab']),
            (programs._ledger,0,[['a',4],['b',2],['a',-3],['c',5]],[['b',2],['c',5]],[['a',1],['b',2]]),
            (programs._rolling,0,[1,2,3,4,5,6,7],[6,9,12,15,18],[6,15]),
            (programs._patch,1,[{}, {'score':1}],[{}, {'score':-1}],[{'score':-2},{'score':-1}]),
            (programs._runs,2,[1,1,0,1,1,1],[[1,2],[1,3]],[[1,2],[0,1]]),
            (programs._counts,1,'b|a| a ||Ä|b|b',['b','a'],['a','Ä']),
            (programs._merge,1,[{'x':8,'b':0},{'b':9,'a':3}],[['x',6],['b',-9]],[['b',-9],['a',-1]]),
            (programs._running,2,[1,1,3,-5],[[1,2],[2,5]],[[0,1],[1,2],[3,0]]),
            (programs._rows,1,[[],[2,3,-1],[0],[3]],[2,3],[-1,0]),
            (programs._lines,0,'#tag\r\nx\n z\r Y',['x','z'],['z','Y']),
            (programs._crop,2,['Abc','Å',''],['aB','å',''],['BC','å','']),
            (programs._bins,0,[-1,0,1,3],[[-1,1],[0,2],[1,1]],[[0,2],[1,2]]),
        )
        for family,op,items,first,second in examples:
            with self.subTest(family=family.__name__):
                for right,expected in enumerate((first,second)):
                    _,_,oracle,_ = family(2,op,bool(right))
                    self.assertEqual(oracle(items),expected)
