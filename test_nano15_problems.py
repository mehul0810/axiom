"""CPU-only checks for reasoning lessons. No benchmark prompts or answer keys."""
from collections import Counter
from itertools import islice
import operator
import re
import unittest
from unittest.mock import patch

from model.nano12.spans import WORD
from model.nano15 import problems


class NumericLessons(unittest.TestCase):
    def test_pairs_and_execution_domain(self):
        compute = {"+":operator.add, "-":operator.sub, "*":operator.mul,
                   "//":operator.floordiv, "%":operator.mod}
        for kind in ("stories","expressions","code"):
            changed = Counter()
            seen = set()
            for left,right in islice(problems.groups(kind,13),650):
                self.assertNotEqual(left[0],right[0])
                self.assertNotEqual(left[1],right[1])
                a,b = (re.findall(r"\d+",row[0]) for row in (left,right))
                if left[-1]!=right[-1]:
                    self.assertEqual(a,b)
                    self.assertEqual(sum(x!=y for x,y in zip(left[-1],right[-1],strict=True)),1)
                    changed["operation"] += 1
                else:
                    self.assertEqual(sum(x!=y for x,y in zip(a,b,strict=True)),1)
                    self.assertEqual(re.sub(r"\d+","#",left[0]),re.sub(r"\d+","#",right[0]))
                    changed["amount"] += 1
                for q,key,positions,ops in (left,right):
                    self.assertIn(len(ops),(2,3))
                    self.assertEqual(len(positions),len(ops)+1)
                    words = WORD.findall(q)
                    self.assertEqual(sorted(positions),[i for i,w in enumerate(words) if w.isdecimal()])
                    seen.update(ops)
                    acc = int(words[positions[0]])
                    for index,op in zip(positions[1:],ops,strict=True):
                        arg = int(words[index])
                        if op.startswith("r"):
                            acc,arg = arg,acc
                            op = op[1:]
                        if op in ("*","//","%"):
                            self.assertTrue(2<=arg<=20)
                        acc = compute[op](acc,arg)
                        self.assertTrue(0<=acc<=999)
                    self.assertEqual(str(acc),key)
            self.assertGreater(changed["amount"],0)
            self.assertGreater(changed["operation"],0)
            self.assertTrue(set(compute)<=seen)
            if kind!="stories":
                self.assertTrue({"r-","r//","r%"}<=seen)

    def test_reproducibility(self):
        for kind in ("stories","code","expressions"):
            def sample(seed):
                return list(islice(problems.groups(kind,seed),20))
            self.assertEqual(sample(121),sample(121))
            self.assertNotEqual(sample(121),sample(122))
        with self.assertRaises(ValueError):
            next(problems.groups("invalid",10))

    def test_story_from_rendered_facts(self):
        stock = "There are 7 cards in each of Jo's 5 packs. Next, Jo gives 2 away. "
        self.assertEqual(problems._solve_story(stock+"How many full groups of 8 can Jo make?"),4)
        self.assertEqual(problems._solve_story(stock+"How many cards left over in groups of 8?"),1)
        self.assertEqual(problems._solve_story(stock+"How many more cards does Jo need to reach 53?"),20)
        self.assertEqual(problems._solve_story(stock+"At 3 cents apiece, how many cents?"),99)
        self.assertEqual(problems._solve_story(stock+"Then Jo adds 9 to the collection. How many remain?"),42)
        with self.assertRaises(ValueError):
            problems._solve_story(stock+"What does 7 mean?")

    def test_independent_arithmetic_reader(self):
        read = problems._solve_program
        self.assertEqual(read("print(101 - 5 * 6)"),71)
        self.assertEqual(read("x = 9\nx += 5\nprint(70 // x)"),5)
        self.assertEqual(read("let y = 8;\ny %= 3;\nconsole.log(56 - y)"),54)
        self.assertEqual(read("print(49 % (5 + 4))"),4)
        with self.assertRaises(ValueError):
            read("print(abs(5))")
        with self.assertRaises(ValueError):
            read("x = 23")
        with self.assertRaises(ValueError):
            read("print(2, 3)")

    def test_corrupt_label_stops_the_pair(self):
        for kind,reader in (("expressions","_solve_program"),("code","_solve_program"),
                            ("stories","_solve_story")):
            with patch.object(problems,reader,return_value=-1), self.assertRaisesRegex(ValueError,"disagree"):
                next(problems.groups(kind,91))


if __name__=="__main__":
    unittest.main()
