"""CPU-only checks for the supplemental story generator."""
from collections import Counter
from itertools import islice
import operator
import re
import unittest
from unittest.mock import patch

from model.nano12.spans import WORD
from model.nano15 import contexts


class ContextLessons(unittest.TestCase):
    def test_seeded_pairs_and_traces(self):
        def sample(seed):
            return list(islice(contexts.groups(seed),16))
        self.assertEqual(sample(7),sample(7))
        self.assertNotEqual(sample(7),sample(8))

        compute = {"+":operator.add, "-":operator.sub, "*":operator.mul,
                   "//":operator.floordiv, "%":operator.mod, "r-":lambda x,y:y-x}
        prefixes,changes = Counter(),Counter()
        endings = set()
        pairs = set()
        for left,right in islice(contexts.groups(1507),1200):
            self.assertNotEqual(left[1],right[1])
            self.assertNotIn((left[0],right[0]),pairs)
            pairs.add((left[0],right[0]))
            prefixes[tuple(left[3][:2])] += 1
            if left[3]==right[3]:
                self.assertEqual(re.sub(r"\d+","#",left[0]),re.sub(r"\d+","#",right[0]))
                a,b = (re.findall(r"\d+",row[0]) for row in (left,right))
                self.assertEqual(sum(x!=y for x,y in zip(a,b,strict=True)),1)
                changes["number"] += 1
            else:
                self.assertEqual(left[3][:-1],right[3][:-1])
                self.assertEqual({left[3][-1],right[3][-1]},{"//","%"})
                self.assertEqual(re.findall(r"\d+",left[0]),re.findall(r"\d+",right[0]))
                changes["question"] += 1
            for prompt,key,positions,ops in (left,right):
                self.assertIn(len(ops),(2,3))
                self.assertEqual(len(positions),len(ops)+1)
                self.assertEqual(prompt.count("?"),1)
                words = WORD.findall(prompt)
                self.assertEqual(sorted(positions),[i for i,w in enumerate(words) if w.isdecimal()])
                for p in positions:
                    self.assertRegex(words[p],r"^[1-9][0-9]{0,2}$")
                total = int(words[positions[0]])
                for op,pos in zip(ops,positions[1:],strict=True):
                    operand = int(words[pos])
                    if op in ("*","//","%"):
                        self.assertTrue(2<=operand<=20)
                    if op in ("//","%"):
                        self.assertGreaterEqual(total,operand)
                    total = compute[op](total,operand)
                    self.assertTrue(0<=total<=999)
                self.assertEqual(str(total),key)
                if len(ops)==3:
                    endings.add(ops[-1])
        self.assertEqual(set(prefixes),{("+","-"),("-","+"),("*","+"),("*","-")})
        self.assertTrue(all(220<=n<=380 for n in prefixes.values()))
        self.assertEqual(endings,{"//","%","r-"})
        self.assertEqual(set(changes),{"number","question"})

    def test_read_rendered_events_and_question(self):
        read = contexts._read
        facts = "Before 7 students withdrew, the course had 32 students. After that, 9 students enrolled."
        self.assertEqual(read("How many students are enrolled now? "+facts),34)
        self.assertEqual(read(facts+" How many more students would bring enrollment to 40?"),6)
        facts = "Water ran into an empty tank for 7 minutes at 8 liters a minute, then 5 liters leaked out."
        self.assertEqual(read(facts+" How many full buckets of 6 liters can be filled?"),8)
        self.assertEqual(read("After filling as many buckets of 6 liters as possible, how many liters remain? "+facts),3)
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            read("The club had 32 dollars. The club counted 3 dollars. How many dollars remain?")
        with self.assertRaisesRegex(ValueError,"Unknown"):
            read(facts+" What is 7?")

    def test_disagreement_blocks_pair(self):
        with patch.object(contexts,"_read",return_value=-1), self.assertRaisesRegex(ValueError,"disagree"):
            next(contexts.groups(4))


if __name__=="__main__":
    unittest.main()
