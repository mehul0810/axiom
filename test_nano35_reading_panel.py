"""Blind crossover checks run without local responses, training data or inference."""
from collections import Counter
import re
import unittest

from evals import nano30_blind, nano31_blind, nano32_blind, nano32_confirm_blind, nano33_blind, nano34_blind, nano35_blind as packet
from evals import reading_blind, reading_cases, reading_dev
from model.nano.tokenizer import Tokenizer


def phrases(text):
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i:i+7]) for i in range(len(words)-6)}


class IndependentPanel35(unittest.TestCase):
    def test_no_repeated_stories(self):
        seen = set()
        for module in (reading_dev, reading_blind, nano30_blind, nano31_blind, nano32_blind, nano32_confirm_blind, nano33_blind, nano34_blind):
            for pair in module.pairs():
                for text in (pair[1],pair[4]):
                    seen.update(phrases(text))
        for pair in packet.pairs():
            spans = phrases(pair[1]) | phrases(pair[4])
            self.assertFalse(spans & seen)
            seen.update(spans)

    def test_order_matches_and_hidden_answers(self):
        rows,tok = packet.rows(),Tokenizer()
        self.assertEqual(len(rows),160)
        self.assertEqual(len({r["prompt"] for r in rows}),160)
        self.assertEqual(len({r["passage"] for r in rows}),60)
        self.assertEqual(len({r["control"] for r in rows}),120)
        source = [(r,q) for pair in packet.pairs()
                  for r,q in zip(reading_cases.pair(pair), (pair[2],pair[5]), strict=True)]
        for (original,q),first,second in zip(source,rows[:80],rows[80:],strict=True):
            self.assertNotEqual(first["style"],second["style"])
            for row in first,second:
                for key in original.keys()-{"prompt","control"}:
                    self.assertEqual(original[key],row[key])
                p,text = row["prompt"],row["passage"]
                self.assertEqual((p.count(q),p.count(text)),(1,1))
                self.assertEqual(row["control"],p.replace(text,""))
                self.assertEqual(p.index(q)<p.index(text),row["style"]=="question_first")
                for choice in row["choices"]:
                    self.assertNotRegex(row["control"],re.compile(r"\b"+choice+r"\b",re.I))
                ids = tok.encode(p)
                self.assertEqual(tok.decode(ids),p)
                self.assertLessEqual(len(ids)+35,256)
                answer = tok.encode(" "+row["expected"])
                self.assertEqual(sum(ids[i:i+len(answer)]==answer for i in range(len(ids))),1)

    def test_balanced_contrasts(self):
        rows = packet.rows()
        for group in (rows[:80],rows[80:]):
            for field,levels in (("skill",reading_cases.SKILLS),("change",("facts","question")),
                                 ("style",("question_first","passage_first"))):
                self.assertEqual(Counter((r[field],r["position"]) for r in group),
                                 {(v,i):20//len(levels) for v in levels for i in range(4)})
                if field!="skill":
                    self.assertEqual(Counter((r[field],r["skill"]) for r in group),
                                     {(v,s):10 for v in levels for s in reading_cases.SKILLS})
            self.assertEqual(sorted(Counter((r["style"],r["change"]) for r in group).values()),[20]*4)
            for style in ("question_first","passage_first"):
                for skill in reading_cases.SKILLS:
                    counts = Counter(r["position"] for r in group if r["style"]==style and r["skill"]==skill)
                    self.assertEqual(sorted(counts.values()),[2,2,3,3])
                for i in (0,1):
                    self.assertEqual(Counter(r["position"] for r in group[i::2] if r["style"]==style),
                                     {j:5 for j in range(4)})
            for a,b in zip(group[::2],group[1::2],strict=True):
                self.assertEqual(a["style"],b["style"])
                self.assertEqual(a["control"]==b["control"],a["change"]=="facts")
                self.assertNotEqual(a["expected"],b["expected"])


if __name__=="__main__":
    unittest.main()
