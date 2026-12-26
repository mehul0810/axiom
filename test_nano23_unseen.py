"""Integrity and isolated grader controls for the Nano 2.3 holdout."""
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals import unseen19, unseen22, unseen22b
from evals.unseen23 import cases, grade


# Handwritten reference answers run only via the isolated Python grader.
_EXPRESSIONS = {
    "rotate": ("slots[1:] + slots[:1]", "slots[-1:] + slots[:-1]"),
    "padding": ("len(text) - len(text.rstrip('.'))", "len(text) - len(text.lstrip('.'))"),
    "best_day": ("sales.index(max(sales))", "len(sales)-1-sales[::-1].index(max(sales))"),
    "arrange": ("' '.join(sorted(line.split(), key=len, reverse=True))",
                "' '.join(sorted(line.split(), key=len))"),
    "audit": ("sum(ids.count(x)>1 for x in set(ids))", "sum(ids.count(x)==1 for x in set(ids))"),
    "deltas": ("[b-a for a,b in zip(levels, levels[1:])]",
               "[a-b for a,b in zip(levels, levels[1:])]"),
    "mask": ("'*'*(len(code)-2)+code[-2:]", "code[:2]+'*'*(len(code)-2)"),
    "balance": ("max(sum(amounts[:i]) for i in range(len(amounts)+1))",
                "min(sum(amounts[:i]) for i in range(len(amounts)+1))"),
    "sample": ("sum(temperatures[1::2])", "sum(temperatures[::2])"),
    "segments": ("next((x for x in path.split('/') if x), '')",
                 "next((x for x in reversed(path.split('/')) if x), '')"),
}


class Holdout(unittest.TestCase):
    def test_packet(self):
        rows = cases()
        self.assertEqual([c["suite"] for c in rows], ["instruction"]*20 + ["implementation"]*20)
        self.assertEqual(len({c["id"] for c in rows}), 40)
        self.assertEqual(len({c["pair"] for c in rows}), 20)

        def prompts(packet):
            return {re.sub(r"\W+", "", c["prompt"].casefold()) for c in packet}

        self.assertEqual(len(prompts(rows)), 40)
        for previous in (unseen19, unseen22, unseen22b):
            self.assertTrue(prompts(rows).isdisjoint(prompts(previous.cases())))
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            for key in ("pair", "form", "inputs", "name", "param"):
                self.assertEqual(left.get(key), right.get(key))
            self.assertNotEqual(left["expected"], right["expected"])
            if left["suite"] == "implementation":
                self.assertIsNot(left["inputs"], right["inputs"])
                self.assertEqual(len(set(map(json.dumps, left["inputs"]))), 10)
                self.assertEqual(len(left["inputs"]), 10)
                self.assertEqual(len(left["expected"]), 10)
                self.assertGreaterEqual(sum(a != b for a, b in zip(
                    left["expected"], right["expected"], strict=True)), 4)

    def test_instruction_keys(self):
        answers = [
            "red", "gold", '{"blue":8,"red":5}', '{"blue":2,"red":11}',
            str(4*12-3), str(4*(12-3)), "Lake.View.jpg", "lake.view.JPG",
            '["soup"]', '["rice"]', str(38 % 4), str(38 // 4),
            '{"B":true,"A":true}', '{"B":false,"A":true}', "Dee", "Ari",
            "07/03/2025", "03/07/2025", '["Fox", "Owl"]', '["Lynx", "Otter"]',
        ]
        for i, (row, answer) in enumerate(zip(cases()[:20], answers, strict=True)):
            self.assertTrue(grade(row, answer), row["id"])
            for invalid in (None, "", answer + " extra", answers[i ^ 1]):
                self.assertFalse(grade(row, invalid), row["id"])

    def test_python_grader(self):
        rows = cases()[20:]
        for i, row in enumerate(rows):
            with self.subTest(task=row["id"]):
                expr = _EXPRESSIONS[row["name"]][i % 2]
                answer = f'def {row["name"]}({row["param"]}):\n    return {expr}'
                self.assertTrue(grade(row, answer))
                self.assertFalse(grade(rows[i ^ 1], answer))


if __name__ == "__main__":
    unittest.main()
