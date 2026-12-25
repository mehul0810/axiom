"""Recover the plans independently from the user-visible questions."""

from collections import Counter, defaultdict
from datetime import datetime
from itertools import permutations
import re
import unittest

from tuning.plan_corpus import rows


class PlanCorpusTests(unittest.TestCase):
    def test_deterministic_balanced_disjoint(self):
        prompts, plans = set(), set()
        templates = defaultdict(set)
        with self.assertRaises(ValueError):
            rows("test")
        for split, count in (("train", 512), ("valid", 16)):
            data = rows(split)
            self.assertEqual(data, rows(split))
            self.assertEqual(Counter(r["family"] for r in data),
                             {split + "_" + k: count for k in ("clock", "join", "sort", "order")})
            self.assertEqual(Counter(r["answer"].split()[0] for r in data),
                             dict(clock=count, join=count, high=count // 2, low=count // 2, order=count))
            for row in data:
                self.assertEqual(set(row), {"prompt", "answer", "family"})
                key = " ".join(re.findall(r"\w+", row["prompt"].casefold()))
                self.assertNotIn(key, prompts)
                self.assertNotIn(row["answer"], plans)
                prompts.add(key)
                plans.add(row["answer"])
                templates[row["family"]].add(re.sub(r"\b(?:\d+|[a-z])\b", "_", key))
        train, valid = set(), set()
        for name, patterns in templates.items():
            if name.startswith("train_"):
                self.assertGreaterEqual(len(patterns), 3)
                train.update(patterns)
            else:
                valid.update(patterns)
        self.assertFalse(train & valid)

    def clock(self, question):
        start, = re.findall(r"\d\d:\d\d", question)
        datetime.strptime(start, "%H:%M")
        offsets = []
        for verb, n, direction in re.findall(
                r"(add|subtract|shift) (\d+) minutes?(?: (earlier|later))?", question):
            self.assertEqual(verb == "shift", bool(direction))
            offsets.append(("-" if verb == "subtract" or direction == "earlier" else "+") + n)
        self.assertIn(len(offsets), (1, 2))
        self.assertIn("HH:MM", question)
        return ["clock", start, *offsets]

    def join(self, question):
        self.assertRegex(question, r"parallel|start together|simultaneous|begin together")
        self.assertRegex(question, r"all finish|all checks pass|every job ends|last export ends")
        times = re.findall(r"(\d+) minutes?\b", question)
        self.assertIn(len(times), (4, 5))
        return ["join", *times]

    def sort(self, question):
        scores = re.findall(r"\b([A-Z])(?:=| \(| has | scored | earned )(\d+)\b", question)
        self.assertIn(len(scores), (4, 5, 6))
        self.assertEqual(len(set(k for k, _ in scores)), len(scores))
        self.assertEqual(len(set(v for _, v in scores)), len(scores))
        high = re.search(r"highest to lowest|descending|largest first", question)
        low = re.search(r"lowest to highest|ascending|smallest first", question)
        self.assertNotEqual(bool(high), bool(low))
        return ["high" if high else "low", *(k + v for k, v in scores)]

    def order(self, question):
        edges, directions = [], set()
        for left, relation, right in re.findall(r"\b([A-Z]) ([a-z ]+) ([A-Z])\.", question):
            first = re.search(r"before|ahead of|left of", relation)
            second = re.search(r"after|behind|right of", relation)
            self.assertNotEqual(bool(first), bool(second))
            directions.add(bool(first))
            edges.append(left + right if first else right + left)
        self.assertEqual(len(directions), 2)
        labels = set("".join(edges))
        self.assertIn(len(labels), (4, 5, 6))
        self.assertEqual(len(edges), len(labels) - 1)
        solutions = ["".join(p) for p in permutations(labels)
                     if all(p.index(a) < p.index(b) for a, b in edges)]
        self.assertEqual(len(solutions), 1)
        self.assertTrue(all(edge in solutions[0] for edge in edges))
        return ["order", *edges]

    def test_every_visible_question(self):
        for row in rows("train") + rows("valid"):
            prompt = row["prompt"]
            with self.subTest(prompt=prompt):
                task = row["family"].split("_")[1]
                expected = " ".join(getattr(self, task)(prompt))
                self.assertEqual(row["answer"], expected)
                numbers = re.findall(r"\d+", prompt)
                self.assertEqual(numbers, re.findall(r"\d+", expected))
                durations_or_scores = numbers[2:] if task == "clock" else numbers
                self.assertTrue(all(1 <= int(n) <= 99 for n in durations_or_scores))
                if task in ("order", "sort"):
                    self.assertIn("uppercase letters", prompt)


if __name__ == "__main__":
    unittest.main()
