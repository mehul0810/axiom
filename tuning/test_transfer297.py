"""Derive answers using only the text shown to the solver."""

from collections import Counter
from datetime import datetime, timedelta
from itertools import permutations
import re
import unittest

if __package__:
    from .transfer297 import rows
else:
    from transfer297 import rows


class TransferTest(unittest.TestCase):
    def test_inventory(self):
        items = rows()
        self.assertEqual(items, rows())
        self.assertEqual(len({item["prompt"] for item in items}), 200)
        self.assertEqual(Counter(item["family"] for item in items),
                         dict(fresh_clock=50, fresh_parallel=50,
                              fresh_scores=50, fresh_precedence=50))
        for item in items:
            self.assertEqual(set(item), {"prompt", "answer", "family"})
            self.assertTrue(all(isinstance(v, str) and v for v in item.values()))

    def test_clock(self):
        crossings = set()
        for item in rows():
            if item["family"] != "fresh_clock":
                continue
            prompt = item["prompt"]
            self.assertTrue(prompt.endswith("only with HH:MM."))
            time, = re.findall(r"\d\d:\d\d", prompt)
            current = datetime.strptime(time, "%H:%M")
            steps = [s for s in prompt.split(".") if "minutes" in s]
            self.assertIn(len(steps), (1, 2))
            self.assertEqual(len(re.findall(r"\d+", prompt)), len(steps) + 2)
            for step in steps:
                amount, = re.findall(r"\d+", step)
                self.assertIn(int(amount), range(1, 100))
                positive = bool(re.search("later|ahead|Add|Delay", step))
                negative = bool(re.search("earlier|back|Subtract", step))
                self.assertNotEqual(positive, negative)
                previous = current
                current += timedelta(minutes=int(amount) * (1 if positive else -1))
                if previous.date() != current.date():
                    crossings.add(positive)
            self.assertEqual(item["answer"], current.strftime("%H:%M"))
        self.assertEqual(crossings, {True, False})

    def test_parallel(self):
        for item in rows():
            if item["family"] != "fresh_parallel":
                continue
            start, running, finish, request = item["prompt"].split(". ", 3)
            self.assertIn("only the integer", request)
            self.assertRegex(running, "together|simultaneously|same time|parallel")
            setup, = map(int, re.findall(r"\d+", start))
            jobs = list(map(int, re.findall(r"\d+", running)))
            wrap, = map(int, re.findall(r"\d+", finish))
            self.assertIn(len(jobs), (2, 3))
            self.assertTrue(all(1 <= n <= 99 for n in [setup, *jobs, wrap]))
            done = sorted(setup + duration for duration in jobs)
            self.assertEqual(item["answer"], str(done[-1] + wrap))

    def test_scores(self):
        for item in rows():
            if item["family"] != "fresh_scores":
                continue
            prompt = item["prompt"]
            self.assertIn("joined without spaces", prompt)
            labels = re.findall(r"\b[A-Z]\b", prompt)
            scores = list(map(int, re.findall(r"\d+", prompt)))
            self.assertIn(len(labels), (4, 5, 6))
            self.assertEqual(len(labels), len(scores))
            self.assertEqual(len(set(labels)), len(labels))
            self.assertEqual(len(set(scores)), len(scores))
            self.assertTrue(all(1 <= n <= 99 for n in scores))
            self.assertEqual(re.findall(r"\b[A-Z]\b|\d+", prompt),
                             [str(v) for pair in zip(labels, scores) for v in pair])
            direction, = re.findall(r"(highest|lowest) score first", prompt)
            ranking = sorted(zip(scores, labels))
            if direction == "highest":
                ranking.reverse()
            self.assertEqual(item["answer"], "".join(label for _, label in ranking))

    def test_precedence(self):
        for item in rows():
            if item["family"] != "fresh_precedence":
                continue
            prompt = item["prompt"]
            self.assertIn("joined without spaces", prompt)
            labels = set(re.findall(r"\b[A-Z]\b", prompt))
            self.assertIn(len(labels), (4, 5, 6))
            constraints = []
            for sentence in prompt.split("."):
                if re.search(r"\b[A-Z]\b", sentence):
                    left, right = re.findall(r"\b[A-Z]\b", sentence)
                    relation, = re.findall(r"before|after", sentence)
                    constraints.append((left, right, relation))
            self.assertEqual(len(constraints), len(labels) - 1)
            self.assertEqual({rel for _, _, rel in constraints}, {"before", "after"})
            solutions = ["".join(p) for p in permutations(labels)
                         if all((p.index(a) < p.index(b)) == (rel == "before")
                                for a, b, rel in constraints)]
            self.assertEqual(solutions, [item["answer"]])


if __name__ == "__main__":
    unittest.main()
