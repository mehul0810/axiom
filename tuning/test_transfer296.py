"""Solve the questions using only the visible instructions."""

import re
import unittest
from collections import Counter
from datetime import datetime, timedelta
from itertools import permutations

from tuning.transfer296 import rows


class TransferTests(unittest.TestCase):
    def test_inventory(self):
        data = rows()
        self.assertEqual(data, rows())
        self.assertEqual(len({row["prompt"] for row in data}), 200)
        self.assertEqual(Counter(row["family"] for row in data), {
            "transfer_clock": 50, "transfer_parallel": 50,
            "transfer_scores": 50, "transfer_precedence": 50,
        })
        for row in data:
            self.assertEqual(set(row), {"prompt", "answer", "family"})
            self.assertTrue(all(isinstance(v, str) and v for v in row.values()))
            numbers = re.findall(r"\d+", re.sub(r"\d\d:\d\d", "", row["prompt"]))
            self.assertTrue(all(1 <= int(n) <= 99 for n in numbers))

    def test_answers(self):
        for row in rows():
            prompt = row["prompt"]
            with self.subTest(prompt=prompt):
                solver = getattr(self, row["family"])
                self.assertEqual(solver(prompt), row["answer"])

    def transfer_clock(self, prompt):
        start, = re.findall(r"\d\d:\d\d", prompt)
        moment = initial = datetime.strptime(start, "%H:%M")
        moves = re.findall(r"(plus|minus|forward|back) (\d+) min", prompt)
        self.assertIn(len(moves), (1, 2))
        self.assertEqual(len(moves), len(re.findall(r" min\b", prompt)))
        for action, value in moves:
            delta = timedelta(minutes=int(value))
            moment += delta if action in ("forward", "plus") else -delta
        self.assertNotEqual(moment.date(), initial.date())
        return moment.strftime("%H:%M")

    def transfer_parallel(self, prompt):
        setup, *pending, cleanup = map(int, re.findall(r"\d+", prompt))
        self.assertIn(len(pending), (2, 3))
        self.assertRegex(prompt, "together|same time|same start|simultaneously")
        elapsed = setup
        while pending:
            elapsed += 1
            pending = [remaining - 1 for remaining in pending if remaining > 1]
        return str(elapsed + cleanup)

    def transfer_scores(self, prompt):
        high, = re.findall(r"(highest|lowest) first", prompt)
        entries = re.findall(r"([A-Z])=(\d+)", prompt)
        self.assertIn(len(entries), (4, 5, 6))
        by_score = {int(score): label for label, score in entries}
        self.assertEqual(len(by_score), len(entries))
        self.assertEqual(len(set(by_score.values())), len(entries))
        result = ""
        while by_score:
            next_score = max(by_score) if high == "highest" else min(by_score)
            result += by_score.pop(next_score)
        return result

    def transfer_precedence(self, prompt):
        labels = set(re.findall(r"\b[A-Z]\b", prompt))
        self.assertIn(len(labels), (4, 5, 6))
        rules = re.findall(r"\b([A-Z]) [a-z]+ (before|after) ([A-Z])\.", prompt)
        self.assertEqual(len(rules), len(labels) - 1)
        self.assertEqual({relation for _, relation, _ in rules}, {"before", "after"})
        valid = [
            "".join(order) for order in permutations(labels)
            if all((order.index(a) < order.index(b)) == (relation == "before")
                   for a, relation, b in rules)
        ]
        self.assertEqual(len(valid), 1)
        return valid[0]
