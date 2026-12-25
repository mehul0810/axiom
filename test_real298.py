"""Independent checks for the frozen real298 answer key."""

from datetime import datetime, timedelta
from itertools import permutations
import re
import unittest

from evals.real298 import CASES


def rows(family):
    return [(q, answer) for key, q, answer in CASES if key.startswith(family + "_")]


class Real298Tests(unittest.TestCase):
    def test_inventory(self):
        families = ("clock", "elapsed", "ranking", "ordering", "ambiguous", "unrelated")
        self.assertEqual([key for key, _, _ in CASES],
                         [f"{group}_{n:02}" for group in families for n in range(1, 11)])
        self.assertEqual(len({q.strip().lower() for _, q, _ in CASES}), 60)
        for group in families[-2:]:
            for question, answer in rows(group):
                self.assertIsNone(answer, question)

    def test_clock(self):
        directions = ("+", "-", "-+", "+", "-", "++", "+-", "--", "+", "--")
        for (question, answer), signs in zip(rows("clock"), directions):
            stamp = re.search(r"\d\d:\d\d", question).group()
            time = datetime.strptime(stamp, "%H:%M")
            steps = re.findall(r"\d+", question.replace(stamp, ""))
            self.assertEqual(len(steps), len(signs))
            for sign, number in zip(signs, steps):
                self.assertTrue(1 <= int(number) <= 99)
                time += timedelta(minutes=int(sign + number))
            self.assertEqual(time.strftime("%H:%M"), answer, question)

    def test_elapsed(self):
        for question, answer in rows("elapsed"):
            prep, *jobs, wrap = map(int, re.findall(r"\d+", question))
            self.assertIn(len(jobs), (2, 3))
            self.assertGreater(min(prep, wrap, *jobs), 0)
            finish_times = [prep + job + wrap for job in jobs]
            self.assertEqual(str(max(finish_times)), answer, question)

    def test_ranking(self):
        for index, (question, answer) in enumerate(rows("ranking")):
            pairs = re.findall(r"\b([A-Z])\b[^A-Z0-9]*(\d+)", question)
            scores = {label: int(value) for label, value in pairs}
            self.assertIn(len(scores), (4, 5, 6))
            self.assertEqual(len(set(scores.values())), len(pairs))
            self.assertTrue(all(1 <= value <= 99 for value in scores.values()))
            order = sorted(scores, key=scores.get, reverse=index % 2 == 0)
            self.assertEqual("".join(order), answer, question)

    def test_unique_orders(self):
        # Each pair records earlier then later, in the order the clues appear.
        constraints = (
            "AD CA DB", "GR RT TK LG", "JW NP WF PJ FS", "YM MH BY",
            "UA EV VU CE", "BZ TQ QB ZD MT", "SK AS KP", "XR NL LX RJ",
            "HC AG YH CA EY", "QF WQ DW",
        )
        for (question, answer), clues in zip(rows("ordering"), constraints):
            labels = set(clues.replace(" ", ""))
            self.assertIn(len(labels), (4, 5, 6))
            self.assertEqual(labels, set(re.findall(r"\b[A-Z]\b", question)) - {"I"})
            valid = ["".join(p) for p in permutations(labels)
                     if all(p.index(a) < p.index(b) for a, b in clues.split())]
            self.assertEqual(valid, [answer], question)
