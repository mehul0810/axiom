"""Independent checks that use only the rendered questions and supplied answers."""

from collections import Counter
from datetime import datetime, timedelta
from itertools import permutations
import re
import unittest

if __package__:
    from .confirm297 import rows
else:
    from confirm297 import rows


class Confirmation(unittest.TestCase):
    def test_packet(self):
        data = rows()
        self.assertEqual(data, rows())
        self.assertEqual(len(set(r["prompt"] for r in data)), 200)
        self.assertEqual(Counter(r["family"] for r in data),
                         {"confirm_" + k: 50 for k in ("clock", "parallel", "scores", "precedence")})
        for r in data:
            self.assertEqual(set(r), {"prompt", "answer", "family"})
            self.assertTrue(all(isinstance(v, str) and v for v in r.values()))

    def test_answers(self):
        crossings = set()
        for r in rows():
            p = r["prompt"]
            with self.subTest(prompt=p):
                labels = re.findall(r"\b[A-Z]\b", p)
                if r["family"] == "confirm_clock":
                    self.assertFalse(labels)
                    when = datetime.strptime(re.search(r"\d\d:\d\d", p)[0], "%H:%M").replace(year=2000)
                    shifts = re.findall(r"(forward|backward) by (\d+) minutes", p)
                    self.assertIn(len(shifts), [1, 2])
                    self.assertEqual(len(re.findall(r"\d+", p)), 2 + len(shifts))
                    for direction, n in shifts:
                        self.assertTrue(1 <= int(n) <= 99)
                        delta = timedelta(minutes=int(n))
                        prev = when
                        when = when - delta if direction == "backward" else when + delta
                        if when.date() != prev.date():
                            crossings.add(direction)
                    expected = when.strftime("%H:%M")
                elif r["family"] == "confirm_parallel":
                    self.assertFalse(labels)
                    stages = [list(map(int, re.findall(r"\d+", s))) for s in p.split(".")[:3]]
                    self.assertIn(list(map(len, stages)), [[1, 2, 1], [1, 3, 1]])
                    self.assertTrue(all(1 <= x <= 99 for stage in stages for x in stage))
                    self.assertIn("start together", p)
                    expected = str(sorted(stages[1])[-1] + stages[0][0] + stages[2][0])
                elif r["family"] == "confirm_scores":
                    values = list(map(int, re.findall(r"\d+", p)))
                    self.assertTrue(4 <= len(set(labels)) == len(labels) == len(set(values)) == len(values) <= 6)
                    self.assertTrue(all(1 <= x <= 99 for x in values))
                    self.assertEqual(p.count("highest to lowest") + p.count("lowest to highest"), 1)
                    ranked = "".join(labels[values.index(v)] for v in sorted(values))
                    expected = ranked if "lowest to highest" in p else ranked[::-1]
                else:
                    letters = set(labels)
                    self.assertTrue(4 <= len(letters) <= 6)
                    constraints = re.findall(r"\b([A-Z])\b [^.]*? (before|after) ([A-Z])\.", p)
                    self.assertEqual(len(constraints), len(letters) - 1)
                    self.assertEqual({s for _, s, _ in constraints}, {"before", "after"})
                    solutions = ["".join(order) for order in permutations(letters)
                                 if all((order.index(a) < order.index(b)) == (s == "before")
                                        for a, s, b in constraints)]
                    self.assertEqual(len(solutions), 1)
                    expected = solutions[0]
                self.assertEqual(r["answer"], expected)
        self.assertEqual(crossings, {"forward", "backward"})
