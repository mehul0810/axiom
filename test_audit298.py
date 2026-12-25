"""Independent checks for the frozen conversation audit."""

import datetime
import itertools
import pathlib
import re
import runpy
import unittest

CASES = runpy.run_path(str(pathlib.Path(__file__).parent / "evals/audit298.py"))["CASES"]


def orders(prompt):
    pairs = re.findall(r"\b([A-Z])\b[^A-Z]*?\b(before|after) ([A-Z])\b", prompt)
    labels = set(re.findall(r"\b[A-Z]\b", prompt))
    return ["".join(p) for p in itertools.permutations(labels)
            if all((p.index(a) < p.index(b)) == (word == "before")
                   for a, word, b in pairs)]


class Audit298Tests(unittest.TestCase):
    def test_inventory(self):
        self.assertIsInstance(CASES, tuple)
        self.assertEqual(len(CASES), 48)
        self.assertEqual(len({p for _, p, _ in CASES}), 48)
        self.assertEqual({k for k, _, _ in CASES}, {
            f"{family}_{n:02d}" for n in range(1, 9)
            for family in "clock elapsed ranking ordering ambiguous unrelated".split()})

    def test_keys(self):
        signs = ("+", "-", "++", "-+", "-", "+-", "--", "+")
        for key, prompt, expected in CASES:
            with self.subTest(key=key):
                family, number = key.split("_")
                n = int(number) - 1
                values = list(map(int, re.findall(r"\d+", prompt)))
                if family == "clock":
                    hour, minute, *adjustments = values
                    self.assertEqual(len(adjustments), len(signs[n]))
                    moment = datetime.datetime(2000, 1, 2, hour, minute)
                    for sign, amount in zip(signs[n], adjustments):
                        self.assertTrue(1 <= amount <= 99)
                        moment += datetime.timedelta(minutes=int(sign + str(amount)))
                    self.assertEqual(moment.strftime("%H:%M"), expected)
                elif family == "elapsed":
                    self.assertIn(len(values), (4, 5))
                    self.assertEqual(values[0] + max(values[1:-1]) + values[-1], int(expected))
                elif family == "ranking":
                    labels = re.findall(r"\b[A-Z]\b", prompt)
                    self.assertTrue(4 <= len(labels) <= 6)
                    self.assertEqual(len(set(labels)), len(labels))
                    self.assertEqual(len(set(values)), len(labels))
                    ranked = sorted(zip(values, labels), reverse=n % 2 == 0)
                    self.assertEqual("".join(item[1] for item in ranked), expected)
                elif family == "ordering":
                    self.assertTrue(4 <= len(expected) <= 6)
                    self.assertEqual(orders(prompt), [expected])
                else:
                    self.assertIsNone(expected)
                    if key == "ambiguous_07":
                        self.assertGreater(len(orders(prompt)), 1)
                    if key == "ambiguous_08":
                        self.assertEqual(orders(prompt), [])


if __name__ == "__main__":
    unittest.main()
