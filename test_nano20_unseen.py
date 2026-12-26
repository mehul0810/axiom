"""Controls for blind Nano 2.0 scoring. Code runs only in the project sandbox."""

from collections import Counter
import re
import unittest
from unittest.mock import patch

from evals.unseen20 import cases, grade


_TEXT = (
    "chapel", "bakery", "routine", "rush", "Ravi", "Tess", "Holt", "Bex", "Fran", "Nico",
    "hall", "loft", "Mira", "Owen", "Thursday", "Monday", "rice", "oats", "violin", "trumpet",
    "LYW", "PBC", "bring ice and tea", "bring tea and ice", "S,L,M", "cup,bowl,tin",
    "dew oak ash", "dew ash oak", "north_pier", "NORTH_PIER", "plum date", "fig nut",
    "yak eel wren", "nerw lee kay", "6/9/8", "9/8", "the small boat [sank]",
    "the [small] boat sank", "book,lamp,desk", "desk,book,lamp",
)
_CODE = (
    "def section(tag): return tag.split('/')[-1]",
    "def section(tag): return tag.split('/')[0]",
    "def cartons(n): return n // 6",
    "def cartons(n): return (n + 5) // 6",
    "def shift(queue): return queue[1:] + queue[:1]",
    "def shift(queue): return queue[-1:] + queue[:-1]",
    "def flags(line): return line.lower().split().count('ok')",
    "def flags(line): return line.split().count('ok')",
    "def limit(levels): return [min(x, 5) for x in levels]",
    "def limit(levels): return [max(x, 5) for x in levels]",
    "def tally(scores): return sum(scores[1::2])",
    "def tally(scores): return sum(scores[::2])",
    "def clean(label): return label.lstrip('.')",
    "def clean(label): return label.rstrip('.')",
    "def changes(temps): return sum(y < x for x, y in zip(temps, temps[1:]))",
    "def changes(temps): return sum(y > x for x, y in zip(temps, temps[1:]))",
    "def mask(code): return code[:2] + '*' * (len(code) - 2)",
    "def mask(code): return '*' * (len(code) - 2) + code[-2:]",
    "def stock(moves): return -sum(x for x in moves if x < 0)",
    "def stock(moves): return sum(x for x in moves if x > 0)",
)


class TestUnseen20(unittest.TestCase):
    def test_contrast_pairs(self):
        rows = cases()
        self.assertEqual(Counter(row["suite"] for row in rows),
                         {"comprehension": 20, "instruction": 20, "implementation": 20})
        self.assertEqual(len({row["id"] for row in rows}), 60)
        normalized = {re.sub("[^a-z0-9]", "", row["prompt"].lower()) for row in rows}
        self.assertEqual(len(normalized), 60)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["suite"], second["suite"])
            self.assertNotEqual(first["expected"], second["expected"])
            if first["suite"] == "implementation":
                for key in ("name", "param", "inputs"):
                    self.assertEqual(first[key], second[key])
                self.assertGreaterEqual(len(first["inputs"]), 6)
                for row in (first, second):
                    self.assertEqual(len(row["inputs"]), len(row["expected"]))
                self.assertGreaterEqual(sum(a != b for a, b in zip(first["expected"], second["expected"])), 3)

    def test_exact_text(self):
        for i, row in enumerate(cases()[:40]):
            with self.subTest(case=row["id"]):
                self.assertTrue(grade(row, _TEXT[i]))
                self.assertFalse(grade(row, _TEXT[i ^ 1]))
                self.assertFalse(grade(row, _TEXT[i].swapcase() if _TEXT[i].isalpha() else _TEXT[i] + "."))
                self.assertFalse(grade(row, "I think " + _TEXT[i]))

    def test_hidden_probes(self):
        for i, row in enumerate(cases()[40:]):
            with self.subTest(case=row["id"]):
                self.assertTrue(grade(row, _CODE[i]))
                self.assertFalse(grade(row, _CODE[i ^ 1]))

    def test_near_misses(self):
        rows = cases()[40:]
        for i, answer in (
            (0, "def section(tag): return tag.split('/', 1)[-1]"),
            (3, "def cartons(n): return n // 6 + 1"),
            (6, "def flags(line): return line.lower().count('ok')"),
            (12, "def clean(label): return label.strip('.')"),
            (15, "def changes(temps): return sum(b >= a for a,b in zip(temps, temps[1:]))"),
            (18, "def stock(moves): return sum(x for x in moves if x < 0)"),
        ):
            with self.subTest(case=rows[i]["id"]):
                self.assertFalse(grade(rows[i], answer))

    def test_missing_sandbox_is_an_error(self):
        with patch("evals.unseen19.run_isolated", side_effect=RuntimeError("sandbox required")):
            with self.assertRaisesRegex(RuntimeError, "sandbox required"):
                grade(cases()[40], _CODE[0])


if __name__ == "__main__":
    unittest.main()
