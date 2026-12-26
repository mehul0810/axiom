"""Structural and independently calculated reference checks for confirm27."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
import runpy
import unittest


# Load the local file explicitly so the checks also run under python3 -IB.
cases = runpy.run_path(str(Path(__file__).parent / "evals" / "confirm27.py"))["cases"]

# In reading order: numerals in the passage, retrieved value, calculation.
# Fractions keep any nonintegral division visible to the test.
_CHECKS = (
    ((8, 5), 5, 8 + 5),
    ((24, 17), 24, 24 - 17),
    ((4, 6, 3), 4, 6 * 4),
    ((18, 3), 3, Fraction(18, 3)),
    ((15, 6, 4), 6, 15 - 6 + 4),
    ((9, 12, 7), 12, 12 - 9),
    ((5, 3, 2), 5, 5 * 3 + 2),
    ((5, 29, 6), 5, Fraction(29 - 5, 6)),
    ((11, 6, 2), 11, 11 + 6),
    ((3, 8, 5), 8, 3 * 8),
    ((20, 5, 9), 20, Fraction(20, 5)),
    ((30, 12, 7), 7, 30 - (12 + 7)),
    ((13, 8, 25), 25, 13 + 8),
    ((21, 9), 9, 21 - 9),
    ((20, 4, 3), 3, Fraction(20, 4)),
    ((2, 7, 1), 7, 2 * (7 + 1)),
    ((14, 9, 5), 14, 14 + 9 + 5),
    ((6, 4, 7), 7, 6 * 4 - 7),
    ((15, 4, 3), 15, 15 + 4 + 3),
    ((27, 3, 4), 3, Fraction(27 - 3, 4)),
    ((6, 3, 20), 20, 20 - 6 * 3),
    ((18, 7, 4), 7, 18 - 7),
    ((5, 4, 2), 2, (4 + 2) * 5),
    ((10, 14, 8), 14, Fraction(10 + 14, 8)),
    ((26, 8, 5), 8, 26 - 8 - 5),
    ((3, 2, 5), 2, 3 * 5),
    ((6, 4, 2), 6, 6 * 4 - 2),
    ((12, 9, 5, 3), 9, 12 + 9 - 5 - 3),
    ((30, 5, 2), 5, Fraction(30, 5) * 2),
    ((16, 7, 9, 4), 4, (16 + 7) - (9 + 4)),
)


class Confirm27Tests(unittest.TestCase):
    def test_contract(self):
        rows = cases()
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({row["id"] for row in rows}), 100)
        self.assertEqual(len({row["prompt"] for row in rows}), 100)
        self.assertEqual(len({row["pair"] for row in rows}), 50)
        self.assertEqual(Counter(row["task"] for row in rows),
                         {"extraction": 30, "calculation": 30, "language": 40})
        passages = set()
        for index in range(0, 100, 2):
            first, second = rows[index:index + 2]
            self.assertEqual(first["pair"], second["pair"])
            self.assertIsInstance(first["pair"], str)
            self.assertTrue(first["pair"])
            passage, question = first["prompt"].split("\n\n")
            other_passage, other_question = second["prompt"].split("\n\n")
            self.assertEqual(passage, other_passage)
            self.assertNotIn(passage, passages)
            passages.add(passage)
            self.assertNotEqual(question.split("?")[0], other_question.split("?")[0])
            self.assertNotEqual(first["expected"], second["expected"])
            tasks = ("extraction", "calculation") if index < 60 else ("language", "language")
            for row, task in zip((first, second), tasks):
                self.assertTrue(row["id"].startswith("confirm27-"))
                self.assertEqual(row["suite"], "instruction")
                self.assertEqual(row["form"], "literal")
                self.assertEqual(row["section"], "mixed" if index < 60 else "language")
                self.assertEqual(row["task"], task)
                self.assertIsInstance(row["expected"], str)
                self.assertTrue(row["expected"].strip())
                self.assertEqual(row["expected"], row["expected"].strip())
                self.assertEqual(row["prompt"].count("?"), 1)
        self.assertEqual(cases(), rows)
        rows[0]["expected"] = None
        self.assertIsNotNone(cases()[0]["expected"])

    def test_arithmetic(self):
        rows = cases()
        self.assertEqual(len(_CHECKS), 30)
        for index, (numbers, retrieved, computed) in enumerate(_CHECKS):
            first, second = rows[index * 2:index * 2 + 2]
            with self.subTest(pair=first["pair"]):
                passage = first["prompt"].split("\n\n")[0]
                self.assertEqual(tuple(map(int, re.findall(r"[0-9]+", passage))), numbers)
                self.assertTrue(2 <= len(numbers) <= 4)
                self.assertTrue(all(0 < n <= 30 for n in numbers))
                self.assertIn(retrieved, numbers)
                self.assertNotIn(computed, numbers)
                self.assertEqual(computed.denominator, 1)
                for row, expected in ((first, retrieved), (second, computed)):
                    self.assertEqual(row["expected"], str(expected))
                    self.assertRegex(row["expected"], r"^[1-9][0-9]*$")
                    self.assertIn("digits only", row["prompt"])

    def test_literal_spans_and_unsupported_questions(self):
        unsupported = set()
        for row in cases()[60:]:
            with self.subTest(item=row["id"]):
                passage = row["prompt"].split("\n\n")[0]
                self.assertIn("unknown", row["prompt"])
                answer = row["expected"]
                if answer == "unknown":
                    unsupported.add(row["id"])
                    self.assertNotIn(answer, passage)
                else:
                    self.assertRegex(passage, r"\b" + re.escape(answer) + r"\b")
                    self.assertRegex(answer, r"^[a-zA-Z]+(?: [a-zA-Z]+)*$")
        self.assertEqual(unsupported, {
            "confirm27-34-b", "confirm27-40-a", "confirm27-45-b", "confirm27-49-a",
        })


if __name__ == "__main__":
    unittest.main()
