"""Controls for the unseen Nano 1.9 assessment. No submission runs in this process."""

from collections import Counter
import unittest
from unittest.mock import patch

from evals.unseen19 import cases, grade


_SEQUENCE_ANSWERS = (
    (9 - 5) * 3, 9 * 3 - 5, 5 * (7 - 2), 5 * 7 - 2,
    8 + 6 - 3, 8 - 6 + 3, (20 + 6) // 2, 20 // 2 + 6,
    4 - 9 + 3, 4 + 9 - 3, (90 - 9) // 3, 90 // 3 - 9,
    -(6 - 10), -6 - 10, 2 * (2 * (5 + 2) + 2), (5 * 2 + 2) * 2 + 2,
)
_READING_ANSWERS = (
    "dawn", "dusk", "fern", "pine", "crane", "swift", "sand", "pebble",
    "cedar", "maple", "frost", "mist", "iris", "hazel", "dune", "cape",
)
_SOLUTIONS = (
    "def turn(text): return text[1:][::-1]",
    "def turn(text): return text[::-1][1:]",
    "def prefix(text): return text.replace('-', '')[:3]",
    "def prefix(text): return text[:3].replace('-', '')",
    "def scaled(nums): return [3*x for x in nums if x > 0]",
    "def scaled(nums): return [3*x for x in nums if x < 0]",
    "def pair(nums): return sorted(nums)[:2]",
    "def pair(nums): return sorted(nums[:2])",
    "def change(n): return (n - 4)**2",
    "def change(n): return n**2 - 4",
    "def offset(n): return abs(n + 3)",
    "def offset(n): return abs(n) + 3",
    "def echo(text): return (text * 2)[:4]",
    "def echo(text): return text[:4] * 2",
    "def magnitude(nums): return abs(sum(nums))",
    "def magnitude(nums): return sum(map(abs, nums))",
)


class TestUnseen19(unittest.TestCase):
    def test_structure(self):
        rows = cases()
        self.assertEqual(Counter(row["suite"] for row in rows),
                         {"sequence": 16, "reading": 16, "implementation": 16})
        self.assertEqual(len(set(row["id"] for row in rows)), 48)
        self.assertEqual(len(set(row["prompt"] for row in rows)), 48)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["suite"], second["suite"])
            self.assertNotEqual(first["expected"], second["expected"])
            if first["suite"] == "reading":
                self.assertEqual(first["prompt"].count("def "), 2)
                self.assertEqual(first["prompt"].split("\n\nWhich")[0], second["prompt"].split("\n\nWhich")[0])
            if first["suite"] == "implementation":
                for key in ("inputs", "name", "param"):
                    self.assertEqual(first[key], second[key])
                self.assertGreaterEqual(len(first["inputs"]), 5)

    def test_text_answers(self):
        controls = tuple(map(str, _SEQUENCE_ANSWERS)) + _READING_ANSWERS
        for index, row in enumerate(cases()[:32]):
            with self.subTest(case=row["id"]):
                self.assertTrue(grade(row, controls[index]))
                self.assertFalse(grade(row, controls[index ^ 1]))
                self.assertFalse(grade(row, "Answer is " + controls[index]))

    def test_code_pairs(self):
        for index, row in enumerate(cases()[32:]):
            with self.subTest(case=row["id"]):
                self.assertTrue(grade(row, _SOLUTIONS[index]))
                self.assertFalse(grade(row, _SOLUTIONS[index ^ 1]))

    def test_code_must_match_signature_and_results(self):
        row = cases()[32]
        self.assertTrue(grade(row, "```python\n" + _SOLUTIONS[0] + "\n```"))
        for bad in ("", "return text", "def turn(x): return x[1:][::-1]",
                    "def turn(text): return ''", _SOLUTIONS[0] + "\ndef other(): pass"):
            self.assertFalse(grade(row, bad))
        self.assertFalse(grade(cases()[38], "def pair(nums): return tuple(sorted(nums)[:2])"))
        self.assertFalse(grade(cases()[38], "def pair(nums): return [float(x) for x in sorted(nums)[:2]]"))
        self.assertFalse(grade(cases()[40], "def change(n): return float((n - 4)**2)"))
        self.assertFalse(grade(cases()[42], "def offset(n): return abs(n + 3) or False"))

    def test_missing_sandbox_never_falls_back(self):
        with patch("evals.unseen19.run_isolated", side_effect=RuntimeError("sandbox required")) as run:
            with self.assertRaisesRegex(RuntimeError, "sandbox required"):
                grade(cases()[32], _SOLUTIONS[0])
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
