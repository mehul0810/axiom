"""Integrity checks for the independent Nano 24 reading pairs."""

import re
import unittest
from collections import defaultdict

from evals.nano24_confirmation import _PAIRS, cases


class ConfirmationIntegrityTests(unittest.TestCase):
    def test_schema_and_stable_identity(self):
        rows = cases()
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({row["id"] for row in rows}), 40)
        self.assertEqual(len({row["prompt"] for row in rows}), 40)
        for row in rows:
            self.assertEqual(set(row), {"id", "pair", "suite", "form", "prompt", "expected"})
            self.assertTrue(all(isinstance(v, str) and v.strip() for v in row.values()))
            self.assertEqual((row["suite"], row["form"]), ("instruction", "literal"))
        self.assertEqual(rows, cases())
        rows[0]["expected"] = ""
        self.assertTrue(cases()[0]["expected"])

    def test_pairs_and_literal_answers(self):
        groups = defaultdict(list)
        for row in cases():
            groups[row["pair"]].append(row)
        self.assertEqual(len(groups), 20)
        self.assertEqual(len({item[1] for item in _PAIRS}), 20)
        formats = set()
        for name, passage, first, second in _PAIRS:
            with self.subTest(pair=name):
                pair = groups[f"nano24-confirmation-{name}"]
                self.assertEqual(len(pair), 2)
                self.assertNotEqual(first[0], second[0])
                self.assertNotEqual(first[1].casefold(), second[1].casefold())
                frames = set()
                for row, (question, answer) in zip(pair, (first, second)):
                    self.assertEqual(row["expected"], answer)
                    self.assertEqual(answer, " ".join(answer.split()))
                    self.assertTrue(1 <= len(answer.split()) <= 4)
                    span = rf"(?<!\w){re.escape(answer)}(?!\w)"
                    self.assertEqual(re.findall(span, passage), [answer])
                    self.assertNotRegex(question, span)
                    prompt = row["prompt"]
                    self.assertEqual(prompt.count(passage), 1)
                    self.assertEqual(prompt.count(question), 1)
                    frames.add(prompt.replace(question, "{question}"))
                self.assertEqual(len(frames), 1)
                formats.add(frames.pop().replace(passage, "{passage}"))
        self.assertGreater(len(formats), 1)


if __name__ == "__main__":
    unittest.main()
