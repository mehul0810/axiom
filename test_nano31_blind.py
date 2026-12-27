"""Validate the fresh reading packet without using weights or private files."""
from collections import Counter
import unittest

from evals import nano31_blind, reading_cases as reading


class BlindReading(unittest.TestCase):
    def test_contrasts_and_hidden_answers(self):
        pairs = nano31_blind.pairs()
        self.assertEqual(len(pairs), 40)
        self.assertEqual(pairs, nano31_blind.pairs())
        for index, entry in enumerate(pairs):
            with self.subTest(pair=index + 1):
                first, second = reading.pair(entry)
                self.assertNotEqual(first["expected"], second["expected"])
                self.assertEqual(first["choices"], second["choices"])
                self.assertEqual(first["change"] == "facts", first["control"] == second["control"])
                self.assertEqual(first["change"] == "facts", first["position"] == second["position"])
                for row in (first, second):
                    self.assertNotRegex(row["prompt"], r"[\[\]]")
                    self.assertTrue(row["prompt"].endswith(reading.INSTRUCTION + "\nAnswer:"))

    def test_balance_and_unique_content(self):
        rows = [row for entry in nano31_blind.pairs() for row in reading.pair(entry)]
        self.assertEqual(len({reading.normal(r["prompt"]) for r in rows}), 80)
        self.assertEqual(len({reading.normal(r["passage"]) for r in rows}), 60)
        self.assertEqual(len({reading.normal(r["control"]) for r in rows}), 60)
        self.assertEqual(len({reading.normal(r["expected"]) for r in rows}), 80)
        self.assertEqual(len({w.casefold() for r in rows for w in r["choices"]}), 160)
        for skill in reading.SKILLS:
            group = [r for r in rows if r["skill"] == skill]
            self.assertEqual(Counter(r["position"] for r in group), {pos: 5 for pos in range(4)})
            self.assertEqual(Counter(r["change"] for r in group), {"facts": 10, "question": 10})
        for change in ("facts", "question"):
            self.assertEqual(Counter(r["position"] for r in rows if r["change"] == change),
                             {pos: 10 for pos in range(4)})
