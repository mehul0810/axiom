"""Validate the independent reading packet with the standard library alone."""

import runpy
import unittest
from pathlib import Path


PACKET = Path(__file__).with_name("evals") / "nano25_confirmation.py"
cases = runpy.run_path(str(PACKET))["cases"]


class ConfirmationPacketTests(unittest.TestCase):
    def test_record_contract(self):
        rows = cases()
        self.assertEqual(
            [row["id"] for row in rows],
            [f"confirm25-{n:02d}" for n in range(1, 41)],
        )
        for row in rows:
            with self.subTest(case=row["id"]):
                self.assertEqual(
                    set(row), {"id", "suite", "pair", "form", "prompt", "expected"}
                )
                self.assertEqual(row["suite"], "instruction")
                self.assertEqual(row["form"], "literal")
                self.assertRegex(row["pair"], r"^[a-z]+(?:-[a-z]+)*$")

    def test_independent_literal_questions(self):
        pairs = set()
        passages = set()
        questions = set()
        rows = cases()
        for first, second in zip(rows[::2], rows[1::2]):
            with self.subTest(pair=first["pair"]):
                self.assertEqual(first["pair"], second["pair"])
                self.assertNotIn(first["pair"], pairs)
                pairs.add(first["pair"])
                self.assertNotEqual(first["expected"], second["expected"])
                sources = set()
                for row in (first, second):
                    parts = row["prompt"].split("\n\n")
                    self.assertEqual(len(parts), 2)
                    self.assertEqual(row["prompt"].count("?"), 1)
                    question, passage = sorted(parts, key=lambda p: not p.endswith("?"))
                    self.assertTrue(question.endswith("?"))
                    self.assertNotIn(question, questions)
                    questions.add(question)
                    sources.add(passage)
                    answer = row["expected"]
                    self.assertTrue(answer.strip())
                    self.assertEqual(answer, answer.strip())
                    self.assertEqual(passage.count(answer), 1)
                    self.assertEqual(passage.casefold().count(answer.casefold()), 1)
                    self.assertNotIn(answer.casefold(), question.casefold())
                self.assertEqual(len(sources), 1)
                self.assertTrue(passages.isdisjoint(sources))
                passages.update(sources)
        self.assertEqual(len(passages), 20)
        self.assertEqual(len(questions), 40)

    def test_calls_are_independent(self):
        original = cases()
        copy = cases()
        self.assertEqual(original, copy)
        copy[0]["expected"] = ""
        self.assertTrue(original[0]["expected"])
        self.assertEqual(original, cases())


if __name__ == "__main__":
    unittest.main()
