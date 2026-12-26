"""Integrity checks for the paired transfer questions, without model inference."""

import unittest
from string import punctuation

from evals.transfer29 import cases


def _words(text):
    return " ".join(word.strip(punctuation) for word in text.split())


class Transfer29Tests(unittest.TestCase):
    def test_pairing_and_literal_answers(self):
        rows = cases()
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({row["id"] for row in rows}), 80)
        self.assertEqual(len({row["pair"] for row in rows}), 40)
        passages = set()
        for index in range(0, len(rows), 2):
            first, second = rows[index:index + 2]
            with self.subTest(pair=first["pair"]):
                self.assertTrue(first["pair"].startswith("x29-p"))
                self.assertEqual(first["pair"], second["pair"])
                self.assertNotEqual(first["expected"].casefold(), second["expected"].casefold())
                passage = first["prompt"].splitlines()[0]
                self.assertTrue(passage.strip())
                self.assertNotIn(passage, passages)
                passages.add(passage)
                questions = set()
                for row in (first, second):
                    self.assertTrue(row["id"].startswith("x29-"))
                    self.assertEqual(row["suite"], "instruction")
                    self.assertEqual(row["task"], "language")
                    self.assertEqual(row["form"], "literal")
                    text, separator, question, instruction = row["prompt"].splitlines()
                    self.assertEqual(text, passage)
                    self.assertEqual(separator, "")
                    self.assertIn("?", question)
                    self.assertNotIn(question, questions)
                    questions.add(question)
                    self.assertEqual(
                        instruction,
                        "Reply with only the exact word or phrase from the passage.",
                    )
                    answer = row["expected"]
                    self.assertTrue(1 <= len(answer.split()) <= 3)
                    self.assertEqual(answer, _words(answer))
                    self.assertIn(answer, text)
                    self.assertIn(f" {answer} ", f" {_words(text)} ")
                    self.assertNotIn(f" {answer.casefold()} ", f" {_words(question).casefold()} ")

    def test_calls_return_independent_records(self):
        rows = cases()
        self.assertEqual(rows, cases())
        rows[0]["expected"] = ""
        self.assertTrue(cases()[0]["expected"])


if __name__ == "__main__":
    unittest.main()
