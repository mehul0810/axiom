"""Unit checks on fresh examples. No benchmark or development rows are fitted."""

import json
import unittest

from model.nano25.passages import training
from model.nano25.reader import fit, predict


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy
        except ImportError:
            raise unittest.SkipTest("Training the reader requires NumPy")
        cls.params = json.loads(json.dumps(fit(training()), allow_nan=False))

    def test_order_and_source_boundaries(self):
        for prompt, target in (
            ("Question: Who signed the letter? Passage: Nora Gray signed the letter. "
             "Ivan delivered it.", "Nora Gray"),
            ("Who signed the letter? Answer only.\nNora signed the letter. Ivan delivered it.", "Nora"),
            ("The door was green. What colour was the door?", "green"),
            ("Text: The hall opens at 5:30 pm. Question: What time does the hall open?", "5:30 pm"),
            ("Which day did she arrive?\nShe arrived on Friday. Reply with only the exact answer.", "Friday"),
            ("The event was in Pine Grove. Where was the event?", "Pine Grove"),
            ("Text: Drew wrote the report.\nReturn only the author.", "Drew"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(predict(self.params, prompt), target)

    def test_complete_values(self):
        for value in ("-$8,531.90", "£2,500.75", "-15.7%", "₹ 8,100", "25 kg"):
            with self.subTest(value=value):
                prompt = f"Source: The amount was {value}.\nWhat was the amount?"
                self.assertEqual(predict(self.params, prompt), value)

    def test_non_extractive_and_missing(self):
        for prompt in (
            "Leo found a hat. What colour is the hat?",
            "The door was green. Who built it?",
            "Drew has three bags. Write a Python function to count them.",
            "The door was green. What colour was it? Reply in uppercase.",
            "They sell tea for $4. What is the total for three cups?",
            "The trip starts today. Who will drive and when?",
            "Summarize the paragraph. Return only the answer.",
            "Give the answer. Answer only with one word.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(predict(self.params, prompt))

    def test_bound_before_scoring(self):
        for text in ("", "x" * 1537, "Go. " * 350 + "Who left?", None):
            self.assertIsNone(predict({}, text))

    def test_invalid_targets(self):
        with self.assertRaises(ValueError):
            fit([("test", "The jacket was gray. What color was it?", "blue")])


if __name__ == "__main__":
    unittest.main()
