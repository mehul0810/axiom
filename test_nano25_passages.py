"""Training-data invariants. No model, tokenizer or evaluation fixtures required."""

from collections import Counter, defaultdict
import random
import re
import unittest
from unittest.mock import patch

from model.nano25 import passages


class PassageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = passages.training()
        cls.pairs = list(zip(cls.rows[::2], cls.rows[1::2]))

    def test_reproducible_balanced_and_unique(self):
        state = random.getstate()
        self.assertEqual(self.rows, passages.training())
        self.assertEqual(state, random.getstate())
        self.assertEqual(len(self.rows), 4032)
        self.assertEqual(len({row[1] for row in self.rows}), len(self.rows))
        self.assertEqual(Counter(row[0] for row in self.rows), {
            "work_email": 672, "household_note": 672, "library_notice": 672,
            "event_logistics": 672, "classroom_announcement": 672, "repair_ticket": 672,
        })
        texts = [first[1].split("\n\n")[1] for first, _ in self.pairs]
        self.assertEqual(len(set(texts)), len(texts))

    def test_same_source_different_questions_and_targets(self):
        for (genre, left, a), (other, right, b) in self.pairs:
            self.assertEqual(genre, other)
            self.assertEqual(left.rsplit("\n\n", 1)[0], right.rsplit("\n\n", 1)[0])
            self.assertNotEqual(left, right)
            self.assertNotEqual(a, b)

    def test_whole_token_spans_or_missing_details(self):
        answers = defaultdict(set)
        missing = Counter()
        for genre, prompt, answer in self.rows:
            instruction, text, question = prompt.split("\n\n")
            self.assertLess(len(prompt.split()), 130)
            self.assertNotRegex(prompt, r"[{}]|\b(?:a orange|the the|a a)\b")
            self.assertEqual(prompt.count("?"), 1)
            self.assertTrue(question.endswith("?"))
            self.assertNotIn(answer, question)
            answers[question].add(answer)
            if answer == "unknown":
                self.assertIn("unknown", instruction)
                self.assertNotIn(answer, text)
                missing[genre] += 1
            else:
                self.assertEqual(text.count(answer), 1)
                self.assertRegex(text, r"(?<!\w)" + re.escape(answer) + r"(?!\w)")
                self.assertEqual(answer.split(), answer.split(" "))
        self.assertEqual(len(missing), 6)
        self.assertEqual(set(missing.values()), {14})
        for question, targets in answers.items():
            if "unknown" in targets:
                self.assertGreater(len(targets), 2, question)

    def test_review_samples_cover_each_template_and_roles_change(self):
        def by_question(pair):
            return {prompt.rsplit("\n\n", 1)[1]: answer for _, prompt, answer in pair}

        samples = passages.samples()
        self.assertEqual(len(samples), 48)
        self.assertEqual(samples, self.pairs[::42])
        for index, sample in enumerate(samples):
            variants = self.pairs[index * 42:(index + 1) * 42]
            targets = {row[2] for pair in variants for row in pair}
            self.assertGreaterEqual(len(targets), 6, sample)
            for original, swapped in zip(variants[::2], variants[1::2]):
                self.assertNotEqual(by_question(original), by_question(swapped))
        # The same two times exchange their meanings in the calendar update.
        original, swapped = self.pairs[5 * 42:5 * 42 + 2]
        before, after = by_question(original), by_question(swapped)
        self.assertEqual(before.keys(), after.keys())
        self.assertEqual(set(before.values()), set(after.values()))
        self.assertTrue(all(before[q] != after[q] for q in before))

    def test_reject_incomplete_ambiguous_and_duplicate_examples(self):
        fields = {"first": "Ann", "second": "Jo"}
        first, second = ("Who called?", "first"), ("Who replied?", "second")
        for text in ("Anna called Jo.", "Ann called Jo. Ann left.", "Jo replied."):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "answer span"):
                passages._pair("test", passages._Passage(text, first, second), fields, "Copy.", False)
        with self.assertRaisesRegex(ValueError, "missing detail"):
            passages._pair("test", passages._Passage("Ann called Jo.", first, second),
                           fields, "Say unknown if absent.", True)
        duplicate = passages._Passage("{name} called {name2}.",
                                       ("Who called?", "name"), ("Who called?", "name2"))
        with patch.object(passages, "_GENRES", {"test": [duplicate]}):
            with self.assertRaisesRegex(ValueError, "Duplicate reading prompt"):
                passages.training()


if __name__ == "__main__":
    unittest.main()
