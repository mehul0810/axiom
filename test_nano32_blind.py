"""Validate the 3.2 holdout independently of any model, cache or training data."""

from collections import Counter
import re
import unittest

from evals import nano32_blind, reading_cases


class BlindReadingTests(unittest.TestCase):
    def test_pairs_and_controls(self):
        entries = nano32_blind.pairs()
        rows = nano32_blind.rows()
        self.assertEqual(len(entries), 40)
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({row["passage"] for row in rows}), 60)
        self.assertEqual(len({row["prompt"] for row in rows}), 80)
        self.assertEqual(len({row["control"] for row in rows}), 60)
        for index, entry in enumerate(entries):
            left, right = rows[index * 2:index * 2 + 2]
            self.assertEqual(left["style"], right["style"])
            self.assertEqual(left["control"] == right["control"], left["change"] == "facts")
            for row, source, question in zip((left, right), reading_cases.pair(entry),
                                             (entry[2], entry[5]), strict=True):
                for key in source.keys() - {"prompt", "control"}:
                    self.assertEqual(row[key], source[key])
                prompt, passage = row["prompt"], row["passage"]
                self.assertEqual(prompt.count(question), 1)
                self.assertEqual(prompt.count(passage), 1)
                self.assertEqual(row["control"], prompt.replace(passage, ""))
                self.assertEqual(prompt.index(question) < prompt.index(passage),
                                 row["style"] == "question_first")
                self.assertNotIn(reading_cases.INSTRUCTION, prompt)
                self.assertFalse(prompt.rstrip().endswith("Answer:"))
                for candidate in row["choices"]:
                    self.assertIsNone(re.search(r"\b" + candidate + r"\b", row["control"], re.I))

    def test_balance(self):
        rows = nano32_blind.rows()
        for key, values in (("skill", reading_cases.SKILLS),
                            ("style", ("question_first", "passage_first")),
                            ("change", ("question", "facts"))):
            self.assertEqual({r[key] for r in rows}, set(values))
            for value in values:
                subset = [r for r in rows if r[key] == value]
                self.assertEqual(Counter(r["position"] for r in subset),
                                 {i: 20 // len(values) for i in range(4)})
                if key != "skill":
                    self.assertEqual(Counter(r["skill"] for r in subset),
                                     {skill: 10 for skill in reading_cases.SKILLS})
                if key == "style":
                    self.assertEqual(Counter(r["change"] for r in subset),
                                     {"facts": 20, "question": 20})


if __name__ == "__main__":
    unittest.main()
