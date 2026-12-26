"""Integrity checks for the paired model-selection readings."""

import re
import unittest
from collections import Counter

from model.nano26.development import development


class DevelopmentTest(unittest.TestCase):
    def test_pair_structure_and_fresh_results(self):
        rows = development()
        self.assertGreaterEqual(len(rows), 120)
        self.assertEqual(len(rows) % 2, 0)
        self.assertGreaterEqual(len({family for family, _, _ in rows}), 8)
        self.assertEqual(rows, development())
        self.assertIsNot(rows, development())
        for left, right in zip(rows[::2], rows[1::2]):
            self.assertEqual(left[0], right[0])
            self.assertNotEqual(left[1].casefold(), right[1].casefold())
            self.assertNotEqual(left[2].casefold(), right[2].casefold())
            # A missing-answer instruction alone must not distinguish the pair.
            self.assertEqual("unknown" in left[1], "unknown" in right[1])

    def test_exact_answers_and_explicit_missing_cases(self):
        rows = development()
        missing = Counter()
        for index, (family, prompt, answer) in enumerate(rows):
            with self.subTest(row=index):
                self.assertEqual(prompt, " ".join(prompt.split()))
                self.assertNotRegex(prompt, r"[.?!]{2}")
                if answer == "unknown":
                    self.assertRegex(prompt, r"(?i)\b(?:answer|reply|say|use|write) unknown\b")
                    missing[family] += 1
                    continue
                self.assertRegex(answer, r"^\w+(?: \w+){0,3}$")
                self.assertIn(answer, prompt)
                occurrences = re.findall(r"\b" + re.escape(answer) + r"\b", prompt, re.I)
                self.assertEqual(occurrences, [answer])
        self.assertEqual(set(missing), {family for family, _, _ in rows})
        self.assertTrue(0.15 <= sum(missing.values()) / len(rows) <= 0.20)

    def test_unique_prompts_and_no_repeated_twelve_word_windows(self):
        prompts = set()
        windows = set()
        for index, (_, prompt, _) in enumerate(development()):
            words = tuple(re.findall(r"\w+", prompt.casefold()))
            self.assertTrue(words not in prompts, f"duplicate prompt at row {index}")
            prompts.add(words)
            for start in range(len(words) - 11):
                window = words[start : start + 12]
                self.assertTrue(window not in windows, f"repeated passage at row {index}")
                windows.add(window)


if __name__ == "__main__":
    unittest.main()
