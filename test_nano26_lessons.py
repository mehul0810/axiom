"""Check the generated training examples independently of the scene definitions."""

from collections import Counter, defaultdict
import re
import unittest

from model.nano26.lessons import training


class ReadingLessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = training()

    def test_deterministic_complete_pairs(self):
        self.assertEqual(self.rows, training())
        self.assertGreaterEqual(len(self.rows), 12_000)
        self.assertEqual(len(self.rows) % 4, 0)
        self.assertEqual(len({p for _, p, _ in self.rows}), len(self.rows))
        bodies = set()
        for i in range(0, len(self.rows), 2):
            (family, left, a), (other, right, b) = self.rows[i:i + 2]
            self.assertEqual(family, other)
            self.assertNotEqual(a, b)
            instruction, body, question = left.split("\n\n")
            second, text, another = right.split("\n\n")
            self.assertEqual((instruction, body), (second, text))
            self.assertNotEqual(question, another)
            self.assertNotIn(body, bodies)
            bodies.add(body)

    def test_unique_word_spans_and_fallback(self):
        for _, prompt, answer in self.rows:
            instruction, text, question = prompt.split("\n\n")
            self.assertIn("unknown", instruction)
            self.assertNotIn("unknown", text)
            self.assertNotRegex(prompt, r"[{}]")
            self.assertEqual(prompt.count("?"), 1)
            self.assertTrue(question.endswith("?"))
            self.assertEqual(answer, " ".join(answer.split()))
            self.assertEqual(prompt.casefold().count(answer.casefold()), 1)
            if answer != "unknown":
                self.assertRegex(text, r"(?<!\w)" + re.escape(answer) + r"(?!\w)")

    def test_same_questions_with_changed_evidence(self):
        for i in range(0, len(self.rows), 4):
            for j in (i, i + 1):
                family, prompt, answer = self.rows[j]
                other, revised, expected = self.rows[j + 2]
                self.assertEqual(family, other)
                self.assertEqual(prompt.split("\n\n")[::2], revised.split("\n\n")[::2])
                if answer == "unknown":
                    self.assertEqual(expected, "unknown")
                else:
                    self.assertNotEqual(expected, "unknown")
                    self.assertNotEqual(answer, expected)

    def test_every_genre_has_missing_and_supported_questions(self):
        counts = Counter(f for f, _, _ in self.rows)
        missing = Counter(f for f, _, a in self.rows if a == "unknown")
        self.assertGreaterEqual(len(counts), 12)
        questions = defaultdict(lambda: defaultdict(set))
        for family, prompt, answer in self.rows:
            questions[family][prompt.split("\n\n")[-1]].add(answer)
        for family in counts:
            self.assertEqual(missing[family] * 6, counts[family])
            shared = [values for values in questions[family].values()
                      if "unknown" in values and len(values) > 2]
            self.assertGreaterEqual(len(shared), 12, family)

    def test_evidence_appears_throughout_each_genre(self):
        positions = defaultdict(Counter)
        for family, prompt, answer in self.rows:
            if answer != "unknown":
                text = prompt.split("\n\n")[1]
                third = 3 * text.index(answer) // len(text)
                positions[family][third] += 1
        for family, counts in positions.items():
            for third in range(3):
                self.assertGreater(counts[third], sum(counts.values()) / 8, family)

    def test_corrected_platform_and_guide_stay_distinct(self):
        # Read just the rendered passage. A car number is a plausible distractor
        # for a platform question when the relevant platform is missing.
        checks = {
            "Which platform number is in the guide?": r"guide still shows platform (\d+)",
            "Which platform number should we use?": r"Use platform (\d+)",
            "What is our car number?": r"seats are in car (\d+)",
        }
        labels = defaultdict(set)
        for _, prompt, answer in self.rows:
            _, text, question = prompt.split("\n\n")
            if question in checks:
                match = re.search(checks[question], text)
                self.assertEqual(answer, match[1] if match else "unknown")
                labels[question].add(bool(match))
        for question in checks:
            self.assertEqual(labels[question], {True, False})

    def test_lost_bag_has_no_alternative_location(self):
        labels = defaultdict(set)
        questions = {"Where did I lose my bag?", "Where did my bag go missing?"}
        for family, prompt, answer in self.rows:
            _, text, question = prompt.split("\n\n")
            if family != "letters" or question not in questions:
                continue
            match = re.search(r"It was in ([^.]+) that I lost my bag\.", text)
            if match:
                self.assertEqual(answer, match[1])
            else:
                self.assertIn("I eventually found my lost bag.", text)
                self.assertNotIn("I lost my bag", text)
                self.assertEqual(answer, "unknown")
            labels[question].add(bool(match))
        for question in questions:
            self.assertEqual(labels[question], {True, False})

    def test_missing_schedule_questions_request_the_exact_unit(self):
        # A bare "When?" can be answered by the day of a broadcast or
        # by "next week" even when the intended time or date is absent.
        contexts = {
            "office_mail": ("next week", "day"),
            "sports": ("next week", "day"),
            "local_news": ("next year", "date"),
            "entertainment": ("radio", "time"),
        }
        checked = Counter()
        for family, prompt, answer in self.rows:
            if family not in contexts or answer != "unknown":
                continue
            context, unit = contexts[family]
            _, text, question = prompt.split("\n\n")
            if context in text.casefold():
                self.assertRegex(question.casefold(), rf"\b{unit}\b")
                checked[family] += 1
        for family in contexts:
            self.assertGreater(checked[family], 0, family)


if __name__ == "__main__":
    unittest.main()
