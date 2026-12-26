"""Check the development set without loading a model or any other split."""

from collections import Counter
import unittest

from model.nano25.development import development


class DevelopmentTests(unittest.TestCase):
    def test_consecutive_pairs(self):
        rows = development()
        self.assertEqual(rows, development())
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({prompt for _, prompt, _ in rows}), 60)
        passages = set()
        for i in range(0, len(rows), 2):
            family, prompt, answer = rows[i]
            other_family, other_prompt, other_answer = rows[i + 1]
            passage, request = prompt.split("\n")
            other_passage, other_request = other_prompt.split("\n")
            with self.subTest(pair=i // 2):
                self.assertEqual(family, other_family)
                self.assertEqual(passage, other_passage)
                self.assertNotIn(passage, passages)
                self.assertNotEqual(request, other_request)
                self.assertNotEqual(answer, other_answer)
            passages.add(passage)

    def test_exact_answers_and_missing_facts(self):
        missing = Counter()
        families = set()
        for family, prompt, answer in development():
            passage, request = prompt.split("\n")
            families.add(family)
            with self.subTest(request=request):
                self.assertTrue(request.endswith("Copy only the exact answer or reply unknown if missing."))
                self.assertTrue(answer.strip())
                self.assertEqual(answer, answer.strip())
                if answer == "unknown":
                    missing[family] += 1
                    self.assertNotIn(answer, passage.casefold())
                else:
                    self.assertEqual(passage.count(answer), 1)
                    self.assertEqual(prompt.casefold().count(answer.casefold()), 1)
        self.assertEqual(families, {"cafe", "playbill", "classified", "review"})
        self.assertEqual(missing, {family: 2 for family in families})


if __name__ == "__main__":
    unittest.main()
