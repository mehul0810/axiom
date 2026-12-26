"""Checks for the paired narrative curriculum, independent of model weights."""
from collections import Counter
import re
import unittest

from model.nano24 import stories


class StoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = stories.training()
        cls.held = stories.development()

    def test_deterministic_disjoint_splits(self):
        self.assertEqual(self.train, stories.training())
        self.assertEqual(self.held, stories.development())
        self.assertEqual(len(self.train), 9984)
        self.assertEqual(len(self.held), 416)
        self.assertEqual(len({q for _, q, _ in self.train + self.held}), 10400)
        self.assertEqual(set(k for k, _, _ in self.train), set(k for k, _, _ in self.held))
        self.assertEqual(len(set(k for k, _, _ in self.train)), 16)
        self.assertEqual({len(a.split()) for _, _, a in self.train}, {1, 2, 3, 4})
        for records in (stories._RECORDS, stories._ROLES):
            for x, y, train, held in records.values():
                for pool in (x, y):
                    self.assertTrue(set(pool[0]).isdisjoint(pool[1]))
                for given, unseen in zip(train, held):
                    self.assertTrue(set(given.split("|")).isdisjoint(unseen.split("|")))
        self.assertTrue({a for _, _, a in self.train}.isdisjoint(a for _, _, a in self.held))

    def test_same_evidence_changed_request_and_swapped_labels(self):
        for rows in (self.train, self.held):
            for first, second in zip(rows[::2], rows[1::2]):
                family, prompt, answer = first
                other, changed, wrong = second
                self.assertEqual(family, other)
                self.assertNotEqual(prompt, changed)
                self.assertNotEqual(answer, wrong)
                self.assertEqual(re.sub(r"[^.?]+\?", "?", prompt), re.sub(r"[^.?]+\?", "?", changed))
                for (_, q, a), distractor in ((first, wrong), (second, answer)):
                    self.assertEqual(q.count(a), 1)
                    self.assertRegex(q, r"(?<!\w)" + re.escape(a) + r"(?!\w)")
                    self.assertIn(distractor, q)
                    stories.verify(family, q, a)
                    with self.assertRaises(ValueError):
                        stories.verify(family, q, distractor)

    def test_distractors_in_other_records(self):
        for family, q, a in self.train + self.held:
            x, y, *_ = (stories._RECORDS | stories._ROLES)[family]
            pool = x if a in x[0] + x[1] else y
            for candidate in stories._entities(pool).findall(q):
                if candidate != a:
                    with self.assertRaises(ValueError):
                        stories.verify(family, q, candidate)

    def test_record_order_and_question_placement(self):
        for family in stories._RECORDS | stories._ROLES:
            variants = Counter()
            for kind, q, a in self.train:
                if kind == family:
                    variants[q.index("?") < q.index(a)] += 1
            self.assertGreater(min(variants[True], variants[False]), 100)

    def test_oracle_reacts_to_role_and_evidence_edits(self):
        text = "Lars returned the set of keys and bought the steel fork."
        question = " What did Lars buy?"
        stories.verify("exchange", text + question, "steel fork")
        switched = "Lars bought the set of keys after returning the steel fork."
        stories.verify("exchange", switched + question, "set of keys")
        with self.assertRaises(ValueError):
            stories.verify("exchange", switched + question, "steel fork")
        with self.assertRaises(ValueError):
            stories.verify("exchange", text + question, "fork")
        with self.assertRaises(ValueError):
            stories.verify("exchange", text + " What did Lars do?", "steel fork")
        with self.assertRaises(ValueError):
            stories.verify("exchange", text + " Lars bought the compass after returning the ring." + question,
                           "steel fork")
        with self.assertRaises(ValueError):
            stories.verify("unknown", text + question, "steel fork")


if __name__ == "__main__":
    unittest.main()
