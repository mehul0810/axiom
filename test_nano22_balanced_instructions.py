"""Read back locally written instruction targets before token selection."""
from collections import Counter
import re
import unittest

from model.nano16.prepare import Exclusions
from model.nano22 import balanced_instructions as lessons
from model.nano22 import instructions as original


class BalancedInstructionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = lessons.training()

    def test_split_uniqueness_and_capacity(self):
        train, dev = original.build()
        self.assertEqual([(k, a) for k, _, a in self.rows[:len(train)]], [(k, a) for k, _, a in train])
        self.assertEqual(Counter(k for k, _, _ in self.rows),
                         {**dict.fromkeys(original.FAMILIES, 450), **dict.fromkeys(lessons.SHORT, 600)})
        for col in (1, 2):
            seen = {original.normal(row[col]) for row in self.rows + dev}
            self.assertEqual(len(seen), len(self.rows) + len(dev))
        tok = original.Tokenizer()
        targets = 0
        for _, q, a in self.rows:
            targets += len(tok.encode(a)) + 1
            self.assertLessEqual(len(tok.encode(q)) + len(tok.encode(a)) + 4, 384)
        self.assertGreater(targets, 50000)

    def test_concise_requests_survive_development_screen_as_intact_pairs(self):
        _, dev = original.build()
        held = Exclusions({original.normal(q) for _, q, _ in dev})
        counts = Counter()
        for pair in zip(self.rows[::2], self.rows[1::2], strict=True):
            if not any(held.matches(text) for _, q, a in pair for text in (q, a)):
                counts[pair[0][0]] += 1
        self.assertEqual(set(counts), set(original.FAMILIES + lessons.SHORT))
        self.assertGreaterEqual(min(counts.values()), 20)

    def test_reject_swapped_answers_and_unsourced_additions(self):
        for (family, q, a), (other, r, b) in zip(self.rows[::2], self.rows[1::2], strict=True):
            self.assertEqual(family, other)
            for prompt, answer, swapped in ((q, a, b), (r, b, a)):
                with self.assertRaises(ValueError):
                    lessons.verify(family, prompt, swapped)
                with self.assertRaises(ValueError):
                    lessons.verify(family, prompt, answer + " The client confirmed.")

    def test_short_pairs_change_one_fact_or_request(self):
        for (family, q, a), (_, r, b) in zip(self.rows[::2], self.rows[1::2], strict=True):
            if family not in lessons.SHORT:
                continue
            self.assertEqual(sum(x != y for x, y in zip(q.split(), r.split(), strict=True)), 1)
            if family == "pickup":
                self.assertIn(f"from {a} to {b}.", q)
            elif family == "request":
                for prompt, answer in ((q, a), (r, b)):
                    who, action = answer.removesuffix("?").split(", could you please ")
                    self.assertTrue(prompt.startswith(f"Ask {who} to {action}."))
                    self.assertTrue(answer.endswith("?"))
            else:
                for prompt, answer in ((q, a), (r, b)):
                    sender, goods = answer.split(" / ")
                    day = re.search(r"For (\w+),", prompt)[1]
                    self.assertIn(f"On {day}, {sender} shipped {goods}.", prompt)

    def test_reject_changed_deadline_and_price(self):
        _, request, message = next(r for r in self.rows if r[0] == "update")
        changed = re.sub(r"by (?:noon|\d+ [ap]m)", "by 8 pm", message)
        with self.assertRaises(ValueError):
            lessons.verify("update", request, changed)
        _, choice, reply = next(r for r in self.rows if r[0] == "choice")
        with self.assertRaises(ValueError):
            lessons.verify("choice", choice, re.sub(r"\$\d+", "$0", reply))
        with self.assertRaises(ValueError):
            lessons.verify("unknown", request, message)
