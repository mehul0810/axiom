"""CPU-only checks for the structured record curriculum."""
from collections import Counter
import re
import unittest

from model.nano24 import records


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = records.training()
        cls.dev = records.development()

    def test_stable_unique_and_disjoint(self):
        self.assertEqual(self.train, records.training())
        self.assertEqual(self.dev, records.development())
        self.assertEqual((len(self.train), len(self.dev)), (5000, 250))
        self.assertEqual(len({q for _, q, _ in self.train + self.dev}), 5250)
        for index in (0, 2):
            self.assertTrue({r[index] for r in self.train}.isdisjoint(r[index] for r in self.dev))
        # Include keys and unused distractors, beyond just the answers.
        pools = [set() for _ in range(2)]
        for sides in records._VALUES.values():
            for values, pool in zip(sides, pools):
                pool.update(values.split("|") if "|" in values else values.split())
        self.assertTrue(pools[0].isdisjoint(pools[1]))
        self.assertEqual(sorted(Counter(f for f, _, _ in self.train).values()), [500] * 10)
        self.assertEqual(len({f for f, _, _ in self.dev}), 3)

    def test_every_pair_contains_both_values_and_rejects_swaps(self):
        for data in self.train, self.dev:
            for (f, q, a), (g, p, b) in zip(data[::2], data[1::2]):
                self.assertEqual(f, g)
                self.assertNotEqual(q, p)
                self.assertNotEqual(a, b)
                for prompt, right, wrong in ((q, a, b), (p, b, a)):
                    for value in (right, wrong):
                        self.assertEqual(prompt.casefold().count(value.casefold()), 1)
                        self.assertRegex(prompt, rf"(?<!\w){re.escape(value)}(?!\w)")
                        self.assertIn(len(value.split()), range(1, 5))
                    records.verify(f, prompt, right)
                    with self.assertRaises(ValueError):
                        records.verify(f, prompt, wrong)

    def test_fresh_table_and_edits_change_answer(self):
        table = ("Status,Ticket,Owner\n"
                 "open,C358,Ari Wells\n"
                 "closed,C120,Ben Shaw\n"
                 "pending,C751,Kim Jones\n")
        query = "Who owns ticket C120?"
        records.verify("csv", table + query, "Ben Shaw")
        for changed, answer in [
            (table.replace("C120", "C999").replace("C358", "C120") + query, "Ari Wells"),
            (table + query.replace("C120", "C751"), "Kim Jones"),
            (table + "What is the status of ticket C120?", "closed"),
            (table.replace("Status,Ticket,Owner", "Owner,Ticket,Status") + query, "closed"),
        ]:
            records.verify("csv", changed, answer)
            with self.assertRaises(ValueError):
                records.verify("csv", changed, "Ben Shaw")

    def test_ambiguous_or_incomplete_data_fails_closed(self):
        text = ("Who is paired with Mae?\nVolunteer shifts\n"
                "* Sue - Task: fold maps; Partner: Jonah\n"
                "* Mae - Partner: Ali; Task: pack lunch\n"
                "* Liz - Task: file notes; Partner: Mark")
        records.verify("bullets", text, "Ali")
        for broken in (
            text.replace("Sue", "Mae"), text.replace("Mark", "Ali"),
            text.replace("pack lunch", ""), text.replace("Task: pack", "Partner: pack"),
            text.replace("Mae?", "Mae or Liz?"), text.replace("Mae?", "Jan?"),
            text.replace("paired", "traveling"), text.rsplit("\n", 1)[0],
        ):
            with self.assertRaises(ValueError, msg=broken):
                records.verify("bullets", broken, "Ali")


if __name__ == "__main__":
    unittest.main()
