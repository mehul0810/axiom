"""Independent checks for the frozen transfer packet."""

import calendar
import datetime
import itertools
import re
import unittest
from evals.transfer299 import CASES as cases, FALLBACK_KEYS


def family(name):
    return [(question, key) for uid, question, key in cases if uid.startswith(name + "_")]


def orders(question):
    clues = re.findall(r"\b([A-Z]) (?:is|comes|stands|goes|finished|played) (before|after) ([A-Z])\b", question)
    edges = [(a, b) if relation == "before" else (b, a) for a, relation, b in clues]
    labels = set(itertools.chain.from_iterable(edges))
    assert 4 <= len(labels) <= 6
    return ["".join(p) for p in itertools.permutations(labels)
            if all(p.index(a) < p.index(b) for a, b in edges)]


class TransferTest(unittest.TestCase):
    def test_packet(self):
        self.assertIsInstance(cases, tuple)
        self.assertEqual(len(cases), 60)
        self.assertEqual(len({q for _, q, _ in cases}), 60)
        self.assertEqual({uid for uid, _, _ in cases},
                         {f"{name}_{i:02}" for name in
                          ("clock", "elapsed", "ranking", "ordering", "ambiguous", "unrelated")
                          for i in range(1, 11)})
        for uid, _, key in cases:
            self.assertEqual(key is None, uid.startswith(("ambiguous_", "unrelated_")))

    def test_clock(self):
        directions = ["+", "+", "-", "-", "++", "-+", "+", "--", "+", "+-"]
        for (q, key), signs in zip(family("clock"), directions):
            start = datetime.datetime.strptime(re.search(r"\d\d:\d\d", q)[0], "%H:%M")
            amounts = re.findall(r"(\d+) minutes?\b", q)
            self.assertEqual(len(amounts), len(signs))
            for sign, amount in zip(signs, amounts):
                self.assertTrue(1 <= int(amount) <= 99)
                start += datetime.timedelta(minutes=int(sign + amount))
            self.assertEqual(start.strftime("%H:%M"), key)

    def test_elapsed(self):
        for q, key in family("elapsed"):
            prep, *runs, cleanup = map(int, re.findall(r"(\d+) minutes", q))
            self.assertIn(len(runs), (2, 3))
            self.assertEqual(str(max(prep + duration for duration in runs) + cleanup), key)

    def test_ranking(self):
        for q, key in family("ranking"):
            scores = re.findall(r"\b([A-Z]) (?:[a-z]+ )?(\d+)\b", q)
            self.assertTrue(4 <= len(scores) <= 6)
            self.assertEqual(len(scores), len({a for a, _ in scores}))
            self.assertEqual(len(scores), len({n for _, n in scores}))
            self.assertTrue(all(1 <= int(n) <= 99 for _, n in scores))
            reverse = q.index("highest") < q.find("lowest") if "lowest" in q and "highest" in q else "highest" in q
            self.assertEqual("".join(a for a, _ in sorted(scores, key=lambda pair: int(pair[1]), reverse=reverse)), key)

    def test_ordering(self):
        for q, key in family("ordering"):
            self.assertEqual(orders(q), [key])
        for q, _ in family("ambiguous")[-3:]:
            self.assertNotEqual(len(orders(q)), 1)

    def test_fallback(self):
        answers = [6 * 8, calendar.day_name[calendar.THURSDAY + 1], 2 * 100,
                   "children", 20 - 17, "equal", calendar.month_name[12], 6,
                   "receive", 36 // 9]
        self.assertEqual(FALLBACK_KEYS,
                         {f"unrelated_{i:02}": str(a) for i, a in enumerate(answers, 1)})


if __name__ == "__main__":
    unittest.main()
