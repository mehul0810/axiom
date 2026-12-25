"""Check the visible questions using independent solutions."""

from collections import Counter
from datetime import datetime, timedelta
from itertools import permutations
import re
import unittest

if __package__:
    from .audit297 import rows
else:
    from audit297 import rows


class TestAudit297(unittest.TestCase):
    def test_packet(self):
        packet = rows()
        self.assertEqual(packet, rows())
        self.assertEqual(Counter(r["family"] for r in packet),
                         dict(audit_clock=50, audit_parallel=50, audit_scores=50, audit_precedence=50))
        self.assertEqual(len({r["prompt"] for r in packet}), 200)
        for r in packet:
            self.assertEqual(set(r), {"prompt", "answer", "family"})
            self.assertTrue(all(isinstance(v, str) and v for v in r.values()))
            plain = re.sub(r"\d\d:\d\d", "", r["prompt"])
            for token in re.findall(r"\d+", plain):
                self.assertTrue(1 <= int(token) <= 99)
            if r["family"] in ("audit_clock", "audit_parallel"):
                self.assertFalse(re.findall(r"\b[A-Z]\b", plain))

    def test_answers(self):
        for r in rows():
            with self.subTest(prompt=r["prompt"]):
                expected = getattr(self, r["family"])(r["prompt"])
                self.assertEqual(r["answer"], expected)

    def audit_clock(self, text):
        self.assertTrue(text.endswith("only HH:MM."))
        start, = re.findall(r"\d\d:\d\d", text)
        time = datetime.strptime(start, "%H:%M")
        steps = [s for s in text.split(".") if "minutes" in s]
        self.assertIn(len(steps), (1, 2))
        for step in steps:
            minutes, = re.findall(r"(\d+) minutes", step)
            positive = bool(re.search(r"Advance|forward|Add", step))
            negative = bool(re.search(r"back|Subtract", step))
            self.assertNotEqual(positive, negative)
            time += timedelta(minutes=int(minutes) * (1 if positive else -1))
        return time.strftime("%H:%M")

    def audit_parallel(self, text):
        self.assertTrue(text.endswith("only the integer."))
        setup, jobs, cleanup, _ = text.split(".", 3)
        self.assertRegex(jobs, "together|same start time|simultaneously|same time")
        self.assertRegex(cleanup, "all finish|last job ends|everything finishes")
        start, = map(int, re.findall(r"(\d+) minutes", setup))
        end, = map(int, re.findall(r"(\d+) minutes", cleanup))
        finishes = [start + int(d) for d in re.findall(r"takes (\d+) minutes", jobs)]
        self.assertIn(len(finishes), (2, 3))
        elapsed = sorted(finishes)[-1] + end
        self.assertLessEqual(elapsed, 99)
        return str(elapsed)

    def audit_scores(self, text):
        self.assertTrue(text.endswith("only the concatenated labels."))
        labels = re.findall(r"\b[A-Z]\b", text)
        values = list(map(int, re.findall(r"\d+", text)))
        self.assertIn(len(labels), (4, 5, 6))
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len(values), len(labels))
        self.assertEqual(len(set(values)), len(values))
        self.assertNotEqual("highest to lowest" in text, "lowest to highest" in text)
        ordered = sorted(zip(values, labels))
        if "highest to lowest" in text:
            ordered.reverse()
        return "".join(label for _, label in ordered)

    def audit_precedence(self, text):
        self.assertTrue(text.endswith("only the concatenated labels."))
        labels = set(re.findall(r"\b[A-Z]\b", text))
        self.assertIn(len(labels), (4, 5, 6))
        constraints = re.findall(r"\b([A-Z]) \w+ (before|after) ([A-Z])\.", text)
        self.assertEqual(len(constraints), len(labels) - 1)
        valid = [p for p in permutations(labels)
                 if all((p.index(a) < p.index(b)) == (word == "before")
                        for a, word, b in constraints)]
        self.assertEqual(len(valid), 1)
        return "".join(valid[0])


if __name__ == "__main__":
    unittest.main()
