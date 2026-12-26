"""Integrity and isolated grader controls for the English transfer holdouts."""
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import unseen19, unseen20, unseen21, unseen22, unseen22b, unseen23, unseen24
from evals.unseen25 import cases, comprehension, grade


# These reference solutions are strings for the existing isolated grader only.
_EXPRESSIONS = {
    "minute_hand": ("(15 - ticks) % 60", "(15 + ticks) % 60"),
    "headlines": ("' '.join(line.split()[::-1])", "' '.join(sorted(line.split()))"),
    "backup": ("sorted(set(bids))[1] if len(set(bids)) > 1 else 0",
               "sorted(set(bids))[-2] if len(set(bids)) > 1 else 0"),
    "digits": ("sum(int(c)**2 for c in str(number))", "sum(map(int, str(number)))"),
    "wave": ("''.join(c.upper() if i % 2 else c.lower() for i, c in enumerate(text))",
             "''.join(c.lower() if i % 2 else c.upper() for i, c in enumerate(text))"),
    "replays": ("[len(list(g)) for _, g in groupby(events)]",
                "[k for k, _ in groupby(events)]"),
    "forecast": ("[max(0, t - 5) for t in temps]", "[max(0, 5 - t) for t in temps]"),
    "mirror": ("word + word[::-1]", "word + word[-2::-1]"),
    "sensors": ("[i for i, n in enumerate(values) if n == min(values)]",
                "[i for i, n in enumerate(values) if n == max(values)]"),
    "bookends": ("message.rstrip('!') + ('!' if message.endswith('!') else '')",
                 "message.rstrip('!')"),
}


class Holdout(unittest.TestCase):
    def test_packet(self):
        rows, reading = cases(), comprehension()
        self.assertIs(grade, unseen22.grade)
        self.assertEqual([c["suite"] for c in rows], ["instruction"] * 20 + ["implementation"] * 20)
        self.assertEqual([c["suite"] for c in reading], ["instruction"] * 40)
        self.assertEqual(len({c["id"] for c in rows + reading}), 80)
        self.assertEqual(len({c["pair"] for c in rows + reading}), 40)
        self.assertEqual(rows, cases())
        self.assertEqual(reading, comprehension())
        for i, row in enumerate(rows, 1):
            self.assertEqual(row["id"], f'u25-{row["suite"]}-{i:02d}')
        for i, row in enumerate(reading, 1):
            self.assertEqual(row["id"], f"u25-reading-{i:02d}")

        def prompts(packet):
            return {re.sub(r"\W+", "", c["prompt"].casefold()) for c in packet}

        current = prompts(rows + reading)
        self.assertEqual(len(current), 80)
        for previous in (unseen19, unseen20, unseen21, unseen22, unseen22b, unseen23, unseen24):
            self.assertTrue(current.isdisjoint(prompts(previous.cases())))
        self.assertTrue(current.isdisjoint(prompts(unseen24.comprehension())))
        for packet in (rows, reading):
            for left, right in zip(packet[::2], packet[1::2], strict=True):
                for key in ("pair", "suite", "form", "inputs", "name", "param"):
                    self.assertEqual(left.get(key), right.get(key))
                self.assertNotEqual(left["expected"], right["expected"])
                if left["suite"] == "implementation":
                    self.assertIsNot(left["inputs"], right["inputs"])
                    self.assertEqual(len(set(map(json.dumps, left["inputs"]))), 10)
                    self.assertEqual(len(left["inputs"]), 10)
                    self.assertEqual(len(left["expected"]), 10)
                    self.assertGreaterEqual(sum(a != b for a, b in zip(
                        left["expected"], right["expected"], strict=True)), 4)

    def test_instruction_keys(self):
        answers = [
            '{"large":13,"small":6}', '{"large":5,"small":6}', "yew", "ash", "47631", "47361",
            '["Luz"]', '["Luz","Rex","Ona","Kay"]', str(3 * ((13 + 1) // 2)), str(3 * 13),
            "black", "red", json.dumps([53 % 8, 36 % 8]), json.dumps([53 // 8, 36 // 8]),
            "f4", "b4", str(8 * ((24 - 9) // 5)), str(8 * ((24 + 4) // 5)),
            '{"second":false,"first":true}', '{"second":false,"first":false}',
        ]
        self.check_answers(cases()[:20], answers)

    def test_reading_keys(self):
        answers = [
            "1938", "1892", "June Hart", "Felix Grey", "cast iron", "English oak",
            "Silver Gull", "Rose of Kent", "starling", "squirrel", "flat stone", "small crab",
            "36 meters", "81 meters", "deep purple", "bright yellow", "King Street", "Bond Road",
            "96.2 FM", "95.3 FM", "$2100", "$3400", "Cedar Yard", "Sun Court", "Petra", "Drew",
            "Blake", "Niko", "7.03 m", "6.72 m", "Northbank", "Westport", "Echo Ridge",
            "Moss Lake", "11 April", "8 April", "yellow", "green", "6 liters", "48 liters",
        ]
        rows = comprehension()
        self.check_answers(rows, answers)
        self.assertEqual(len(set(answers)), 40)
        passages = []
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            paragraph, question = left["prompt"].split("\n\n")
            same_paragraph, other_question = right["prompt"].split("\n\n")
            self.assertEqual(paragraph, same_paragraph)
            self.assertNotEqual(question, other_question)
            passages.append(paragraph)
            for task in (left, right):
                self.assertEqual(task["form"], "literal")
                answer = task["expected"]
                self.assertIn(len(answer.split()), range(1, 5))
                self.assertEqual(paragraph.count(answer), 1)
                self.assertNotIn(answer, task["prompt"].split("\n\n")[1])
                if answer.swapcase() != answer:
                    self.assertFalse(grade(task, answer.swapcase()))
        self.assertEqual(len(set(passages)), 20)

    def check_answers(self, rows, answers):
        for i, (row, answer) in enumerate(zip(rows, answers, strict=True)):
            with self.subTest(task=row["id"]):
                self.assertTrue(grade(row, answer))
                for invalid in (None, "", answer + " extra", answers[i ^ 1]):
                    self.assertFalse(grade(row, invalid))

    def test_python_grader(self):
        rows = cases()[20:]
        for i, row in enumerate(rows):
            with self.subTest(task=row["id"]):
                expr = _EXPRESSIONS[row["name"]][i % 2]
                setup = "    from itertools import groupby\n" if row["name"] == "replays" else ""
                answer = f'def {row["name"]}({row["param"]}):\n{setup}    return {expr}'
                self.assertTrue(grade(row, answer))
                self.assertFalse(grade(rows[i ^ 1], answer))


if __name__ == "__main__":
    unittest.main()
