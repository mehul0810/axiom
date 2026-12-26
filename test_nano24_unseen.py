"""Integrity and isolated grader controls for the two Nano 2.4 holdouts."""
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import unseen19, unseen22, unseen23
from evals.unseen24 import cases, comprehension, grade


# Run these independently written reference answers only via the isolated grader.
_EXPRESSIONS = {
    "billable": ("(minutes + 14) // 15", "minutes // 15"),
    "monogram": ("''.join(w[-1].upper() for w in name.split())",
                 "''.join(w[0].upper() for w in name.split())"),
    "playoffs": ("[max(scores[i:i+2]) for i in range(0, len(scores), 2)]",
                 "[min(scores[i:i+2]) for i in range(0, len(scores), 2)]"),
    "status_count": ("sum(s.strip().upper() == 'OK' for s in line.split(','))",
                     "sum(s.strip() == 'OK' for s in line.split(','))"),
    "relative": ("[h - min(heights) for h in heights]", "[h - max(heights) for h in heights]"),
    "separator": ("label.replace('-', ':', 1)", "label.replace('-', ':')"),
    "weekend": ("min((a+b for a,b in zip(sales, sales[1:])), default=0)",
                "max((a+b for a,b in zip(sales, sales[1:])), default=0)"),
    "bin_label": ("code.ljust(4, '0')", "code.rjust(4, '0')"),
    "quality": ("[x for x in readings if x < 3 or x > 7]", "[x for x in readings if 3 <= x <= 7]"),
    "motifs": ("sum(text.startswith('AA', i) for i in range(len(text)))", "text.count('AA')"),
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

        def prompts(packet):
            return {re.sub(r"\W+", "", c["prompt"].casefold()) for c in packet}

        current = prompts(rows + reading)
        self.assertEqual(len(current), 80)
        for previous in (unseen19, unseen22, unseen23):
            self.assertTrue(current.isdisjoint(prompts(previous.cases())))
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
            "sol", "priya", '{"bowls":4,"mugs":0}', '{"bowls":0,"mugs":3}',
            "20:25", "19:05", '["Jo","Mel"]', '["Kai","Tess"]',
            str(5 * (8 - 2)), str(5 * 2), "Ian", "Omar", "TX/23/06", "TX/06/23",
            '{"B":true,"A":true}', '{"B":true,"A":false}', str(30 // 5 * 2),
            str(30 + 30 // 5 * 2), '["Ada"]', '["Dale"]',
        ]
        self.check_answers(cases()[:20], answers)

    def test_reading_keys(self):
        answers = [
            "clarinet", "cello", "Pier 12", "Pier 7", "Dev", "Rina", "11 cm", "14 cm",
            "BQ-729", "BQ-792", "toasted almonds", "diced apples", "11:00", "08:30",
            "Willow Park", "Railway Museum", "lighthouse", "sailboat", "Miller Falls",
            "Eagle Point", "16", "27", "12 May", "3 May", "bell", "rear rack", "$4",
            "$5", "navy blue", "dark green", "Approved Project Costs", "Team Decisions",
            "Turin", "Venice", "Venus", "Saturn", "320 g", "840 g", "A Map of Winter",
            "The Clockmaker",
        ]
        rows = comprehension()
        self.check_answers(rows, answers)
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
                answer = f'def {row["name"]}({row["param"]}):\n    return {expr}'
                self.assertTrue(grade(row, answer))
                self.assertFalse(grade(rows[i ^ 1], answer))


if __name__ == "__main__":
    unittest.main()
