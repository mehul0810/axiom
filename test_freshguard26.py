"""Check the public rows using the rendered questions, independent of author tables."""

import re
import runpy
import unittest
from collections import Counter
from pathlib import Path

cases = runpy.run_path(str(Path(__file__).parent / "evals" / "freshguard26.py"))["cases"]


# Locate the source evidence for each answer. None denotes an unstated fact.
_EVIDENCE = (
    (r"meet in the ([^.]+)", r"Starting in (\w+)"),
    (r"used a (.+?) to bail", r"A (\w+) watched"),
    (r"(\w+) beat Dorset", r"title to (\w+)"),
    (r"gate on (.+?) this", None),
    (r"accepted (\w+) in place", r"Until (\d+)"),
    (r"The (.+?) took first", r"chose the (.+?) for its looks"),
    (r"belongs to (\w+)", r"Mine is (\w+)"),
    (r"coach to (\w+)", r"board at bay (\d+)"),
    (None, r"wrote (\w+) on"),
    (r"sign read ([A-Z ]+),", r"the (\w+) arrows"),
    (r"means a (\w+)", r"page (\d+)"),
    (r"signature, ([^,]+)", r"date, (\d+)"),
    (r"It was a (\w+)", r"dragging a (\w+)"),
    (r"the (\w+) wheel", r"replace the (\w+)"),
    (None, r"watching my (\w+)"),
    (r"On (\w+) the cook", r"captain bought (\w+)"),
    (r"down to the (\w+)", r"At (\w+) every tent"),
    (r"lined with (\w+)", None),
    (r"reeds at (\d+:\d+)", r"ashore with a (\w+)"),
    (r"approved a (.+?) by", r"named (.+?) as"),
    (None, r"carried (\w+) in"),
    (r"A (\w+) earned", r"offered a (\w+)"),
    (r"named (\w+) began", r"with a (\w+) crowing"),
    (r"right at the (\w+)", r"The (\w+) door"),
    (r"and (.+?) plays the guard", r"performance, (.+?) plays the queen"),
    (r"Born in (\w+)", r"Oslo in (\d+)"),
    (r"receipts in the (\w+)", None),
    (r"The (\w+) is the exception", r"Its floor is (\w+)"),
    (r"sister (\w+) played", r"the (\w+) solo"),
    (r"bakery in (\w+)", r"took (\w+) bakers"),
    (r"fishes a (\w+)", r"this game ([^.]+)"),
    (r"the (\w+) was worse", r"My (\w+) boot"),
    (r"marked (\w+)", r"intact (\w+) hammer"),
    (r"win to car (\d+)", None),
    (r"followed by (\w+)", r"expected (\w+)"),
    (r"(\d+) bicycles before", r"(\d+) after lunch"),
    (r"pet was a (\w+)", r"dog called (\w+)"),
    (None, r"Ask for (\w+)"),
    (r"pipe in (\d+)", r"flood of (\d+)"),
    (r"piano to the ([^.]+)", r"neighbour (\w+)"),
)

# Match the omitted attribute to the question, not just the number of unknowns.
_OMISSIONS = {
    (4, 1): "time",
    (9, 0): "cost",
    (15, 0): "born",
    (18, 1): "owner",
    (21, 0): "station",
    (27, 1): "postal code",
    (34, 1): "seconds",
    (38, 0): "asking",
}

# Recover a known quantity from the answer and the numbers in the problem.
_BALANCES = (
    lambda answer, per, trays, sold: answer + sold == trays * per,
    lambda answer, bought, bad, pages: pages * answer + bad == bought,
    lambda answer, bikes, wheels, trikes, extra: answer - wheels * bikes == trikes * extra,
    lambda answer, rows, seats, crew, sold: crew + sold + answer == seats * rows,
    lambda answer, laps, length, home: answer - home == length * laps,
    lambda answer, pies, per, owned: owned + answer == pies * per,
    lambda answer, boxes, per, added, tables: tables * answer - added == boxes * per,
    lambda answer, total, morning, days, evening: total - answer == morning * days + evening,
    lambda answer, adults: answer - adults == adults * 2,
    lambda answer, adults, full, kids, reduced: answer - adults * full == kids * reduced,
    lambda answer, jars, weight, empty: jars * (answer + empty) == weight,
    lambda answer, cards, traded: 2 * (answer + traded) == cards,
    lambda answer, length, width, gate: gate + answer == length + width + length + width,
    lambda answer, boxes, per, broken, bowls: bowls * answer + broken == per * boxes,
    lambda answer, first, pause, second: answer - pause == first + second,
    lambda answer, count, price, pen, bill: bill - answer == count * price + pen,
    lambda answer, red, green, folders: answer - red * folders == green * folders,
    lambda answer, players, spent, left: answer - spent * players == players * left,
    lambda answer, rate, first, idle, last: answer + idle * rate == (first + idle + last) * rate,
    lambda answer, age, gap, years: answer - years - gap == age,
)


class FreshGuard26Tests(unittest.TestCase):
    def test_schema_and_order(self):
        rows = cases()
        self.assertEqual(len(rows), 120)
        self.assertEqual(rows, cases())
        self.assertEqual(len({row["prompt"] for row in rows}), 120)
        self.assertEqual(Counter(row["pair"] for row in rows).most_common()[0][1], 2)
        for i, row in enumerate(rows):
            section = "reading" if i < 80 else "computation"
            pair = f"fg26-{section}-{(i if i < 80 else i - 80) // 2 + 1:02d}"
            self.assertEqual(set(row), {"id", "pair", "section", "prompt", "expected", "suite", "form"})
            self.assertEqual(row["id"], pair + ("-b" if i % 2 else "-a"))
            self.assertEqual(row["pair"], pair)
            self.assertEqual(row["section"], section)
            self.assertEqual((row["suite"], row["form"]), ("instruction", "literal"))
            self.assertIsInstance(row["expected"], str)
            self.assertTrue(row["expected"].strip())
            self.assertLessEqual(len(row["prompt"]), 370)
            if i % 2:
                self.assertNotEqual(row["expected"], rows[i - 1]["expected"])

    def test_reading_evidence(self):
        rows = cases()[:80]
        self.assertEqual(len(_EVIDENCE), 40)
        passages = set()
        questions = set()
        missing = set()
        for index, row in enumerate(rows):
            with self.subTest(row=row["id"]):
                passage, question, instruction = row["prompt"].splitlines()
                self.assertIn("reply unknown", instruction)
                passages.add(passage)
                questions.add(question)
                pair, member = divmod(index, 2)
                self.assertEqual(passage, rows[index ^ 1]["prompt"].splitlines()[0])
                clue = _EVIDENCE[pair][member]
                if clue is None:
                    missing.add((pair + 1, member))
                    self.assertIn(_OMISSIONS[pair + 1, member], question)
                    self.assertEqual(row["expected"], "unknown")
                    self.assertNotIn("unknown", passage)
                else:
                    self.assertEqual(re.findall(clue, passage), [row["expected"]])
                    self.assertEqual(passage.count(row["expected"]), 1)
        self.assertEqual(missing, set(_OMISSIONS))
        self.assertEqual(len({i for i, _ in missing}), 8)
        self.assertEqual((len(passages), len(questions)), (40, 80))

    def test_computation_balances(self):
        rows = cases()[80:]
        self.assertEqual(len(_BALANCES), 20)
        for index, row in enumerate(rows):
            with self.subTest(row=row["id"]):
                problem, instruction = row["prompt"].splitlines()
                self.assertIn("digits", instruction)
                other = rows[index ^ 1]["prompt"]
                self.assertEqual(re.sub(r"\d+", "#", row["prompt"]), re.sub(r"\d+", "#", other))
                nums = re.findall(r"\d+", problem)
                alt = re.findall(r"\d+", other)
                self.assertEqual(sum(a != b for a, b in zip(nums, alt)), 1)
                self.assertRegex(row["expected"], r"^[1-9][0-9]*$")
                self.assertNotIn(row["expected"], nums)
                self.assertTrue(_BALANCES[index // 2](int(row["expected"]), *map(int, nums)))

    def test_no_long_boilerplate_across_pairs(self):
        owners = {}
        for row in cases():
            words = re.findall(r"[a-z0-9]+", row["prompt"].lower())
            for i in range(len(words) - 11):
                phrase = tuple(words[i:i + 12])
                self.assertEqual(owners.setdefault(phrase, row["pair"]), row["pair"], phrase)


if __name__ == "__main__":
    unittest.main()
