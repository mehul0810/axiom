"""Independent controls for the sealed 2.1 pairs. Use only the isolated code grader."""

from collections import Counter
import json
import re
import unittest
from unittest.mock import patch

from evals import unseen19, unseen20, unseen21


def _compact(value):
    return json.dumps(value, separators=(",", ":"))


def _text_answers():
    woods = "maple lime pine beech fir".split()
    cost = 2 * 3 + 5
    line = "cat and catfish saw a cat"
    tag = "D7n3B8m"
    sizes = {"wax": 3, "silk": 7, "chalk": 2, "wire": 4}
    zones = dict(Lia="East", Moe="West", Bo="North")
    for a, b in (("Bo", "Lia"), ("Bo", "Moe")):
        zones[a], zones[b] = zones[b], zones[a]
    title = "Tides and Stars"
    days = "Tuesday Wednesday Thursday Friday Saturday".split()
    closed = {"Wednesday", "Saturday"}
    return (
        "shield: radio", "buzz: radio",
        "\n".join(woods[1::2]), "\n".join(woods[::2]),
        f"coins={cost}", f"coins={20-cost}",
        line.replace("cat", "CAT"), re.sub(r"\bcat\b", "CAT", line),
        _compact(dict(city="Oslo", month=11)), _compact(dict(city="Oslo", day=6)),
        "".join(re.findall(r"(?<=\d)[A-Za-z]", tag)), "".join(re.findall(r"[A-Za-z](?=\d)", tag)),
        _compact(sorted(sizes, key=sizes.get)), _compact(sorted(sizes, key=sizes.get, reverse=True)),
        zones["Moe"], zones["Lia"],
        title.replace(" ", "-"), title.replace(" ", "- "),
        ", ".join(day for day in days if day in closed), ", ".join(day for day in days if day not in closed),
    )


_CODE = (
    "def clock_part(minutes): return minutes // 60",
    "def clock_part(minutes): return minutes % 60",
    "def unseal(stamp): return stamp.removesuffix('X')",
    "def unseal(stamp): return stamp.removeprefix('X')",
    "def row_gap(marks): return marks[0] - marks[-1]",
    "def row_gap(marks): return marks[-1] - marks[0]",
    "def stitch(phrase): return phrase[:1] + '/' + phrase[1:] if phrase else ''",
    "def stitch(phrase): return phrase[:-1] + '/' + phrase[-1:] if phrase else ''",
    "def lane_ids(entries): return [i for i, x in enumerate(entries) if x == 0]",
    "def lane_ids(entries): return [i for i, x in enumerate(entries) if x != 0]",
    "def fare(miles): return miles + 3 * min(miles, 2)",
    "def fare(miles): return miles + 3 * min(miles, 4)",
    "def fold_spaces(message): return message.replace(' ', '-')",
    r"def fold_spaces(message): import re; return re.sub(r'\s+', '-', message)",
    "def double_hits(tickets): return [x for x in tickets if tickets.count(x) == 1]",
    "def double_hits(tickets): return [x for x in tickets if tickets.count(x) == 2]",
    "def pulse(samples): return [sum(samples[:i]) for i in range(len(samples))]",
    "def pulse(samples): return [sum(samples[:i+1]) for i in range(len(samples))]",
    "def signal_word(note): return max(note.split()[::-1], key=len, default='')",
    "def signal_word(note): return max(note.split(), key=len, default='')",
)


class TestUnseen21(unittest.TestCase):
    def test_contract(self):
        rows = unseen21.cases()
        self.assertIs(unseen21.grade, unseen19.grade)
        self.assertEqual(Counter(r["suite"] for r in rows), {"instruction": 20, "implementation": 20})
        self.assertEqual([r["id"] for r in rows], [f"unseen21-{i:02d}" for i in range(1, 41)])
        previous = {r["prompt"].casefold() for s in (unseen19, unseen20) for r in s.cases()}
        self.assertEqual(len({r["prompt"].casefold() for r in rows} - previous), 40)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a["suite"], b["suite"])
            self.assertNotEqual(a["expected"], b["expected"])
            if a["suite"] == "implementation":
                for key in ("name", "param", "inputs"):
                    self.assertEqual(a[key], b[key])
                self.assertIsNot(a["inputs"], b["inputs"])
                for r in (a, b):
                    self.assertEqual(r["prompt"].count(f"{r['name']}({r['param']})"), 1)
                    self.assertEqual(len(r["inputs"]), len(r["expected"]))
                    self.assertGreaterEqual(len(set(map(_compact, r["inputs"]))), 6)
                self.assertGreaterEqual(sum(x != y for x, y in zip(a["expected"], b["expected"])), 3)

    def test_exact_answers_and_opposite_variants(self):
        for subset, answers in ((unseen21.cases()[:20], _text_answers()), (unseen21.cases()[20:], _CODE)):
            self.assertEqual(len(subset), len(answers))
            for i, case in enumerate(subset):
                with self.subTest(case=case["id"]):
                    self.assertTrue(unseen21.grade(case, answers[i]))
                    self.assertFalse(unseen21.grade(case, answers[i ^ 1]))
                    if case["suite"] == "instruction":
                        self.assertFalse(unseen21.grade(case, answers[i] + "."))

    def test_boundary_errors_are_detected(self):
        rows = unseen21.cases()[20:]
        for i, answer in (
            (2, "def unseal(stamp): return stamp.rstrip('X')"),
            (4, "def row_gap(marks): return max(marks) - min(marks)"),
            (8, "def lane_ids(entries): return [x for x in entries if x == 0]"),
            (13, "def fold_spaces(message): return '-'.join(message.split())"),
            (15, "def double_hits(tickets): return [x for x in tickets if tickets.count(x) > 1]"),
        ):
            with self.subTest(case=rows[i]["id"]):
                self.assertFalse(unseen21.grade(rows[i], answer))

    def test_sandbox_is_mandatory(self):
        with patch("evals.unseen19.run_isolated", side_effect=RuntimeError("sandbox required")):
            with self.assertRaisesRegex(RuntimeError, "sandbox required"):
                unseen21.grade(unseen21.cases()[20], _CODE[0])
