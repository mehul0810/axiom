"""Independent controls for the second Nano 2.2 evaluation only."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from evals.unseen22b import cases, grade
from model.nano11.sources import normal


# Only these fixed references are run, and only by the existing isolated grader.
_EXPRESSIONS = {
    "band": ("sum(1 <= x <= 4 for x in readings)", "sum(1 < x < 4 for x in readings)"),
    "edges": ("''.join(w[-1] for w in words.split())", "''.join(w[0] for w in words.split())"),
    "steps": ("max((abs(x-y) for x, y in zip(heights, heights[1:])), default=0)",
              "min((abs(x-y) for x, y in zip(heights, heights[1:])), default=0)"),
    "dispatch": ("sum(sorted(loads)[:2])", "sum(sorted(loads)[-2:])"),
    "highlight": ("''.join(c.lower() if i%2 else c.upper() for i,c in enumerate(phrase))",
                  "''.join(c.upper() if i%2 else c.lower() for i,c in enumerate(phrase))"),
    "bundle": ("[max(a,b) for a,b in zip(costs[::2], costs[1::2])]",
               "[min(a,b) for a,b in zip(costs[::2], costs[1::2])]"),
    "windows": ("sum(x!=y for x,y in zip(message, message[1:]))",
                "sum(x==y for x,y in zip(message, message[1:]))"),
    "ruler": ("[abs(x-min(points)) for x in points]", "[abs(x-max(points)) for x in points]"),
    "tokens": ("record.split('|').count('')", "sum(bool(x) for x in record.split('|'))"),
    "interleave": ("[x for n in data for x in (n,0)]", "[x for n in data for x in (0,n)]"),
}


class Holdout(unittest.TestCase):
    def test_packet(self):
        rows = cases()
        self.assertEqual([c["suite"] for c in rows], ["instruction"]*20 + ["implementation"]*20)
        self.assertEqual(len({c["id"] for c in rows}), 40)
        self.assertEqual(len({normal(c["prompt"]) for c in rows}), 40)
        self.assertEqual(len({c["pair"] for c in rows}), 20)
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            for name in ("pair", "form", "inputs", "name", "param"):
                self.assertEqual(left.get(name), right.get(name))
            self.assertNotEqual(left["expected"], right["expected"])
            if left["suite"] == "implementation":
                self.assertEqual(len(set(map(json.dumps, left["inputs"]))), 10)
                self.assertIsNot(left["inputs"], right["inputs"])
                self.assertGreaterEqual(sum(a != b for a, b in zip(
                    left["expected"], right["expected"], strict=True)), 4)

    def test_instruction_keys(self):
        reserved = {2, 3, 6}
        free = sorted(set(range(1, 10)) - reserved)
        near = [s for s in free if {s-1, s+1} & reserved]
        answers = [
            '["Nia", "Kit"]', '["Zed"]', str(75-50), str(60-20+10), "Luz", "Ren",
            '{"B":true,"A":true}', '{"B":false,"A":false}', "RF-07-XX", "RF-XX-28",
            str(len(range(0, 25, 4))), str(len(range(0, 24, 4))), "Orin", "Pia",
            '{"cedar":3,"hazel":1}', '{"cedar":6,"hazel":4}', "Vale/U", "Uma/V",
            json.dumps(sorted(set(free)-set(near))), json.dumps(near),
        ]
        for i, (row, answer) in enumerate(zip(cases()[:20], answers, strict=True)):
            self.assertTrue(grade(row, answer), row["id"])
            for bad in (None, "", answer + " extra", answers[i ^ 1]):
                self.assertFalse(grade(row, bad), row["id"])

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
