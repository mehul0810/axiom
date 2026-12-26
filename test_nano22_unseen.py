"""Holdout integrity and hand-authored grader controls. Python grading requires macOS."""

import json
import unittest

from evals.unseen22 import cases, grade


# Trusted references are separate from both the prompts and the expected output tables.
REFERENCES = {
    "subtotal": (lambda numbers: sum(n for n in numbers if n % 2),
                 lambda numbers: sum(n for n in numbers if not n % 2)),
    "locate_zero": (lambda values: values.index(0) if 0 in values else -1,
                    lambda values: len(values)-1-values[::-1].index(0) if 0 in values else -1),
    "changes": (lambda levels: sum(a < b for a, b in zip(levels, levels[1:])),
                lambda levels: sum(a > b for a, b in zip(levels, levels[1:]))),
    "field": (lambda line: line.partition(':')[0] if ':' in line else '',
              lambda line: line.partition(':')[2]),
    "totals": (lambda items: [sum(items[:i+1]) for i in range(len(items))],
               lambda items: [sum(items[i:]) for i in range(len(items))]),
    "clean_code": (lambda text: ''.join(c for c in text if c.isalpha()),
                   lambda text: ''.join(c for c in text if c.isdigit())),
    "limit": (lambda scores: [max(5, x) for x in scores],
              lambda scores: [min(5, x) for x in scores]),
    "streak": (lambda bits: max(map(len, bits.split('1'))),
               lambda bits: max(map(len, bits.split('0')))),
    "unique_ids": (lambda ids: list(dict.fromkeys(ids)),
                   lambda ids: list(dict.fromkeys(ids[::-1]))[::-1]),
    "middle": (lambda data: sorted(data)[(len(data)-1)//2],
               lambda data: sorted(data)[len(data)//2]),
}


def reference_answer(case, index):
    import ast
    from pathlib import Path
    # Extract only these trusted lambdas. Candidate execution belongs to unseen19.
    source = Path(__file__).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "REFERENCES")
    pair = next(v for k, v in zip(node.value.keys, node.value.values)
                if k.value == case["name"])
    return f'def {case["name"]}({case["param"]}):\n    return {ast.unparse(pair.elts[index].body)}'


class Holdout(unittest.TestCase):
    def test_shape(self):
        rows = cases()
        self.assertEqual([c["suite"] for c in rows],
                         ["instruction"] * 20 + ["implementation"] * 20)
        for key in ("id", "prompt"):
            self.assertEqual(len({c[key] for c in rows}), 40)
        self.assertEqual(len({c["pair"] for c in rows}), 20)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["pair"], b["pair"])
            self.assertNotEqual(a["expected"], b["expected"])
            self.assertEqual(a.get("inputs"), b.get("inputs"))
            self.assertEqual(a.get("form"), b.get("form"))

    def test_reference_tables(self):
        for i, case in enumerate(cases()[20:]):
            fn = REFERENCES[case["name"]][i % 2]
            inputs = case["inputs"]
            self.assertGreaterEqual(len(set(map(json.dumps, inputs))), 6)
            self.assertEqual([fn(x) for x in inputs], case["expected"], case["id"])

    def test_instruction(self):
        rows = cases()[:20]
        def encode(c):
            if c["form"] == "json":
                return json.dumps(c["expected"], indent=2, sort_keys=True)
            if c["form"] == "word":
                return c["expected"].upper()
            return str(c["expected"])
        for i, case in enumerate(rows):
            answer = encode(case)
            self.assertTrue(grade(case, " " + answer + "\n"))
            for wrong in (None, True, "", answer + " extra", encode(rows[i ^ 1])):
                self.assertFalse(grade(case, wrong))
        for index, invalid in [
            (0, '["Uma","Kai"]'), (2, "150.0"), (6, '{"printer":0,"scanner":1}'),
            (6, '{"printer":true,"printer":false,"scanner":true}'),
            (12, '[6.0,2,6]'), (14, "Blue-Lake-7"), (18, '{"coins":62.0}'),
            (18, '{"coins":62,"more":false}'), (18, "[" * 2000 + "]" * 2000),
        ]:
            self.assertFalse(grade(rows[index], invalid))

    def test_python_grader(self):
        rows = cases()[20:]
        for i, case in enumerate(rows):
            with self.subTest(case=case["id"]):
                answer = reference_answer(case, i % 2)
                self.assertTrue(grade(case, answer))
                self.assertFalse(grade(rows[i ^ 1], answer))
        self.assertFalse(grade(rows[0], "return 0"))
        self.assertFalse(grade(rows[0], "def subtotal(numbers): return False"))


if __name__ == "__main__":
    unittest.main()
