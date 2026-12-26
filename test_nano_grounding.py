"""CPU contracts for generated contrastive grounding lessons."""
import ast
from collections import Counter
from itertools import islice
import json
import operator
import re
import unittest

from model.nano.tokenizer import Tokenizer
from model.nano_lab import grounding


class GroundingTests(unittest.TestCase):
    def test_seeded_pairs_and_budgets(self):
        tok = Tokenizer()
        rows = list(islice(grounding.records(3107), 1024))
        self.assertEqual(rows, list(islice(grounding.records(3107), 1024)))
        self.assertNotEqual(rows[:8], list(islice(grounding.records(3108), 8)))
        seen = set()
        for offset in range(0, len(rows), 8):
            group = rows[offset:offset+8]
            self.assertEqual(Counter(k for k, _, _ in group),
                             {"copy": 2, "json": 2, "retrieval": 2, "tool": 2})
            for (k, p, a), (kind, q, b) in zip(group[::2], group[1::2]):
                self.assertEqual(k, kind)
                self.assertNotEqual(a, b)
                if k in ("copy", "retrieval"):
                    for answer in (a, b):
                        self.assertIn(answer, p)
                        self.assertIn(answer, q)
        for _, prompt, answer in rows:
            normal = " ".join(prompt.casefold().split())
            self.assertNotIn(normal, seen)
            seen.add(normal)
            source, target = tok.encode(prompt), tok.encode(answer)
            self.assertEqual(tok.decode(source), prompt)
            self.assertEqual(tok.decode(target), answer)
            self.assertLessEqual(len(source)+len(target)+4, 512)

    def test_typed_field_error_controls(self):
        check = grounding._verify_structured
        source = 'code="023"\nactive=false'
        check(source, "=", ["code", "active"], "json", None, '{"code":"023","active":false}')
        for bad in ('{"code":23,"active":false}', '{"code":"023","active":0}',
                    '{"active":false,"code":"023"}', '{"code":"023","active":false,"new":1}'):
            with self.assertRaises(ValueError):
                check(source, "=", ["code", "active"], "json", None, bad)
        with self.assertRaises(ValueError):
            check(source, "=", ["code"], "python", "save", 'load(code="023")')
        with self.assertRaises(ValueError):
            check(source, "=", ["active"], "call", "save",
                  '{"name":"save","arguments":{"active":0}}')

    def test_ambiguous_functions_are_rejected(self):
        with self.assertRaises(ValueError):
            grounding._lookup("def one(v): return v+3\ndef two(v): return v+3", (operator.add, 3))

    def test_function_prompts_match_named_definition(self):
        for k, prompt, answer in islice(grounding.records(42), 800):
            if k != "retrieval":
                continue
            code = "\n".join(line for line in prompt.splitlines() if not line.startswith("Python functions"))
            funcs = {f.name: f.body[0].value for f in ast.parse(code).body}
            self.assertIn(answer, funcs)
            expr = funcs[answer]
            if "add " in prompt and "to its input" in prompt:
                self.assertIsInstance(expr.op, ast.Add)
                self.assertIn(f"add {expr.right.value} to its input", prompt)
            if "reverse the character order" in prompt:
                self.assertIsInstance(expr, ast.Subscript)
                self.assertEqual(ast.literal_eval(expr.slice.step), -1)

    def test_output_literals_belong_to_prompt(self):
        styles = set()
        for k, p, a in islice(grounding.records(22), 800):
            if k not in ("json","tool"):
                continue
            lines = [line for line in p.splitlines() if not line.endswith("Read values as JSON literals.")]
            fields = dict()
            for line in lines:
                key, value = re.split(r"\s*[:=]\s*", line, maxsplit=1)
                fields[key] = json.loads(value)
            if a.startswith("{"):
                result = json.loads(a)
                if k=="tool":
                    self.assertIn(result["name"], p)
                    result = result["arguments"]
                styles.add(k)
            else:
                styles.add("keyword")
                call = ast.parse(a, mode="eval").body
                self.assertIn(call.func.id, p)
                result = {x.arg: ast.literal_eval(x.value) for x in call.keywords}
            self.assertTrue(result)
            for key,value in result.items():
                self.assertEqual(json.dumps(fields[key]), json.dumps(value))
        self.assertEqual(styles, {"tool", "json", "keyword"})
