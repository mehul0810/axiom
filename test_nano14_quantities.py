"""Check the rendered arithmetic lessons without running any generated code."""

import ast
from collections import Counter
from itertools import islice
import operator
import re
import unittest

from model.nano14.quantities import records


_TOKENS = re.compile(r"\w+|[^\w\s]")
_SYMBOLS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Mod: "%", ast.FloorDiv: "//"}
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "//": operator.floordiv, "%": operator.mod}
_LABELS = {"Python:": "python", "JavaScript:": "javascript", "Ruby:": "ruby"}
_EXPR = re.compile(r"[()\d]+(?: *[+×*/%-]+ *[()\d]+){1,2}")


def _read_expression(node, env, language):
    """Recover left-associated operations and operands from printed syntax."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return (node.value,), ()
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Call):
        if language != "javascript" or ast.unparse(node.func) != "Math.floor":
            raise ValueError("Unexpected function call")
        node, = node.args
        if not isinstance(node.op, ast.Div):
            raise ValueError("Expected floor of division")
    elif isinstance(node.op, ast.Div) and language not in ("ruby", "math"):
        raise ValueError("Unexpected fractional division")
    symbol = "//" if isinstance(node.op, ast.Div) else _SYMBOLS[type(node.op)]
    values, ops = _read_expression(node.left, env, language)
    right, nested = _read_expression(node.right, env, language)
    if nested or len(right) != 1:
        raise ValueError("Operation order differs from left fold")
    if language == "math" and isinstance(node.op, ast.Div) and values[0] % right[0]:
        raise ValueError("Fractional result in exact division")
    return values + right, ops + (symbol,)


def _printed_program(prompt):
    lines = prompt.splitlines()
    if lines[0] in _LABELS or lines[0].startswith("```"):
        lines.pop()
    else:
        lines.pop(0)
    header = lines.pop(0)
    if header.startswith("```"):
        if lines.pop() != "```":
            raise ValueError("Unclosed fence")
        language = header[3:]
    else:
        language = _LABELS[header]

    # Only the tiny common arithmetic subset is normalized to Python syntax.
    program = "\n".join(lines)
    if language == "javascript":
        program = program.replace("const ", "").replace("console.log(", "print(")
    *definitions, output = ast.parse(program).body
    env = {}
    for assignment in definitions:
        target, = assignment.targets
        if target.id in env:
            raise ValueError("Variable set twice")
        env[target.id] = _read_expression(assignment.value, env, language)
    if output.value.func.id != ("puts" if language == "ruby" else "print"):
        raise ValueError("Unexpected output operation")
    result, = output.value.args
    return _read_expression(result, env, language)


class QuantityTests(unittest.TestCase):
    def test_repeatable(self):
        for kind in ("math", "output"):
            sample = list(islice(records(42, kind), 20))
            self.assertEqual(sample, list(islice(records(42, kind), 20)))
            self.assertNotEqual(sample, list(islice(records(43, kind), 20)))
        with self.assertRaises(ValueError):
            next(records(42, "unknown"))

    def test_word_problems_with_reordered_or_unrelated_counts(self):
        # Solve these cases in reading order, without looking at the annotations.
        rules = {
            "After buying": lambda have, labels, more: have + more,
            "The show starts": lambda seats, booked, minutes: seats - booked,
            "I used": lambda used, initial: initial - used,
            "I spent": lambda food, travel, initial: initial - food - travel,
            "removed": lambda per_bag, bags, initial: (initial - per_bag) * bags,
            "full bags. I pack": lambda full, loose, capacity: full + loose // capacity,
            "gives away every": lambda size, initial, more: initial % size + more,
        }
        covered = set()
        for pair in islice(records(299, "math"), 2000):
            for text, answer, _, _ in pair:
                text = re.sub(r"^\w+ \d+: ", "", text)
                for cue, rule in rules.items():
                    if cue in text:
                        expected = rule(*map(int, re.findall(r"\d+", text)))
                        self.assertEqual(answer, str(expected), text)
                        covered.add(cue)
        self.assertEqual(covered, set(rules))

    def test_counterfactuals_and_labels(self):
        for kind in ("math", "output"):
            seen = set()
            counts = Counter()
            answers = Counter()
            for left, right in islice(records(826, kind), 1000):
                self.assertNotEqual(left[1], right[1])
                self.assertEqual(left[2:], right[2:])
                first, second = (_TOKENS.findall(row[0]) for row in (left, right))
                self.assertEqual(len(first), len(second))
                changed = [i for i, (a, b) in enumerate(zip(first, second)) if a != b]
                self.assertEqual(len(changed), 1)
                self.assertIn(changed[0], left[2])
                for text, answer, positions, ops in (left, right):
                    self.assertNotIn(text, seen)
                    seen.add(text)
                    tokens = _TOKENS.findall(text)
                    self.assertLessEqual(len(tokens), 75)
                    self.assertIn(len(ops), (1, 2))
                    self.assertEqual(len(positions), len(ops) + 1)
                    self.assertEqual(len(set(positions)), len(positions))
                    values = tuple(int(tokens[i]) for i in positions)
                    self.assertTrue(all(0 <= n <= 999 for n in values))
                    result = values[0]
                    for op, n in zip(ops, values[1:]):
                        result = _OPS[op](result, n)
                        self.assertTrue(0 <= result <= 999)
                    self.assertEqual(answer, str(result), text)
                    counts[len(ops)] += 1
                    counts[ops[0]] += 1
                    counts["distractor"] += sum(t.isdecimal() for t in tokens) > len(positions)
                    counts["reordered"] += positions != tuple(sorted(positions))
                    answers[answer] += 1
                    if kind == "output":
                        self.assertEqual(_printed_program(text), (values, ops), text)
                    elif match := _EXPR.search(text):
                        counts["formula"] += 1
                        node = ast.parse(match[0].replace("×", "*")).body[0].value
                        self.assertEqual(_read_expression(node, {}, "math"), (values, ops), text)
            self.assertEqual(len(seen), 2000)
            self.assertGreaterEqual(counts[2], 400)
            self.assertGreaterEqual(counts[1], 800)
            for key in ("distractor", "reordered", *_OPS):
                self.assertGreater(counts[key], 100, key)
            self.assertLess(max(answers.values()), 200)
            if kind == "math":
                self.assertGreater(counts["formula"], 200)
