"""Offline curriculum contracts. The execution preflight is exercises.verify()."""
import ast
import re
import unittest
from collections import Counter
from unittest.mock import patch

from model.nano21.prepare import Filter
from model.nano30 import exercises as tasks


class CompositionTests(unittest.TestCase):
    def test_quotas_determinism_and_leakage(self):
        train = tasks.training()
        held = tasks.held()
        self.assertEqual(train, tasks.training())
        self.assertEqual(held, tasks.held())
        self.assertEqual(Counter(s for s, _, _ in train), {"code": 256, "reason": 256})
        self.assertEqual(Counter(c["suite"] for c in held), {"code": 24, "reason": 24})
        self.assertEqual(len({c["id"] for c in held}), 48)
        protected = {tasks.normal(c["prompt"]) for c in held}
        protected.update(tasks.normal(c["expected"]) for c in held if c["suite"] == "code")
        block = Filter(protected)
        self.assertFalse(any(block.matches(t) for _, q, a in train for t in (q, a)))
        for c in held:
            self.assertEqual(c["tests"].count("assert "), 10 if c["suite"] == "code" else 0)

    def test_training_does_not_construct_the_test_split(self):
        with patch.object(tasks, "_rows", wraps=tasks._rows) as build:
            tasks.training()
            build.assert_called_once_with(False)

    def test_compositions_distinct_even_ignoring_loop_variable_and_aggregation(self):
        def signatures(test):
            outputs = {}
            for _, source, cases in tasks._programs(test):
                tree = ast.parse(source.replace("item", "x"))
                expr, = [node for node in ast.walk(tree) if isinstance(node, (ast.ListComp, ast.GeneratorExp))]
                signature = (ast.dump(expr.elt), ast.dump(expr.generators[0]))
                outputs.setdefault(signature, []).append(cases)
            return outputs

        train, held = signatures(False), signatures(True)
        self.assertFalse(set(train) & set(held))
        self.assertEqual((len(train), len(held)), (64, 6))
        self.assertEqual(len({repr(cases) for test in (False, True)
                              for _, _, cases in tasks._programs(test)}), 280)
        self.assertFalse(set(tasks._orders(False)) & set(tasks._orders(True)))

    def test_all_routes_from_displayed_map_and_reversed_counterexamples(self):
        for split in (False, True):
            for prompt, expected in tasks._routes(split):
                _, *rows, question = prompt.splitlines()
                table = {}
                for row in rows:
                    name, links = row.split(": ")
                    table[name] = dict(link.split(" to ") for link in links.split(", "))
                start, = re.findall(r"\b(?:at|Leave) (\w+)", question)
                a, b = re.findall(r"\b(?:blue|red|green|gold)\b", question)
                self.assertEqual(table[table[start][a]][b], expected)
                self.assertNotIn(expected, [start, table[start][a], table[start][b], table[table[start][b]][a]])

    def test_arithmetic_checked_against_independent_coefficients(self):
        for split in (False, True):
            for prompt, answer in tasks._numbers(split):
                n = int(re.search(r"\d+", prompt)[0])
                first, second = sorted((rule for rule in tasks._RULES if rule[0] in prompt),
                                       key=lambda rule: prompt.index(rule[0]))
                y = n*first[2] + first[3]
                self.assertEqual(y*second[2]+second[3], int(answer))
                self.assertNotEqual((n*second[2]+second[3])*first[2]+first[3], int(answer))
        corrupted = list(tasks._RULES)
        corrupted[0] = ("double the value", lambda n: n, 2, 0)
        with patch.object(tasks, "_RULES", corrupted), self.assertRaisesRegex(ValueError, "oracle"):
            list(tasks._numbers(False))


if __name__ == "__main__":
    unittest.main()
