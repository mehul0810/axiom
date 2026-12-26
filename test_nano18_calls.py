"""Original local checks, independent of any benchmark or model checkpoint."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model.nano18 import calls, call_data


class Exclusions:
    def __init__(self):
        self.first = None

    def matches(self, prompt):
        if self.first is None:
            self.first = prompt
        return prompt == self.first


class TypedCallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exclusions = Exclusions()
        with TemporaryDirectory() as folder:
            cls.audit, cls.training, cls.dev = call_data.train(cls.exclusions, folder)
            cls.weights = json.loads((Path(folder) / "calls.json").read_text())

    def test_training_exclusions_and_transfer(self):
        prompts = [prompt for prompt, _ in self.training + self.dev]
        self.assertEqual(len(prompts), self.audit["verified"])
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertNotIn(self.exclusions.first, prompts)
        self.assertGreaterEqual(self.audit["rejected"]["held"], 1)
        operations = {answer.split("(")[0] for _, answer in self.training}
        self.assertFalse(operations.intersection(answer.split("(")[0] for _, answer in self.dev))
        exact = sum(calls.predict(self.weights, q) == a for q, a in self.dev)
        self.assertEqual(exact, self.audit["dev_exact"])
        self.assertGreater(exact / len(self.dev), .90)

    def test_natural_roles_reverse_order_and_omitted_defaults(self):
        prompt = ("Please send seven pallets to Redwood Bay from Oak Valley. "
                  "freight.quote(destination: str, count: int, source: str, insured: bool=False)")
        self.assertEqual(calls.predict(self.weights, prompt),
                         "freight.quote(destination='Redwood Bay', count=7, source='Oak Valley')")
        self.assertEqual(calls.predict(self.weights, "What is 17 times 11? math.product(x: int, y: int)"),
                         "math.product(x=17, y=11)")

    def test_keyword_binding_and_literal_types(self):
        prompt = ('Use ledger.write(label: str, amount: float, verified: bool=False) '
                  'with amount=-28.75, verified=yes and label="Oak & Pine".')
        self.assertEqual(calls.predict(self.weights, prompt),
                         "ledger.write(label='Oak & Pine', amount=-28.75, verified=True)")
        request = 'Use gallery.title(name: str) with name="a(); print(123)".'
        expr = ast.parse(calls.predict(self.weights, request), mode="eval").body
        self.assertEqual(ast.literal_eval(expr.keywords[0].value), "a(); print(123)")
        self.assertEqual(sum(isinstance(node, ast.Call) for node in ast.walk(expr)), 1)

    def test_refuse_unsupported_signatures_and_missing_quantities(self):
        for prompt in ("q(a: int, b: int) with 3", "q(a: int) or r(a: int) with 2",
                       "q(a: int=object()) with 2", "q(a: list[int]) with 2",
                       "q(a: int) use 1e308", "q(a: float) use 1e999",
                       "q(a: int, a: int) use 1, 2", "q(a: int) " + "5 " * 5000,
                       "What is a call?", "use q(a: int, /) with 2"):
            with self.subTest(prompt=prompt[:60]):
                self.assertIsNone(calls.predict(self.weights, prompt))
        self.assertIsNone(calls.predict({}, "q(a: int) with 3"))

    def test_independent_verifier_rejects_reversed_names_and_wrong_types(self):
        prompt = "Use join_words(left: str, right: str, separator: str='space'). Join the words with left=elm and right=birch. Return just the call."
        call_data._verify(prompt, "join_words(left='elm', right='birch')", False)
        with self.assertRaises(ValueError):
            call_data._verify(prompt, "join_words(left='birch', right='elm')", False)
        prose = "Call panel.new(width: int, height: int). Create a panel 7 inches tall by 13 inches wide."
        call_data._read_prose(prose, "panel.new(width=13, height=7)")
        for bad in ("panel.new(width=7, height=13)", "panel.new(width=13, height=7.0)"):
            with self.assertRaises(ValueError):
                call_data._read_prose(prose, bad)


if __name__ == "__main__":
    unittest.main()
