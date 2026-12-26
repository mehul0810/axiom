"""CPU-only tests for authored composition lessons and the fitted decoder."""
import ast
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from model.nano19 import code_data, composer, constraints, requests


class Exclusions:
    def __init__(self, protected=()):
        self.protected = set(protected)

    def matches(self, prompt):
        return prompt in self.protected


def build(protected=()):
    serialized = {}

    def capture(path, text, encoding):
        serialized[path.name] = text.encode(encoding)

    with patch.object(Path, 'write_text', capture):
        stats, train, dev = code_data.train(Exclusions(protected), Path('unused'))
    return stats, train, dev, serialized['composer.json']


def body_key(source):
    """Ignore function name, parameter spelling and annotations when checking overlap."""
    function = ast.parse(source).body[0]
    mapping = {arg.arg: f'arg{i}' for i, arg in enumerate(function.args.args)}
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and node.id in mapping:
            node.id = mapping[node.id]
    return tuple(ast.dump(statement) for statement in function.body)


class CompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats, cls.train, cls.dev, cls.serialized = build()
        cls.weights = json.loads(cls.serialized)

    def test_reproducible_and_disjoint(self):
        self.assertEqual(build(), (self.stats, self.train, self.dev, self.serialized))
        self.assertEqual((len(self.train), len(self.dev)), (3200, 180))
        train = {body_key(source) for _, source in self.train}
        dev = {body_key(source) for _, source in self.dev}
        self.assertEqual((len(train), len(dev)), (self.stats['train_chains'], self.stats['dev_chains']))
        self.assertTrue(train.isdisjoint(dev))
        self.assertEqual({len(body) for body in dev}, {2, 3})
        prompts = {' '.join(q.casefold().split()) for q, _ in self.train + self.dev}
        self.assertEqual(len(prompts), len(self.train) + len(self.dev))

    def test_protected_prompts_are_replaced(self):
        blocked = [self.train[0][0], self.dev[0][0]]
        stats, train, dev, _ = build(blocked)
        self.assertGreater(stats['excluded'], 0)
        self.assertTrue(set(blocked).isdisjoint(q for q, _ in train + dev))
        self.assertEqual((len(train), len(dev)), (3200, 180))

    def test_serialized_model_reconstructs_lessons_and_printed_examples(self):
        self.assertEqual(set(self.weights['labels']), set(code_data._PHRASES))
        self.assertEqual(self.stats['dev_correct'], len(self.dev))
        for prompt, expected in self.train + self.dev:
            self.assertEqual(constraints.predict(self.weights, prompt), expected, prompt)
            normalized = requests.function_text(prompt)
            self.assertEqual(constraints.predict(self.weights, normalized), expected, prompt)

    def test_reference_detects_bad_implementation(self):
        with patch.object(composer.Rules, 'double', ('int', 'int', lambda x: x + 2)):
            with self.assertRaises(ValueError):
                code_data._verify(('double', 'square'))

    def test_order_and_argument_references(self):
        self.assertEqual(constraints.predict(self.weights, 'Implement step(n) in Python. Double n, then add 1.'),
                         'def step(n):\n    result = n * 2\n    return result + 1')
        self.assertEqual(constraints.predict(self.weights, 'Implement step(n) in Python. Add 1, then double it.'),
                         'def step(n):\n    result = n + 1\n    return result * 2')
        prompt = 'Implement adjust(raw, delta): subtract delta from it, then square it.'
        self.assertEqual(constraints.predict(self.weights, prompt),
                         'def adjust(raw, delta):\n    result = raw - delta\n    return result ** 2')
        self.assertIsNone(constraints.predict(self.weights, prompt.replace('delta from it', 'it from delta')))

    def test_no_name_capture_and_exact_signature(self):
        prompt = 'Write a Python function total(sum: list[int]) -> int. Keep only even numbers and then sum the numbers.'
        self.assertEqual(constraints.predict(self.weights, prompt),
                         'def total(sum: list[int]) -> int:\n    from builtins import sum as _sum'
                         '\n    result = [v for v in sum if v % 2 == 0]\n    return _sum(result)')
        prompt = 'Implement adjust(result: int) -> int: double it, then square it.'
        self.assertEqual(constraints.predict(self.weights, prompt),
                         'def adjust(result: int) -> int:\n    _result = result * 2\n    return _result ** 2')

    def test_doctest_examples_must_agree(self):
        prompt = ('def compute(v, k):\n    """Given a list of integers, keep values greater than k, '
                  'then square each value, then sum the numbers.\n    >>> compute([2, 1, -1, 3], 1)\n'
                  '    13\n    >>> compute([], 0)\n    0\n    """')
        self.assertEqual(constraints.predict(self.weights, prompt),
                         'def compute(v, k):\n    result = [_v for _v in v if _v > k]'
                         '\n    result = [_v ** 2 for _v in result]\n    return sum(result)')
        self.assertIsNone(constraints.predict(self.weights, prompt.replace('13', '14')))
        self.assertIsNone(constraints.predict(self.weights, prompt.replace('    0\n', '    1\n')))
        query = 'Implement check(n): negate it, then check whether it is positive.\nassert check(-3) == '
        self.assertIsNotNone(constraints.predict(self.weights, query + 'True'))
        self.assertIsNone(constraints.predict(self.weights, query + '1'))

    def test_signed_literals_and_negation_are_not_dropped(self):
        for phrase in ('multiply it by -2', 'multiply by -3', 'subtract -1', 'do not double it',
                       'multiply by negative two', 'add -1', 'double it or triple it'):
            self.assertIsNone(constraints.predict(self.weights, f'Implement f(x: int): {phrase}, then square it.'))
        prompt = 'Implement step(n: int): negate it, then add one.\nassert step(-3) == 4'
        self.assertIsNotNone(constraints.predict(self.weights, prompt))

    def test_reject_untrusted_syntax_and_unsupported_requests(self):
        for prompt in (
            'Write a Python function clean(s). Remove all whitespace.',
            'Implement run(x): double it, then square it if positive.',
            'Implement run(x): double it, then reverse the string.',
            'Implement run(x): double it, then reverse it.',
            'Implement run(x): square it, then double it.',
            'Implement run(x): return the sum of the list, then double the list.',
            'Implement run(x): keep only even numbers, then reverse the string.',
            'Implement run(x): double it, then add one, then double it, then square it.',
            'Implement run(x): double it, then format it as currency.',
            'Implement run(x, y): double it, then square it.',
            'Implement run(x, x): double it, then add x.',
            'Implement run(x: str): double it, then square it.',
            'Implement run(x) -> bool: double it, then square it.',
            'Implement run(x=callback()): double it, then square it.',
            'Implement run(x: make_type()): double it, then square it.',
            'Implement run(class): double it, then square it.',
            'Implement run(x): double it, then square it.\nassert run(callback()) == 4',
            'Implement run(x): double it, then square it.\nassert run(1) == callback()',
            'Implement run(x): double it, then square it.\nassert other(1) == 4',
            'Implement run(x): double it, then square it.\nassert run(1) == 2 + 2',
            'Implement run(x): double it, then square it.\nassert run(1) == 4\npass',
            'Implement run(x): double it, then square it.' + ' ' * 2048,
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(constraints.predict(self.weights, prompt))


if __name__ == '__main__':
    unittest.main()
