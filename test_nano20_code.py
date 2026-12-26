"""CPU-only checks of fitted program induction and independently verified data."""
import ast
import json
import unittest
from unittest.mock import patch

from model.nano11.sources import normal
from model.nano20 import code_data, programs


class Held:
    def __init__(self, blocked=()):
        self.blocked = set(blocked)

    def matches(self, text):
        return text in self.blocked


def _body(source):
    function = ast.parse(source).body[0]
    args = {arg.arg: f'param{i}' for i, arg in enumerate(function.args.args)}
    for node in ast.walk(function):
        if isinstance(node, ast.Name):
            node.id = args.get(node.id, node.id)
    return tuple(ast.dump(stmt) for stmt in function.body)


class ProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probed = []

        def probe(source, cases):
            cls.probed.append((source, len(cases)))

        cls.train, cls.dev, weights, cls.stats = code_data.build(Held(), probe=probe)
        cls.weights = json.loads(json.dumps(weights, sort_keys=True))

    def predict(self, text):
        return programs.predict(self.weights, text)

    def test_independent_verification_and_disjoint_bodies(self):
        pairs = self.train + self.dev
        self.assertEqual((len(self.train), len(self.dev)), (6144, 256))
        self.assertEqual(len({normal(q) for q, _ in pairs}), len(pairs))
        self.assertEqual(self.probed, [(a, 10) for _, a in pairs])
        self.assertEqual(self.stats['dev_correct'], 256)
        train, dev = ({_body(a) for _, a in rows} for rows in (self.train, self.dev))
        self.assertTrue(train.isdisjoint(dev))
        self.assertEqual(len(train), self.stats['train_bodies'])
        self.assertEqual(len(dev), self.stats['dev_chains'])
        for q, a in pairs:
            self.assertEqual(self.predict(q), a, q)

    def test_screen_both_splits_and_reference_mutation(self):
        blocked = {self.train[0][0], self.dev[0][0]}
        train, dev, _, stats = code_data.build(Held(blocked))
        self.assertGreaterEqual(stats['excluded'], 2)
        self.assertEqual((len(train), len(dev)), (6144, 256))
        self.assertTrue(blocked.isdisjoint(q for q, _ in train + dev))
        with patch.dict(code_data._REFERENCE, {'right': code_data._REFERENCE['left']}):
            with self.assertRaises(ValueError):
                code_data._verify(('right',))

    def test_inverted_order_and_noncommuting_maps(self):
        q = 'Write a Python function with signature def remodel(text): that first trims whitespace at ' \
            'the beginning and end of the string and then reverses the remaining characters. Return the new string.'
        self.assertEqual(self.predict(q), 'def remodel(text):\n    result = text.strip()\n    return result[::-1]')
        a = 'Implement transform(xs): remove duplicates before taking absolute values.'
        b = a.replace('before', 'after')
        self.assertEqual(self.predict(a), programs.render(('unique', 'magnitudes'), 'transform(xs)', ['xs']))
        self.assertEqual(self.predict(b), programs.render(('magnitudes', 'unique'), 'transform(xs)', ['xs']))
        self.assertEqual(programs.apply(('unique', 'magnitudes'), ([-2, 2, -2],)), [2, 2])
        self.assertEqual(programs.apply(('magnitudes', 'unique'), ([-2, 2, -2],)), [2])
        self.assertEqual(self.predict('Implement gap(a, b): subtract a from b.'), 'def gap(a, b):\n    return b - a')
        self.assertEqual(self.predict('Implement gap(a, b): subtract b from a.'), 'def gap(a, b):\n    return a - b')

    def test_metamorphic_rotation_and_boundary(self):
        for xs in ([], [1], [0, 2, -3], [5, 5, 1, 8, 3]):
            for k in (-99, -1, 0, 1, 100):
                self.assertEqual(programs.apply(('left', 'right'), (xs, k)), xs)
                self.assertEqual(programs.apply(('at_least',), (xs, k)),
                                 programs.apply(('above',), (xs, k - 1)))
        prompt = 'Create cut(xs: list[int], limit: int) -> list[int]. Keep values greater than or equal to limit.'
        self.assertIn('v >= limit', self.predict(prompt))
        self.assertIn('v > limit', self.predict(prompt.replace(' or equal to', '')))

    def test_examples_and_name_binding(self):
        q = ('Write a Python function that returns the sum of squares of odd numbers. '
             'Example: assert tally([1, 2, 3]) == 10')
        self.assertEqual(self.predict(q), programs.render(('odds', 'squares', 'total'), 'tally(x)', ['x']))
        self.assertIsNone(self.predict(q.replace('10', '14')))
        self.assertIsNone(self.predict(q.replace('function that', 'function named other that')))
        doctest = ('def sample(v, k):\n    """Keep only values above k, then sum them.\n'
                   '    >>> sample([1, 2, 3], 2)\n    3\n    """')
        self.assertEqual(self.predict(doctest), programs.render(('above', 'total'), 'sample(v, k)', ['v', 'k']))
        self.assertIsNone(self.predict(doctest.replace('>>> sample', '>>> other')))
        self.assertIn('from builtins import sum as _sum', self.predict('Implement total(sum): sum the numbers.'))
        calls = 'Implement run(x).\nassert run(2) == 8\nassert run(-3) == -27\nassert run(4) == 64'
        self.assertEqual(self.predict(calls), 'def run(x):\n    return x ** 3')
        self.assertIsNone(self.predict(calls.splitlines()[0] + '\n' + calls.splitlines()[1]))
        self.assertIsNone(self.predict(calls + '\nassert run(4) == 4'))

    def test_fail_closed(self):
        for prompt in (
            'Explain how to implement f(x): double it.', 'Implement f(x): do not double it.',
            'Write f(x) in JavaScript. Double it.', 'Implement f(x: str): square it.',
            'Implement f(x) -> bool: square it.', 'Define f(x, y): add 1.',
            'Implement f(x): subtract -1.', 'Implement f(x): sort it unless already sorted.',
            'Implement f(x): double it, then reverse it.', 'Implement f(x): reverse it or sort it.',
            'Implement f(x): double it.\nassert f(1) == callback()',
            'Implement f(x): double it.\nassert f(1) == 1+1',
            'Implement f(x): double it.\nassert f(callback()) == 2',
            'Implement f(x): double it.\nassert f(0) == False',
            'Implement f(x): double it.\nassert f(1) == 2\nassert f(0) == 1',
            'Implement f(x=callback()): double it.', 'Implement f(x: evil()): double it.',
            'Implement f(x, x): subtract x.', 'Implement f(class): double it.',
            'Implement f(x): double it.' + ' ' * 2048,
            'Implement f(x): double it.\n' + 'assert f(1) == 2\n' * 7,
            'Implement f(x): double it.\nassert f(' + '9' * 300 + ') == 2',
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(self.predict(prompt))


if __name__ == '__main__':
    unittest.main()
