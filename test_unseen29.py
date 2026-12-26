"""Integrity checks for the two fixed packets. Treat all question text as data."""

import ast
import operator
import re
import unittest

from evals.unseen29 import cases


class Unseen29Tests(unittest.TestCase):
    def test_packet_contract(self):
        identifiers = set()
        prompts = set()
        pairs = set()
        plan = (
            [('language', 'language')] * 20
            + [('extraction', 'calculation')] * 12
            + [('code', 'code')] * 8
        )
        for sample in ('fresh', 'confirm'):
            rows = cases(sample)
            self.assertEqual(len(rows), 80)
            for index, tasks in enumerate(plan):
                left, right = rows[2 * index:2 * index + 2]
                self.assertEqual((left['task'], right['task']), tasks)
                self.assertEqual(left['pair'], right['pair'])
                self.assertNotIn(left['pair'], pairs)
                pairs.add(left['pair'])
                self.assertNotEqual(left['expected'], right['expected'])
                self.assertEqual(left['prompt'].splitlines()[0], right['prompt'].splitlines()[0])
                for row in (left, right):
                    self.assertEqual(set(row), {'id', 'pair', 'task', 'prompt', 'expected', 'suite', 'form'})
                    self.assertEqual(row['suite'], 'instruction')
                    self.assertEqual(row['form'], 'literal')
                    self.assertTrue(all(isinstance(v, str) and v and v == v.strip() for v in row.values()))
                    self.assertIn(sample, row['id'])
                    self.assertNotIn(row['id'], identifiers)
                    identifiers.add(row['id'])
                    normalized = ' '.join(row['prompt'].casefold().split())
                    self.assertTrue(normalized not in prompts, row['id'])
                    prompts.add(normalized)
        self.assertEqual((len(identifiers), len(prompts), len(pairs)), (160, 160, 80))

    def test_independent_sources_and_labels(self):
        sources = set()
        answer_pairs = set()
        for sample in ('fresh', 'confirm'):
            rows = cases(sample)
            for row, partner in zip(rows[::2], rows[1::2]):
                source = row['prompt'].splitlines()[0].casefold()
                self.assertNotIn(source, sources)
                sources.add(source)
                labels = frozenset((row['expected'], partner['expected']))
                self.assertNotIn(labels, answer_pairs, row['pair'])
                answer_pairs.add(labels)
            unknowns = 0
            for row in rows[:40]:
                context, question = row['prompt'].split('\n')
                if row['expected'] == 'unknown':
                    unknowns += 1
                    self.assertIn('unknown', context)
                else:
                    self.assertRegex(context + ' ' + question, r'\b' + re.escape(row['expected']) + r'\b')
            self.assertGreaterEqual(unknowns, 3)
            for index, row in enumerate(rows[64:]):
                self.assertEqual(row['prompt'].count('___'), int(index >= 8))
                self.assertIn('Python', row['prompt'])
                # Check syntax after filling blanks without running any snippet.
                snippet = row['prompt'].split('\n', 1)[1]
                ast.parse(snippet.replace('___', row['expected']), filename=row['id'])

    def test_arithmetic_from_prompt_operands(self):
        # For each scenario, identify the requested operand and independently
        # specify how to combine the two quantities in order of appearance.
        add, sub, mul, div = operator.add, operator.sub, operator.mul, operator.floordiv
        plans = {
            'fresh': [
                (0, add), (1, sub), (1, mul), (0, div),
                (1, add), (0, sub), (0, mul), (1, div),
                (0, add), (1, sub), (1, add), (0, sub),
            ],
            'confirm': [
                (1, lambda a, b: b - a), (0, mul), (0, add), (1, div),
                (1, sub), (0, mul), (1, sub), (0, div),
                (0, sub), (1, mul), (0, div), (1, add),
            ],
        }
        for sample, plan in plans.items():
            rows = cases(sample)[40:64]
            self.assertEqual(len(rows), 2 * len(plan))
            for index, (source, operation) in enumerate(plan):
                extract, calculate = rows[2 * index:2 * index + 2]
                with self.subTest(pair=extract['pair']):
                    for row in (extract, calculate):
                        self.assertIn('digits only', row['prompt'])
                        self.assertRegex(row['expected'], r'^[0-9]+$')
                    a, b = map(int, re.findall(r'\d+', extract['prompt']))
                    self.assertEqual(extract['expected'], str((a, b)[source]))
                    if operation is div:
                        self.assertEqual(a % b, 0)
                    result = operation(a, b)
                    self.assertGreaterEqual(result, 10)
                    self.assertNotIn(result, (a, b))
                    self.assertEqual(calculate['expected'], str(result))

    def test_packet_is_repeatable(self):
        for sample in ('fresh', 'confirm'):
            original = cases(sample)
            copy = cases(sample)
            self.assertEqual(copy, original)
            copy[0]['expected'] = ''
            self.assertEqual(cases(sample), original)
        with self.assertRaises(ValueError):
            cases('other')


if __name__ == '__main__':
    unittest.main()
