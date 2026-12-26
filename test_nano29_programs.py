"""CPU-only checks for the original Nano 2.9 programming curriculum."""
import ast
import inspect
import itertools
import json
import unittest
from collections import Counter
from dataclasses import replace

from model.nano29 import programs


class ProgramExamplesTest(unittest.TestCase):
    def test_corpus_contract(self):
        rows = programs.examples()
        self.assertEqual(rows, programs.examples())
        summary = programs.verify()
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        self.assertEqual(summary['examples'], len(rows))
        self.assertGreaterEqual(len(rows), 1000)
        self.assertGreaterEqual(summary['families'], 40)
        self.assertEqual(len(set(row['prompt'] for row in rows)), len(rows))
        self.assertEqual(summary['by_kind'], Counter(row['kind'] for row in rows))
        self.assertEqual(set(summary['by_kind']), {'implement', 'trace', 'repair'})
        self.assertEqual(summary['reference_checks'], summary['by_kind']['trace'])
        self.assertEqual(summary['verified_repairs'], summary['by_kind']['repair'])
        self.assertEqual(summary['families'], summary['by_kind']['implement'])
        self.assertGreaterEqual(summary['verified_repairs'], 10)
        for row in rows:
            self.assertEqual(set(row), {'family', 'kind', 'prompt', 'answer'})
            self.assertTrue(all(isinstance(v, str) and v.strip() for v in row.values()))
            self.assertLess(len(row['prompt']) + len(row['answer']), 1000)

    def test_displayed_source_is_the_checked_function(self):
        tasks = {t.function.__name__: t for t in programs._TASKS}
        for row in programs.examples():
            task = tasks[row['family']]
            source = inspect.getsource(task.function).strip()
            if row['kind'] == 'trace':
                self.assertTrue(row['prompt'].startswith(source + '\n\n'))
                ast.parse(row['answer'], mode='eval')
            else:
                self.assertEqual(row['answer'], source)
                if row['kind'] == 'repair':
                    faulty = inspect.getsource(task.broken).strip()
                    self.assertIn(faulty.replace(task.broken.__name__, row['family'], 1), row['prompt'])
                    self.assertNotIn(source, row['prompt'])
            self.assertEqual(ast.parse(source).body[0].name, row['family'])

    def test_checks_catch_incorrect_functions_and_ineffective_repairs(self):
        task = next(t for t in programs._TASKS if t.function is programs.lower_bound)
        with self.assertRaisesRegex(AssertionError, 'expected'):
            programs._checked_call(replace(task, function=task.broken), ([2, 2], 2))
        with self.assertRaisesRegex(AssertionError, 'No counterexample'):
            list(programs._examples_for(replace(task, broken=task.function), [([2, 2], 2)]))

        def mutating(xs, n):
            xs.clear()
            return 0

        with self.assertRaisesRegex(AssertionError, 'modified'):
            programs._checked_call(replace(task, function=mutating), ([2], 0))

    def test_exhaustive_short_inputs(self):
        small = [list(vs) for n in range(4) for vs in itertools.product((-1, 0, 1), repeat=n)]
        inputs = {
            'list': [(xs,) for xs in small],
            'target': [(xs, n) for xs in small for n in range(-3, 4)],
            'sorted_target': [(sorted(xs), n) for xs in small for n in range(-2, 3)],
            'size': [(xs, n) for xs in small for n in range(1, 5)],
            'steps': [(xs, n) for xs in small for n in range(-4, 5)],
            'pair': list(itertools.product(small, repeat=2)),
            'sorted_pair': list(itertools.product(list(map(sorted, small)), repeat=2)),
            'text': [(''.join(cs),) for n in range(4)
                     for cs in itertools.product('Aab0() ', repeat=n)],
            'mapping': [(dict(zip(('z', 'a', 'b'), xs)),) for xs in small],
        }
        for task in programs._TASKS:
            with self.subTest(function=task.function.__name__):
                for args in inputs[task.inputs]:
                    programs._checked_call(task, args)

    def test_distinguishing_boundaries(self):
        self.assertFalse(programs.pair_exists([5], 10))
        self.assertTrue(programs.pair_exists([5, 5], 10))
        self.assertEqual(programs.count_ranges([0, 0, 0], 0), 6)
        self.assertEqual(programs.best_window([-4, -2, -3], 2), -5)
        self.assertEqual(programs.other_products([0, 2, -3]), [-6, 0, 0])
        self.assertEqual(programs.other_products([0]), [1])
        self.assertIsNone(programs.runner_up([3, 3]))
        self.assertEqual(programs.last_index([-5, -5, 0], -5), 1)
        self.assertEqual(programs.rotate_left([1, 2, 3], -4), [3, 1, 2])
        self.assertFalse(programs.balanced(')('))
        self.assertEqual(programs.word_counts(' ONE\tone ONE  '), {'one': 3})
        self.assertEqual(programs.top_key({'z': -4, 'a': -4}), 'a')


if __name__ == '__main__':
    unittest.main()
