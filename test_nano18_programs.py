"""CPU-only checks for Nano 1.8's supervised expression decoder."""
import ast
import json
import tempfile
import unittest
from pathlib import Path

from model.nano18 import program_data, programs


class Screening:
    def matches(self, prompt):
        return prompt.startswith('Implement run(')


class TestPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            cls.audit, cls.rows, cls.dev = program_data.train(Screening(), Path(directory))
            cls.model = json.loads((Path(directory) / 'programs.json').read_text())

    def test_grammar_probes_and_screening(self):
        lessons = list(program_data.lessons())
        self.assertEqual({entry[0] for entry in lessons}, set(programs.forms()))
        self.assertEqual(len(lessons), len(programs.forms()))
        self.assertEqual(self.audit['excluded'], len(lessons))
        self.assertEqual(self.audit['behavior_checks'], sum(len(entry[1]) for entry in lessons))
        self.assertGreaterEqual(self.audit['behavior_checks'], 3 * len(lessons))
        prompts = [q for q, _ in self.rows + self.dev]
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertFalse(any(Screening().matches(q) for q in prompts))
        self.assertGreater(self.audit['accuracy'], .4)
        self.assertGreater(self.audit['coverage'], .7)

    def test_trusted_body_corresponds_to_rendered_ast(self):
        for label, rule in programs.forms().items():
            source = programs.render(label, 'run', [])
            tree = ast.parse(source)
            self.assertEqual(ast.dump(rule.body), ast.dump(tree.body[0].body[-1].value), label)
            self.assertEqual([arg.arg for arg in rule.args.args],
                             [arg.arg for arg in tree.body[0].args.args])

    def test_prompt_styles(self):
        for prompt, expected in [
            ('Implement reverseString(data: str) -> str', 'def reverseString(data):\n    return data[::-1]'),
            ('Write Python code to find the greatest common divisor. assert hcf(8, 6) == 2',
             'def hcf(a, b):\n    import math\n    return math.gcd(a, b)'),
            ('def f(s: str):\n    """Count the vowels in this text."""',
             programs.render('vowels', 'f', ['s'])),
            ('Write a Python function named shout that converts a string to uppercase.',
             'def shout(s):\n    return s.upper()'),
            ('Implement anagram("bat", "tab") -> True',
             'def anagram(a, b):\n    return sorted(a) == sorted(b)'),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(programs.predict(self.model, prompt), expected)

    def test_capture_avoidance(self):
        self.assertEqual(programs.render('sum_list', 'sum', ['_sum']),
                         'def sum(_sum):\n    from builtins import sum as __sum\n    return __sum(_sum)')
        self.assertEqual(programs.render('squares', 'calc', ['x']),
                         'def calc(x):\n    return [_x ** 2 for _x in x]')
        self.assertEqual(programs.render('root', 'root', ['math']),
                         'def root(math):\n    import math as _math\n    return _math.sqrt(math)')

    def test_untrusted_or_unsupported_requests(self):
        for prompt in [
            'Implement f(x=side_effect()) to double a number.',
            'Implement f() to sum a list.',
            'def count(x = side_effect()): return x',
            'def __import__(n):\n    """Square the number."""',
            'def square(*arguments): pass',
            'def sum_list(**kw): pass',
            'Write a JavaScript function to test a palindrome.',
            'Write a Python function.',
            'Python function ' + 'a' * 6001,
            'A red boat is tied up at a dock.',
        ]:
            with self.subTest(prompt=prompt[:100]):
                self.assertIsNone(programs.predict(self.model, prompt))
        self.assertIsNone(programs.render('sum_list', 'run', ['x): pass']))
        self.assertIsNone(programs.render('add', 'run', ['x', 'x']))
        self.assertIsNone(programs.predict({}, 'Implement factorial(n)'))


if __name__ == '__main__':
    unittest.main()
