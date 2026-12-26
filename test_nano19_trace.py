"""Reader and corpus regressions using original examples only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model.nano19 import trace, trace_data


class _Exclude:
    def __init__(self, prompt=None):
        self.prompt = prompt

    def matches(self, prompt):
        return prompt == self.prompt


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            cls.stats, cls.train, cls.dev = trace_data.train(_Exclude(), folder)
            cls.weights = json.loads(Path(folder, "trace.json").read_text())

    def test_corpus_balance_split_and_replay(self):
        self.assertEqual((len(self.train), len(self.dev)), (2560, 160))
        rows = self.train + self.dev
        self.assertEqual(len({" ".join(q.casefold().split()) for q, _ in rows}), len(rows))
        self.assertTrue({a for _, a in self.train}.isdisjoint(a for _, a in self.dev))
        for q, answer in rows:
            self.assertLess(len(q), 300)
            self.assertEqual(trace.predict(self.weights, q), answer, q)
        for (q, a), (r, b) in zip(rows[::2], rows[1::2]):
            self.assertNotEqual(a, b)
            self.assertEqual(trace.parse(q)[0], trace.parse(r)[0])
            self.assertEqual([d[0] for d in trace.parse(q)[1]], [d[0] for d in trace.parse(r)[1]])

    def test_held_prompt_excludes_entire_counterfactual_group(self):
        with TemporaryDirectory() as folder:
            _, tr, dv = trace_data.train(_Exclude(self.train[0][0]), folder)
            self.assertEqual(tr, self.train[4:])
            self.assertEqual(dv, self.dev)

    def test_new_names_worded_number_and_swapped_arguments(self):
        pair = "def go_1(q): return q-1\ndef GoTwo(z): return 1+z"
        self.assertEqual(trace.predict(self.weights, f"Which one adds one?\n{pair}"), "GoTwo")
        self.assertEqual(trace.predict(self.weights, f"{pair}\nWhich function subtracts 1?"), "go_1")
        self.assertIsNone(trace.predict(self.weights, f"{pair}\nWhich subtracts the input from 1?"))
        compare = "def u(start, end): return end-start\ndef v(day, night): return day-night"
        self.assertEqual(trace.predict(self.weights, f"{compare}\nWhich returns the first minus the second?"), "v")

    def test_two_step_substitution_repeated_constant(self):
        q = """def left(x):
    v = x + 2
    return 2 * v
Which function doubles then adds 2?
def right(z: int) -> int:
    partial = z * 2
    return partial + 2"""
        self.assertEqual(trace.predict(self.weights, q), "right")
        self.assertEqual(trace.predict(self.weights, q.replace("doubles then adds 2", "adds 2 then doubles")), "left")

    def test_boundary_bool_and_tie(self):
        pair = """def under(q):
    if q < 84:
        return True
    return False
def inclusive(x): return 84 >= x"""
        self.assertEqual(trace.predict(self.weights, f"{pair}\nWhich function returns True for 84?"), "inclusive")
        self.assertEqual(trace.predict(self.weights, f"{pair}\nWhich function returns False for 84?"), "under")
        self.assertIsNone(trace.predict(self.weights, f"{pair}\nWhich function returns 1 for 84?"))
        self.assertIsNone(trace.predict(self.weights, f"{pair}\nWhich function returns True for 80?"))

    def test_abstain_on_unsafe_ambiguous_or_unsupported(self):
        for code in ("x + 1", "1 + x", "x ** 100000", "x // 0", "other(x)", "x.real", "x + unknown",
                     "__import__('os')", "x.__class__()", "-" * 800 + "x"):
            q = f"Which function adds 1?\ndef up(x): return x + 1\ndef down(x): return {code}"
            self.assertIsNone(trace.predict(self.weights, q), q)
        for q in (
                "def abs(x): return abs(x)\ndef b(x): return -x\nWhich returns the absolute value?",
                "def f(x): return x+1\ndef f(y): return y-1\nWhich adds 1?",
                "Which adds 1?\ndef f(x): return x+1",
                "Which adds 1?\ndef f(x): return x+1\ndef b(x): return x-1\ndef c(x): return x",
                "Which adds 1?\ndef f(x): return x+1\ndef b(x):\n    hidden = 1//0\n    return x",
                "Which function is faster?\ndef f(x): return x+1\ndef b(x): return x-1",
                "Which adds 1?\ndef f(x): return x+1\ndef b(x): return x-1\nWhich subtracts 1?"):
            self.assertIsNone(trace.predict(self.weights, q), q)


if __name__ == "__main__":
    unittest.main()
