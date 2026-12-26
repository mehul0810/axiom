"""Development isolation, counterexamples and independent Unicode checks for Nano 2.1."""
import ast
from collections import Counter
from random import Random
import unittest
from unittest.mock import patch

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano21 import code_data as data


class Reserve:
    """Reject one answer as well as one prompt and require pair-level rejection."""

    def __init__(self):
        self.denied = []

    def matches(self, text):
        if not self.denied or len(self.denied) == 1 and text.startswith("def ") and "return " in text:
            self.denied.append(text)
        return text in self.denied


def structure(code):
    # Ignore both function names and parameter names/annotations.
    tree = ast.parse(code)
    (fn,) = tree.body
    params = tuple(a.arg for a in fn.args.args)
    aliases = dict(zip(params, ("input_0", "input_1")))
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            n.id = aliases.get(n.id, n.id)
    return fn.name, params, tuple(ast.dump(stmt) for stmt in fn.body)


class CodeLessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reserve = Reserve()
        cls.train, cls.dev, cls.checks = data.build(cls.reserve)

    def test_paired_lessons_and_probe_alignment(self):
        self.assertEqual((len(self.train), len(self.dev)), (12288, 128))
        rows = self.train + self.dev
        self.assertEqual(len(set(normal(q) for q, _ in rows)), len(rows))
        self.assertEqual([a for q, a in rows], [a for a, _ in self.checks])
        self.assertEqual(len(self.reserve.denied), 2)
        self.assertTrue(set(self.reserve.denied).isdisjoint(x for row in rows for x in row))
        tok = Tokenizer()
        self.assertGreaterEqual(sum(len(tok.encode(a)) + 1 for _, a in self.train), 505000)
        self.assertLessEqual(max(len(tok.encode(q)) + len(tok.encode(a)) + 4 for q, a in rows), 384)
        repairs = 0
        for i in range(0, len(rows), 2):
            (a, first), (b, second) = self.checks[i:i+2]
            self.assertEqual(a.splitlines()[0], b.splitlines()[0])
            self.assertEqual(len(first), 10)
            self.assertEqual(len({repr(x) for x, _ in first}), 10)
            self.assertEqual([x for x, _ in first], [x for x, _ in second])
            self.assertNotEqual(first, second)
            if b in rows[i][0]:
                self.assertIn(a, rows[i+1][0])
                repairs += 1
        self.assertGreater(repairs, 500)

    def test_distinct_name_style_frames_and_normalized_bodies(self):
        def inventory(rows):
            names, params, bodies = zip(*(structure(a) for _, a in rows))
            self.assertEqual(set(Counter(names).values()), {2})
            return set(names), {p for args in params for p in args}, set(bodies)

        train = inventory(self.train)
        dev = inventory(self.dev)
        for training, validation in zip(train, dev, strict=True):
            self.assertTrue(training.isdisjoint(validation))
        self.assertEqual(len(dev[2]), 128)
        prior = data.old._chains() + data.old.previous._chains()
        self.assertTrue(dev[2].isdisjoint(structure(data._body(c))[2] for c in prior))
        self.assertTrue(set(data._DEV_STYLES).isdisjoint(data._STYLES + data._REPAIRS))

    def test_final_sigma_and_combining_marks(self):
        for mode, expected in (("lower", "ος"), ("title", "Ος"), ("swapcase", "ος")):
            self.assertEqual(data._reference((mode,), ("ΟΣ",)), expected)
            for text in ("ΟΣΑ", "ΟΣ\u0301", "XΣ\u0301Z", "ΑΣ'Α", "ΣΑ ΟΣ"):
                self.assertEqual(data._reference((mode,), (text,)), getattr(text, mode)())

    def test_independent_reference_and_distinct_draws(self):
        rng = Random(61)
        for kind in ("int", "str", "list"):
            self.assertNotEqual(data._probes(kind, None, rng), data._probes(kind, None, rng))
        probes = data._probes("list", "int", rng)
        with patch.dict(data.old._REFERENCE, {"right": data.old._REFERENCE["left"]}):
            with self.assertRaisesRegex(ValueError, "Independent reference failed"):
                data._checks(("right",), probes)
