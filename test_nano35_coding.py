"""Check the filter curriculum and its split without executing any generated code."""
import ast
from collections import Counter
import re
from unittest import TestCase
from unittest.mock import patch

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal
from model.nano35 import coding


def _grams(prompt):
    words = normal(prompt).split()
    return {tuple(words[i:i+12]) for i in range(len(words)-11)}


def _expected(spec, xs):
    k, keep, expr, mode = spec
    mapped = {
        "n": lambda x: x, "2 * n": lambda x: 2*x, "-n": lambda x: -x,
        "abs(n)": abs, "n * n": lambda x: x*x, "n + 1": lambda x: x+1,
        "3 * n": lambda x: 3*x, "n - 1": lambda x: x-1,
    }
    results = [mapped[expr](x) for x in xs if (x % k == 0) == keep]
    return {"forward": results, "reverse": results[::-1], "ascending": sorted(results),
            "sum": sum(results)}[mode]


class FilterCurriculum(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = coding.training()
        cls.dev = coding.development_cases()

    def test_training_inherits_only_approved_affine_targets(self):
        prior = coding.prior.training()
        old = {a for _, a in prior}
        counts = Counter(a for _, a in self.train)
        self.assertEqual({a for a, n in counts.items() if n == 4}, old)
        self.assertEqual(Counter(counts.values()), {4: 392, 8: 288})
        reserved = {coding.programs.reference(s, d, m, "n")
                    for s, d in coding.programs.RESERVED for m in coding.programs.MODES}
        self.assertTrue(reserved.isdisjoint(counts))
        self.assertTrue(set(counts).isdisjoint(r["expected"] for r in self.dev))
        prompts = [q for q, _ in self.train+prior]
        grams = set().union(*map(_grams, prompts))
        for row in self.dev:
            self.assertTrue(grams.isdisjoint(_grams(row["prompt"])))
        prompts.extend(r["prompt"] for r in self.dev)
        self.assertEqual(len(prompts), len(set(map(normal, prompts))))

    def test_split_withholds_a_complete_predicate(self):
        train = list(coding._specs(False))
        dev = list(coding._specs(True))
        self.assertEqual({(k, keep) for k, keep, *_ in dev}, {(6, False)})
        self.assertNotIn((6, False), {(k, keep) for k, keep, *_ in train})
        self.assertEqual(len(set(dev)), 24)
        self.assertEqual(len(set(train)), 288)
        self.assertTrue({spec[2:] for spec in dev} <= {spec[2:] for spec in train})
        self.assertTrue(all("n % 6 != 0" not in source for _, source in self.train))
        self.assertEqual([row["expected"] for row in self.dev[::2]],
                         [coding._source(*spec) for spec in dev])

    def test_independent_oracles_examples_and_limits(self):
        for dev in (False, True):
            for spec in coding._specs(dev):
                for (xs,), expected in coding._checks(spec):
                    self.assertEqual(expected, _expected(spec, xs))
                if not dev:
                    examples = [re.search(r"For instance, (\[.*?\]) gives (.*?)\.", p)
                                for p in coding._prompts(*spec)]
                    samples = [m.groups() for m in examples if m]
                    self.assertEqual(len(samples), 1)
                    inputs, output = map(ast.literal_eval, samples[0])
                    self.assertEqual(output, _expected(spec, inputs))
        tok = Tokenizer()
        for prompt, source in self.train + [(r["prompt"], r["expected"]) for r in self.dev]:
            self.assertLessEqual(4 + len(tok.encode(prompt)) + len(tok.encode(source)), 256)

    def test_development_pairs_and_assertions(self):
        self.assertEqual(len(set(r["id"] for r in self.dev)), 48)
        for a, b in zip(self.dev[::2], self.dev[1::2], strict=True):
            self.assertEqual((a["style"], b["style"]), ("specification", "email"))
            self.assertEqual(a["expected"], b["expected"])
            self.assertEqual(a["tests"], b["tests"])
            tree = ast.parse(a["tests"])
            self.assertEqual(sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                                 and node.func.id == "process" for node in ast.walk(tree)), 10)
            self.assertEqual(a["tests"].count("assert items =="), 10)

    def test_verifier_checks_every_target_and_rejects_drift(self):
        with patch("model.nano20.verify_code.check", return_value={"functions": 704}) as run:
            self.assertEqual(coding.verify(), {"functions": 704})
            records, = run.call_args.args
            self.assertEqual(len(records), 704)
            self.assertTrue(all(len(tests) == 10 for _, tests in records))
            self.assertEqual(len({repr(tests) for _, tests in records}), len(records))
            run.reset_mock()
            duplicate = [*self.train[:-1], (self.train[0][0], self.train[-1][1])]
            for rows in (duplicate, self.train[:-1]):
                with patch.object(coding, "training", return_value=rows), self.assertRaises(ValueError):
                    coding.verify()
            with patch.object(coding, "development_cases",
                              return_value=[dict(self.dev[0], tests="pass"), *self.dev[1:]]):
                with self.assertRaises(ValueError):
                    coding.verify()
            run.assert_not_called()
