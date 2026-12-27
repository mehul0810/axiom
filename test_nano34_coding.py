"""CPU checks for the Python training split and its independent development references."""
import ast
from collections import Counter
import re
from unittest import TestCase
from unittest.mock import patch

from model.nano.tokenizer import EOS, Tokenizer
from model.nano11.sources import normal
from model.nano34 import coding


def _outputs(s, d, mode, values):
    items = [s*x+d for x in values]
    return {"forward": items, "reverse": items[::-1], "ascending": sorted(items), "sum": sum(items)}[mode]


class CodingCurriculum(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = coding.training()
        cls.dev = coding.development()

    def test_complete_split_by_pair_and_instruction(self):
        def keys(dev):
            specs = list(coding._specs(dev))
            pairs = Counter((s, d) for s, d, _ in specs)
            self.assertEqual(set(pairs.values()), {4})
            self.assertTrue(set(pairs).isdisjoint(coding.programs.RESERVED))
            return set(pairs)

        train, dev = keys(False), keys(True)
        self.assertTrue(set(coding.programs.compositions()) <= train)
        self.assertTrue(train.isdisjoint(dev))
        for i in (0, 1):
            self.assertTrue({pair[i] for pair in dev} <= {pair[i] for pair in train})

        words = {normal(q) for q, _ in self.train + self.dev}
        self.assertEqual(len(words), 7840 + 96)
        test_grams = {tuple(tokens[i:i+12]) for q, _ in self.dev for tokens in [normal(q).split()]
                      for i in range(len(tokens)-11)}
        for q, _ in self.train:
            tokens = normal(q).split()
            self.assertTrue(test_grams.isdisjoint(tuple(tokens[i:i+12]) for i in range(len(tokens)-11)))

    def test_rendered_examples_and_limits(self):
        tok = Tokenizer()
        symbols = {EOS}
        for scale, offset, mode in coding._specs(False):
            prompts = list(coding._descriptions(scale, offset, mode))
            self.assertEqual(len(prompts), 20)
            examples = [re.search(r"For \[1, -2, 0\] the answer should be (.*?)\.", p) for p in prompts]
            expected = _outputs(scale, offset, mode, [1, -2, 0])
            self.assertEqual([ast.literal_eval(m[1]) for m in examples if m], [expected]*3)
        for prompt, source in self.train + self.dev:
            answer = tok.encode(source)
            self.assertLessEqual(4+len(tok.encode(prompt))+len(answer), 256)
            symbols.update(answer)
        self.assertEqual(len(symbols), 42)

    def test_development_grading_matches_sources(self):
        cases = coding.development_cases()
        self.assertEqual([(row["prompt"], row["expected"]) for row in cases], self.dev)
        self.assertEqual(len({row["id"] for row in cases}), 96)
        self.assertEqual(Counter(row["style"] for row in cases), {0: 32, 1: 32, 2: 32})
        self.assertTrue({a for _, a in self.train}.isdisjoint(a for _, a in self.dev))
        identities = {coding.programs.reference(*spec, "n"): spec for spec in coding._specs(True)}
        for row in cases:
            self.assertEqual(row["suite"], "code")
            self.assertEqual(len(row["tests"]), 10)
            for (values,), expected in row["tests"]:
                self.assertEqual(_outputs(*identities[row["expected"]], values), expected)

    def test_verifier_rejects_corrupt_targets_before_execution(self):
        for rows in (self.train[:-1], [*self.train[1:], ("other", "malformed source")]):
            with patch.object(coding, "_rows", return_value=iter(rows)), patch("model.nano20.verify_code.check") as run:
                with self.assertRaises(ValueError):
                    coding.verify()
                run.assert_not_called()
