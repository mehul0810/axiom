"""The 3.6 parser learns semantic slots, never tokens from a held-out function."""
from collections import Counter
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from model.nano16.prepare import shape
from model.nano21.prepare import Filter
from model.nano36 import coding


class SemanticPrograms(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = coding.examples()
        cls.train = {s for _, s in cls.rows}
        cls.pairs = coding.development()
        cls.dev = {s for pair in cls.pairs for _, s in pair}

    def test_only_approved_affine_operations(self):
        transforms = {(int(scale), int(amount)*(1 if sign == "add" else -1), mode)
                      for op, scale, sign, amount, mode in self.train if op == "affine"}
        self.assertEqual(transforms, set(coding.affine._specs(False)))
        forbidden = set(coding.programs.RESERVED) | coding.affine._DEV
        self.assertTrue({(k, d) for k, d, _ in transforms}.isdisjoint(forbidden))
        self.assertEqual(Counter(s for _, s in self.rows), {s: 16 for s in self.train})
        self.assertEqual(len(self.train), 848)

    def test_predicate_coverage_and_complete_contrast_pairs(self):
        targets = {s for s in self.train if s[0] == "filter"}
        predicates = {(d, p) for _, d, p, *_ in targets}
        self.assertEqual(predicates, set(product(map(str, range(2, 10)), ("include", "exclude")))
                         - {("6", "exclude")})
        held = {("filter", "9", action, mapping, mode)
                for action, mapping, mode in product(("include", "exclude"),
                                                      ("absolute", "square", "increment"),
                                                      coding.programs.MODES)}
        self.assertEqual(self.dev, held)
        self.assertTrue(self.dev.isdisjoint(self.train))
        for _, d, p, m, order in targets | held:
            if d != "6":
                other = "include" if p == "exclude" else "exclude"
                split = held if d == "9" and m in coding._WITHHELD else targets
                self.assertIn(("filter", d, other, m, order), split)

    def test_all_programs_differ_even_from_previously_reserved_behaviors(self):
        cases = self.dev | self.train
        targets = [coding._checks(s) for s in cases]
        self.assertEqual(len(set(map(repr, targets))), len(cases))
        previous = {("filter", "6", "exclude", verb, mode)
                    for verb, mode in product(coding._MAP, coding.programs.MODES)}
        previous.update(("affine", str(k), "add" if d > 0 else "subtract", str(abs(d)), mode)
                        for k, d in set(coding.programs.RESERVED) | coding.affine._DEV
                        for mode in coding.programs.MODES)
        self.assertTrue(set(map(repr, targets)).isdisjoint(repr(coding._checks(s)) for s in previous))
        self.assertTrue({coding.render(s) for s in cases}.isdisjoint(coding.render(s) for s in previous))

    def test_prompt_identity_and_digit_normalized_fragments(self):
        train = [q for q, _ in self.rows]
        dev = [q for pair in self.pairs for q, _ in pair]
        self.assertEqual(len(set(map(coding.normal, train + dev))), len(train) + len(dev))
        reserved = Filter(set(map(shape, dev)))
        self.assertFalse(any(reserved.matches(shape(q)) for q in train))

    def test_both_prompt_styles_share_the_same_code_and_oracle(self):
        cases = coding.development_cases()
        self.assertEqual(len(cases), 48)
        self.assertEqual(len(set(c["id"] for c in cases)), 48)
        for (left, right), a, b in zip(self.pairs, cases[::2], cases[1::2], strict=True):
            self.assertEqual(left[1], right[1])
            self.assertEqual((left[0], right[0]), (a["prompt"], b["prompt"]))
            self.assertEqual((a["style"], b["style"]), ("specification", "email"))
            self.assertEqual(a["expected"], coding.render(left[1]))
            self.assertEqual(a["expected"], b["expected"])
            self.assertEqual(a["tests"], b["tests"])
            self.assertEqual(a["tests"].count("assert items =="), 10)

    def test_reject_mixed_slots_and_code_injection(self):
        valid = ("filter", "9", "exclude", "square", "sum")
        self.assertEqual(coding.render(valid), "def process(values):\n    return sum(n * n for n in values if n % 9 != 0)")
        for index, value in enumerate(("affine", "0", "add", "n + 1", "sum()")):
            with self.assertRaises(ValueError):
                coding.render((*valid[:index], value, *valid[index+1:]))
        for invalid in (valid[:4], (*valid, "extra"), None, [1]*5):
            with self.assertRaises(ValueError):
                coding.render(invalid)

    def test_verifier_checks_all_programs_and_rejects_dropped_or_duplicate_prompts(self):
        with patch("model.nano20.verify_code.check", return_value={"functions": 872}) as run:
            self.assertEqual(coding.verify(), {"functions": 872})
            records, = run.call_args.args
            self.assertEqual(len(records), 872)
            self.assertEqual({source for source, _ in records},
                             {coding.render(s) for s in self.dev | self.train})
            self.assertTrue(all(len(tests) == 10 for _, tests in records))
            run.reset_mock()
            duplicate = [*self.rows[:-1], self.rows[-2]]
            for bad in (self.rows[:-1], duplicate):
                with patch.object(coding, "examples", return_value=bad), self.assertRaises(ValueError):
                    coding.verify()
            run.assert_not_called()
