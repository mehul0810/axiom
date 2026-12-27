"""Offline admission and composition checks. No generated answer is executed here."""
import ast
import unittest
from unittest.mock import patch

from evals.nano30_tasks import admissible
from model.nano20 import verify_code
from model.nano21.prepare import Filter
from model.nano30 import exercises
from model.nano31 import coding


class Coding(unittest.TestCase):
    def test_diagnostic_wording_preserves_every_function_and_test(self):
        from evals import nano31_wording as wording
        new = wording.variants()
        self.assertEqual(list(new), list(wording.MODES))
        known = {q for _,q,_ in coding.training()}
        old = coding.held()
        for block in new.values():
            for a,b in zip(old,block,strict=True):
                self.assertNotEqual(a["prompt"],b["prompt"])
                self.assertNotIn(b["prompt"],known)
                self.assertEqual(dict(b,prompt=a["prompt"]),a)

    def test_deterministic_turns_with_ten_cases_per_function(self):
        train, held = coding.training(), coding.held()
        self.assertEqual(train, coding.training())
        self.assertEqual(held, coding.held())
        self.assertEqual(len(train), 768)
        self.assertEqual(len(held), 24)
        self.assertEqual(len({r["id"] for r in held}), 24)
        for suite, _, answer in train:
            self.assertEqual(suite, "code")
            self.assertIsNotNone(admissible(answer))
        for row in held:
            self.assertEqual(row["suite"], "code")
            self.assertIsNotNone(admissible(row["expected"]))
            assertions = [n for n in ast.walk(ast.parse(row["tests"])) if isinstance(n, ast.Assert)]
            self.assertEqual(len(assertions), 10)
        with patch.object(verify_code, "check", return_value="verified") as gate:
            self.assertEqual(coding.verify(), "verified")
        records, = gate.call_args.args
        self.assertEqual([a for a, _ in records], [a for _, _, a in train] + [r["expected"] for r in held])
        self.assertEqual(len({repr(tests) for _, tests in records}), 792)
        self.assertTrue(all(len(tests) == 10 for _, tests in records))

    def test_exclusions_across_versions_and_behavioral_reservations(self):
        protected = [r for r in exercises.held() + coding.held() if r["suite"] == "code"]
        forbidden = Filter({coding.normal(row[k]) for row in protected for k in ("prompt", "expected")})
        for suite, q, a in exercises.training() + coding.training():
            if suite == "code":
                self.assertFalse(forbidden.matches(q))
                self.assertFalse(forbidden.matches(a))
        # Every withheld operation is missing from training across all four output forms.
        def operations(test):
            return {repr(tests) for _, _, tests in list(coding._programs(test))[::4]}
        trained, withheld = operations(False), operations(True)
        self.assertEqual((len(trained), len(withheld)), (192, 6))
        self.assertTrue(trained.isdisjoint(withheld))

    def test_answers_for_short_and_odd_length_inputs(self):
        expected = {
            ("slice", 0, 4): [4, 1, 9],
            ("slice", 1, 3): [-3, 0, -4],
            ("pair", 1, 0): [-3, -2, 3, -4],
            ("pair", 4, 1): [-2, 0],
            ("edit", 2, 0): [-1, 1, 3, 1, 5],
            ("edit", 1, 4): [4, 1, 3, 0, 4],
        }
        self.assertEqual(set(expected), {(f, *key) for f, group in coding._RESERVED.items() for key in group})
        for args, results in expected.items():
            self.assertEqual(coding._oracle(*args, []), [])
            self.assertEqual(coding._oracle(*args, [-2, 1, 3, 0, 4]), results)
        self.assertEqual(coding._oracle("pair", 4, 1, [5]), [])
        self.assertEqual(coding._oracle("slice", 1, 3, [-1, 5]), [1, -5])

    def test_incomplete_duplicate_or_unverified_data_fails_closed(self):
        first = next(coding._programs(False))
        for bad, error in (([first], "Missing"), ([first, first], "Duplicate"),
                           ([("prompt", "z " * 512, [])], "does not fit")):
            with patch.object(coding, "_programs", return_value=bad), self.assertRaisesRegex(ValueError, error):
                coding.training()
        with patch.object(verify_code, "check", side_effect=RuntimeError("sandbox unavailable")):
            with self.assertRaisesRegex(RuntimeError, "sandbox unavailable"):
                coding.verify()


if __name__ == "__main__":
    unittest.main()
