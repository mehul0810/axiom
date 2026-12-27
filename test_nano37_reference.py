"""Tiny numerical changes and swapped CPU measurements must remain visible."""
from copy import deepcopy
import math
import unittest

from evals import nano37_reference as ref


class Precision(unittest.TestCase):
    def setUp(self):
        row = ref.load(ref.old.REPORT)["runs"][1]
        self.rows = [row,*(dict(deepcopy(row),model=ref.KEY) for _ in range(2))]

    def test_reference_inputs(self):
        self.assertTrue(all(ref.check(self.rows).values()))
        self.assertRaises(ValueError,ref.check,self.rows[::-1])
        self.assertRaises(ValueError,ref.check,self.rows[:2])

    def test_two_matching_invalid_results_are_not_a_reference(self):
        for field,value in (("loss",-1.),("loss",float("inf")),("loss",False),("token_digest","")):
            rows = deepcopy(self.rows)
            for row in rows[1:]:
                row["host"][field] = value
            self.assertRaises(ValueError,ref.check,rows)
        for row in self.rows[1:]:
            row.pop("mlx_digest")
        self.assertRaises(ValueError,ref.check,self.rows)

    def test_preserve_differences_in_tokens_or_summation(self):
        self.rows[2]["host"]["token_digest"] = "0"*64
        self.assertFalse(ref.check(self.rows)["matched"])
        for row in self.rows[1:]:
            row["host"]["loss"] = math.nextafter(row["host"]["loss"],math.inf)
        self.assertFalse(ref.check(self.rows)["nonincreasing"])
        self.assertFalse(ref.check(self.rows)["unchanged"])
