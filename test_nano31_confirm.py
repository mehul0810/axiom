"""CPU-only checks from the 24 public exercise instructions and synthetic verdicts."""
from copy import deepcopy
import unittest

from evals import nano31_confirm as confirm
from model.nano31 import coding


class IndependentPython(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=i, suite="code", prompt=row["prompt"])
                      for i, row in enumerate(coding.held())]

    def test_manual_results_for_each_operation_and_output(self):
        values = [-4, 7, 2, -3, 0, -6, 5]
        expected = [[16, 49, 4], [0, 6, -5], [-11, 5, 5, -3, 6, -11],
                    [-28, -6, 0], [16, 7, 2, 9, 0, 36, 5], [-3, 7, 3, -3, 1, -5, 5]]
        for i, result in enumerate(expected):
            variants = result, result[::-1], sorted(result), sum(result)
            for j, answer in enumerate(variants):
                prompt = self.cases[4 * i + j]["prompt"]
                self.assertEqual(confirm.oracle(prompt, values), answer)
                self.assertEqual(confirm.oracle(prompt, []), 0 if j == 3 else [])
        self.assertEqual(confirm.oracle(self.cases[4]["prompt"], [-8]), [8])
        self.assertEqual(confirm.oracle(self.cases[12]["prompt"], [7]), [])
        with self.assertRaises(ValueError):
            confirm.oracle(self.cases[0]["prompt"].replace("three", "four"), values)

    def test_distinct_inputs_and_distinguishable_outputs(self):
        inputs = confirm.lists()
        self.assertEqual(inputs, confirm.lists())
        self.assertEqual(len(set(map(tuple, inputs))), 64)
        signatures = set()
        for row in self.cases:
            probes = confirm.probes(row, inputs)["tests"]
            self.assertEqual(probes.count("assert "), 64)
            self.assertEqual(probes.count("repr(result) == "), 64)
            signatures.add(probes)
        self.assertEqual(len(signatures), 24)
        self.assertEqual(confirm.groups(self.cases), [list(range(i, i+4)) for i in range(0, 24, 4)])
        with self.assertRaises(ValueError):
            confirm.groups(self.cases[:-1] + [dict(self.cases[0], id=23)])

    def test_reversals_cannot_cancel_in_the_aggregate(self):
        groups = confirm.groups(self.cases)
        votes = {r["id"]: "passed" if r["id"] < 4 else "failed" for r in self.cases}
        base = dict(positive_controls=24, decisions={k: votes.copy() for k in confirm.tasks.MODELS})
        key = confirm.tasks.KEY
        other = deepcopy(base)
        other["decisions"][key].update({0: "failed", 4: "passed"})
        row = confirm.summary(groups, base, other)[key]
        self.assertEqual((row["lost"], row["gained"], row["changed"], row["both"]), (1, 1, 2, 3))
        self.assertEqual(row["per_composition"], [3, 1, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            confirm.summary(groups, base, dict(other, positive_controls=23))
        other["decisions"][key][0] = "rejected"
        with self.assertRaises(ValueError):
            confirm.summary(groups, base, other)
        del other["decisions"][key][0]
        with self.assertRaises(ValueError):
            confirm.summary(groups, base, other)


if __name__ == "__main__":
    unittest.main()
