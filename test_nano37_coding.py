"""Exercise semantic separation and the five-field renderer without a model or GPU."""
from collections import Counter
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from model.nano30 import exercises
from model.nano31 import coding as edits
from model.nano37 import coding


class ProgramContrasts(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = coding.examples()
        cls.train = {s for _, s in cls.rows}
        cls.dev = set(coding._labels(True))

    def test_distinguish_editing_filtering_and_mapping(self):
        operations = {
            ("conditional", "3", "include", "double", "forward"): [7, 2, -6, 4, 5, -12, 7, 0, -8, -10],
            ("filter", "3", "include", "double", "forward"): [-6, -12, 0],
            ("map", "1", "all", "double", "forward"): [14, 4, -6, 8, 10, -12, 14, 0, -16, -20],
            ("affine", "1", "add", "3", "forward"): [10, 5, 0, 7, 8, -3, 10, 3, -5, -7],
            ("affine", "1", "subtract", "3", "forward"): [4, -1, -6, 1, 2, -9, 4, -3, -11, -13],
        }
        for slots, answer in operations.items():
            with self.subTest(slots=slots):
                self.assertIn(slots, self.train)
                check = coding._checks(slots)[5]
                self.assertEqual(check[0], [[7, 2, -3, 4, 5, -6, 7, 0, -8, -10]])
                self.assertEqual(check[1], answer)
        self.assertEqual(coding.render(("affine", "1", "add", "3", "forward")),
                         "def process(values):\n    return [n + 3 for n in values]")

    def test_preserve_prior_splits_even_across_variable_renaming(self):
        # Reconstruct withheld 3.0 and 3.1 outputs from the original oracles
        # on the same inputs. Exact text comparisons miss equivalent functions.
        def signature(outputs):
            return repr(list(outputs))

        def behavior(slots):
            return signature(y for _, y in coding._checks(slots))

        xs = coding.prior._INPUTS
        old = set()
        for i in range(6):
            select = exercises._FILTERS[i][2]
            apply = exercises._MAPS[i][2]
            for _, _, aggregate in exercises._OUTPUTS:
                old.add(signature(aggregate([apply(x) for x in row if select(x)]) for row in xs))
        self.assertEqual(len(old), 24)
        self.assertEqual(sum(behavior(s) in old for s in coding.prior._labels(False)), 12)
        for family, reserved in edits._RESERVED.items():
            for i, j in reserved:
                for _, _, aggregate in edits._OUTPUTS:
                    old.add(signature(aggregate(edits._oracle(family, i, j, row)) for row in xs))
        for slots in coding._reserved_behaviors():
            old.add(behavior(slots))
        self.assertTrue(old.isdisjoint(behavior(s) for s in self.train | self.dev))

    def test_new_combinations_are_only_evaluated(self):
        modes = coding.programs.MODES
        withheld = {("conditional", "8", op, name, mode)
                    for op, name, mode in product(("include", "exclude"),
                                                  ("double", "square", "increment"), modes)}
        self.assertEqual(self.dev, withheld)
        self.assertTrue(self.dev.isdisjoint(self.train))
        pairs = coding.development()
        cases = coding.development_cases()
        self.assertEqual(len({row["id"] for row in cases}), 48)
        for pair, left, right in zip(pairs, cases[::2], cases[1::2], strict=True):
            slots = pair[0][1]
            self.assertIn(slots, withheld)
            self.assertEqual(pair[1][1], slots)
            self.assertEqual((left["style"], right["style"]), ("specification", "email"))
            self.assertEqual(left["expected"], right["expected"])
            self.assertEqual(left["expected"], coding.render(slots))
            self.assertEqual(left["tests"], right["tests"])
            self.assertEqual(left["tests"].count("assert items =="), 10)

    def test_reject_invalid_slots_and_arbitrary_source(self):
        good = ("conditional", "8", "include", "double", "sum")
        for index, value in enumerate(("map", "0", "all", "identity", "sum()")):
            invalid = (*good[:index], value, *good[index+1:])
            self.assertRaises(ValueError, coding.render, invalid)
        for invalid in (None, (), good[:4], [1]*5, (*good, "extra"),
                        ("affine", "1", "add", "3; pass", "forward"),
                        ("map", "1", "all", "n * n", "reverse")):
            self.assertRaises(ValueError, coding.render, invalid)

    def test_all_sources_and_refusal_prompts_are_checked(self):
        self.assertEqual(Counter(s[0] for s in self.train),
                         dict(affine=448, filter=444, conditional=368, map=23))
        self.assertEqual(len(self.rows), 20296)
        with patch("model.nano20.verify_code.check", return_value={"checks": 13070}) as verify:
            self.assertEqual(coding.verify(), {"checks": 13070})
            records, = verify.call_args.args
            self.assertEqual(len(records), 1307)
            self.assertEqual({src for src, _ in records},
                             {coding.render(s) for s in self.train | self.dev})
            self.assertTrue(all(len(tests) == 10 for _, tests in records))
            verify.reset_mock()
            with patch.object(coding, "unsupported", return_value=coding.unsupported()[:-1]):
                self.assertRaises(ValueError, coding.verify)
            with patch.object(coding, "examples", return_value=self.rows[1:]):
                self.assertRaises(ValueError, coding.verify)
            verify.assert_not_called()
