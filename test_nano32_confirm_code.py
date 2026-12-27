"""Check assessment wording and controls without reading predictions or running Python solutions."""
import re
import unittest

from evals import nano31_wording, nano32_code_cases as initial, nano32_confirm_code as confirm
from model.nano11.sources import normal
from model.nano21.prepare import Filter
from model.nano30 import exercises
from model.nano31 import coding as earlier
from model.nano32 import coding


class Confirmation(unittest.TestCase):
    def test_controls_and_function_pairing_match_the_original(self):
        rows, first = confirm.held(), initial.held()
        self.assertEqual(confirm.STYLES, ("specification", "email"))
        self.assertEqual([r["style"] for r in rows], ["specification"]*24 + ["email"]*24)
        self.assertEqual(len({r["id"] for r in rows + first}), 96)
        self.assertEqual(confirm.references(), initial.references())
        self.assertEqual(len({r["tests"] for r in rows}), 24)
        for row, original in zip(rows, first, strict=True):
            self.assertEqual(row.keys(), original.keys())
            for field in ("suite", "expected", "tests"):
                self.assertEqual(row[field], original[field])
            self.assertEqual(row["tests"].count("assert "), 10)

    def test_distinct_instructions_across_all_three_versions(self):
        known = {normal(q) for module in (exercises, earlier, coding)
                 for k, q, _ in module.training() if k == "code"}
        for rows in (exercises.held(), earlier.held(), *nano31_wording.variants().values(), initial.held()):
            known.update(normal(r["prompt"]) for r in rows if r["suite"] == "code")
        prompts = {normal(r["prompt"]) for r in confirm.held()}
        self.assertEqual(len(prompts), 48)
        self.assertFalse(any(map(Filter(known).matches, prompts)))

        def phrases(texts):
            for text in texts:
                words = text.split()
                for i in range(len(words)-4):
                    yield tuple(words[i:i+5])

        self.assertTrue(set(phrases(prompts)).isdisjoint(phrases(known)))

    def test_both_wordings_imply_the_same_signed_values_and_output_order(self):
        # Parse only the new instructions and compare against each frozen example.
        terms = {
            "specification": (r"raw score is (\d+) times the entry.*raw score (plus|minus) (\d+)",
                              ("increasing input position", "decreasing input position",
                               "nondecreasing numerical order", "sum of all final scores")),
            "email": (r"multiplied by (\d+).*go (up|down) by (\d+)",
                      ("order I sent them", "last input back to the first",
                       "sorted from smallest to largest", "total of the adjusted readings")),
        }
        seen = set()
        for row, (program, tests) in zip(confirm.held(), confirm.references()*2, strict=True):
            style, text = row["style"], row["prompt"]
            self.assertEqual(row["expected"], program)
            self.assertIn("process(values)", text)
            self.assertIn("Python", text)
            pattern, endings = terms[style]
            scale, sign, amount = re.search(pattern, text).groups()
            mode, = [i for i, ending in enumerate(endings) if ending in text]
            offset = int(amount) if sign in ("plus", "up") else -int(amount)
            seen.add((style, int(scale), offset, mode))
            for (values,), expected in tests:
                scores = [int(scale)*x + offset for x in values]
                result = (scores, scores[::-1], sorted(scores), sum(scores))[mode]
                self.assertEqual(result, expected)
        self.assertEqual(seen, {(style, s, d, i) for style in terms
                                for s, d in coding.RESERVED for i in range(4)})


if __name__ == "__main__":
    unittest.main()
