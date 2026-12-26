"""CPU checks on synthetic Nano 2.8 examples, without weights or evaluation data."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
missing = None
try:
    from model.nano.tokenizer import BOS, EOS, Tokenizer
    from model.nano28 import freeze, numeric, prepare, train
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "tokenizers"):
        raise
    missing = exc.name


@unittest.skipIf(missing, f"Nano checks need {missing}")
class NumericalReader(unittest.TestCase):
    story = "Nia filled 6 cups and Leo filled 8 cups."
    question = "How many cups did Leo fill?"

    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer()
        cls.choice = numeric.Proposal("14", (6, 8), "calculate")

    def test_every_training_directive_and_layout_preserves_operands(self):
        for cue in prepare.DIGITS:
            for layout in range(4):
                with self.subTest(cue=cue, layout=layout):
                    prompt = prepare.prior.combine(self.story, self.question, cue, layout)
                    self.assertEqual((self.story, self.question, (6, 8)), numeric.parse(prompt))

    def test_requires_unambiguous_digits_only_request(self):
        prompt = self.story + " " + self.question
        for suffix in ("", " Give the answer.", " Answer in Roman numerals.", " Give the units."):
            self.assertIsNone(numeric.parse(prompt + suffix), suffix)
        prompt += " Respond with digits only."
        for conflict in ("Include units.", "Give a reason.", "Use Roman numerals.",
                         "Show your work.", "Return JSON.", "How many did Nia fill?"):
            self.assertIsNone(numeric.parse(prompt + " " + conflict), conflict)
        for value in ("-6", "6.2", "6%", "six", "1,006", "8"):
            self.assertIsNone(numeric.parse(prompt.replace("6", value)), value)

    def test_both_decisions_must_clear_the_margin(self):
        prompt = self.story + " " + self.question + " Answer with one number."
        params = dict(prior=0, intent={"bias": -1}, extract={"exclusive": 2}, margin=1)
        self.assertEqual(numeric.Proposal("8", (6, 8), "quantity"), numeric.propose(params, prompt))
        self.assertIsNone(numeric.propose(dict(params, margin=1.1), prompt))
        self.assertIsNone(numeric.propose(dict(params, extract={}), prompt))
        prompt = self.story + " How many cups did they fill altogether? Answer with one number."
        params.update(intent={"bias": 1}, compute={"two_+": 2}, extra=[])
        self.assertEqual(self.choice, numeric.propose(params, prompt))
        self.assertIsNone(numeric.propose(dict(params, compute={}), prompt))

    def test_preserves_specialists_unfinished_and_numeric_answers(self):
        for route in ("program", "compute", "literal", "quantity", "calculate"):
            before = ("8 cups", True, 4, route)
            self.assertEqual(before, numeric.apply(self.tok, before, self.choice, 64))
        for draft in ("99", " 12 ", "８", "-8", "+ 8", "−8 cups", "about - 8", ".8 cups",
                      "8.5", "8/2", "8%", "6 and 8", "6 + 8 = 14", "８ cups"):
            before = (draft, True, 4, "fallback")
            self.assertEqual(before, numeric.apply(self.tok, before, self.choice, 64), draft)
        before = ("8 cups", False, 4, "fallback")
        self.assertEqual(before, numeric.apply(self.tok, before, self.choice, 64))

    def test_only_reachable_formatted_values_survive_and_eos_must_fit(self):
        for draft, value, route in (("8 cups", "8", "normalize"), ("There are 48.", "48", "normalize"),
                                    ("99 cups", "14", "calculate"), ("cups", "14", "calculate")):
            cap = 7 + len(self.tok.encode(value)) + 1
            for source in ("fallback", "evidence", "grounded"):
                with self.subTest(draft=draft, source=source):
                    before = (draft, True, 7, source)
                    self.assertEqual(before, numeric.apply(self.tok, before, None, cap))
                    self.assertEqual(before, numeric.apply(self.tok, before, self.choice, cap-1))
                    self.assertEqual((value, True, cap, route), numeric.apply(self.tok, before, self.choice, cap))


@unittest.skipIf(missing, f"Nano checks need {missing}")
class Training(unittest.TestCase):
    def test_disjoint_holdout_families_and_intact_numerical_pairs(self):
        rows = [dict(family=f"scene-{i}") for i in range(48) for _ in range(10)]
        for kind in ("numbers", "language"):
            parts = prepare.split(rows, kind)
            self.assertEqual(parts, prepare.split(rows, kind))
            ids = [i for group in parts.values() for i in group]
            self.assertEqual(len(ids), len(set(ids)))
            groups = {name: {rows[i]["family"] for i in indices} for name, indices in parts.items()}
            fitted = groups["train"] | groups.get("causal", set())
            self.assertEqual(12, len(groups["dev"]))
            self.assertFalse(fitted & groups["dev"])
            if kind == "language":
                self.assertEqual(10, len(groups["test"]))
                self.assertFalse(groups["test"] & (fitted | groups["dev"]))
                self.assertEqual((78, 182), (len(parts["causal"]), len(parts["train"])))
            else:
                self.assertEqual((96, 360), (len(parts["dev"]), len(parts["train"])))
                for indices in parts.values():
                    self.assertEqual([i+1 for i in indices[::2]], indices[1::2])
        for partial in (rows[:-1], rows[:-10]):
            with self.assertRaises(ValueError):
                prepare.split(partial, "numbers")

    def test_equations_require_exact_division_and_distinct_operands(self):
        e = dict(facts=[24, 6, 3], expression=[0, 1, "//", 2, "+"])
        self.assertEqual(("7", "24 ÷ 6 = 4. 4 + 3 = 7."), prepare.proof(e))
        for program in ([0, 0, "+"], [2, 1, "//"]):
            with self.assertRaises(ValueError):
                prepare.proof(dict(e, expression=program))
        with self.assertRaisesRegex(ValueError, "final quantity"):
            prepare.proof(dict(facts=[9, 6, 3], expression=[0, 1, "-", 2, "-"]))

    def test_masks_predict_document_content_or_answer_and_final_eos(self):
        tok = Tokenizer()
        texts = ["Short.", "A longer paragraph. " * 14]
        rows = prepare.encode_prose(texts, tok)
        tokens, mask = train.causal(rows)
        self.assertEqual(0, tokens.shape[1] % 32)
        self.assertEqual((2, tokens.shape[1]-1), mask.shape)
        for i, text in enumerate(texts):
            self.assertEqual(BOS, tokens[i, 0])
            self.assertEqual(len(rows[i])-1, mask[i].sum())
            self.assertEqual([*tok.encode(text), EOS], tokens[i, 1:][mask[i] == 1].tolist())
            self.assertTrue((tokens[i, 1:][mask[i] == 0] == BOS).all())
        pairs = list(train.encode_pairs(tok, [(texts[0], "8"), (texts[1], "15 cups")]))
        tokens, mask = train.prior.base.masked(pairs)
        for i, answer in enumerate(("8", "15 cups")):
            self.assertEqual([*tok.encode(answer), EOS], tokens[i, 1:][mask[i] == 1].tolist())
        for invalid in ("   ", "long " * 500):
            with self.assertRaises(ValueError):
                prepare.encode_prose([invalid], tok)

    def test_complete_grid_prioritizes_retention_then_computation_then_pairs(self):
        trials = [dict(scale=s, dev=dict(losses=0, by_kind={"compute": 4},
                                        pairs=3, exact=10, loss=1.)) for s in train.GRID]
        trials[0]["dev"].update(losses=1, by_kind={"compute": 9})
        trials[1]["dev"].update(pairs=5)
        trials[2]["dev"].update(by_kind={"compute": 5}, exact=12)
        trials[3]["dev"].update(by_kind={"compute": 5}, pairs=4)
        self.assertEqual(trials[3], train.best(trials))
        for broken in (trials[:-1], trials[::-1], [trials[0], *trials[:-1]]):
            with self.assertRaises(ValueError):
                train.best(broken)

    def test_frozen_arrays_require_the_original_key_and_content(self):
        data = b"synthetic dependency"
        digest = sha256(data).hexdigest()
        key = "packed-" + digest + "-0"
        entry = dict(keys=[key], sha256=digest)
        manifest = dict(arrays={"features": entry})
        cache = Mock()
        cache.get.return_value = data
        self.assertEqual({"dep.2.6." + key: data}, freeze.dependencies(cache, manifest))
        cache.get.assert_called_once_with("2.6", key)
        for invalid in (None, b"changed"):
            cache.get.return_value = invalid
            with self.assertRaisesRegex(ValueError, "dependency"):
                freeze.dependencies(cache, manifest)
        cache.get.return_value = data
        for keys in ([], ["other"], [key, key]):
            entry["keys"] = keys
            with self.assertRaisesRegex(ValueError, "single immutable array"):
                freeze.dependencies(cache, manifest)


if __name__ == "__main__":
    unittest.main()
