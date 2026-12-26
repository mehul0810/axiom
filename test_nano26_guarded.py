"""Post-trial regression tests using constructed inputs only."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals import nano26_guard_check as check, nano26_recovery as recovery
from model.nano.tokenizer import Tokenizer
from model.nano26 import guarded, selector


class Protection(unittest.TestCase):
    def test_serving_and_replay_keep_computed_answers(self):
        tok = Tokenizer()
        text = "Kim packed 3 bags with 4 pens each. How many pens did Kim pack?"
        choice = selector.Evidence("Kim packed 3 bags with 4 pens each.", "3", 3., False)
        for answer in ("12", "-12", "1.2", "12 pens", "yes", "unknown", "Kim"):
            before = (answer, True, 4, "fallback")
            self.assertEqual(guarded.Decoder.apply(tok,before,(text,choice),384),before)
            draft = check.worker.completion(*before)
            self.assertEqual(recovery.restore(text, draft, {"answer":"3"}), draft)
        self.assertEqual(selector.apply(tok, ("12",True,4,"fallback"),choice,384)[0], "3")

    def test_evidence_still_replaces_unsupported_fallback_at_full_cost(self):
        text = "Lia drove home after work. Who drove home?"
        tok = Tokenizer()
        before = ("Niko", True, 3, "fallback")
        choice = selector.Evidence("Lia drove home after work.", "Lia", 1., False)
        total = 4+len(tok.encode("Lia"))
        actual = guarded.Decoder.apply(tok,before,(text,choice),total)
        self.assertEqual(actual, ("Lia",True,total,"evidence"))
        self.assertEqual(guarded.Decoder.apply(tok,before,(text,choice),total-1),before)
        self.assertEqual(guarded.Decoder.apply(tok,before,None,total),before)
        self.assertEqual(recovery.restore(text,check.worker.completion(*before),
                                          check.worker.completion(*actual))["answer"], "Lia")

    def test_fresh_interventions_count_unchanged_and_both_directions(self):
        rows = [dict(id=i, suite="instruction", form="literal", expected=str(i)) for i in range(4)]
        changed = check.interventions(rows, [dict(answer=str(i)) for i in (4,1,2,3)],
                                      [dict(answer=str(i)) for i in (0,1,5,3)])
        self.assertEqual(changed["changed"],2)
        self.assertEqual(changed["protected_numeric"],2)
        self.assertEqual(changed["transition"]["gains"],1)
        self.assertEqual(changed["transition"]["lost_ids"],[2])

    def test_cross_section_duplicate_rejected_even_if_separate_windows_pass(self):
        rows = [dict(id=i,pair=i//2,prompt=f"Case {i}",suite="instruction",form="literal",
                     expected=str(i),section="reading" if i<80 else "computation") for i in range(120)]
        check.validate(rows)
        rows[-1]["prompt"] = rows[0]["prompt"]
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            check.validate(rows)


if __name__ == "__main__":
    unittest.main()
