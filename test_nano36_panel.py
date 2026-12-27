"""The independent panels require no model, training files or saved answers."""
import re
import unittest
from unittest.mock import patch

from evals import nano36_panel as panel
import test_nano35_reading_panel as prior


class IndependentPanel36(unittest.TestCase):
    def test_crossover_schema(self):
        # Run the existing word-boundary, format and positional balance checks
        # against this packet without changing the earlier frozen test module.
        with patch.object(prior, "packet", panel):
            check = prior.IndependentPanel35()
            check.test_order_matches_and_hidden_answers()
            check.test_balanced_contrasts()

    def test_disjoint_stories(self):
        from evals import (reading_dev, reading_blind, nano30_blind, nano31_blind, nano32_blind,
                           nano32_confirm_blind, nano33_blind, nano34_blind, nano35_blind)
        seen = set()
        for module in (reading_dev, reading_blind, nano30_blind, nano31_blind, nano32_blind,
                       nano32_confirm_blind, nano33_blind, nano34_blind, nano35_blind):
            for pair in module.pairs():
                seen.update(prior.phrases(pair[1]), prior.phrases(pair[4]))
        cases = [(r[1], r[4]) for r in panel.pairs()]
        cases.extend((c + " " + a, c + " " + b) for c,a,b,_,_ in panel._EVIDENCE)
        for i, (a,b) in enumerate(cases):
            spans = prior.phrases(a) | prior.phrases(b)
            self.assertTrue(spans and spans.isdisjoint(seen), i)
            seen.update(spans)

    def test_missing_facts(self):
        cases, tok = panel.missing(), prior.Tokenizer()
        self.assertEqual(len(cases), 40)
        seen = {r["prompt"] for r in panel.rows()}
        for i, ((yes, label), (no, fallback)) in enumerate(cases):
            context, fact, distractor, q, answer = panel._EVIDENCE[i]
            self.assertNotEqual(yes, no)
            self.assertEqual(yes.replace(fact, distractor), no)
            self.assertEqual((label, fallback), (answer, "unknown"))
            self.assertRegex(label, "^[A-Za-z]+$")
            target = re.compile(r"\b"+label+r"\b", re.I)
            self.assertNotRegex(q, target)
            self.assertEqual(target.findall(yes), [label])
            for prompt in (yes,no):
                self.assertNotIn(prompt, seen)
                seen.add(prompt)
                self.assertEqual(prompt.count(q), 1)
                self.assertEqual(prompt.count(context), 1)
                self.assertEqual(prompt.count("unknown"), 1)
                self.assertEqual(prompt.index(q) < prompt.index(context), bool(i%2))
                ids = tok.encode(prompt)
                self.assertEqual(tok.decode(ids), prompt)
                self.assertLessEqual(len(ids)+35,256)


if __name__ == "__main__":
    unittest.main()
