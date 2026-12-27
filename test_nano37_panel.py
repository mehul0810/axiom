"""Recheck the prior panel contract, old story overlap and distractor balance."""
from collections import Counter
import re
import unittest
from unittest.mock import patch

from evals import nano36_panel as previous, nano37_panel as panel
import test_nano35_reading_panel as reading
import test_nano36_panel as evidence


class IndependentPanel37(unittest.TestCase):
    def test_balanced_matched_panels(self):
        # The same comparison needs the previous item counts, position
        # balance, token limits, hidden choices and matched questions.
        with patch.object(evidence, "panel", panel):
            checks = evidence.IndependentPanel36()
            checks.test_crossover_schema()
            checks.test_disjoint_stories()
            checks.test_missing_facts()

    def test_disjoint_from_previous_panel(self):
        def passages(module):
            for pair in module.pairs():
                yield pair[1]
                yield pair[4]
            for context,fact,distractor,_,_ in module._EVIDENCE:
                yield context + " " + fact
                yield context + " " + distractor

        previous_words = set().union(*(reading.phrases(p) for p in passages(previous)))
        for i, passage in enumerate(passages(panel)):
            self.assertTrue(previous_words.isdisjoint(reading.phrases(passage)), i)

    def test_ranked_answer_positions(self):
        for group in (panel.rows()[:80], panel.rows()[80:]):
            self.assertEqual(len({r["expected"].casefold() for r in group}), 80)
            counts = Counter(r["choices"].index(r["expected"]) for r in group)
            self.assertEqual(counts, {i: 20 for i in range(4)})

    def test_distractor_retains_word_half_the_time(self):
        counts = Counter()
        for i, ((_, label), (no, _)) in enumerate(panel.missing()):
            present = bool(re.search(r"\b"+label+r"\b", no, re.I))
            counts[i % 2, present] += 1
        self.assertEqual(counts, {(i, value): 10 for i in (0,1) for value in (False,True)})


if __name__ == "__main__":
    unittest.main()
