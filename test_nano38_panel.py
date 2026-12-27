"""Check the crossover design and overlap without training files, weights or predictions."""
from collections import Counter
import re
import unittest
from unittest.mock import patch

from evals import nano36_panel, nano37_panel, nano38_panel as panel
import test_nano35_reading_panel as reading
import test_nano36_panel as evidence


class IndependentPanel38(unittest.TestCase):
    def test_crossover_and_missing_fact_contracts(self):
        # Use the same schema, sequence limits and within-panel seven-word
        # overlap checks as the previous two independent panels.
        with patch.object(evidence, "panel", panel):
            checks = evidence.IndependentPanel36()
            checks.test_crossover_schema()
            checks.test_disjoint_stories()
            checks.test_missing_facts()

    def test_disjoint_from_both_previous_panels(self):
        def passages(module):
            for pair in module.pairs():
                yield pair[1]
                yield pair[4]
            for context, fact, distractor, _, _ in module._EVIDENCE:
                yield context + " " + fact
                yield context + " " + distractor

        seen = {span for old in (nano36_panel, nano37_panel)
                for text in passages(old) for span in reading.phrases(text)}
        for i, text in enumerate(passages(panel)):
            self.assertTrue(seen.isdisjoint(reading.phrases(text)), i)

    def test_choice_balance_and_order(self):
        current = panel.rows()
        old = nano37_panel.rows()
        for name in ("style", "position", "skill", "change"):
            self.assertEqual([r[name] for r in current], [r[name] for r in old])
        for group in (current[:80], current[80:]):
            self.assertEqual(len({r["expected"].casefold() for r in group}), 80)
            counts = Counter(r["choices"].index(r["expected"]) for r in group)
            self.assertEqual(counts, {i: 20 for i in range(4)})

    def test_missing_fact_contrasts(self):
        counts = Counter()
        for i, ((_, label), (no, _)) in enumerate(panel.missing()):
            hits = re.findall(r"\b"+label+r"\b", no, re.I)
            self.assertIn(hits, ([], [label]))
            counts[i % 2, bool(hits)] += 1
        self.assertEqual(counts, {(i, value): 10 for i in (0, 1) for value in (False, True)})
        self.assertEqual(len({p[0][1].casefold() for p in panel.missing()}), 40)


if __name__ == "__main__":
    unittest.main()
