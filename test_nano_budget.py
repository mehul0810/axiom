"""Cross-check reusable budgeting against both unchanged Nano training loops."""
import subprocess
import sys
import unittest
from model.nano.tokenizer import Tokenizer
from model.nano16.language_data import masked
from model.nano24 import train as prior
from model.nano25 import train as recent
from model.nano_lab import budget


class BudgetTests(unittest.TestCase):
    def test_cli_rejects_unknown_flags(self):
        result = subprocess.run([sys.executable, "-B", "-m", "model.nano_lab.budget", "--invalid"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments", result.stderr)

    def test_group_order_matches_both_loops_with_ties_and_partial_batches(self):
        lengths = [7 + (i % 43) for i in range(103)]
        rows = [range(n) for n in lengths]
        for module in (prior, recent):
            with self.subTest(seed=module.SEED):
                groups = list(budget.schedule(lengths, epochs=module.EPOCHS, batch=module.BATCH,
                                              seed=module.SEED))
                if module is prior:
                    self.assertEqual(groups, list(prior.schedule([(r, None) for r in rows])))
                else:
                    self.assertEqual([g for _, g in groups], list(recent.batches(rows)))
                for e in range(module.EPOCHS):
                    self.assertEqual(sorted(i for epoch, g in groups if e == epoch for i in g),
                                     list(range(len(rows))))

    def test_counts_match_real_masks(self):
        rows = [("reading", "Where?", "At the dock."), ("replay", "Show me Python.", "print(4)")]
        report = budget.profile(rows, epochs=2, batch=2, seed=77)
        self.assertEqual(report, budget.profile(iter(rows), epochs=2, batch=2, seed=77))
        tokens, mask = masked(list(budget.encode_pairs(Tokenizer(), [(q, a) for _, q, a in rows])))
        self.assertEqual(report["targets"], 2 * int(mask.sum()))
        self.assertEqual(report["padded_positions"], 2 * tokens.size)
        self.assertEqual(report["steps"], 2)
        for i, (kind, _, _) in enumerate(rows):
            self.assertEqual(report["groups"][kind]["answer_tokens"], 2 * (int(mask[i].sum()) - 1))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            budget.profile(rows * 2, epochs=1, batch=2, seed=1)

    def test_bad_schedules_rejected(self):
        for lengths, batch, epochs in (([], 2, 1), ([0], 2, 1), ([1], 0, 2), ([1], 1, False)):
            with self.assertRaises(ValueError):
                list(budget.schedule(lengths, batch=batch, epochs=epochs, seed=1))
