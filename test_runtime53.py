"""Adaptive scheduling never changes the number of visible tokens."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from axiom.runtime import moe
from evals.open_compare import adaptive_observed


class AdaptiveTests(unittest.TestCase):
    def test_packed_baseline_alone_cannot_pass(self):
        report = dict(engine="axiom", packed=True)
        self.assertFalse(adaptive_observed(report))
        stats = dict(sync_blocks=9, tight_blocks=0, short_pages=0, medium_pages=10)
        self.assertTrue(adaptive_observed(dict(report, schedule=stats)))
        self.assertFalse(adaptive_observed(dict(report, engine="native", schedule=stats)))
        for key, value in (("medium_pages", 0), ("sync_blocks", 0), ("tight_blocks", -1)):
            self.assertFalse(adaptive_observed(dict(report, schedule={**stats, key: value})))

    def test_growth(self):
        for offset in range(514):
            for incoming in (1, 3, 64, 127, 128, 257, 2048):
                end = offset + incoming
                capacity = offset + moe.cache_step(offset, incoming)
                self.assertGreaterEqual(capacity, end)
                self.assertLessEqual(capacity, ((end + 255) // 256) * 256)
        self.assertEqual([moe.cache_step(0, x) for x in (1, 64, 65, 128, 129, 257)],
                         [64, 64, 128, 128, 256, 512])

    def test_prefill_headroom(self):
        budget = 4 << 30
        self.assertFalse(moe.tight_prefill(2 << 30, budget))
        self.assertTrue(moe.tight_prefill(2560 << 20, budget))
        self.assertTrue(moe.tight_prefill(3 << 30, budget))
        self.assertTrue(moe.tight_prefill(0, budget))
        self.assertTrue(moe.tight_prefill(1, 0))
