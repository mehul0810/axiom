"""Synthetic CPU checks for the post-hoc diagnostic."""
import unittest

import numpy as np

from evals import nano35_stability as s


class StabilityTests(unittest.TestCase):
    def test_masked_input_matches_training(self):
        data = dict(paragraphs=["blue sky " * i for i in range(1, 62)],
                    train=[("missing", "sky outside?", None)] * 5)
        spec, batch = s.first_batch(data)
        self.assertEqual(spec, s.features.lexicon(data))
        rows, _, _ = s.features.examples(data, spec)
        _, indices = next(s.budget.schedule(list(map(len, rows)), batch=s.train.BATCH,
                                            epochs=1, seed=s.prepare.SEED))
        expected = s.batches.masked([rows[i] for i in indices], np.random.default_rng(s.prepare.SEED))
        for lhs, rhs in zip(batch, expected, strict=True):
            np.testing.assert_array_equal(lhs, rhs)
        self.assertGreater(np.count_nonzero(batch[-1]), 0)

    def test_matched_gathers(self):
        table, upstream, repeated, unique = s.probe_inputs()
        np.testing.assert_array_equal(table[repeated], table[unique])
        self.assertEqual(upstream.shape, table[unique].shape)
        self.assertEqual(len(set(unique)), len(unique))
        self.assertLess(len(set(repeated)), len(repeated))
        self.assertEqual(list(map(s.fingerprint, s.probe_inputs())),
                         list(map(s.fingerprint, (table, upstream, repeated, unique))))

    def test_detect_single_bit_change_and_incomplete_runs(self):
        x = np.array([1], np.float32)
        rows = [dict(a=s.fingerprint(x), b=s.fingerprint(x)) for _ in range(s.REPEATS)]
        self.assertEqual(s.counts(rows), dict(leaves=2, changed=0, distinct=1))
        rows[-1]["a"] = s.fingerprint(np.nextafter(x, np.float32(2)))
        self.assertEqual(s.counts(rows), dict(leaves=2, changed=1, distinct=2))
        with self.assertRaises(ValueError):
            s.counts(rows[:-1])
        rows[-1].pop("a")
        with self.assertRaises(ValueError):
            s.counts(rows)
        with self.assertRaises(ValueError):
            s.fingerprint(np.array([np.nan]))


if __name__ == "__main__":
    unittest.main()
