from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import probe


class BlockProbe(unittest.TestCase):
    def test_swiglu_layout(self):
        x = np.array([[1., 2.]])
        gate = np.eye(2)[[0, 1, 1, 0]]
        down = np.array([[2., 3.]])
        expected = 4 / (1 + np.exp(-1)) + 6 / (1 + np.exp(-2))
        np.testing.assert_allclose(probe.reference(x,gate,down), [[expected]])

    def test_single_bad_case_cannot_hide_in_mean(self):
        y = np.ones((4,16))
        x = y.copy()
        x[0] *= 1.011
        self.assertFalse(probe.parity(x,y)['passed'])
        self.assertTrue(probe.parity(y,y)['passed'])
        for bad in (np.zeros_like(y), np.full_like(y,np.nan), y[:1]):
            with self.assertRaises(ValueError):
                probe.parity(x,bad)

    def test_balanced_order(self):
        counts = Counter((i,order[0]) for i,order in probe.schedule())
        self.assertEqual(len(counts), 8)
        self.assertEqual(set(counts.values()), {4})

    def test_wrong_checkpoint(self):
        with self.assertRaises(ValueError):
            probe.matrices(Path(__file__))

    def test_report(self):
        data = json.loads(Path(__file__).with_name('results.json').read_text())
        self.assertEqual(data['script_sha256'], probe.sha(Path(probe.__file__)))
        self.assertEqual(data['checkpoint_sha256'], probe.CHECKSUM)
        self.assertEqual([r['positions'] for r in data['runs']], list(probe.SIZES))
        self.assertEqual(data['relative_l2_limit'], probe.LIMIT)
        for r in data['runs']:
            x = probe.inputs(r['positions'])
            self.assertEqual(r['input_sha256'], hashlib.sha256(x.tobytes()).hexdigest())
            self.assertEqual(set(r['latency']), {'CPU_ONLY','CPU_AND_NE'})
            for stats in r['latency'].values():
                samples = stats['samples_ms']
                self.assertEqual(len(samples), probe.STEPS)
                self.assertGreater(min(samples), 0)
                self.assertAlmostEqual(stats['median_ms'], np.median(samples))
                self.assertAlmostEqual(stats['p95_ms'], np.percentile(samples,95))
            self.assertEqual(set(r['parity']), {'cpu_vs_fp32','eligible_vs_cpu','eligible_vs_fp32'})
            for info in r['parity'].values():
                self.assertEqual(len(info['relative_l2']), 4)
                self.assertLessEqual(max(info['relative_l2']),probe.LIMIT)
                self.assertTrue(info['passed'])
        self.assertTrue(data['parity_passed'])
