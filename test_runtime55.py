"""Regression checks for the optional native Metal expert path."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evals.open_compare import meets_target, metal_observed


class TargetTests(unittest.TestCase):
    def test_joint_thresholds(self):
        limit = int(17.5 * 2**30)
        good = dict(metal=True, count=70, changed_mlx_outputs=[],
                    median_decode_tps=70, peak_mlx_bytes=limit-1)
        self.assertTrue(meets_target(good))
        for key, value in (("metal", False), ("count", 21), ("changed_mlx_outputs", ["one"]),
                           ("peak_mlx_bytes", limit), ("median_decode_tps", 69.99),
                           ("median_decode_tps", None)):
            self.assertFalse(meets_target({**good, key: value}))

    def test_cpu_demand_cannot_substitute(self):
        schedule = dict(sync_blocks=9, tight_blocks=0, short_pages=10, medium_pages=0,
                        expert_calls=4, expert_rows=32)
        run = dict(engine="axiom", packed=True, schedule=schedule, mapped_bytes=1024,
                   modules={"_axiom_gather.so": "a" * 64})
        self.assertFalse(metal_observed(run))
        schedule["metal_calls"] = 3
        self.assertFalse(metal_observed(run))
        schedule["metal_calls"] = 4
        self.assertTrue(metal_observed(run))
        self.assertFalse(metal_observed(dict(run, modules={})))
        self.assertFalse(metal_observed(dict(run, mapped_bytes=0)))


@unittest.skipUnless(os.getenv("AXIOM_TEST_MOE_GPU") == "1" and
                     os.getenv("AXIOM_EXPERT_RESIDENCY") in ("metal", "adaptive"), "requires built Metal extension")
class GatherTests(unittest.TestCase):
    def test_sparse_duplicate_and_unaligned_rows(self):
        import mlx.core as mx
        import numpy as np
        from axiom.runtime.metal_rows import extension
        from axiom.runtime.residency import ExpertStore, FIRST_LAYER
        from axiom_models import resolve_model_path

        _, path, _ = resolve_model_path("qwen35-35b-a3b", capability="chat")
        ref = ExpertStore(path)
        src = ExpertStore(path, metal=True)
        names = ("gate", "up", "down")
        ids = [0, 35, 255, 0, 8, 67, 221, 102]
        for layer in range(FIRST_LAYER, 40):
            offsets = [off for name in names for off in src.arrays(layer, name)]
            bank = extension().Rows(src.file.fileno(), offsets)
            with self.assertRaises(ValueError):
                bank.gather(mx.arange(257, dtype=mx.uint32))
            gate, up, down = [ref.arrays(layer, name) for name in names]
            expected = [np.concatenate((g[ids], u[ids]), axis=1) for g, u in zip(gate, up)]
            expected.extend(d[ids] for d in down)
            result = bank.gather(mx.array(ids, dtype=mx.uint32))
            parts = [bank.projection(mx.array(ids, dtype=mx.uint32), pair) for pair in (True, False)]
            self.assertEqual([p.size * 3 // result.size for p in parts], [2, 1])
            staged = mx.concatenate(parts)
            mx.async_eval(result, staged)
            del bank
            mx.synchronize()
            np.testing.assert_array_equal(np.asarray(staged), np.asarray(result))
            np.testing.assert_array_equal(np.asarray(result),
                                          np.concatenate([a.view(np.uint32).ravel() for a in expected]))
