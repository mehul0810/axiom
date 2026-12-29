"""Tests for adaptive scheduling, exact direct projections and benchmark evidence."""
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from axiom.runtime import scheduling
from evals.open_compare import direct_observed, meets_56_target, swap_summary


class ScheduleTests(unittest.TestCase):
    def test_joint_threshold(self):
        result = dict(metal=True, direct=True, median_decode_tps=80, count=70, minimum_span_s=1,
                      system_swap=swap_summary("1000\nused = 1M\n1001\nused = 1M"),
                      changed_mlx_outputs=[], peak_mlx_bytes=16*2**30-1)
        self.assertTrue(meets_56_target(result))
        for samples in ("1000\nused = 1M\n1594\nused = 1M", "1000\nused = 1M\n1001\nused = 2M"):
            self.assertFalse(meets_56_target({**result, "system_swap": swap_summary(samples)}))
        for key, bad in (("system_swap", {}), ("minimum_span_s", 120), ("direct", False), ("median_decode_tps", 79.999),
                         ("changed_mlx_outputs", ["one"]), ("peak_mlx_bytes", 16*2**30)):
            self.assertFalse(meets_56_target({**result, key: bad}))

    def test_policy(self):
        choose = scheduling.choose_policy
        self.assertEqual(choose(60, 0, 0, "", False), (7, True))
        self.assertEqual(choose(60, 2048, 0, "high swap use", False), (8, True))
        self.assertEqual(choose(60, 200, 128, "rising swap", False), (8, False))
        self.assertEqual(choose(None, 0, 0, "", False), (8, False))
        for reason in ("eco mode", "serious thermal state", "low power mode", "high one-minute load"):
            self.assertFalse(choose(60, 0, 0, reason, False)[1])
        self.assertFalse(choose(60, 0, 0, "", True)[1])

    def test_live_planner_suppresses_boost_on_swap_growth_and_unknown_power(self):
        import axiom_resources as resources
        token = scheduling.policy.set((8, False))
        self.addCleanup(scheduling.policy.reset, token)
        planner = resources.Planner()
        with (patch.dict(os.environ, AXIOM_EXPERT_RESIDENCY="adaptive"),
              patch.object(resources.sys, "platform", "darwin"),
              patch.object(resources, "_load", return_value=0),
              patch.object(resources, "_working_set", return_value=None),
              patch.object(resources, "_power", side_effect=[("nominal", False)] * 2 + [(None, False)]),
              patch.object(resources, "memory_sample", side_effect=[(50, 0), (50, 128), (50, 0)])):
            planner.before_load()
            self.assertEqual(scheduling.policy.get(), (7, True))
            planner(10).check()
            self.assertEqual(scheduling.policy.get(), (8, False))
            planner(10).check()
            self.assertEqual(scheduling.policy.get(), (7, False))

    def test_priority_cleanup_on_cancellation(self):
        token = scheduling.policy.set((8, True))
        self.addCleanup(scheduling.policy.reset, token)
        lib = Mock()
        with patch.object(scheduling, "_darwin", return_value=lib):
            with self.assertRaises(GeneratorExit):
                with scheduling.request_priority() as raised:
                    self.assertTrue(raised)
                    raise GeneratorExit()
        lib.pthread_override_qos_class_end_np.assert_called_once_with(
            lib.pthread_override_qos_class_start_np.return_value)

    def test_daemon_eco_then_balanced(self):
        from axiom_daemon import SharedModelServer
        token = scheduling.policy.set((8, True))
        self.addCleanup(scheduling.policy.reset, token)
        seen = []
        def generate(*args, **kwargs):
            seen.append(scheduling.policy.get()[1])
            return "ready", "stop"
        server = SharedModelServer(lambda: (SimpleNamespace(axiom_mapped_layers=8), None),
                                   lambda: None, generate)
        for eco in (True, False):
            server.handle(dict(op="generate", messages=[dict(role="user", content="hi")], eco=eco))
        self.assertEqual(seen, [False, True])

    def test_staging_only_cannot_certify_direct(self):
        stats = dict(sync_blocks=1, tight_blocks=0, short_pages=1, medium_pages=1,
                     expert_rows=256, expert_calls=16, metal_calls=16)
        report = dict(engine="axiom", packed=True, mapped_bytes=1024, mapped_layers=8,
                      rows=[{"generation_tokens": 2}], schedule=stats, modules={"_axiom_gather.so": "a"*64})
        self.assertFalse(direct_observed(report))
        stats["direct_calls"] = 8
        self.assertTrue(direct_observed(report))
        report["rows"].append({"generation_tokens": 2})
        self.assertFalse(direct_observed(report))
        stats["direct_calls"] = 16
        self.assertTrue(direct_observed(report))
        stats["direct_calls"] = 24
        self.assertFalse(direct_observed(report))


@unittest.skipUnless(os.getenv("AXIOM_TEST_MOE_GPU") == "1" and
                     os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive", "requires 35B Metal")
class DirectTests(unittest.TestCase):
    def test_exact_projection_bytes(self):
        import mlx.core as mx
        from axiom.runtime.residency import ExpertStore
        from axiom.runtime.metal_rows import extension
        from axiom_models import resolve_model_path

        _, path, _ = resolve_model_path("qwen35-35b-a3b", capability="chat")
        store = ExpertStore(path, metal=True)
        ids = mx.array([[[0, 35, 255, 0, 8, 67, 221, 102]]], mx.uint32)
        for i in range(32, 40):
            offsets = [off for name in ("gate", "up", "down") for off in store.arrays(i, name)]
            bank = extension().Rows(store.file.fileno(), offsets)
            masked = bank.gather(mx.array([256], dtype=mx.uint32))
            self.assertTrue(mx.all(masked == 0).item(), i)
            reference = store.layer(i, dict(expert_calls=0, expert_rows=0))(ids, False)
            for pair, shape in ((True, (1, 1, 1, 1, 2048)), (False, (1, 1, 8, 1, 512))):
                x = mx.random.normal(shape, dtype=mx.bfloat16, key=mx.random.key(i))
                expected = reference(x, pair)
                result = bank.direct(ids, x)
                self.assertTrue(mx.array_equal(expected.view(mx.uint8), result.view(mx.uint8)).item(), i)
            with self.assertRaises(ValueError):
                bank.direct(ids, mx.zeros((2048,), mx.float32))
