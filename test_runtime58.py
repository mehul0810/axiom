"""Acceptance boundaries for the adaptive M1 Max backend."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_resources as resources
from axiom.runtime import backend, metal_rows, scheduling
from evals.ane_router import eligible_for_routing
from evals.open_compare import timing_summary


class RuntimeTests(unittest.TestCase):
    def test_power_reads_live_state_without_loading_metal(self):
        with (patch.dict(os.environ, AXIOM_EXPERT_RESIDENCY="adaptive"),
              patch.object(resources.sys, "platform", "darwin"),
              patch.object(resources.subprocess, "run", return_value=SimpleNamespace(stdout=b"[1,true]")) as run,
              patch.object(metal_rows, "extension") as extension):
            extension.cache_info.return_value.currsize = 0
            self.assertEqual(resources._power(), ("fair", True))
            extension.assert_not_called()
            extension.cache_info.return_value.currsize = 1
            extension.return_value.power.side_effect = [(0, False), (3, True), (4, False), AttributeError()]
            self.assertEqual(resources._power(), ("nominal", False))
            self.assertEqual(resources._power(), ("critical", True))
            run.assert_called_once()
            self.assertEqual(resources._power(), ("fair", True))
            self.assertEqual(resources._power(), ("fair", True))
            self.assertEqual(run.call_count, 3)

    def test_native_memory_preserves_units_unknowns_and_critical_stop(self):
        self.addCleanup(scheduling.policy.reset, scheduling.policy.set(scheduling.policy.get()))
        with (patch.object(resources, "_loaded_sensors") as sensors,
              patch.object(resources, "_shell_memory_sample", return_value=(None, None)) as fallback,
              patch.object(resources.sys, "platform", "darwin"),
              patch.object(resources, "_power", return_value=("nominal", False))):
            sensors.return_value.memory.side_effect = [
                (40, 2048 << 20), (7, 0), (-1, 0), (True, 0), (50, -1),
                (101, 1), AttributeError(), RuntimeError(), OSError(),
            ]
            self.assertEqual(resources.memory_sample(), (40, 2048))
            with self.assertRaisesRegex(RuntimeError, "critical memory pressure"):
                resources.Planner().before_load()
            fallback.assert_not_called()
            for _ in range(7):
                self.assertEqual(resources.memory_sample(), (None, None))
            self.assertEqual(fallback.call_count, 7)

    def test_lookup_requires_healthy_live_policy_and_headroom(self):
        self.addCleanup(scheduling.policy.reset, scheduling.policy.set((7, True)))
        with (patch.dict(os.environ, AXIOM_EXPERT_RESIDENCY="adaptive", AXIOM_SPECULATION="lookup"),
              patch.object(resources.sys, "platform", "darwin"),
              patch.object(resources, "_load", side_effect=[None, 0, 0, 0]),
              patch.object(resources, "_working_set", return_value=0.25),
              patch.object(resources, "_power", return_value=("nominal", False)),
              patch.object(resources, "memory_sample", side_effect=[(70, 0), (70, 0), (70, 0), (70, 3000)])):
            self.assertFalse(resources.Planner()(100).signals_known)
            self.assertFalse(backend.allow_lookup(2048))
            resources.Planner("eco")(100)
            self.assertFalse(backend.allow_lookup(2048))
            resources.Planner()(100)
            self.assertFalse(backend.allow_lookup(128))
            self.assertTrue(backend.allow_lookup(512))
            resources.Planner()(100)
            self.assertFalse(backend.allow_lookup(2048))

    def test_neural_engine_requires_both_exactness_and_lower_roundtrip(self):
        plan = dict(preferred=["MLNeuralEngineComputeDevice"], same_top8=128,
                    same_scores=True, roundtrip_us=40)
        result = dict(samples=128, mlx_us=50, CPU_AND_NE=plan)
        self.assertTrue(eligible_for_routing(result))
        for key, value in (("preferred", ["MLCPUComputeDevice"]), ("same_top8", 127),
                           ("same_scores", False), ("roundtrip_us", 50), ("roundtrip_us", 0)):
            with patch.dict(plan, {key: value}):
                self.assertFalse(eligible_for_routing(result))

    def test_timing_summary_does_not_impute_missing_text(self):
        rows = [dict(ttft=i, request_to_text_s=None if i == 1 else i+1, request_s=22)
                for i in range(1, 21)]
        stats = timing_summary(rows)
        self.assertEqual(stats["ttft"], dict(count=20, p50=10.5, p95=19))
        self.assertEqual(stats["request_to_text_s"]["count"], 19)
        self.assertEqual(stats["total_request_s"], 440)
        self.assertNotIn("footprint_bytes", stats)
        with self.assertRaises(ValueError):
            timing_summary([dict(ttft=float("nan"))])

    def test_compaction_cannot_cross_matrix_threshold(self):
        self.addCleanup(scheduling.policy.reset, scheduling.policy.set((8, False)))
        for count in (0, 8, 56, 64, 1016, 1023, 1025, 4104):
            self.assertFalse(metal_rows.compact_prefill(count))
        for tokens in (128, 129, 256, 512):
            self.assertTrue(metal_rows.compact_prefill(8 * tokens))
            self.assertFalse(metal_rows.direct_prefill(8 * tokens))
        for schedule in ((7, True), (7, False), (8, True)):
            scheduling.policy.set(schedule)
            self.assertFalse(metal_rows.compact_prefill(128 * 8))


@unittest.skipUnless(os.getenv("AXIOM_TEST_MOE_GPU") == "1" and
                     os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive", "requires 35B Metal")
class ProjectionTests(unittest.TestCase):
    def test_compact_matrix_projections_equal_staged_bytes(self):
        import mlx.core as mx
        from axiom.runtime.residency import ExpertStore
        from axiom_models import resolve_model_path

        self.addCleanup(scheduling.policy.reset, scheduling.policy.set(scheduling.policy.get()))
        _, path, _ = resolve_model_path("qwen35-35b-a3b", capability="chat")
        with resources.model_session("benchmark"):
            full = ExpertStore(path, metal=True).layer(39, dict(expert_calls=0, expert_rows=0))
            scheduling.policy.set((8, False))
            counters = dict(expert_calls=0, expert_rows=0)
            compact = ExpertStore(path, metal=True, adaptive=True).layer(39, counters)
            for tokens, unique in ((128, 8), (129, 137), (256, 255), (512, 256)):
                count = tokens * 8
                ids = mx.sort(((mx.arange(count, dtype=mx.uint32) % unique) * 31) % 256)
                staged, packed = full(ids, True), compact(ids, True)
                for pair, width in ((True, 2048), (False, 512)):
                    x = mx.random.normal((count, 1, width), dtype=mx.bfloat16,
                                         key=mx.random.key(tokens + width))
                    a, b = staged(x, pair), packed(x, pair)
                    self.assertTrue(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item(), tokens)
                    del a, b, x
                del staged, packed
            self.assertEqual(counters["compact_calls"], 4)
            self.assertEqual(counters["staged_rows_saved"], 4 * 256 - (8 + 137 + 255 + 256))
