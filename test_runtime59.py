"""Checks for scorer failure, cache bounds, device admission and packet evidence."""
from contextlib import nullcontext
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, MagicMock, patch

import axiom_cache
import axiom_resources
from axiom.runtime import ane, orchestration as runtime, scheduling
from evals.open_compare import memory_check, reference_58, runtime_peaks, split_observed


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(scheduling.policy.reset, scheduling.policy.set((7, True)))
        self.mx = SimpleNamespace(get_active_memory=lambda: runtime.PEAK_LIMIT - runtime.DRAFT_RESERVE,
                                  get_cache_memory=lambda: 0, get_memory_limit=lambda: runtime.PEAK_LIMIT,
                                  set_cache_limit=Mock(return_value=1024))

    def test_draft_budget_checks_before_admission_and_respects_lower_limits(self):
        with patch.dict(os.environ, AXIOM_SPECULATION="ane"):
            model = SimpleNamespace(axiom_mapped_layers=8)
            self.assertTrue(runtime.allow_draft(self.mx, model, 512))
            self.assertFalse(runtime.allow_draft(self.mx, model, 128))
            self.assertFalse(runtime.allow_draft(self.mx, SimpleNamespace(axiom_mapped_layers=7), 512))
            with patch.object(self.mx, "get_cache_memory", return_value=1):
                self.assertFalse(runtime.allow_draft(self.mx, model, 512))
            with patch.object(self.mx, "get_memory_limit", return_value=runtime.PEAK_LIMIT - 1):
                self.assertFalse(runtime.allow_draft(self.mx, model, 512))
            scheduling.policy.set((8, True))
            self.assertFalse(runtime.allow_draft(self.mx, model, 512))
            self.assertFalse(runtime.draft_headroom(None))

    def test_context_policy(self):
        with patch.object(sys, "platform", "darwin"):
            plan = SimpleNamespace(signals_known=True, reason="", blocked="")
            self.assertTrue(runtime.allow_context("semantic", plan))
            self.assertFalse(runtime.allow_context(None, plan))
            plan.reason = "high swap use"
            self.assertTrue(runtime.allow_context("ane", plan))
            for reason in ("rising swap", "high swap use, eco mode", "low system memory"):
                plan.reason = reason
                self.assertFalse(runtime.allow_context("ane", plan))
            plan.reason = ""
            plan.signals_known = False
            self.assertFalse(runtime.allow_context("semantic", plan))

    def test_scratch_lifetime_and_exception(self):
        with self.assertRaises(GeneratorExit):
            with runtime.scratch_budget(self.mx):
                self.assertTrue(runtime.compact_staging.get())
                self.mx.set_cache_limit.assert_called_with(1024)
                raise GeneratorExit
        self.assertFalse(runtime.compact_staging.get())
        self.mx.set_cache_limit.assert_called_with(1024)
        self.mx.set_cache_limit.reset_mock()
        with patch.object(self.mx, "get_active_memory", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            with runtime.scratch_budget(self.mx):
                pass
        self.mx.set_cache_limit.assert_not_called()

    def test_prefix_staging_uses_same_budget(self):
        model = Mock(axiom_mapped_layers=8)
        model.side_effect = lambda *a, **kw: self.assertTrue(runtime.compact_staging.get())
        self.mx.stream = lambda _: nullcontext()
        self.mx.array = lambda a: a
        self.mx.eval = self.mx.clear_cache = Mock()
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=self.mx), "mlx.core": self.mx,
                                      "mlx_lm.generate": SimpleNamespace(generation_stream=None)}):
            axiom_cache._prefill(model, [], list(range(512)), 512)
        model.assert_called_once()
        self.assertFalse(runtime.compact_staging.get())


class ScorerTests(unittest.TestCase):
    def test_reject_bad_input_before_launch(self):
        with patch.object(ane.subprocess, "Popen") as launch, ane.DraftScorer() as rank:
            for row in ([0.] * 3, [float("inf")] * 4, [-10.] * 4):
                self.assertIsNone(rank([row, row]))
            self.assertIsNone(rank([[0.] * 4] * 17))
            launch.assert_not_called()

    def test_worker_cleanup_and_accounting(self):
        for peak, value in ((0, 1), (ane.MAX_FOOTPRINT + 1, 0), (1, float("nan"))):
            child = MagicMock()
            child.__enter__.return_value = child
            child.stdin.write.return_value = 256
            with patch.object(ane.select, "select", return_value=([1], [], [])), \
                    patch.object(ane.os, "read", return_value=ane._DRAFT.pack(peak, *([value] * 16))):
                with ane.DraftScorer() as rank:
                    rank.child = child
                    self.assertIsNone(rank([[0.] * 4] * 2))
                    self.assertTrue(rank.failed)
                    self.assertEqual(rank.peak_bytes, peak)
                    self.assertIsNone(rank.child)
                    child.stdin.close.assert_called_once()

    def test_timeout_kills_unresponsive_worker_and_rejects_unknown_peak(self):
        child = MagicMock()
        child.__enter__.return_value = child
        child.stdin.write.return_value = 256
        child.wait.side_effect = ane.subprocess.TimeoutExpired("score", 0.2)
        with patch.object(ane.select, "select", return_value=([], [], [])), ane.DraftScorer() as rank:
            rank.child = child
            self.assertIsNone(rank([[0.] * 4] * 2))
            self.assertTrue(rank.failed)
            self.assertIsNone(rank.child)
            child.kill.assert_called_once()

    def test_context_requires_eligible_worker_and_well_formed_results(self):
        query = [0.] * 511 + [1.]
        good = ane._CONTEXT.pack(10, *([0.5] * 32))
        with patch.object(ane, "_ready", return_value=True), patch.object(ane.subprocess, "run") as run:
            run.return_value.stdout = good
            self.assertEqual(ane.context_scores(query, [query, query]), [0.5, 0.5])
            self.assertEqual(len(run.call_args.kwargs["input"]), 1024 * 32 * 4)
            run.return_value.stdout = good[:-1]
            self.assertIsNone(ane.context_scores(query, [query, query]))
            run.side_effect = ane.subprocess.CalledProcessError(2, "score")
            self.assertIsNone(ane.context_scores(query, [query, query]))

    def test_packet_accounting(self):
        rows = [dict(peak_mlx_bytes=800, lookup={}, prompt_tokens=257, step=128)]
        run = dict(load_peak_bytes=900, rows=rows, peak_physical_bytes=1000, peak_process_rss_bytes=700,
                   loaded_bytes=600, mapped_bytes=300, mapped_layers=8, schedule=dict(split_calls=16), metal_backend=dict(compiler="metal4"))
        self.assertEqual(runtime_peaks(run)["mlx"], 900)
        result = dict(count=70, changed_mlx_outputs=[], direct=True, fused_prefill=True, recurrent=True)
        self.assertFalse(reference_58(run))
        self.assertTrue(split_observed(run))
        self.assertFalse(split_observed(dict(run, schedule=dict(split_calls=1))))
        with patch("evals.open_compare.reference_58", return_value=True):
            self.assertEqual(memory_check(run, dict(run, peak_process_rss_bytes=701), result)["rss"], 1)
            self.assertEqual(memory_check(run, dict(run, load_peak_bytes=901), result)["load"], 1)
            self.assertIsNone(memory_check(run, dict(run, peak_physical_bytes=None), result))
            self.assertIsNone(memory_check(run, run, dict(result, changed_mlx_outputs=["case"])))
        rows[0]["lookup"] = dict(scorer_peak_bytes=10)
        self.assertEqual(runtime_peaks(run)["physical"], 1010)
        rows[0]["lookup"]["scorer_failed"] = True
        self.assertIsNone(runtime_peaks(run))
