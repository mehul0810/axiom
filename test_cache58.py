"""Adaptive single-session checkpoint tests using a replayable CPU decoder."""
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from axiom_cache import PromptCache
from axiom_daemon import DaemonStream
from axiom.runtime.scheduling import policy


class AdaptiveCacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, AXIOM_EXPERT_RESIDENCY="adaptive"))
        self.enterContext(patch("axiom_cache._prefill", self.prefill))
        self.addCleanup(policy.reset, policy.set((7, True)))
        self.model = SimpleNamespace(model_type="qwen3_5_moe", axiom_mapped_layers=7, make_cache=list)
        self.tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages)
        self.cache = PromptCache(context=16384)
        self.replayed = []

    def prefill(self, model, layers, tokens, step):
        self.assertEqual(len(tokens) % step, 0)
        checkpoint = tuple(layers or ()) + tuple(tokens)
        self.replayed.append(len(tokens))
        return checkpoint, list(checkpoint)

    def generate(self, model, tokenizer, *, prompt, max_tokens, prefill_step_size,
                 prompt_cache=None, logits_processors=None):
        # The decoder must still see every input token and the full penalty
        # window. Simulate its in-place writes to the recurrent state.
        self.assertEqual((prompt_cache or []) + prompt, self.ids)
        self.assertGreaterEqual(len(prompt), 20 if logits_processors else 1)
        self.assertEqual(max_tokens, 32)
        if prompt_cache is not None:
            self.assertEqual(len(prompt_cache) % prefill_step_size, 0)
            prompt_cache.append(-1)
        yield SimpleNamespace(text="ok", finish_reason="stop")

    def turn(self, ids, **kwargs):
        self.ids = ids
        list(self.cache.stream(self.model, self.tokenizer, self.generate, ids, 32, [],
                               logits_processors=[object()], **kwargs))
        self.cache.commit()
        return self.cache.reused_tokens

    def test_context_probe_reports_actual_steps_and_skipped_windows(self):
        from axiom_resources import Plan
        from evals import context_probe

        mx = Mock()
        mx.get_peak_memory.return_value = 1024
        self.enterContext(patch.dict(sys.modules, {"mlx": SimpleNamespace(core=mx), "mlx.core": mx}))
        self.enterContext(patch.object(context_probe, "make_repetition_processors", return_value=[object()]))
        self.enterContext(patch.object(context_probe, "footprint", return_value=2048))
        ids = list(range(2000))
        self.enterContext(patch.object(context_probe, "packet", return_value=(ids, len(ids))))

        def generate(*args, **kwargs):
            self.assertEqual((kwargs.get("prompt_cache") or []) + kwargs["prompt"], ids)
            yield SimpleNamespace(token=42, text="MARIGOLD", finish_reason="stop")

        def trial(plan, size):
            return context_probe.measure(self.model, self.tokenizer, generate, lambda _: plan, 16384, size)

        healthy = Plan(16, 1024, "", "", profile="high")
        a, b = trial(healthy, 2048)["trials"]
        self.assertEqual((a["step"], a["planner_ceiling"], b["reused_tokens"]), (512, 1024, 1536))
        self.assertTrue(b["exact_recall"])
        pressure = Plan(16, 128, "high swap use", "", profile="low")
        self.assertIn("skipped", trial(pressure, 8192))
        self.assertEqual(trial(pressure, 2048)["trials"][1]["reused_tokens"], 0)

    def test_repeated_edits_keep_only_complete_stable_chunks(self):
        head = list(range(1100))
        prompts = [head + [tail] * 700 for tail in range(4)]
        self.assertEqual([self.turn(ids) for ids in prompts], [0, 0, 1024, 1024])
        self.assertEqual(self.replayed, [1536, 1024, 0, 0])
        self.assertEqual(self.cache.stats(), dict(checkpoints=4, hits=2, reused_tokens=2048,
                                                  retained_tokens=1024))
        # A growing conversation can advance to newer checkpoints again.
        longer = prompts[-1] + [8] * 400
        self.assertEqual(self.turn(longer), 1024)
        self.assertEqual(self.turn(longer), 2048)
        self.assertEqual(self.turn([9] + longer[1:]), 0)
        self.assertEqual(self.cache.stats()["retained_tokens"], 2048)

    def test_long_context_limits_change_only_the_resident_copy(self):
        ids = list(range(16352))
        self.assertEqual(self.turn(ids), 0)
        self.assertEqual(self.turn(ids), 15872)
        policy.set((8, False))
        self.assertEqual(self.turn(ids), 0)
        self.assertEqual(self.turn(ids), 8192)
        self.assertEqual(self.cache.stats()["retained_tokens"], 8192)
        policy.set((7, True))
        self.assertEqual(self.turn(ids), 8192)
        self.assertEqual(self.turn(ids), 15872)
        self.assertEqual(self.turn(ids, prefill_step_size=128), 0)
        self.assertIsNone(self.cache._saved)
        self.assertEqual(self.turn(ids), 0)

    def test_exact_boundary_and_no_reuse_across_changes(self):
        ids = list(range(1555))  # One token shy of a third chunk plus penalty window.
        self.assertEqual(self.turn(ids), 0)
        self.assertEqual(self.turn(ids), 1024)
        self.assertEqual(self.turn(ids, trimmed=True), 0)
        self.assertEqual(self.turn(ids, enable_thinking=True), 0)
        self.assertEqual(self.turn(ids, prefill_step_size=256), 0)
        self.assertEqual(self.turn(ids, prefill_step_size=256), 1280)
        self.tokenizer = object()
        self.assertEqual(self.turn(ids, prefill_step_size=256), 0)
        self.model = SimpleNamespace(**vars(self.model))
        self.assertEqual(self.turn(ids, prefill_step_size=256), 0)
        self.cache.clear()
        self.assertEqual(sum(self.cache.stats().values()), 0)
        self.assertEqual(self.turn(ids, prefill_step_size=256), 0)
        stream = self.cache.stream(self.model, self.tokenizer, self.generate, ids, 32, [],
                                   prefill_step_size=256)
        next(stream)
        stream.close()
        self.cache.discard()
        self.assertEqual(self.turn(ids, prefill_step_size=256), 0)

    def test_reset_cannot_be_undone_when_a_stream_finishes(self):
        self.ids = list(range(1800))
        stream = self.cache.stream(self.model, self.tokenizer, self.generate, self.ids, 32, [])
        next(stream)
        self.cache.clear()
        list(stream)
        self.cache.commit()
        self.assertEqual(sum(self.cache.stats().values()), 0)
        self.assertEqual(self.turn(self.ids), 0)

    def test_only_the_adaptive_35b_changes_checkpoint_placement(self):
        for mode, mapped in (("metal", 7), ("adaptive", 0)):
            with self.subTest(mode=mode, mapped=mapped), patch.dict(os.environ, AXIOM_EXPERT_RESIDENCY=mode):
                self.model.axiom_mapped_layers = mapped
                self.cache.clear()
                self.assertEqual([self.turn([1] * 1100 + [n] * 700) for n in range(3)], [0, 0, 0])
                self.assertEqual(self.cache.stats()["retained_tokens"], 1536)

    def test_daemon_capability_rotation_and_pressure(self):
        daemon = DaemonStream(self.generate, [object()], 16384)
        self.ids = list(range(1800))

        def request(token, **options):
            list(daemon(self.model, self.tokenizer, self.ids, 32, cache_token=token, **options))
            return daemon.commit()

        first = request("new")
        second = request(first["cache_token"])
        self.assertEqual(second["reused_tokens"], 1536)
        self.assertEqual(request(first["cache_token"])["reused_tokens"], 0)
        self.assertEqual(daemon.cache.stats()["hits"], 0)
        self.assertEqual(request("new", context_limit=4096), {})
        self.assertIsNone(daemon.cache._saved)


if __name__ == "__main__":
    unittest.main()
