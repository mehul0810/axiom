"""Checks for pinned MLX scheduling and matched report comparison."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from axiom.runtime import moe
from evals.open_compare import GRADERS, compare, swap_summary


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(os="test", packages={}, device="GPU", modules=dict.fromkeys(GRADERS, "sha"),
                         engine="axiom", packet="test", protocol="axiom-public-pilot-v1",
                         revision="pinned", cap=384, context=2048, decoding="greedy",
                         thinking=False, repetition_penalty=1.08, repetition_window=20,
                         rows=[dict(id=str(i), suite=str(i // 3), prompt_tokens=17,
                                    prompt_ids_sha256=str(i), step=128, passed=i % 2 == 0,
                                    answer="test", token_hash="a", generation_tokens=42,
                                    finish_reason="stop", decode_tps=74, seconds=1,
                                    peak_mlx_bytes=1024) for i in range(21)])
        self.run = dict(self.base, rows=[r.copy() for r in self.base["rows"]])

    def test_same_score_can_hide_losses_and_different_tokens(self):
        self.run["rows"][0]["passed"] = False
        self.run["rows"][1]["passed"] = True
        self.run["rows"][2]["token_hash"] = "b"
        result = compare(self.base, self.run)
        self.assertEqual(result["changed_mlx_outputs"], ["0", "1", "2"])
        self.assertEqual(result["lost"], ["0"])
        self.assertEqual(result["gained"], ["1"])

    def test_refuse_unmatched_inputs_and_timing(self):
        for field, value in (("prompt_ids_sha256", "bad"), ("step", 256), ("id", "missing")):
            with self.subTest(field=field), patch.dict(self.run["rows"][0], {field: value}):
                with self.assertRaises(ValueError):
                    compare(self.base, self.run)
        for key, value in (("cap", 512), ("rows", []), ("packet", "unknown"),
                           ("device", "CPU"), ("modules", dict.fromkeys(GRADERS, "other"))):
            with self.assertRaises(ValueError):
                compare(self.base, dict(self.run, **{key: value}))

    def test_system_swap_counts_growth_from_start(self):
        report = swap_summary("used = 500.00M\nused = 600.25M\nused = 430.0M")
        self.assertEqual(report["growth_mib"], 100.25)
        with self.assertRaises(ValueError):
            swap_summary("used = 0M")


class ProfileTests(unittest.TestCase):
    def test_model_selection_requires_both_identity_fields(self):
        spec = dict(repo="mlx-community/Qwen3.5-35B-A3B-4bit", revision=moe.REVISION)
        self.assertEqual(moe.chat_options(spec), dict(inference_revision=moe.REVISION))
        self.assertEqual(moe.chat_options(dict(spec, repo="local/test")), {})
        self.assertEqual(moe.chat_options(dict(spec, revision="other")), {})
        self.assertEqual(moe.chat_options({}), {})

    def test_exact_runtime_only(self):
        mx = Mock()
        mx.device_info.return_value = {"device_name": "Apple M1 Max"}
        with patch.object(moe, "version", side_effect={"mlx": "0.33.0", "mlx-lm": "0.32.2"}.__getitem__):
            self.assertTrue(moe.supported(moe.REVISION, "gpu", mx))
            self.assertFalse(moe.supported(None, "gpu", mx))
            self.assertFalse(moe.supported(moe.REVISION, "cpu", mx))
            mx.device_info.return_value = {}
            self.assertFalse(moe.supported(moe.REVISION, "gpu", mx))
        with patch.object(moe, "version", return_value="unknown"):
            self.assertFalse(moe.supported(moe.REVISION, "gpu", mx))


@unittest.skipUnless(os.environ.get("AXIOM_TEST_MOE_GPU") == "1", "requires pinned 35B on M1 Max")
class MetalProjectionTests(unittest.TestCase):
    def check_lookup(self, model, tokenizer, planner):
        # Compare the isolated verifier directly, even on a host where the
        # scheduler declines live drafting. No user prompt or saved cache.
        import mlx.core as mx
        from mlx_lm import stream_generate
        from axiom.runtime.speculation import lookup_stream
        ids = tokenizer.encode("A B C D E F G H I J K L M N O P Q R S T U V W X Y Z\nA B C D E F G")

        def force_other(tokens, logits):
            return mx.where(mx.arange(logits.shape[-1]) == ids[0], 0., -float("inf"))[None, :]

        def output(stream):
            return [(r.token, r.text, r.finish_reason) for r in stream]

        for processor in (None, [force_other]):
            opts = dict(prefill_step_size=planner(8).check().prefill_step_size, max_tokens=8, logits_processors=processor)
            expected = output(stream_generate(model, tokenizer, ids, **opts))
            actual = output(lookup_stream(stream_generate, model, tokenizer, ids, **opts))
            self.assertEqual(expected, actual)
            stats = model.axiom_lookup_stats
            self.assertGreater(stats["rejected" if processor else "accepted"], 0)
            self.assertEqual(stats["proposed"], stats["accepted"] + stats["rejected"] + stats["discarded"])

    def test_prefill_and_next_token_scores(self):
        import mlx.core as mx
        import numpy as np
        from axiom.runtime.backend import encode_chat, make_mlx_backend
        from axiom.runtime.scheduling import policy
        from axiom_models import check_snapshot, resolve_model_path
        from axiom_resources import Planner, model_session

        self.addCleanup(policy.reset, policy.set(policy.get()))
        _, path, spec = resolve_model_path("qwen35-35b-a3b", capability="chat")
        options = moe.chat_options(spec)
        self.assertTrue(moe.supported(options.get("inference_revision"), "gpu", mx))
        planner = Planner("balanced")

        def scores(model, ids, step):
            cache = model.make_cache()
            for start in range(0, len(ids), step):
                y = model(mx.array([ids[start:start + step]]), cache=cache)
                mx.eval([layer.state for layer in cache])
            first = mx.contiguous(y[:, -1, :])
            followup = model(mx.array([[42]]), cache=cache)[:, -1, :]
            # A second generated token exercises reuse of the compiled recurrent
            # step with updated state instead of just its initial invocation.
            second = model(mx.array([[107]]), cache=cache)[:, -1, :]
            mx.eval(first, followup, second)
            # Keep just the bytes being compared. An MLX slice can otherwise
            # keep a full sequence of vocabulary logits alive across loads.
            return tuple((value.shape, value.dtype, np.asarray(value.view(mx.uint8)).tobytes())
                         for value in (first, followup, second))

        expected = {}
        with model_session("benchmark", planner=planner):
            for profile in ({}, options):
                planner.before_load()
                check_snapshot(path, spec)
                load, release, _ = make_mlx_backend(path, **profile)
                model, tokenizer = load()
                try:
                    if profile and os.getenv("AXIOM_EXPERT_RESIDENCY") in ("demand", "metal", "adaptive"):
                        self.assertIn("expert_calls", model.axiom_stats())
                        if os.getenv("AXIOM_EXPERT_RESIDENCY") in ("metal", "adaptive"):
                            self.assertIn("metal_calls", model.axiom_stats())
                    if profile:
                        from mlx_lm.models.cache import KVCache
                        pages = [c for c in model.make_cache() if isinstance(c, KVCache)]
                        self.assertEqual(len(pages), 10)
                        page = pages[0]
                        for end, capacity in ((5, 64), (64, 64), (69, 128), (129, 256),
                                              (256, 256), (257, 512), (640, 768)):
                            block = mx.arange(page.offset, end).reshape(1, 1, -1, 1)
                            keys, values = page.update_and_fetch(block, -block)
                            self.assertEqual(page.keys.shape[2], capacity)
                            self.assertEqual(page.offset, end)
                            self.assertEqual(keys.flatten().tolist(), list(range(end)))
                            self.assertEqual((-values).flatten().tolist(), list(range(end)))
                        from copy import deepcopy
                        fork = deepcopy(page)
                        fork.update_and_fetch(block, -block)
                        self.assertEqual(page.offset, 640)
                        self.assertEqual(page.keys_and_values()[0].flatten().tolist(), list(range(640)))
                    ids = encode_chat(tokenizer, [dict(role="user", content="Blue sky. " * 200)])
                    for length in (1, 7, 8, 31, 32, 64, 95, 96, 97, 127, 128, 129, 512):
                        self.assertGreaterEqual(len(ids), length)
                        step = min(128, planner(2).check().prefill_step_size)
                        # Exercise the conservative schedule at least once
                        # even if ample headroom permits the faster path.
                        if profile and length == 128:
                            policy.set((8, False))
                        pair = scores(model, ids[:length], step)
                        if not profile:
                            expected[length] = pair
                        else:
                            for a, b in zip(expected.pop(length), pair, strict=True):
                                self.assertTrue(a == b, length)
                        mx.clear_cache()
                    if profile and os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive":
                        self.assertGreater(model.axiom_stats()["prefill_calls"], 0)
                        self.assertGreater(model.axiom_stats()["recurrent_calls"], 0)
                        self.assertGreater(model.axiom_stats()["compact_calls"], 0)
                        self.check_lookup(model, tokenizer, planner)
                finally:
                    del model, tokenizer
                    release()
