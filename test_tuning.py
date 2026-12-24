"""Keep local training, head-to-head grading and model storage isolated."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evals import workflows as bench
from tuning import adapters, train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.object(adapters, "STORAGE", self.root))
        stack.enter_context(patch.object(bench, "STORAGE", self.root))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_training_and_validation_exclude_all_evaluation_prompts(self):
        def normalized(prompt):
            return " ".join(prompt.casefold().split())

        prompts = [normalized(q) for domain in adapters.BASES for split in ("train", "valid")
                   for q, _ in train.examples(domain, split)]
        self.assertEqual(len(prompts), 320)
        self.assertEqual(len(set(prompts)), len(prompts))
        for suite in (bench.CASES, bench.TRANSFER_CASES, bench.INDEPENDENT_CASES):
            self.assertFalse(set(prompts).intersection(normalized(c.prompt) for c in suite))

    def test_only_target_and_one_stop_token_follow_runtime_prefix(self):
        tokenizer = Mock(eos_token_id=90, all_special_ids=[90, 91])
        tokenizer.apply_chat_template.return_value = [1, 2, 3]
        tokenizer.encode.return_value = [5, 6]
        self.assertEqual(train.encode_pair(tokenizer, "Count", "42"), ([1, 2, 3, 5, 6, 90], 3))
        call = tokenizer.apply_chat_template.call_args
        self.assertEqual(call.args[0], bench.assisted_messages([{"role": "user", "content": "Count"}]))
        self.assertTrue(call.kwargs["sanitize_control_tokens"])
        self.assertTrue(call.kwargs["add_generation_prompt"])
        self.assertFalse(call.kwargs["enable_thinking"])
        tokenizer.encode.assert_called_once_with("42", add_special_tokens=False)
        for reply in ([], [91], [6] * (train.LIMIT - 3)):
            tokenizer.encode.return_value = reply
            with self.assertRaises(ValueError):
                train.encode_pair(tokenizer, "Count", "42")

    @unittest.skipUnless(os.environ.get("AXIOM_TEST_CACHE_GPU") == "1", "needs MLX")
    def test_real_mlx_loss_excludes_prompt_and_padding_for_both_lengths(self):
        import mlx.core as mx

        # Only answer and EOS targets have high probability. Any shift into
        # the prefix or padding must raise the loss, even at equal token count.
        class TargetOnly:
            training = False

            def __call__(self, tokens):
                predicted = mx.array([[0, 2, 3, 1, 1], [0, 0, 3, 1, 1]])
                return (mx.arange(4) == predicted[..., None]).astype(mx.float32) * 12

        batch = mx.array([[1, 1, 2, 3, 0, 0], [1, 1, 1, 3, 0, 0]])
        loss, count = train.assistant_loss(TargetOnly(), batch, mx.array([[2, 4], [3, 4]]))
        self.assertEqual(count.item(), 3)
        self.assertLess(loss.item(), 0.0001)

    def test_invalid_steps_paths_and_existing_runs_do_not_load_a_model(self):
        adapters.location("used", "reasoning").mkdir(parents=True)
        (self.root / "link").symlink_to(self.root / "used", target_is_directory=True)
        with patch.object(train, "resolve_model_path") as resolve:
            for name, steps in [("../other", 1), ("link", 1), ("used", 1), ("trial", 0), ("trial", 81)]:
                with self.assertRaises(ValueError):
                    train.run(name, "reasoning", steps)
            self.assertFalse((self.root / "trial").exists())
            resolve.assert_not_called()

    def test_partial_mismatched_modified_and_linked_adapters_are_rejected(self):
        directory = adapters.location("trial", "javascript")
        directory.mkdir(parents=True)
        weights = directory / adapters.WEIGHTS
        weights.write_bytes(b"test")
        args = ("trial", "javascript", "qwen3-4b", "abcd")
        with self.assertRaises(ValueError):
            adapters.verified_adapter(*args)
        digest = hashlib.sha256(b"test").hexdigest()
        record = dict(base=args[2], domain=args[1], revision=args[3], weights_sha256=digest)
        (directory / "training.json").write_text(json.dumps(record))
        config = directory / "adapter_config.json"
        config.write_text(json.dumps(adapters.recipe("javascript")))
        data, actual = adapters.verified_adapter(*args)
        self.assertEqual((data, actual), (b"test", digest))
        for key, rev in (("qwen35-4b", "abcd"), ("qwen3-4b", "other")):
            with self.assertRaises(ValueError):
                adapters.verified_adapter("trial", "javascript", key, rev)
        config.write_text('{"fine_tune_type":"full"}')
        with self.assertRaises(ValueError):
            adapters.verified_adapter(*args)
        config.write_text(json.dumps(adapters.recipe("javascript")))
        weights.write_bytes(b"other")
        with self.assertRaises(ValueError):
            adapters.verified_adapter(*args)
        self.assertEqual(data, b"test")
        weights.rename(self.root / "other")
        weights.symlink_to(self.root / "other")
        with self.assertRaises(ValueError):
            adapters.verified_adapter(*args)

    def test_wrong_flags_and_adapter_storage_reports_fail_before_inference(self):
        for flags in (["--independent", "--transfer"], ["--independent", "--case", "js_toggle"],
                      ["--adapters", "trial"], ["--domain-bases"], ["--assist", "--adapters", ""],
                      ["--assist", "--adapters", "trial", "--domain-bases"],
                      ["--assist", "--adapters", "trial", "--model", "qwen3-4b"],
                      ["--assist", "--domain-bases", "--category", "chat"],
                      ["--assist", "--output", str(self.root / "report.json")]):
            with patch.object(bench, "run") as run, self.assertRaises(SystemExit):
                bench.main(flags)
            run.assert_not_called()

    def test_both_arms_and_repairs_use_the_same_conservative_plan(self):
        for base, run, expected in ((True, None, "eco"), (False, "trial", "eco"), (False, None, "balanced")):
            args = SimpleNamespace(domain_bases=base, adapters=run)
            with patch.object(bench, "resolve_model_path", return_value=("key", "dir", {"max_context": 4096})), \
                    patch.object(bench, "model_session", side_effect=RuntimeError("paused")) as session:
                for previous in (None, {"case": {}}):
                    with self.assertRaisesRegex(RuntimeError, "paused"):
                        bench.run_batch([], args, "key", "code", previous=previous)
                    session.assert_called_with("benchmark", mode=expected)

    def test_same_labelled_bases_with_untuned_repairs_and_unaffected_controls(self):
        cases = [next(c for c in bench.CASES if c.category == category)
                 for category in ("reasoning", "javascript", "blender", "chat")]
        for run_name in (None, "trial"):
            calls = []

            def batch(group, args, key, purpose, previous=None, *, domain=None):
                calls.append((key, domain, previous is not None, [c.category for c in group]))
                rows = [dict(id=c.id, category=c.category, answer="", detail="", model=key,
                             status="fail" if c.reference and not previous else "pass") for c in group]
                return {"model": key}, rows

            args = SimpleNamespace(check=False, assist=True, model=None, max_tokens=384,
                                   domain_bases=run_name is None, adapters=run_name)
            with patch("axiom_assist.route_model", return_value="qwen35-4b"), patch.object(bench, "run_batch", batch):
                report = bench.run(cases, args)
            self.assertEqual(calls, [(key, domain if run_name else None, False, [domain])
                                     for domain, key in adapters.BASES.items()] + [
                                         ("qwen35-4b", None, False, ["chat"]),
                                         ("qwen35-4b", None, True, ["javascript", "blender"])])
            self.assertEqual(report["first_pass"]["pass"], 2)
            self.assertEqual(report["summary"]["pass"], 4)
            self.assertEqual([r["id"] for r in report["cases"]], [c.id for c in cases])
