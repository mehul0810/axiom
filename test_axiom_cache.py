"""Session cache tests. Set AXIOM_TEST_CACHE_GPU=1 for real model parity."""

import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from axiom_cache import PromptCache
from axiom_chat import prepare_prompt


@unittest.skipUnless(os.environ.get("AXIOM_TEST_CACHE_GPU") == "1", "opt-in local Metal test")
class MetalParity(unittest.TestCase):
    def test_greedy_token_equivalence(self):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "model" / "qwen_eval"))
        from speed import verify_model
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        from mlx_lm import load, stream_generate

        path, _ = verify_model("qwen35-4b")
        model, tokenizer = load(str(path), trust_remote_code=False,
                                tokenizer_config={"trust_remote_code": False,
                                                  "local_files_only": True})
        cache = PromptCache()
        history = []
        for label, text, cap, hit in (
            ("first", "Our jar is teal. Reply only OK.", 16, False),
            ("follow-up", "What color is our jar? One word.", 16, True),
            ("cap", "Count from one to twenty in words.", 3, True),
            ("interrupted", "What did I say about a jar?", 16, True),
            ("retry", "What did I say about a jar?", 16, False),
            ("reset", "Our jar is teal. Reply only OK.", 16, False),
            ("long", "oak " * 1200 + "Reply only with Maple.", 16, True),
            ("trim", "elm " * 1000 + "Reply only with Ash.", 16, False),
            ("after trim", "Reply with one tree name.", 16, True),
        ):
            if label == "reset":
                cache.clear()
                history.clear()
            ids, kept, removed = prepare_prompt(tokenizer, history, text, cap)
            self.assertEqual(bool(removed), label == "trim", label)
            messages = [*kept, {"role": "user", "content": text}]
            step = 128 if label in ("long", "trim", "after trim") else 2048
            stream = cache.stream(model, tokenizer, stream_generate, ids, cap,
                                  messages, trimmed=bool(removed), prefill_step_size=step)
            if label == "interrupted":
                next(stream)
                stream.close()
                self.assertGreater(cache.reused_tokens, 0)
                cache.discard()
                continue
            actual = list(stream)
            expected = list(stream_generate(model, tokenizer, prompt=ids, max_tokens=cap,
                                            prefill_step_size=step))
            self.assertEqual(bool(cache.reused_tokens), hit, label)
            print(label, len(ids), cache.reused_tokens, len(actual), flush=True)
            self.assertEqual([(x.token, x.text, x.finish_reason) for x in actual],
                             [(x.token, x.text, x.finish_reason) for x in expected], label)
            if label == "cap":
                self.assertEqual(actual[-1].finish_reason, "length")
            answer = "".join(x.text for x in actual).strip()
            self.assertTrue(answer)
            history = [*messages, {"role": "assistant", "content": answer}]
            cache.commit()


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = PromptCache()
        self.model = SimpleNamespace(make_cache=list)
        self.codec = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: messages)
        self.seen = []

        def prefill(model, layers, tokens, step):
            self.step = step
            checkpoint = list(layers or []) + list(tokens)
            return checkpoint, checkpoint.copy()

        self.patch = patch("axiom_cache._prefill", prefill)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def generate(self, model, tokenizer, prompt, max_tokens, prefill_step_size, prompt_cache=None):
        self.generation_step = prefill_step_size
        self.seen.append((list(prompt_cache or []), prompt))
        if prompt_cache is not None:
            prompt_cache.extend([99, 999])
        yield SimpleNamespace(finish_reason="stop")

    def turn(self, prefix, **kwargs):
        list(self.cache.stream(self.model, self.codec, self.generate,
                               prefix + [99], 1, prefix, **kwargs))
        self.cache.commit()
        self.assertEqual(self.seen[-1], (prefix, [99]))
        return self.cache.reused_tokens

    def test_exact_boundaries_and_isolated_generation(self):
        self.assertEqual(self.turn([1]), 0)
        self.assertEqual(self.turn([1, 2]), 1)
        self.assertEqual(self.turn([1, 2]), 2)
        self.assertEqual(self.turn([1, 3]), 0)
        self.assertEqual(self.turn([1]), 0)
        self.assertEqual(self.turn([1, 4], trimmed=True), 0)
        self.cache.clear()
        self.assertEqual(self.turn([1, 4]), 0)

    def test_model_and_tokenizer_identity(self):
        self.turn([1])
        self.model = SimpleNamespace(make_cache=list)
        self.assertEqual(self.turn([1, 2]), 0)
        self.codec = SimpleNamespace(apply_chat_template=self.codec.apply_chat_template)
        self.assertEqual(self.turn([1, 2, 3]), 0)

    def test_empty_mismatched_or_full_template_uses_uncached_generation(self):
        for rendered in ([], [3], [1, 99]):
            self.turn([1])
            list(self.cache.stream(self.model, self.codec, self.generate, [1, 99], 1, rendered))
            self.assertEqual(self.seen[-1], ([], [1, 99]))
            self.cache.commit()
            self.assertEqual(self.turn([1]), 0)

    def test_optional_prefix_template_failure_releases_old_state(self):
        self.turn([1])
        with patch.object(self.codec, "apply_chat_template", side_effect=RuntimeError("unsupported")):
            responses = list(self.cache.stream(self.model, self.codec, self.generate, [1, 2, 99],
                                               1, [1, 2], prefill_step_size=128))
        self.assertEqual(len(responses), 1)
        self.assertEqual(self.seen[-1], ([], [1, 2, 99]))
        self.assertEqual(self.generation_step, 128)
        self.assertEqual(self.cache.reused_tokens, 0)
        self.cache.commit()
        self.assertEqual(self.turn([1, 2, 3]), 0)

    def test_chunk_policy(self):
        self.turn([1, 2], prefill_step_size=128)
        self.assertEqual((self.step, self.generation_step), (128, 128))
        list(self.cache.stream(self.model, self.codec, self.generate, [1, 99], 1, [],
                               prefill_step_size=128))
        self.assertEqual(self.generation_step, 128)
        for step in (0, -1, 2049, None):
            with self.assertRaises(ValueError):
                self.turn([1], prefill_step_size=step)

    def test_context_budget(self):
        self.assertEqual(self.turn([1] * 2046), 0)
        for ids, cap in (([], 5), ([1], 0), ([1] * 2048, 1)):
            with self.assertRaises(ValueError):
                list(self.cache.stream(self.model, self.codec, self.generate, ids, cap, [1]))
        self.assertEqual(self.turn([1]), 0)

    def test_incomplete_generation_and_rejected_answers(self):
        for outcome in ("empty", "error", "interrupted", "missing-finish", "rejected"):
            def generate(*args, **kwargs):
                if outcome == "empty":
                    return
                if outcome == "error":
                    raise RuntimeError("failed")
                if outcome == "interrupted":
                    raise KeyboardInterrupt
                yield SimpleNamespace(finish_reason="stop" if outcome == "rejected" else None)

            self.turn([1])
            stream = self.cache.stream(self.model, self.codec, generate, [1, 2, 99], 1, [1, 2])
            if outcome in ("error", "interrupted"):
                with self.assertRaises(RuntimeError if outcome == "error" else KeyboardInterrupt):
                    list(stream)
            else:
                list(stream)
            if outcome == "rejected":
                self.cache.discard()
            else:
                self.cache.commit()
            self.assertEqual(self.turn([1, 2, 3]), 0)


if __name__ == "__main__":
    unittest.main()
