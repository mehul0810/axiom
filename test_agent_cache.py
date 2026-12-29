"""Agent prefix reuse and rejection boundaries, without loading MLX."""

from contextlib import redirect_stdout
import io
import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_agent as agent


class Tokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        ids = list("".join(m["role"] + ":" + m["content"] + "\n" for m in messages).encode())
        return ids + ([256] if add_generation_prompt else [])


class AgentCacheTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(make_cache=list)
        self.tokenizer = Tokenizer()
        self.reused = []

        def prefill(model, layers, tokens, step):
            self.reused.append(len(layers or ()))
            state = (layers or ()) + tuple(tokens)
            return state, list(state)

        self.enterContext(patch("axiom_cache._prefill", side_effect=prefill))

    def test_action_reminder_preserves_evidence_and_rendered_prefix(self):
        result = dict(role="user", content="Tool result: value")
        events = [dict(role="assistant", content="read"), result]
        first, kept = agent.make_prompt(self.tokenizer, "task", events)
        second, _ = agent.make_prompt(self.tokenizer, "task", events * 2)
        self.assertEqual(result["content"], "Tool result: value")
        self.assertEqual(kept, events)
        self.assertIn(b'"tool":"finish"', bytes(first[:-1]))
        self.assertEqual(first[:-1], second[:len(first)-1])
        with self.assertRaises(ValueError):
            agent.parse_action('{"message":"value"}', "stop")

    def test_optional_reminder_never_displaces_a_read_at_the_limit(self):
        events = [dict(role="assistant", content="read"),
                  dict(role="user", content="Tool result: " + "x" * 1500)]
        original = agent.encode_chat(self.tokenizer, [dict(role="system", content=agent.SYSTEM),
                                                     dict(role="user", content="Coding task: task"), *events])
        ids, kept = agent.make_prompt(self.tokenizer, "task", events, output_tokens=384,
                                      context_limit=len(original) + 384)
        self.assertEqual(ids, original)
        self.assertEqual(kept, events)

    def test_early_json_stop_reuses_only_within_one_task(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            for _ in range(2):
                actions = iter(['{"tool":"search","query":"name"}', '{"tool":"finish"}'])

                def generate(model, tokenizer, *, prompt_cache, prompt, **kwargs):
                    self.assertEqual(prompt[-1], 256)
                    self.assertEqual(len(prompt_cache) % 2048, 0)
                    self.assertNotIn(257, prompt_cache)
                    prompt_cache.append(257)
                    yield SimpleNamespace(text=next(actions), finish_reason=None)
                    self.fail("must stop decoding after the first valid JSON action")

                agent.agent(self.model, self.tokenizer, generate, root, "Find name " + "x" * 2100, max_steps=2)
        self.assertEqual([x > 0 for x in self.reused], [False, True, False, True])

    def test_short_actions_never_split_the_original_prompt(self):
        def generate(*args, **kwargs):
            self.assertNotIn("prompt_cache", kwargs)
            self.assertEqual(len(kwargs["prompt"]), 2048)
            yield SimpleNamespace(text='{"tool":"finish"}', finish_reason=None)
        agent.infer_action(self.model, self.tokenizer, generate, [1]*2048, None, agent.PromptCache(8192))
        self.assertEqual(self.reused, [])

    def test_pressure_change_releases_previous_checkpoint(self):
        plans = iter([SimpleNamespace(status="normal", profile="normal", prefill_step_size=2048),
                      SimpleNamespace(status="pressure", profile="low", prefill_step_size=128)])
        steps = []

        def generate(*args, **kwargs):
            steps.append(kwargs["prefill_step_size"])
            yield SimpleNamespace(text='{"tool":"search","query":"name"}', finish_reason=None)

        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            agent.agent(self.model, self.tokenizer, generate, root, "Find name " + "x" * 2100, max_steps=2,
                        planner=lambda _: next(plans))
        self.assertEqual(self.reused, [0, 0])
        self.assertEqual(steps[-1], 128)

    def test_step_change_with_unchanged_context_discards_prefix(self):
        cache = agent.PromptCache(context=4096)
        ids = [1] * 2300

        def generate(*args, **kwargs):
            yield SimpleNamespace(text='{"tool":"finish"}', finish_reason=None)

        for step in (2048, 128, 128):
            agent.infer_action(self.model, self.tokenizer, generate, ids,
                               SimpleNamespace(prefill_step_size=step), cache)
        self.assertEqual(self.reused, [0, 0, 2176])

    def test_invalid_action_and_stream_close_failure_evict_previous_prefix(self):
        cache = agent.PromptCache(context=agent.CONTEXT)
        ids = list(range(2200))

        def infer(text, fail=False):
            def generate(*args, **kwargs):
                try:
                    yield SimpleNamespace(text=text, finish_reason=None)
                finally:
                    if fail:
                        raise RuntimeError("decoder close failed")

            return agent.infer_action(self.model, self.tokenizer, generate, ids, None, cache)

        valid = '{"tool":"finish"}'
        infer(valid)
        with self.assertRaisesRegex(ValueError, "malformed"):
            infer('{"tool":"invalid"}')
        infer(valid)
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            infer(valid, fail=True)
        infer(valid)
        self.assertEqual(self.reused, [0, 2048, 0, 2048, 0])


class MetalAgentTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("AXIOM_TEST_AGENT_GPU") == "1",
                         "requires local 4B and 9B weights")
    def test_action_tokens_match_without_executing_tools(self):
        from axiom.runtime.backend import make_mlx_backend
        from axiom_models import check_snapshot, resolve_model_path
        from axiom_resources import model_session

        for key in ("qwen35-4b", "qwen35-9b"):
            _, path, spec = resolve_model_path(key, capability="agent")
            with model_session("benchmark") as plan:
                check_snapshot(path, spec)
                load, release, generate = make_mlx_backend(path)
                model, tokenizer = load()
                try:
                    for hints in ("", "Reference notes. " + "oak " * 2112):
                        with self.subTest(model=key, long=bool(hints)):
                            self.compare_actions(model, tokenizer, generate, plan, hints)
                finally:
                    del model, tokenizer
                    release()

    def compare_actions(self, model, tokenizer, generate, plan, hints):
        cache = agent.PromptCache(8192)
        events = []
        for turn in range(2):
            ids, _ = agent.make_prompt(tokenizer,
                "Read item.py and report the value of DEFAULT_LIMIT. Do not modify any files.",
                events, project_files=["item.py"], hints=hints)

            def capture(*args, **kwargs):
                for response in generate(*args, **kwargs):
                    tokens.append(response.token)
                    yield response

            tokens = []
            direct = agent.infer_action(model, tokenizer, capture, ids, plan)
            expected, tokens = tokens, []
            cached = agent.infer_action(model, tokenizer, capture, ids, plan, cache)
            self.assertEqual(tokens, expected)
            self.assertEqual(cached, direct)
            if turn:
                self.assertEqual(cached["tool"], "finish")
                self.assertIn("72", cached["message"])
                if hints:
                    self.assertGreater(cache.reused_tokens, 0)
            else:
                self.assertEqual(cached, {"tool": "read", "path": "item.py"})
                events = [dict(role="assistant", content=json.dumps(direct)),
                          dict(role="user", content="Tool result: DEFAULT_LIMIT = 72")]
