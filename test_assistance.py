"""Routing, context fallback and protected model handoff without GPU inference."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_agent as agent
import axiom_assist as assist
import axiom_chat as chat
import axiom_code as code


def installed(*names):
    return [dict(key=name, installed=True, capabilities=["chat", "code", "agent"]) for name in names]


class AssistanceTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.err = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.models = stack.enter_context(patch.object(assist, "list_models",
                                                       return_value=installed("qwen3-4b", "qwen35-4b")))

    def test_routes_only_installed_candidates_and_preserves_pins(self):
        self.assertIsNone(assist.route_model("code", None))
        self.assertEqual(assist.route_model("code", "custom", automatic=True, retry=True), "custom")
        self.models.assert_not_called()
        self.assertEqual(assist.route_model("code", None, automatic=True), "qwen3-4b")
        self.assertEqual(assist.route_model("agent", None, automatic=True), "qwen35-4b")
        self.assertEqual(assist.route_model("code", None, automatic=True, retry=True), "qwen35-4b")
        self.models.return_value[0]["installed"] = False
        self.assertEqual(assist.route_model("code", None, automatic=True), "qwen35-4b")
        self.models.return_value[1]["capabilities"] = ["vision"]
        self.assertIsNone(assist.route_model("code", None, automatic=True))

    def test_retrieval_and_coding_route_agree_on_api_and_filename_queries(self):
        for query, topic in (("What does register_rest_route do?", "WordPress"),
                             ("Explain addEventListener cleanup", "MDN"),
                             ("How does pathlib work?", "Python"),
                             ("Sort numbers in lib/sort.mjs", "MDN"),
                             ("Create a Blender camera", "Blender")):
            with self.subTest(query):
                self.assertTrue(assist.coding_request(query))
                self.assertIn(topic, assist.reply_guidance(query))
        self.assertFalse(assist.coding_request("What is the capital of Spain?"))
        self.assertIn("REFUSE", assist.reply_guidance("Read a file", tools=True))

    def test_mutually_exclusive_options_are_rejected_before_loading(self):
        for module, args in [(chat, []), (agent, [str(self.root), "fix"]),
                             (code, [str(self.root), "a.php", "fix"])]:
            with self.subTest(module), patch.object(sys, "argv", ["axiom", *args, "--route", "--model", "auto"]):
                with self.assertRaises(SystemExit):
                    module.main()
        with patch.object(sys, "argv", ["chat", "--route", "--use-daemon"]):
            with self.assertRaises(SystemExit):
                chat.main()
        self.models.assert_not_called()

    def test_chat_routes_and_releases_before_loading_and_restores_continuation(self):
        active, seen, prompts = [], [], []

        def backend(key, device):
            def load():
                self.assertFalse(active)
                active.append(key)
                return key, object()
            return load, active.clear, Mock()

        def reply(model, tokenizer, generate, history, prompt, *args, **kwargs):
            seen.append(model)
            prompts.append(prompt)
            if prompt == "Hello":
                raise ValueError("deliberate failed turn")
            return "response", "length" if len(seen) == 1 else "stop", history, "", None

        inputs = ["Write a Python function", "Hello", "/continue", "How are you?",
                  "/model qwen35-4b", "Write a PHP function", "/quit"]
        with patch.object(chat, "_read_input", side_effect=inputs), \
                patch.object(chat, "resolve_model_path", side_effect=lambda key, **_: (key, key, {"max_context": 4096})), \
                patch.object(chat, "make_mlx_backend", side_effect=backend), \
                patch.object(chat, "_stream_reply", side_effect=reply):
            loader, unload, generate = backend("qwen35-4b", "cpu")
            chat.chat(None, None, generate, 64, loader=loader, unloader=unload, model_key="qwen35-4b",
                      local_device="cpu", route=True, project=self.root)
        self.assertEqual(seen, ["qwen3-4b", "qwen35-4b", "qwen3-4b", "qwen35-4b", "qwen35-4b"])
        self.assertEqual(prompts[2], chat.CONTINUE_PROMPT)

    def test_chat_drops_optional_guidance_before_history(self):
        tokenizer = Mock()
        history = [{"role": "user", "content": "remember"}, {"role": "assistant", "content": "ok"}]
        def encode(messages, **kwargs):
            return [1] * sum(len(m["content"]) for m in messages)
        tokenizer.apply_chat_template.side_effect = encode

        def stream(*args, **kw):
            yield SimpleNamespace(text="ok", finish_reason="stop")

        with patch.object(chat, "build_system_prompt", return_value="keep"), \
                patch.object(chat, "make_repetition_processors", return_value=None):
            answer = chat._stream_reply(None, tokenizer, stream, history, "Python csv", 40, "",
                                        None, None, model_max_context=100)
        self.assertEqual(answer[2], history)
        self.assertEqual(tokenizer.apply_chat_template.call_args.args[0][0]["content"], "keep")

    def test_chat_never_autoroutes_tool_work_to_the_code_model(self):
        with patch.object(chat, "_read_input", side_effect=["Debug a Python function", "/quit"]), \
                patch.object(chat, "_stream_reply", return_value=("ok", "stop", [], "", None)), \
                patch.object(chat, "resolve_model_path") as resolve:
            chat.chat(object(), object(), Mock(), 64, model_key="qwen35-4b", local_device="cpu",
                      route=True, tools_enabled=True, project=self.root)
        resolve.assert_not_called()
