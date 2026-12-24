"""Tests for model registry, profiles, reasoning, tools, daemon, and thread scope."""

import contextlib
import io
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axiom_chat
from axiom_daemon import SharedModelServer, send_request
from axiom_models import get_model, list_models
from axiom_profiles import select_context_profile
from axiom_reasoning import choose_thinking
from axiom_threads import ThreadStore
from axiom_tools import execute_tool, parse_tool_call


class PlatformTests(unittest.TestCase):
    def test_model_registry(self):
        with patch("axiom_models._overrides", return_value={}):
            key, spec = get_model()
        self.assertEqual(key, "qwen35-4b")
        self.assertIn("repo", spec)
        keys = {m["key"] for m in list_models()}
        self.assertTrue({"qwen35-4b", "qwen35-9b", "qwen3-4b"}.issubset(keys))
        with self.assertRaises(ValueError):
            get_model("nonexistent-model")

    def test_context_profiles(self):
        normal = select_context_profile("auto", resource_plan=None, model_max_context=16384)
        self.assertEqual((normal["profile"], normal["context"]), ("normal", 8192))
        pressured = select_context_profile(
            "auto",
            resource_plan=SimpleNamespace(reason="thermal", prefill_step_size=128),
            model_max_context=16384,
        )
        self.assertEqual((pressured["profile"], pressured["context"], pressured["prefill_step_size"]), ("low", 4096, 128))
        capped = select_context_profile("high", model_max_context=8192)
        self.assertEqual(capped["context"], 8192)
        with self.assertRaises(ValueError):
            select_context_profile("ultra")

    def test_reasoning_toggle(self):
        self.assertFalse(choose_thinking("debug this crash", "off"))
        self.assertTrue(choose_thinking("hi", "on"))
        self.assertFalse(choose_thinking("hi", "auto"))
        self.assertTrue(choose_thinking("help me debug this PHP error", "auto"))
        self.assertTrue(choose_thinking("Order A, B, C, D: A after D", "auto"))
        self.assertTrue(choose_thinking("Tasks A and B have no prerequisites. Earliest total time?", "auto"))
        with self.assertRaises(ValueError):
            choose_thinking("hi", "invalid")

    def test_tools_parse_permissions_and_bounds(self):
        self.assertIsNone(parse_tool_call("normal assistant prose"))
        call = parse_tool_call('```json\n{"tool":"save_script","path":"local/a.py","content":"x = 1"}\n```')
        self.assertEqual(call["tool"], "save_script")
        with self.assertRaises(ValueError):
            parse_tool_call('{"tool":"read_file"}')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            declined = execute_tool(call, root, permission_mode="ask", confirm=lambda _: False)
            self.assertFalse(declined["ok"])
            saved = execute_tool(call, root, permission_mode="auto")
            self.assertTrue(saved["ok"])
            checked = execute_tool({"tool": "check_python", "path": "local/a.py"}, root)
            self.assertTrue(checked["ok"])
            read_res = execute_tool({"tool": "read_file", "path": "local/a.py"}, root)
            self.assertIn("1: x = 1", read_res["output"])
            with self.assertRaises(ValueError):
                execute_tool({"tool": "read_file", "path": "../secret.txt"}, root)

    def test_shared_daemon_single_load_and_idle_unload(self):
        calls = {"load": 0, "unload": 0}

        def loader():
            calls["load"] += 1
            return object(), object()

        def unloader():
            calls["unload"] += 1

        def generator(_m, _t, messages, max_tokens, enable_thinking=False):
            return f"ok:{messages[-1]['content']}", "stop"

        server = SharedModelServer(loader, unloader, generator, idle_timeout=1)
        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / "axiom.sock"
            thread = threading.Thread(target=server.serve, args=(sock,), daemon=True)
            thread.start()
            for _ in range(30):
                if sock.exists():
                    break
                time.sleep(0.05)
            self.assertTrue(send_request({"op": "ping"}, sock)["ok"])
            r1 = send_request({"op": "generate", "messages": [{"role": "user", "content": "one"}]}, sock)
            r2 = send_request({"op": "generate", "messages": [{"role": "user", "content": "two"}]}, sock)
            self.assertEqual((r1["text"], r2["text"]), ("ok:one", "ok:two"))
            self.assertEqual(calls["load"], 1)
            self.assertTrue(send_request({"op": "unload"}, sock)["unloaded"])
            self.assertEqual(calls["unload"], 1)
            send_request({"op": "shutdown"}, sock)
            thread.join(timeout=3)

    def test_thread_scope_and_permission_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ThreadStore(Path(tmp) / "threads.db")
            tid = store.create("Task", cwd="/tmp/project", permission_mode="ask")
            loaded = store.load(tid)
            self.assertEqual((loaded["cwd"], loaded["permission_mode"]), ("/tmp/project", "ask"))
            store.set_permission_mode(tid, "auto")
            self.assertEqual(store.load(tid)["permission_mode"], "auto")

    def test_chat_structured_tool_loop(self):
        class FakeTok:
            def apply_chat_template(self, messages, **kwargs):
                return [1] * sum(len(m["content"]) for m in messages)

        replies = [
            '{"tool":"ask_user","question":"Red or white leather?"}',
        ]

        def generate(*args, **kwargs):
            yield SimpleNamespace(text=replies.pop(0), finish_reason="stop")

        out = io.StringIO()
        with patch("builtins.input", side_effect=["make a cricket ball", "/quit"]), \
             contextlib.redirect_stdout(out):
            rc = axiom_chat.chat(None, FakeTok(), generate, 512, tools_enabled=True)
        self.assertEqual(rc, 0)
        self.assertIn("Axiom asks: Red or white leather?", out.getvalue())


if __name__ == "__main__":
    unittest.main()
