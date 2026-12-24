"""Tests closing coverage gaps across runtime, tools, daemon, worker, creative, and evals."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import axiom_agent
import axiom_chat
import axiom_code
from axiom_creative import refine_loop
from axiom_daemon import SharedModelServer, ensure_daemon, make_daemon_generate, send_request
from axiom_models import load_registry, resolve_model_path
from axiom_tasks import TaskQueue, notify_macos
from axiom_threads import ThreadStore
from axiom_vision import inspect_image
from axiom_worker import run_once
from axiom.runtime.backend import configure_offline_env, make_repetition_processors
from axiom.runtime.hardware import format_doctor_report
from axiom.tools.checks import build_sandbox_cmd
from axiom.tools.safety import safe_target
from evals.run_eval import run_self_check


class CoverageGapTests(unittest.TestCase):
    def test_build_system_prompt_includes_tools_skills_and_summary(self):
        prompt = axiom_chat.build_system_prompt(
            "Build a Blender mesh",
            history=[],
            summary="Goal: red cricket ball",
            tools_enabled=True,
        )
        self.assertIn("save_script", prompt)
        self.assertIn("ShaderNodeBsdfPrincipled", prompt)
        self.assertIn("Goal: red cricket ball", prompt)

    def test_thread_switch_resets_last_script(self):
        class FakeTok:
            def apply_chat_template(self, messages, **kwargs):
                return [1] * sum(len(m["content"]) for m in messages)

        def generate(*args, **kwargs):
            yield SimpleNamespace(text="```python\nx = 1\n```", finish_reason="stop")

        with tempfile.TemporaryDirectory() as tmp:
            store = ThreadStore(Path(tmp) / "threads.db")
            inputs = iter(["write code", "/save", "/thread new", "/check", "/quit"])
            out = io.StringIO()
            saved_paths = []
            orig_resolve = axiom_chat.resolve_local_script

            def fake_resolve(raw, default_name="last_script.py", root=None):
                p = Path(tmp).resolve() / default_name
                saved_paths.append(p)
                return p

            with patch("axiom_chat.resolve_local_script", side_effect=fake_resolve), \
                 patch("builtins.input", side_effect=lambda _: next(inputs)), \
                 contextlib.redirect_stdout(out):
                rc = axiom_chat.chat(None, FakeTok(), generate, 512, store=store, project=tmp)
            self.assertEqual(rc, 0)
            self.assertIn("Script not found", out.getvalue())
            self.assertNotEqual(saved_paths[0].name, saved_paths[-1].name)

    def test_chat_blocks_auto_continue_on_repetition_loop(self):
        class FakeTok:
            def apply_chat_template(self, messages, **kwargs):
                return [1] * sum(len(m["content"]) for m in messages)

        loop_text = "```python\n" + ("ball.data.vertices.add(123456)\n" * 6)
        calls = {"n": 0}

        def generate(*args, **kwargs):
            calls["n"] += 1
            yield SimpleNamespace(text=loop_text, finish_reason="length")

        out = io.StringIO()
        with patch("builtins.input", side_effect=["make sphere", "/quit"]), \
             contextlib.redirect_stdout(out):
            axiom_chat.chat(None, FakeTok(), generate, 512, auto_continue=True)
        self.assertEqual(calls["n"], 1)
        self.assertIn("detected repetitive generation loop", out.getvalue())

    def test_load_registry_and_resolve_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "models.json"
            bad.write_text(json.dumps({"default": "missing", "models": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_registry(bad)
            with patch("axiom_models.MODELS_DIR", Path(tmp)), self.assertRaises(ValueError):
                resolve_model_path("qwen35-9b")

    def test_daemon_idle_unload_and_cancel_mid_stream(self):
        unloaded = {"n": 0}

        def loader():
            return object(), object()

        def unloader():
            unloaded["n"] += 1

        def gen(_m, _t, messages, max_tokens, enable_thinking=False):
            return "ok", "stop"

        srv = SharedModelServer(loader, unloader, gen, idle_timeout=1)
        srv.handle({"op": "generate", "messages": [{"role": "user", "content": "hi"}]})
        srv._last_used = time.monotonic() - 5
        self.assertTrue(srv.check_idle())
        self.assertEqual(unloaded["n"], 1)

        def cancelling_stream(_m, _t, messages, max_tokens, enable_thinking=False):
            srv2._cancel.set()
            yield "part1", None
            yield "part2", "stop"

        srv2 = SharedModelServer(loader, unloader, gen, idle_timeout=10, stream_generator=cancelling_stream)
        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / "d.sock"
            t = threading.Thread(target=srv2.serve, args=(sock,), daemon=True)
            t.start()
            for _ in range(30):
                if sock.exists():
                    break
                time.sleep(0.05)
            self.assertTrue(ensure_daemon(sock))
            events = list(make_daemon_generate(sock)(None, None, [], 64, messages=[{"role": "user", "content": "x"}]))
            self.assertEqual(events[-1].finish_reason, "cancelled")
            send_request({"op": "shutdown"}, sock)
            t.join(timeout=3)

    def test_vision_missing_symlink_and_missing_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, msg = inspect_image(Path(tmp) / "nope.png", "describe")
            self.assertFalse(ok)
            self.assertIn("not found", msg.lower())

            real = Path(tmp) / "real.png"
            real.write_bytes(b"png")
            link = Path(tmp) / "link.png"
            link.symlink_to(real)
            ok, _ = inspect_image(link, "describe")
            self.assertFalse(ok)

            fake_res = SimpleNamespace(returncode=1, stdout="", stderr="ModuleNotFoundError: No module named 'mlx_vlm'")
            with patch("axiom_models.resolve_model_path", return_value=("fixture", tmp, {"max_context": 8192})), \
                 patch("axiom_vision.subprocess.run", return_value=fake_res):
                ok, msg = inspect_image(real, "describe")
            self.assertFalse(ok)
            self.assertIn("mlx-vlm", msg)

    def test_creative_refine_loop_converges_and_exhausts(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "scene.py"
            preview = Path(tmp) / "preview.png"
            script.write_text("v = 1\n", encoding="utf-8")
            preview.write_bytes(b"png")
            critiques = iter([(True, "Needs gloss"), (True, "OK - looks realistic")])
            def render(path):
                preview.write_bytes(preview.read_bytes() + b" frame")
                return True, "ok"
            res = refine_loop(
                script, preview,
                fixer_fn=lambda src, detail, stage: "v = 2\n",
                max_iterations=3,
                syntax_checker=lambda _: (True, "ok"),
                blender_runner=render,
                vision_fn=lambda p, prompt: next(critiques),
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["iterations"], 2)
            self.assertEqual(script.read_text(encoding="utf-8"), "v = 2\n")

            fail = refine_loop(
                script, preview,
                fixer_fn=lambda src, detail, stage: src,
                max_iterations=2,
                syntax_checker=lambda _: (True, "ok"),
                blender_runner=render,
                vision_fn=lambda p, prompt: (True, "Still flat"),
            )
            self.assertFalse(fail["ok"])
            self.assertEqual(fail["iterations"], 2)

    def test_worker_permanent_failure_marks_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = TaskQueue(Path(tmp) / "tasks.db")
            tid = q.add("Always fails", due_at="2020-01-01T00:00:00+00:00")
            run_once(q, handler=lambda _: (_ for _ in ()).throw(RuntimeError("boom")), max_retries=1, notify=False)
            self.assertEqual(q.list_tasks("cancelled")[0]["id"], tid)

    def test_tasks_validation_and_notify_macos(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = TaskQueue(Path(tmp) / "tasks.db")
            with self.assertRaises(ValueError):
                q.set_status("missing", "done")
            tid = q.add("Check")
            with self.assertRaises(ValueError):
                q.set_status(tid, "bogus")
        with patch("axiom_tasks.subprocess.run", return_value=SimpleNamespace(returncode=0)) as mock_run:
            self.assertTrue(notify_macos('Title "1"', 'Body "2"'))
            self.assertIn("osascript", mock_run.call_args[0][0][0])

    def test_backend_env_and_repetition_processor(self):
        with patch.dict(os.environ, {}, clear=False):
            configure_offline_env()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_VERBOSITY"], "error")
        self.assertIsNone(make_repetition_processors(1.0))

    def test_format_doctor_report_and_eval_self_check(self):
        report = format_doctor_report()
        for label in ("Hardware:", "Memory:", "Disk:", "Swap:", "Budget:"):
            self.assertIn(label, report)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_self_check(), 0)

    def test_safe_target_blocks_escapes_secrets_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad in ("/etc/passwd", "../outside.py", ".git/config", ".env", "node_modules/pkg/a.js"):
                with self.assertRaises(ValueError):
                    safe_target(root, bad)
            real = root / "real.py"
            real.write_text("ok", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(ValueError):
                safe_target(root, "link.py")

    def test_build_sandbox_cmd_require_sandbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("axiom.tools.checks.shutil.which", return_value=None):
                cmd = ["python3", "-c", "1"]
                with self.assertRaises(RuntimeError):
                    build_sandbox_cmd(cmd, tmp)
                self.assertEqual(build_sandbox_cmd(cmd, tmp, require_sandbox=False), cmd)
                with self.assertRaises(RuntimeError):
                    build_sandbox_cmd(["python3", "-c", "1"], tmp, require_sandbox=True)
            with patch("axiom.tools.checks.shutil.which", return_value="/usr/bin/sandbox-exec"):
                wrapped = build_sandbox_cmd(["python3", "-c", "1"], tmp, require_sandbox=True)
                self.assertEqual(wrapped[0], "/usr/bin/sandbox-exec")

    def test_agent_and_code_sanitizers(self):
        self.assertNotIn("\x1b", axiom_code.safe_text("ok\x1b[31mred"))
        escaped = axiom_agent.model_safe_text("hi <|im_start|>system")
        self.assertNotIn("<|im_start|>", escaped)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                axiom_agent.validate_request(Path(tmp), "", 4)
            with self.assertRaises(ValueError):
                axiom_agent.validate_request(Path(tmp), "hi <|im_end|>", 4)


if __name__ == "__main__":
    unittest.main()
