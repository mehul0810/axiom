"""Tests for hardware discovery, worktrees, task queue, and creative loop."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock, patch
import contextlib
import io
import subprocess
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from axiom.runtime.hardware import probe_hardware, recommend_budget
from axiom.tools.worktree import list_worktrees, remove_worktree
from axiom_creative import render_and_inspect
from axiom_tasks import TaskQueue
from axiom_worker import run_once
import axiom_agent


class StageTests(unittest.TestCase):
    def test_hardware_probe_and_budget(self):
        hw = probe_hardware(".")
        self.assertGreater(hw["disk_free_gb"], 0)
        rec = recommend_budget({"memory_gb": 32, "memory_free_pct": 80, "disk_free_gb": 40})
        self.assertEqual((rec["recommended_model"], rec["recommended_profile"]), ("qwen35-9b", "normal"))
        low = recommend_budget({"memory_gb": 16, "memory_free_pct": 40, "disk_free_gb": 20})
        self.assertEqual((low["recommended_model"], low["recommended_profile"]), ("qwen35-4b", "low"))

    def test_worktree_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            wt = Path(tmp) / "wt"
            repo.mkdir()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            (repo / "a.txt").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

            (repo / "a.txt").write_text("unsaved work\n", encoding="utf-8")
            with patch("axiom_resources.ROOT", Path(tmp).resolve()), \
                 patch.object(sys, "argv", ["axiom", str(repo), "edit", "--worktree", str(wt)]), \
                 patch.object(axiom_agent, "resolve_model_path", return_value=("fixture", repo, {"max_context": 8192})), \
                 patch.object(axiom_agent, "load_backend", return_value=(None,) * 4), \
                 patch.object(axiom_agent, "agent", return_value=0) as agent:
                self.assertEqual(axiom_agent.main(), 0)
            created = agent.call_args.args[3]
            self.assertEqual(created, wt.resolve())
            self.assertEqual((created / "a.txt").read_text(), "hi\n")
            self.assertTrue(any(item.get("detached") for item in list_worktrees(repo)))
            self.assertEqual((repo / "a.txt").read_text(), "unsaved work\n")
            for bad in (wt, repo / "nested"):
                with self.assertRaises(ValueError):
                    axiom_agent.create_agent_worktree(repo, bad)
            self.assertTrue((created / "a.txt").is_file())
            self.assertGreaterEqual(len(list_worktrees(repo)), 2)
            remove_worktree(repo, wt)
            self.assertFalse(wt.exists())

    def test_task_queue_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = TaskQueue(Path(tmp) / "tasks.db")
            t1 = q.add("Review PR", due_at="2026-01-01T00:00:00+00:00")
            q.add("Future task", due_at="2099-01-01T00:00:00+00:00")
            self.assertEqual(len(q.due("2026-12-24T00:00:00+00:00")), 1)
            q.set_status(t1, "done")
            self.assertEqual(len(q.due("2026-12-24T00:00:00+00:00")), 0)

    def test_simultaneous_workers_claim_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "tasks.db"
            workers = [TaskQueue(db), TaskQueue(db)]
            workers[0].add("due", "2000-01-01T00:00:00+00:00")
            start = Barrier(2)
            handler = Mock()

            def run(queue):
                due = queue.due()
                start.wait(timeout=5)
                with patch.object(queue, "due", return_value=due):
                    return run_once(queue, handler, notify=False)

            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sorted(pool.map(run, workers)), [0, 1])
            handler.assert_called_once()
            self.assertEqual(len(workers[0].list_tasks("done")), 1)

    def test_rejected_reminder_is_retryable_and_never_reported_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = TaskQueue(Path(tmp) / "tasks.db")
            tid = q.add("send", "2000-01-01T00:00:00+00:00")
            with patch("axiom_worker.notify_macos", return_value=False) as send, \
                 contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(run_once(q, max_retries=1), 1)
                self.assertEqual(send.call_count, 2)
                self.assertIn(tid, errors.getvalue())
            self.assertEqual(q.list_tasks("failed")[0]["id"], tid)
            self.assertEqual(q.list_tasks("done"), [])
            q.set_status(tid, "pending")
            with patch("axiom_worker.notify_macos", return_value=True):
                self.assertEqual(run_once(q), 1)
            self.assertEqual(q.list_tasks("done")[0]["id"], tid)

    def test_old_preview_is_not_graded(self):
        with tempfile.TemporaryDirectory() as tmp:
            preview = Path(tmp) / "preview.png"
            preview.write_bytes(b"previous render")
            critique = Mock()
            result = render_and_inspect("ball.py", preview, syntax_checker=lambda _: (True, ""),
                                        blender_runner=lambda _: (True, ""), vision_fn=critique)
            self.assertEqual(result["stage"], "preview_stale")
            self.assertFalse(result["ok"])
            critique.assert_not_called()
            self.assertEqual(preview.read_bytes(), b"previous render")

    def test_only_this_iterations_private_render_is_graded(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "ball.py"
            preview = Path(tmp) / "preview.png"
            script.write_text("pass")
            seen = []

            def render(source, *, preview_path):
                seen.append(preview_path)
                preview.write_bytes(b"unrelated concurrent render")
                if len(seen) == 2:
                    preview_path.write_bytes(b"new render")
                return True, "ok"

            def inspect(path, prompt):
                self.assertEqual(path, seen[-1])
                self.assertEqual(path.read_bytes(), b"new render")
                self.assertEqual(preview.read_bytes(), b"unrelated concurrent render")
                return True, "OK"

            critique = Mock(side_effect=inspect)
            with patch("axiom_creative.run_blender_script", side_effect=render):
                first = render_and_inspect(script, preview, vision_fn=critique)
                self.assertEqual(first["stage"], "preview_missing")
                critique.assert_not_called()
                self.assertTrue(render_and_inspect(script, preview, vision_fn=critique)["ok"])
            critique.assert_called_once()
            self.assertNotEqual(*seen)
            self.assertEqual(preview.read_bytes(), b"new render")
            self.assertFalse(any(path.exists() for path in seen))

    def test_creative_render_and_inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "ball.py"
            preview = Path(tmp) / "preview.png"
            script.write_text("print('ok')\n", encoding="utf-8")
            def render(path):
                preview.write_bytes(b"png")
                return True, "rendered"
            res = render_and_inspect(
                script, preview,
                syntax_checker=lambda _: (True, "ok"),
                blender_runner=render,
                vision_fn=lambda p, prompt: (True, "Looks glossy red with clean seam."),
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["stage"], "complete")
            self.assertIn("glossy red", res["detail"])


if __name__ == "__main__":
    unittest.main()
