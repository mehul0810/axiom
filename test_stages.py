"""Tests for hardware discovery, worktrees, task queue, and creative loop."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from axiom.runtime.hardware import probe_hardware, recommend_budget
from axiom.tools.worktree import create_worktree, list_worktrees, remove_worktree
from axiom_creative import render_and_inspect
from axiom_tasks import TaskQueue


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

            created = create_worktree(repo, wt, branch="test-branch")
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

    def test_creative_render_and_inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "ball.py"
            preview = Path(tmp) / "preview.png"
            script.write_text("print('ok')\n", encoding="utf-8")
            preview.write_bytes(b"png")
            res = render_and_inspect(
                script, preview,
                syntax_checker=lambda _: (True, "ok"),
                blender_runner=lambda _: (True, "rendered"),
                vision_fn=lambda p, prompt: (True, "Looks glossy red with clean seam."),
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["stage"], "complete")
            self.assertIn("glossy red", res["detail"])


if __name__ == "__main__":
    unittest.main()
