"""Regression tests for code-review P0/P1/P2 fixes."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import axiom_chat
from axiom.tools.checks import check_python_file, find_blender, run_blender_script
from axiom_threads import ThreadStore


class ReviewFixTests(unittest.TestCase):
    def test_check_python_writes_no_bytecode(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "sample.py"
            script.write_text("x = 1 + 2\n", encoding="utf-8")
            ok, msg = check_python_file(script)
            self.assertTrue(ok, msg)
            self.assertFalse((Path(tmp) / "__pycache__").exists())
            self.assertEqual(list(Path(tmp).glob("*.pyc")), [])

    def test_blender_exit_code_on_exception(self):
        if not find_blender():
            self.skipTest("Blender not installed")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "boom.py"
            bad.write_text("raise RuntimeError('INTENTIONAL_TEST_FAILURE')\n", encoding="utf-8")
            ok, msg = run_blender_script(bad, timeout=60)
            self.assertFalse(ok, "Blender should return non-zero when --python-exit-code 1 precedes --python")
            self.assertIn("exit", msg.lower())
            self.assertIn("INTENTIONAL_TEST_FAILURE", msg)

    def test_compaction_watermark_prevents_repeated_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ThreadStore(Path(tmp) / "threads.db")
            tid = store.create("Build widget", cwd=tmp)
            _, a1 = store.append_turn(tid, "first goal", "first answer")
            store.append_turn(tid, "second goal", "second answer")
            store.advance_compaction(tid, "Goal: first goal", a1)
            reloaded = store.load(tid)
            self.assertEqual(reloaded["compacted_upto_id"], a1)
            self.assertEqual([m["content"] for m in reloaded["messages"]], ["second goal", "second answer"])

    def test_structured_compaction_buckets(self):
        summary = axiom_chat.compact_dropped_turns("", [
            {"role": "user", "content": "Build app/main.py and do not use global state."},
            {"role": "assistant", "content": "I decided to use SQLite in local/state.db."},
        ])
        self.assertIn("Goal:", summary)
        self.assertIn("Constraints:", summary)
        self.assertIn("Decisions:", summary)
        self.assertIn("Artifacts:", summary)
        self.assertIn("app/main.py", summary)

    def test_readme_updated_from_stale_2k_chat_limit(self):
        readme = Path("README.md").read_text(encoding="utf-8")
        self.assertIn("8,192 tokens", readme)
        self.assertNotIn("The total context limit is\n2,048 tokens", readme)


    def test_is_repetitive_detects_loop_and_allows_normal_code(self):
        loop = "import bpy\n" + ("ball.data.vertices.add(int(4 * math.pi * radius * 2))\n" * 6)
        self.assertTrue(axiom_chat.is_repetitive(loop))
        normal = "def f(x):\n    return x + 1\ndef g(y):\n    return y * 2\n"
        self.assertFalse(axiom_chat.is_repetitive(normal))

if __name__ == "__main__":
    unittest.main()
