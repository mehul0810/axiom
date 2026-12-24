"""Synthetic two-terminal sessions and script repair without MLX or Blender."""

import contextlib
import io
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_chat as chat
from axiom_threads import ThreadConflict, ThreadStore


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.store = ThreadStore(self.root / "threads.db")
        self.other = ThreadStore(self.store.db_path)
        self.tid = self.store.create(cwd=self.root)
        self.script = self.root / "scene.py"
        self.original = "def keep():\n    return 42\nif True\n    print(keep())\n"
        self.fixed = self.original.replace("if True", "if True:")
        self.reply = f"```python\n{self.fixed}```"
        self.tok = Mock()
        self.tok.apply_chat_template.return_value = [1, 2]
        stack.enter_context(patch.object(chat, "make_repetition_processors", return_value=None))
        stack.enter_context(patch.object(chat, "load_agents_instructions", return_value=[]))

    def session(self, commands, replies=(), approvals=(), **kwargs):
        replies = iter(replies)

        def generate(*args, **options):
            reply = next(replies)
            if callable(reply):
                reply = reply()
            text, finish = reply if isinstance(reply, tuple) else (reply, "stop")
            yield SimpleNamespace(text=text, finish_reason=finish)

        choices = iter(approvals)

        def confirm(prompt):
            answer = next(choices)
            return answer() if callable(answer) else answer

        out = io.StringIO()
        with patch.object(chat, "_read_input", side_effect=[*commands, "/quit"]), \
             patch("builtins.input", side_effect=confirm), patch.object(chat.sys.stdin, "isatty", return_value=True), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            tokenizer = None if kwargs.get("loader") else self.tok
            self.assertEqual(chat.chat(None, tokenizer, generate, 256, store=self.store,
                                       thread_id=self.tid, **kwargs), 0)
        self.assertIsNone(next(choices, None))
        self.assertIsNone(next(replies, None))
        return out.getvalue()

    def test_resume_continued_reply_after_switch_and_compaction(self):
        fragments = ["```python\ndef keep():\n", "    ret", "urn 42\n```"]
        self.session(["code"], [(fragments[0], "length"), (fragments[1], "length")], model_key="fixture")
        data = self.store.load(self.tid)
        self.assertEqual(data["continuation_model"], "fixture")
        self.store.advance_compaction(self.tid, "Goal: keep", data["messages"][1]["id"])
        self.session(["/thread new", "/continue", f"/thread {self.tid}", "/continue"], [fragments[2]])
        prompt = self.tok.apply_chat_template.call_args.args[0]
        self.assertEqual([m["content"] for m in prompt[1:]], [chat.CONTINUE_PROMPT, fragments[1], chat.CONTINUE_PROMPT])
        self.assertIn("did not hit", self.session(["/continue", "/save scene.py"]))
        self.assertEqual(self.script.read_text(), "def keep():\n    return 42\n")
        self.assertEqual(self.store.load(self.tid)["last_answer"], "".join(fragments))
        self.session(["/clear"])
        self.assertFalse(self.store.load(self.tid)["last_answer"])

    def test_routed_resume_uses_saved_model_and_preserves_failed_attempt(self):
        self.session(["hello"], [("half", "length")], model_key="origin")
        with patch.object(chat, "resolve_model_path", side_effect=ValueError("missing")) as resolve:
            self.assertIn("missing", self.session(["/continue"], route=True, model_key="other"))
            resolve.assert_called_once_with("origin", capability="chat")
        self.assertEqual(self.store.load(self.tid)["continuation_model"], "origin")
        self.session(["/continue"], ["way"], model_key="origin")
        self.assertEqual(self.store.load(self.tid)["last_answer"], "halfway")

    def test_continuation_requires_previous_fragment_in_prompt(self):
        self.session(["code"], [("partial", "length")])
        before = self.store.load(self.tid)

        def encode(messages, **options):
            return [1] * (4000 if any(m["role"] == "assistant" for m in messages) else 16)

        self.tok.apply_chat_template.side_effect = encode
        out = self.session(["/continue"], profile_mode="low")
        self.assertIn("Cannot continue without the previous reply", out)
        self.assertIn("--max-tokens", out)
        self.assertEqual(self.store.load(self.tid), before)
        self.session(["/continue"], [("ly", "length")], profile_mode="normal")
        data = self.store.load(self.tid)
        self.assertEqual(data["last_answer"], "partially")
        self.store.advance_compaction(self.tid, "Goal: code", data["messages"][-1]["id"])
        compacted = self.store.load(self.tid)
        self.assertIn("Cannot continue without the previous reply", self.session(["/continue"]))
        self.assertEqual(self.store.load(self.tid), compacted)

    def test_only_complete_standalone_replies_can_run_tools(self):
        self.store.set_permission_mode(self.tid, "auto")
        tool = '{"tool":"save_script","path":"scene.py","content":"x = 1"}'
        with patch.object(chat, "execute_tool", side_effect=AssertionError("fragment executed")):
            self.session(["code"], [(tool, "length")], tools_enabled=True)
            self.session(["plain"], [("answer ", "length")], tools_enabled=False)
            self.session(["/continue"], [tool], tools_enabled=True)
        self.assertFalse(self.script.exists())
        self.assertFalse(self.store.load(self.tid)["script_path"])
        self.assertIn("Automatic tools are disabled", self.tok.apply_chat_template.call_args.args[0][0]["content"])
        self.session(["save"], [tool, "done"], tools_enabled=True)
        self.assertEqual(self.script.read_text(), "x = 1\n")

    def test_split_role_marker_is_rejected_on_resume(self):
        self.session(["code"], [("partial <|im_", "length")])
        before = self.store.load(self.tid)
        self.assertIn("reserved chat marker", self.session(["/continue"], ["start|>"]))
        self.assertEqual(self.store.load(self.tid), before)

    def test_newer_clear_and_compaction_win_over_pending_generations(self):
        self.store.append_turn(self.tid, "old", "reply", summary="Goal: old")

        def clear():
            self.other.clear_thread(self.tid)
            return "obsolete"

        out = self.session(["old context", f"/thread {self.tid}", "new"], [clear, "new reply"])
        self.assertIn(f"/thread {self.tid} to reload", out)
        data = self.store.load(self.tid)
        self.assertEqual([m["content"] for m in data["messages"]], ["new", "new reply"])
        self.assertEqual(data["summary"], "")
        watermark = data["messages"][-1]["id"]

        def compact():
            self.other.advance_compaction(self.tid, "Goal: recent", watermark)
            return "obsolete"

        out = self.session(["question", "/mode auto", "/clear"], [compact])
        self.assertEqual(out.count("Thread changed"), 3)
        data = self.store.load(self.tid)
        self.assertEqual((data["summary"], data["compacted_upto_id"]), ("Goal: recent", watermark))
        self.assertFalse(data["messages"])
        self.assertEqual(data["permission_mode"], "ask")

    def test_stale_or_failed_save_is_not_recorded(self):
        _, end = self.store.append_turn(self.tid, "keep", "reply")
        version = self.store.load(self.tid)["revision"]
        self.other.set_permission_mode(self.tid, "auto")
        write = Mock()
        with self.assertRaises(ThreadConflict):
            self.store.remember_script(self.tid, "scene.py", "new", expected_revision=version, save=write)
        write.assert_not_called()
        with self.assertRaises(ThreadConflict):
            self.store.advance_compaction(self.tid, "Goal: stale", end, expected_revision=version)
        before = self.store.load(self.tid)
        with self.assertRaises(OSError):
            self.store.remember_script(self.tid, "scene.py", "new", expected_revision=before["revision"],
                                       save=Mock(side_effect=OSError("no space")))
        self.assertEqual(before, self.store.load(self.tid))

    def test_read_lock_prevents_file_changes_before_sqlite_commit(self):
        self.script.write_text(self.original)
        self.session(["code"], [self.reply])
        before = self.store.load(self.tid)
        connect = self.store._connect

        def short_timeout():
            con = connect()
            con.execute("PRAGMA busy_timeout = 30")
            return con

        with contextlib.closing(self.other._connect()) as reader, \
             patch.object(self.store, "_connect", side_effect=short_timeout):
            reader.execute("BEGIN")
            reader.execute("SELECT revision FROM threads").fetchall()
            self.assertIn("database is locked", self.session(["/save scene.py"]))
            self.assertEqual(self.script.read_text(), self.original)
            self.assertIn("database is locked", self.session(["/check scene.py"], [self.reply], ["y", "y"]))
            self.assertEqual(self.script.read_text(), self.original)
            self.assertEqual(before, self.store.load(self.tid))
        self.assertIn("Saved", self.session(["/save scene.py"]))
        self.assertEqual(self.script.read_text(), self.fixed)

    def test_residual_commit_failure_reports_applied_file(self):
        self.script.write_text(self.original)
        self.session(["code"], [self.reply])
        before = self.store.load(self.tid)
        connect = self.store._connect

        def fail_script_commit():
            con = connect()
            saving = False

            def authorize(action, first, second, *_):
                nonlocal saving
                if action == sqlite3.SQLITE_UPDATE and second == "script_path":
                    saving = True
                if saving and action == sqlite3.SQLITE_TRANSACTION and first == "COMMIT":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            con.set_authorizer(authorize)
            return con

        with patch.object(self.store, "_connect", side_effect=fail_script_commit):
            out = self.session(["/save scene.py"])
        self.assertIn("Saved 'scene.py' on disk", out)
        self.assertIn("could not save the thread selection", out)
        self.assertEqual(self.script.read_text(), self.fixed)
        self.assertEqual(before, self.store.load(self.tid))

    def test_failed_atomic_replace_preserves_original_and_selection(self):
        self.script.write_text(self.original)
        self.session(["code"], [self.reply])
        before = self.store.load(self.tid)
        with patch("axiom_tools.os.replace", side_effect=OSError("replace failed")):
            self.assertIn("replace failed", self.session(["/save scene.py"]))
        self.assertEqual(self.script.read_text(), self.original)
        self.assertEqual(before, self.store.load(self.tid))
        self.assertFalse(list(self.root.glob(".axiom-*")))

    def test_thread_changes_while_tool_approval_is_pending(self):
        def changed():
            self.other.clear_thread(self.tid)
            return "yes"

        tool = '{"tool":"save_script","path":"scene.py","content":"x = 1"}'
        out = self.session(["save"], [tool], [changed], tools_enabled=True)
        self.assertIn("Thread changed", out)
        self.assertFalse(self.script.exists())
        self.assertFalse(self.store.load(self.tid)["script_path"])

    def test_reviewed_repair_sees_whole_script_without_persisting_it(self):
        self.script.write_text(self.original)
        self.script.chmod(0o750)
        self.other.set_permission_mode(self.tid, "auto")
        out = self.session(["/check scene.py", "/check", "/save copy.py"], [self.reply], ["y", "y"],
                           tools_enabled=True)
        prompt = self.tok.apply_chat_template.call_args.args[0]
        self.assertIn(self.original, prompt[-1]["content"])
        self.assertIn("Automatic tools are disabled", prompt[0]["content"])
        self.assertIn("-if True\n+if True:", out)
        self.assertIn("Syntax OK", out)
        self.assertEqual(self.script.read_text(), self.fixed)
        self.assertEqual(self.script.stat().st_mode & 0o777, 0o750)
        self.assertFalse((self.root / "copy.py").exists())
        data = self.store.load(self.tid)
        self.assertFalse(data["messages"])
        self.assertEqual(data["script_path"], "scene.py")

    def test_declined_invalid_and_incomplete_repairs_leave_original_intact(self):
        self.script.write_text(self.original)
        self.other.set_permission_mode(self.tid, "auto")
        before = self.store.load(self.tid)
        for reply, approvals in (
            (self.reply, ["y", "n"]),
            ("```python\nif False\n```", ["y", "n"]),
            ((self.reply, "length"), ["y"]),
            (self.reply + "\n" + self.reply, ["y"]),
            ('{"tool":"save_script","path":"scene.py","content":"oops"}', ["y"]),
        ):
            with self.subTest(reply=reply):
                self.session(["/check scene.py"], [reply], approvals, tools_enabled=True)
                self.assertEqual(self.script.read_text(), self.original)
                self.assertEqual(self.store.load(self.tid), before)
        self.script.write_text(self.original + "x" * chat.MAX_FILE_BYTES)
        self.assertIn("UTF-8 text up to", self.session(["/check scene.py"]))

    def test_changes_during_review_cancel_the_repair(self):
        def changed():
            self.script.write_text("# newer\n")
            return "yes"

        def cleared():
            self.other.clear_thread(self.tid)
            return "yes"

        for callback, expected in [(changed, "# newer\n"), (cleared, self.original)]:
            self.script.write_text(self.original)
            out = self.session(["/check scene.py"], [self.reply], ["yes", callback])
            self.assertIn("changed", out)
            self.assertEqual(self.script.read_text(), expected)
            self.assertFalse(self.store.load(self.tid)["script_path"])

    def test_blender_confirms_and_runs_each_candidate_once_after_memory_handoff(self):
        self.script.write_text(self.original)
        slot = Mock()
        slot.requested.return_value = False
        runs = []

        def run(path):
            self.assertEqual(slot.acquire.call_count, slot.release.call_count)
            self.assertEqual(self.script.read_text(), self.original)
            runs.append(path.read_text())
            return len(runs) == 3, "done" if len(runs) == 3 else "failure"

        with patch.object(chat, "run_blender_script", side_effect=run):
            self.session(["/blender scene.py"], ["```python\nx = 1\n```", self.reply], ["y"] * 4,
                         slot=slot, loader=lambda: (object(), self.tok))
        self.assertEqual(runs, [self.original, "x = 1\n", self.fixed])
        self.assertEqual(slot.release.call_count, 2)
        self.assertEqual(self.script.read_text(), self.fixed)
        self.assertFalse(list(self.root.glob(".axiom-repair-*")))

    def test_cancelled_blender_candidate_preserves_file(self):
        self.script.write_text(self.original)
        with patch.object(chat, "run_blender_script", side_effect=[(False, "failed"), KeyboardInterrupt]) as run:
            out = self.session(["/blender scene.py"], [self.reply], ["y", "y"])
        self.assertEqual(run.call_count, 2)
        self.assertIn("Blender interrupted", out)
        self.assertEqual(self.script.read_text(), self.original)
        self.assertFalse(list(self.root.glob(".axiom-repair-*")))
        self.assertFalse(self.store.load(self.tid)["script_path"])
