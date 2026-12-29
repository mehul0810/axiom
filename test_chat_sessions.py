"""Exercise thread isolation and resource handling through the chat entry point."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sqlite3
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import axiom_chat as chat
from axiom_resources import Plan
from axiom_threads import ThreadStore


class Tokenizer:
    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, **kwargs):
        self.prompts.append(messages)
        ids = [1] * sum(len(m["content"]) for m in messages)
        return {"input_ids": ids} if kwargs.get("return_dict", True) else ids


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        location = patch("axiom_resources.ROOT", self.root)
        location.start()
        self.addCleanup(location.stop)
        self.store = ThreadStore(self.root / "threads.db")
        self.tok = Tokenizer()

    def session(self, inputs, replies=(), **kwargs):
        responses = iter(replies)

        def generate(*args, **options):
            yield SimpleNamespace(text=next(responses), finish_reason="stop")

        out = io.StringIO()
        with patch("builtins.input", side_effect=[*inputs, "/quit"]) as ask, contextlib.redirect_stdout(out):
            chat.chat(None, self.tok, generate, 128, store=self.store, **kwargs)
        self.questions = [call.args[0] for call in ask.call_args_list if call.args[0].startswith("Allow ")]
        return out.getvalue()

    def test_switch_permissions_and_root_together(self):
        other = self.root / "other"
        other.mkdir()
        b = self.store.create(cwd=str(other))
        a = self.store.create(cwd=str(self.root), permission_mode="auto")
        (other / "AGENTS.md").write_text("Use project B.")
        (self.root / "AGENTS.md").write_text("Use project A.")
        save = '{"tool":"save_script","path":"out.py","content":"x = 1"}'
        out = self.session([f"/thread {b}", "save", "no"], [save, "declined"], thread_id=a, tools_enabled=True)
        self.assertIn(f"Project: {other} · tool permission: ask", out)
        self.assertIn("Use project B.", self.tok.prompts[-1][0]["content"])
        self.assertEqual(len(self.questions), 1)
        for detail in (str(other), "save_script", "out.py"):
            self.assertIn(detail, self.questions[0])
        self.assertFalse((self.root / "out.py").exists())
        self.assertFalse((other / "out.py").exists())
        self.session([f"/thread {a}", "save", "/thread new", "save", "no"],
                     [save, "saved", save, "declined"], thread_id=b, tools_enabled=True)
        self.assertIn("Use project A.", self.tok.prompts[-1][0]["content"])
        self.assertEqual((self.root / "out.py").read_text(), "x = 1\n")
        self.assertEqual(self.store.load(self.store.list_threads()[0]["id"])["permission_mode"], "ask")

    def test_invalid_thread_project_keeps_previous_approval_scope(self):
        active = self.store.create(cwd=str(self.root))
        missing = self.store.create(cwd=str(self.root / "gone"), permission_mode="auto")
        save = '{"tool":"save_script","path":"out.py","content":"x = 1"}'
        self.session([f"/thread {missing}", "save", "no"], [save, "declined"],
                     thread_id=active, tools_enabled=True)
        self.assertEqual(len(self.questions), 1)
        self.assertFalse((self.root / "out.py").exists())
        self.assertFalse(self.store.load(missing)["messages"])
        with self.assertRaisesRegex(ValueError, "differs"):
            self.session([], thread_id=active, project=self.root.parent)

    def test_resume_script_and_clear(self):
        self.session(["Secret", "/save"], ["```python\nx = 1\n```"], project=self.root)
        tid = self.store.list_threads()[0]["id"]
        default = self.root / "local" / f"thread_{tid}_script.py"
        (self.root / "local" / "last_script.py").write_text("old")
        with patch.object(chat, "run_blender_script", return_value=(True, "ok")) as run, \
             patch.object(chat, "check_python_file", return_value=(True, "ok")) as check:
            out = self.session(["/check", "/blender", "/clear", "/save bad.py", "/check", "/blender", "/threads"],
                               thread_id=tid)
            self.assertEqual(self.store.load(tid)["title"], "New task")
            self.assertFalse(self.store.load(tid)["script_sha256"])
            self.assertNotIn("Secret", out)
            self.assertFalse((self.root / "bad.py").exists())
            self.session(["next", "/check", "/blender"], ["response"], thread_id=tid)
            run.assert_called_once_with(default)
            check.assert_called_once_with(default)
            self.assertEqual(default.read_text(), "x = 1\n")

    def test_another_thread_replaced_the_same_file(self):
        first = self.store.create(cwd=str(self.root), permission_mode="auto")
        second = self.store.create(cwd=str(self.root), permission_mode="auto")
        for tid, value in ((first, 1), (second, 2)):
            save = '{"tool":"save_script","path":"local/script.py","content":"x = %d"}' % value
            self.session(["save"], [save, "done"], thread_id=tid, tools_enabled=True)
        script = self.root / "local" / "script.py"
        self.assertEqual(script.read_text(), "x = 2\n")
        with patch.object(chat, "run_blender_script", return_value=(True, "ok")) as run, \
             patch.object(chat, "check_python_file", return_value=(True, "ok")) as check:
            out = self.session(["/check", "/blender"], thread_id=first)
            self.assertEqual(out.count("Script changed"), 2)
            run.assert_not_called()
            check.assert_not_called()
            self.session(["/check", "/blender"], thread_id=second)
            run.assert_called_once_with(script)
            check.assert_called_once_with(script)

    def test_custom_script_switch_and_symlink_revalidation(self):
        self.session(["code", "/save scripts/example.py"], ["```python\nx = 1\n```"], project=self.root)
        tid = self.store.list_threads()[0]["id"]
        path = self.root / "scripts" / "example.py"
        with patch.object(chat, "run_blender_script", return_value=(True, "ok")) as run:
            self.session(["/thread new", "/blender", f"/thread {tid}", "/blender"], thread_id=tid)
            path.rename(path.with_suffix(".old"))
            path.symlink_to(path.with_suffix(".old"))
            self.assertIn("Symlink", self.session(["/blender"], thread_id=tid))
            run.assert_called_once_with(path)

    def test_pre_upgrade_writer_invalidates_state_and_cannot_restore_clear(self):
        tid = self.store.create(permission_mode="auto")
        self.store.append_turn(tid, "code", "half", continuation_model="original")
        before = self.store.load(tid)
        with sqlite3.connect(self.store.db_path) as old:
            old.execute("UPDATE threads SET permission_mode='ask', updated_at=updated_at WHERE id=?", (tid,))
        with self.assertRaisesRegex(ValueError, "reload"):
            self.store.check_revision(tid, before["revision"])
        self.store.append_turn(tid, "code", "half", continuation_model="original")
        with sqlite3.connect(self.store.db_path) as old:
            old.execute("INSERT INTO messages (thread_id, role, content, created_at) "
                        "VALUES (?, 'assistant', 'separate reply', 'now')", (tid,))
            old.execute("UPDATE threads SET title='legacy', updated_at=updated_at WHERE id=?", (tid,))
        current = self.store.load(tid)
        self.assertEqual(current["last_answer"], "separate reply")
        self.assertFalse(current["continuation_model"])
        self.store.clear_thread(tid, expected_revision=current["revision"])
        with self.assertRaisesRegex(sqlite3.IntegrityError, "Restart Axiom"), sqlite3.connect(self.store.db_path) as old:
            old.execute("INSERT INTO messages (thread_id, role, content, created_at) "
                        "VALUES (?, 'assistant', 'stale', 'now')", (tid,))
            old.execute("UPDATE threads SET summary='stale', updated_at=updated_at WHERE id=?", (tid,))
        self.assertEqual(self.store.load(tid)["summary"], "")
        self.assertFalse(self.store.load(tid)["messages"])

    def test_simultaneous_sessions_upgrade_one_database(self):
        db = self.root / "shared.db"
        with sqlite3.connect(db) as con:
            con.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, title TEXT, summary TEXT, cwd TEXT, "
                        "permission_mode TEXT, compacted_upto_id INTEGER, created_at TEXT, updated_at TEXT)")
            con.execute("INSERT INTO threads VALUES ('old', 'Project A', '', ?, 'ask', 0, '', '')", (str(self.root),))
            con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, thread_id TEXT, role TEXT, "
                        "content TEXT, created_at TEXT)")
            con.execute("CREATE INDEX idx_messages_thread ON messages(thread_id, id)")
            con.execute("INSERT INTO messages VALUES (1, 'old', 'user', 'Keep this text', '')")
        start = Barrier(6)

        def resume(_):
            start.wait(timeout=5)
            return ThreadStore(db).load("old")

        with ThreadPoolExecutor(max_workers=6) as pool:
            for thread in pool.map(resume, range(6)):
                self.assertEqual(thread["title"], "Project A")
                self.assertEqual(thread["messages"][0]["content"], "Keep this text")
                self.assertFalse(thread["script_path"])
                self.assertFalse(thread["script_sha256"])
                self.assertEqual(thread["revision"], 0)
                self.assertFalse(thread["continuation_model"])
                self.assertFalse(thread["last_answer"])

    def test_legacy_database_migration_ignores_shared_script(self):
        db = self.root / "legacy.db"
        with sqlite3.connect(db) as con:
            con.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, title TEXT, summary TEXT, cwd TEXT, "
                        "created_at TEXT, updated_at TEXT)")
            con.execute("INSERT INTO threads VALUES ('legacy', 'Demo', '', ?, '', '')", (str(self.root),))
        self.store = ThreadStore(db)
        self.store.append_turn("legacy", "old", "answer")
        (self.root / "local").mkdir()
        (self.root / "local" / "last_script.py").write_text("old")
        default = self.root / "local" / "thread_legacy_script.py"
        with patch.object(chat, "run_blender_script", return_value=(True, "ok")) as run:
            self.session(["/blender"], thread_id="legacy")
            run.assert_not_called()
            default.write_text("x = 1")
            self.session(["/blender"], thread_id="legacy")
            run.assert_not_called()
            self.session(["/blender local/thread_legacy_script.py", "/clear"], thread_id="legacy")
            self.session(["new", "/blender"], ["ok"], thread_id="legacy")
            run.assert_called_once_with(default)

    def test_trim_twice_then_resume(self):
        self.session(["Goal " + "g"*2000, "second" + "s"*2000, "third" + "t"*2000],
                     ["one", "two", "three"], project=self.root, profile_mode="low")
        tid = self.store.list_threads()[0]["id"]
        data = self.store.load(tid)
        self.assertIn("Goal: Goal", self.tok.prompts[-1][0]["content"])
        self.assertEqual([m["id"] for m in data["messages"]], [5, 6])
        self.session(["resume"], ["ok"], thread_id=tid)
        self.assertEqual(len(self.tok.prompts[-1]), 4)
        self.assertTrue(all("id" not in m for m in self.tok.prompts[-1]))

    def test_cli_high_profile_lazy_unload_and_options(self):
        calls, refs = [], []

        def load():
            if refs:
                self.assertTrue(all(ref() is None for ref in refs[-1]))
            model, tokenizer = Tokenizer(), Tokenizer()
            refs.append((weakref.ref(model), weakref.ref(tokenizer)))
            return model, tokenizer

        def generate(model, tok, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(text="ok", finish_reason="stop")

        args = ["chat", "--profile", "high", "--project", str(self.root), "--tools", "--auto"]
        with patch.object(chat.sys, "argv", args), patch.object(chat, "THREADS_DB", self.store.db_path), \
             patch.object(chat, "resolve_model_path", return_value=("model", ".", {"max_context": 16384})), \
             patch.object(chat, "make_mlx_backend", return_value=(load, lambda: None, generate)), \
             patch.object(chat, "make_repetition_processors", return_value=["penalty"]), \
             patch("axiom_resources.plan_turn", side_effect=lambda n, **kw: Plan(n, 2048, "", "")), \
             patch("axiom_chat._read_input", side_effect=["q"*9000, "/unload", "hello", "/quit"]), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(chat.main(), 0)
        self.assertEqual(len(refs), 2)
        self.assertGreater(len(calls[0]["prompt"]), 8192)
        self.assertEqual(calls[0]["prefill_step_size"], 512)
        self.assertEqual(calls[0]["logits_processors"], ["penalty"])
        data = self.store.load(self.store.list_threads()[0]["id"])
        self.assertEqual((data["cwd"], data["permission_mode"]), (str(self.root), "auto"))

    def test_cli_daemon_loads_only_local_tokenizer_and_forwards_options(self):
        calls = []

        def generate(model, tok, **kwargs):
            self.assertIsNone(model)
            self.assertIs(tok, self.tok)
            calls.append(kwargs)
            yield SimpleNamespace(text="ok", finish_reason="stop")

        generate._axiom_daemon = True
        generate.reset_session = Mock()
        generate.status = Mock(return_value={"model_key": "model", "loaded": True, "busy": False})
        generate.unload = Mock(return_value={"unloaded": True})
        factory = Mock(return_value=self.tok)
        transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=factory))
        args = ["chat", "--use-daemon", "--project", str(self.root), "--device", "cpu", "--thinking", "on"]
        with patch.dict(chat.sys.modules, {"transformers": transformers}), \
             patch.object(chat.sys, "argv", args), patch.object(chat, "THREADS_DB", self.store.db_path), \
             patch.object(chat, "resolve_model_path", return_value=("model", ".", {})), \
             patch.object(chat, "make_mlx_backend", side_effect=AssertionError("local MLX load")), \
             patch.object(chat, "make_repetition_processors", side_effect=AssertionError("local MLX import")), \
             patch("axiom_daemon.ensure_daemon", return_value=True) as ensure, \
             patch("axiom_daemon.make_daemon_generate", return_value=generate) as backend, \
             patch("axiom_resources.plan_turn", side_effect=lambda n, **kw: Plan(n, 128, "", "")), \
             patch("axiom_chat._read_input", side_effect=["hi", "/status", "/unload", "/clear", "/quit"]), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(chat.main(), 0)
        ensure.assert_called_once_with(model="model", model_path=".", device="cpu", idle_timeout=120)
        backend.assert_called_once_with(model="model", model_path=".", device="cpu")
        factory.assert_called_once_with(".", local_files_only=True, trust_remote_code=False)
        self.assertEqual(calls[0]["messages"][-1]["content"], "hi")
        self.assertIsInstance(calls[0]["prompt"], list)
        self.assertTrue(calls[0]["enable_thinking"])
        self.assertEqual(calls[0]["prefill_step_size"], 128)
        generate.status.assert_called_once()
        generate.unload.assert_called_once()
        self.assertEqual(generate.reset_session.call_count, 2)
