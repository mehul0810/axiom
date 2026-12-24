"""Lightweight SQLite persistence for Axiom task threads (stdlib only)."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ThreadConflict(ValueError):
    def __init__(self, thread_id):
        super().__init__(f"Thread changed in another session. Use /thread {thread_id} to reload before retrying.")


class ScriptSelectionError(sqlite3.Error):
    """The script was installed, but its thread selection could not be committed."""


class ThreadStore:
    """Stores chat/task threads on disk under local/threads.db."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def _init_db(self):
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    compacted_upto_id INTEGER NOT NULL DEFAULT 0,
                    cwd TEXT NOT NULL DEFAULT '',
                    permission_mode TEXT NOT NULL DEFAULT 'ask',
                    script_path TEXT NOT NULL DEFAULT '',
                    script_sha256 TEXT NOT NULL DEFAULT '',
                    revision INTEGER NOT NULL DEFAULT 0,
                    reply_start_id INTEGER NOT NULL DEFAULT 0,
                    continuation_model TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_thread
                    ON messages(thread_id, id);
                """
            )
            # Multiple terminals may open a pre-upgrade database together. Take
            # the write lock before inspecting columns so only one adds them.
            con.execute("BEGIN IMMEDIATE")
            cols = {r["name"] for r in con.execute("PRAGMA table_info(threads)").fetchall()}
            if "cwd" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN cwd TEXT NOT NULL DEFAULT ''")
            if "permission_mode" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN permission_mode TEXT NOT NULL DEFAULT 'ask'")
            if "compacted_upto_id" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN compacted_upto_id INTEGER NOT NULL DEFAULT 0")
            if "script_path" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN script_path TEXT NOT NULL DEFAULT ''")
            if "script_sha256" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN script_sha256 TEXT NOT NULL DEFAULT ''")
            if "revision" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
            if "reply_start_id" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN reply_start_id INTEGER NOT NULL DEFAULT 0")
            if "continuation_model" not in cols:
                con.execute("ALTER TABLE threads ADD COLUMN continuation_model TEXT NOT NULL DEFAULT ''")
            # Older clients touch updated_at in every transaction but never
            # claim a revision. Invalidate open sessions and their reply links
            # even when two commits share a timestamp. A legacy compaction
            # cannot safely replace a summary that a newer session may have cleared.
            con.execute("""
                CREATE TRIGGER IF NOT EXISTS legacy_thread_update
                AFTER UPDATE OF updated_at ON threads
                WHEN NEW.revision = OLD.revision
                BEGIN
                    SELECT RAISE(ABORT, 'Restart Axiom before updating this thread summary.')
                    WHERE OLD.revision > 0 AND NEW.summary <> '' AND NEW.summary <> OLD.summary;
                    UPDATE threads SET revision = revision + 1, reply_start_id = 0,
                                       continuation_model = '' WHERE id = NEW.id;
                END
            """)

    def create(self, title="New task", cwd="", permission_mode="ask"):
        thread_id = uuid.uuid4().hex[:8]
        now = _now()
        clean_title = " ".join(title.split())[:80] or "New task"
        if permission_mode not in ("ask", "auto"):
            raise ValueError("permission_mode must be 'ask' or 'auto'.")
        with self._connect() as con:
            con.execute(
                "INSERT INTO threads (id, title, summary, compacted_upto_id, cwd, permission_mode, created_at, updated_at) "
                "VALUES (?, ?, '', 0, ?, ?, ?, ?)",
                (thread_id, clean_title, str(cwd), permission_mode, now, now),
            )
        return thread_id

    def exists(self, thread_id):
        with self._connect() as con:
            row = con.execute("SELECT 1 FROM threads WHERE id = ?", (thread_id,)).fetchone()
            return row is not None

    def list_threads(self, limit=20):
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT t.id, t.title, t.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id) AS message_count
                FROM threads t
                ORDER BY t.updated_at DESC, t.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def load(self, thread_id):
        with self._connect() as con:
            # Metadata, visible history and any compacted answer fragments must agree.
            con.execute("BEGIN")
            meta = con.execute(
                "SELECT id, title, summary, compacted_upto_id, cwd, permission_mode, script_path, script_sha256, "
                "revision, reply_start_id, continuation_model "
                "FROM threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
            if meta is None:
                raise ValueError(f"Thread not found: {thread_id}")
            watermark = int(meta["compacted_upto_id"] or 0)
            rows = con.execute(
                "SELECT id, role, content FROM messages WHERE thread_id = ? AND id > ? ORDER BY id ASC",
                (thread_id, watermark),
            ).fetchall()
            last_answer = rows[-1]["content"] if rows and rows[-1]["role"] == "assistant" else ""
            if meta["reply_start_id"] and (not rows or meta["reply_start_id"] != rows[-1]["id"]):
                # Keep fragments out of the prompt if already summarized. /save still
                # needs the entire last logical reply, including earlier fragments.
                last_answer = "".join(row["content"] for row in con.execute(
                    "SELECT content FROM messages WHERE thread_id = ? AND id >= ? AND role = 'assistant' ORDER BY id",
                    (thread_id, meta["reply_start_id"]),
                ))
        return {
            "id": meta["id"],
            "title": meta["title"],
            "summary": meta["summary"],
            "compacted_upto_id": watermark,
            "cwd": meta["cwd"],
            "permission_mode": meta["permission_mode"],
            "script_path": meta["script_path"],
            "script_sha256": meta["script_sha256"],
            "revision": meta["revision"],
            "last_answer": last_answer,
            "continuation_model": meta["continuation_model"],
            "messages": [{"role": r["role"], "content": r["content"], "id": r["id"]} for r in rows],
        }

    def check_revision(self, thread_id, expected_revision):
        with self._connect() as con:
            if not con.execute("SELECT 1 FROM threads WHERE id = ? AND revision = ?",
                               (thread_id, expected_revision)).fetchone():
                raise ThreadConflict(thread_id)

    @contextmanager
    def _write(self, thread_id, expected_revision, *, exclusive=False):
        """Claim one revision before inserting messages, deleting history or writing a script."""
        with self._connect() as con:
            if exclusive:
                # Readers can block COMMIT after a normal SQLite UPDATE. Acquire
                # the final lock before a file write that SQLite cannot roll back.
                con.execute("BEGIN EXCLUSIVE")
            claimed = con.execute(
                "UPDATE threads SET revision = revision + 1, updated_at = ? "
                "WHERE id = ? AND (? IS NULL OR revision = ?)",
                (_now(), thread_id, expected_revision, expected_revision),
            )
            if not claimed.rowcount:
                if expected_revision is None:
                    raise ValueError(f"Thread not found: {thread_id}")
                raise ThreadConflict(thread_id)
            yield con

    def append_turn(self, thread_id, user_text, assistant_text, summary=None, compacted_upto_id=None,
                    *, expected_revision=None, continuing=False, continuation_model=""):
        now = _now()
        with self._write(thread_id, expected_revision) as con:
            meta = con.execute("SELECT title, reply_start_id, continuation_model, compacted_upto_id "
                               "FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if continuing and not meta["continuation_model"]:
                raise ValueError("There is no truncated reply to continue.")
            cur_u = con.execute(
                "INSERT INTO messages (thread_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (thread_id, user_text, now),
            )
            cur_a = con.execute(
                "INSERT INTO messages (thread_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (thread_id, assistant_text, now),
            )
            title = meta["title"]
            if title == "New task":
                title = " ".join(user_text.split())[:60] or title
            if compacted_upto_id is not None and int(compacted_upto_id) < int(meta["compacted_upto_id"] or 0):
                raise ValueError("Cannot move thread compaction backwards.")
            con.execute(
                "UPDATE threads SET title = ?, summary = COALESCE(?, summary), "
                "compacted_upto_id = COALESCE(?, compacted_upto_id), reply_start_id = ?, continuation_model = ? "
                "WHERE id = ?",
                (title, summary, compacted_upto_id, meta["reply_start_id"] if continuing else cur_a.lastrowid,
                 continuation_model, thread_id),
            )
        return cur_u.lastrowid, cur_a.lastrowid

    def advance_compaction(self, thread_id, summary, upto_id, *, expected_revision=None):
        with self._write(thread_id, expected_revision) as con:
            updated = con.execute(
                "UPDATE threads SET summary = ?, compacted_upto_id = ? WHERE id = ? AND COALESCE(compacted_upto_id, 0) <= ?",
                (summary, int(upto_id), thread_id, int(upto_id)),
            )
            if not updated.rowcount:
                raise ValueError("Cannot move thread compaction backwards.")

    def set_permission_mode(self, thread_id, mode, *, expected_revision=None):
        if mode not in ("ask", "auto"):
            raise ValueError("permission_mode must be 'ask' or 'auto'.")
        with self._write(thread_id, expected_revision) as con:
            con.execute("UPDATE threads SET permission_mode = ? WHERE id = ?", (mode, thread_id))

    def remember_script(self, thread_id, relative_path, digest, *, expected_revision=None, save=None):
        path = Path(relative_path)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError("Saved script path must be project-relative.")
        applied = False
        try:
            with self._write(thread_id, expected_revision, exclusive=save is not None) as con:
                con.execute("UPDATE threads SET script_path = ?, script_sha256 = ? WHERE id = ?",
                            (path.as_posix(), digest, thread_id))
                if save is not None:
                    save()
                    applied = True
        except sqlite3.Error as error:
            if applied:
                raise ScriptSelectionError(
                    f"Saved {path.as_posix()!r} on disk, but could not save the thread selection ({error}). "
                    f"Reload with /thread {thread_id} and specify the script path explicitly."
                ) from error
            raise

    def clear_thread(self, thread_id, *, expected_revision=None):
        with self._write(thread_id, expected_revision) as con:
            con.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            con.execute(
                "UPDATE threads SET title = 'New task', summary = '', compacted_upto_id = 0, "
                "script_path = '', script_sha256 = '', reply_start_id = 0, continuation_model = '' WHERE id = ?",
                (thread_id,),
            )
