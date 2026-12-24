"""Lightweight SQLite persistence for Axiom task threads (stdlib only)."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
            meta = con.execute(
                "SELECT id, title, summary, compacted_upto_id, cwd, permission_mode, script_path, script_sha256, created_at, updated_at "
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
        return {
            "id": meta["id"],
            "title": meta["title"],
            "summary": meta["summary"],
            "compacted_upto_id": watermark,
            "cwd": meta["cwd"],
            "permission_mode": meta["permission_mode"],
            "script_path": meta["script_path"],
            "script_sha256": meta["script_sha256"],
            "messages": [{"role": r["role"], "content": r["content"], "id": r["id"]} for r in rows],
        }

    def append_turn(self, thread_id, user_text, assistant_text, summary=None, compacted_upto_id=None):
        now = _now()
        with self._connect() as con:
            meta = con.execute("SELECT title FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if meta is None:
                raise ValueError(f"Thread not found: {thread_id}")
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
            if summary is None and compacted_upto_id is None:
                con.execute("UPDATE threads SET title = ?, updated_at = ? WHERE id = ?", (title, now, thread_id))
            elif compacted_upto_id is None:
                con.execute(
                    "UPDATE threads SET title = ?, summary = ?, updated_at = ? WHERE id = ?",
                    (title, summary, now, thread_id),
                )
            else:
                con.execute(
                    "UPDATE threads SET title = ?, summary = ?, compacted_upto_id = MAX(compacted_upto_id, ?), updated_at = ? WHERE id = ?",
                    (title, summary if summary is not None else "", int(compacted_upto_id), now, thread_id),
                )
        return cur_u.lastrowid, cur_a.lastrowid

    def advance_compaction(self, thread_id, summary, upto_id):
        with self._connect() as con:
            con.execute(
                "UPDATE threads SET summary = ?, compacted_upto_id = MAX(compacted_upto_id, ?), updated_at = ? WHERE id = ?",
                (summary, int(upto_id), _now(), thread_id),
            )

    def set_permission_mode(self, thread_id, mode):
        if mode not in ("ask", "auto"):
            raise ValueError("permission_mode must be 'ask' or 'auto'.")
        with self._connect() as con:
            con.execute(
                "UPDATE threads SET permission_mode = ?, updated_at = ? WHERE id = ?",
                (mode, _now(), thread_id),
            )

    def remember_script(self, thread_id, relative_path, digest):
        path = Path(relative_path)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError("Saved script path must be project-relative.")
        with self._connect() as con:
            con.execute("UPDATE threads SET script_path = ?, script_sha256 = ?, updated_at = ? WHERE id = ?",
                        (path.as_posix(), digest, _now(), thread_id))

    def clear_thread(self, thread_id):
        now = _now()
        with self._connect() as con:
            con.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            con.execute(
                "UPDATE threads SET title = 'New task', summary = '', compacted_upto_id = 0, "
                "script_path = '', script_sha256 = '', updated_at = ? WHERE id = ?",
                (now, thread_id),
            )
