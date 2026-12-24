"""Durable SQLite task & reminder queue for Axiom (stdlib only)."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import subprocess
import uuid


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskQueue:
    """Persistent task and reminder store under local/tasks.db."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self):
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    command TEXT NOT NULL DEFAULT '',
                    due_at TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def add(self, title, due_at="", command=""):
        tid = uuid.uuid4().hex[:8]
        now = _now()
        with self._connect() as con:
            con.execute(
                "INSERT INTO tasks (id, title, command, due_at, status, created_at, updated_at) VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                (tid, title.strip()[:160], command.strip()[:500], due_at.strip(), now, now),
            )
        return tid

    def list_tasks(self, status=None):
        with self._connect() as con:
            if status:
                rows = con.execute("SELECT * FROM tasks WHERE status = ? ORDER BY due_at ASC, created_at ASC", (status,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM tasks ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def due(self, at_iso=None):
        cutoff = at_iso or _now()
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM tasks WHERE status = 'pending' AND due_at != '' AND due_at <= ? ORDER BY due_at ASC",
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]

    def claim(self, task_id):
        """Only the worker that transitions a due row may perform the side effect."""
        now = _now()
        with self._connect() as con:
            row = con.execute(
                "UPDATE tasks SET status = 'running', updated_at = ? "
                "WHERE id = ? AND status = 'pending' AND due_at != '' AND due_at <= ?",
                (now, task_id, now),
            )
            return row.rowcount == 1

    def finish(self, task_id, status):
        if status not in ("done", "cancelled", "failed"):
            raise ValueError("Invalid completion status.")
        with self._connect() as con:
            con.execute("UPDATE tasks SET status = ?, updated_at = ? WHERE id = ? AND status = 'running'",
                        (status, _now(), task_id))

    def set_status(self, task_id, status):
        if status not in ("pending", "done", "cancelled", "failed"):
            raise ValueError("Invalid task status.")
        with self._connect() as con:
            cur = con.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                (status, _now(), task_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Task not found: {task_id}")


def notify_macos(title, message):
    """Send a native macOS notification banner using osascript."""
    script = "on run argv\n display notification (item 2 of argv) with title (item 1 of argv)\nend run"
    try:
        res = subprocess.run(["osascript", "-e", script, str(title)[:80], str(message)[:240]],
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return res.returncode == 0
