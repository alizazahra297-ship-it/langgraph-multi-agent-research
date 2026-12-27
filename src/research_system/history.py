"""Previous-research history persisted in SQLite.

The LangGraph checkpointer already stores workflow state per thread;
this module keeps a small, human-readable index of sessions (topic,
status, timestamps, draft/final report) so the Streamlit "Previous
Research History" section can list and reopen earlier runs. It uses
its own table in the same SQLite database file as the checkpoints
(or an in-memory database for tests), so there is one file to back
up and no extra service to run.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HistoryStore:
    """SQLite-backed index of research sessions."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = str(db_path)
        if self._path != ":memory:":
            parent = Path(self._path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_history (
                    thread_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'started',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    draft_report TEXT NOT NULL DEFAULT '',
                    final_report TEXT NOT NULL DEFAULT ''
                )
                """
            )

    def record(self, thread_id: str, state: dict[str, Any]) -> None:
        """Insert or update the history row for a session."""
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO research_history
                    (thread_id, topic, status, created_at, updated_at,
                     draft_report, final_report)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    topic = excluded.topic,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    draft_report = excluded.draft_report,
                    final_report = excluded.final_report
                """,
                (
                    thread_id,
                    str(state.get("topic", "")),
                    str(state.get("status", "started")),
                    now,
                    now,
                    str(state.get("draft_report", "") or ""),
                    str(state.get("final_report", "") or ""),
                ),
            )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Most recent sessions first (without full report text)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT thread_id, topic, status, created_at, updated_at,
                       (final_report != '') AS has_final
                FROM research_history
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, thread_id: str) -> dict[str, Any] | None:
        """Full history row for one session, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM research_history WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM research_history"
            ).fetchone()
        return int(row["n"]) if row else 0
