"""Local SQLite-backed chat history (sessions + messages)."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    steering_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL,
    steering_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


@dataclass
class Session:
    id: str
    title: str
    created_at: float
    updated_at: float
    steering: list[dict]


@dataclass
class Message:
    id: int
    session_id: str
    role: str
    content: str
    created_at: float
    steering: list[dict]


class HistoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._conn:
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # --- Sessions -----------------------------------------------------------
    def create_session(self, title: str | None = None, steering: list[dict] | None = None) -> Session:
        sid = uuid.uuid4().hex[:12]
        now = time.time()
        title = title or "New chat"
        steering_json = json.dumps(steering or [])
        with self._conn:
            self._conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at, steering_json) VALUES (?, ?, ?, ?, ?)",
                (sid, title, now, now, steering_json),
            )
        return Session(id=sid, title=title, created_at=now, updated_at=now, steering=steering or [])

    def list_sessions(self) -> list[Session]:
        rows = self._conn.execute(
            "SELECT id, title, created_at, updated_at, steering_json FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [
            Session(
                id=r[0],
                title=r[1],
                created_at=r[2],
                updated_at=r[3],
                steering=json.loads(r[4]),
            )
            for r in rows
        ]

    def rename_session(self, session_id: str, title: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title, time.time(), session_id),
            )

    def update_session_steering(self, session_id: str, steering: list[dict]) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE sessions SET steering_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(steering), time.time(), session_id),
            )

    def delete_session(self, session_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def touch(self, session_id: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (time.time(), session_id)
            )

    # --- Messages -----------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        steering: list[dict] | None = None,
    ) -> Message:
        now = time.time()
        steering_json = json.dumps(steering or [])
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at, steering_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, now, steering_json),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            mid = cur.lastrowid
        return Message(
            id=mid,
            session_id=session_id,
            role=role,
            content=content,
            created_at=now,
            steering=steering or [],
        )

    def messages_for(self, session_id: str) -> list[Message]:
        rows = self._conn.execute(
            "SELECT id, session_id, role, content, created_at, steering_json "
            "FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [
            Message(
                id=r[0],
                session_id=r[1],
                role=r[2],
                content=r[3],
                created_at=r[4],
                steering=json.loads(r[5]),
            )
            for r in rows
        ]

    def to_api_messages(self, session_id: str, include_system: str | None = None) -> list[dict]:
        msgs = self.messages_for(session_id)
        out = []
        if include_system:
            out.append({"role": "system", "content": include_system})
        for m in msgs:
            out.append({"role": m.role, "content": m.content})
        return out
