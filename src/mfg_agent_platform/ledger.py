"""Execution ledger and audit log.

Every write-tool execution is recorded under a key that is stable for one
tool call (thread id + tool call id). LangGraph re-runs a node from its start
after a crash or restart, so before a write runs the runtime looks it up:

  succeeded  return the recorded result; the business system is not called again
  started    the process died mid-call and the outcome is unknown: idempotent
             tools retry with the same key, others are marked "unknown" for a
             person to reconcile instead of risking a duplicate
  failed     the call raised before reaching a result; recorded, not retried

The audit table records approvals, rejections and executions with the actor,
so every external change can be traced to a person and a conversation.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

Status = Literal["started", "succeeded", "failed", "unknown"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS executions (
    key          TEXT PRIMARY KEY,
    thread_id    TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    tool         TEXT NOT NULL,
    args         TEXT NOT NULL,
    actor        TEXT NOT NULL,
    status       TEXT NOT NULL,
    result       TEXT,
    attempts     INTEGER NOT NULL DEFAULT 1,
    started_at   REAL NOT NULL,
    finished_at  REAL
);
CREATE TABLE IF NOT EXISTS audit (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    thread_id TEXT NOT NULL,
    actor     TEXT NOT NULL,
    event     TEXT NOT NULL,
    detail    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_thread ON audit (thread_id, id);
"""


@dataclass
class Execution:
    key: str
    thread_id: str
    tool_call_id: str
    tool: str
    args: dict[str, Any]
    actor: str
    status: Status
    result: str | None
    attempts: int


def execution_key(thread_id: str, tool_call_id: str) -> str:
    return f"{thread_id}:{tool_call_id}"


class Ledger:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def get(self, key: str) -> Execution | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT key, thread_id, tool_call_id, tool, args, actor, status, result, attempts "
                "FROM executions WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return Execution(*row[:4], json.loads(row[4]), *row[5:])  # type: ignore[arg-type]

    def start(self, key: str, thread_id: str, tool_call_id: str, tool: str,
              args: dict[str, Any], actor: str) -> None:
        """Record that a write is about to run (or, for a retry, run again)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO executions (key, thread_id, tool_call_id, tool, args, actor, status, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'started', ?) "
                "ON CONFLICT(key) DO UPDATE SET status = 'started', attempts = attempts + 1, "
                "started_at = excluded.started_at, finished_at = NULL",
                (key, thread_id, tool_call_id, tool, json.dumps(args, ensure_ascii=False), actor, time.time()),
            )

    def finish(self, key: str, status: Status, result: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE executions SET status = ?, result = ?, finished_at = ? WHERE key = ?",
                (status, result, time.time(), key),
            )

    def executions(self, status: Status | None = None) -> list[Execution]:
        query = "SELECT key FROM executions" + (" WHERE status = ?" if status else "") + " ORDER BY started_at"
        with self._lock:
            keys = [r[0] for r in self._conn.execute(query, (status,) if status else ())]
        return [e for k in keys if (e := self.get(k))]

    def audit(self, thread_id: str, actor: str, event: str, **detail: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit (ts, thread_id, actor, event, detail) VALUES (?, ?, ?, ?, ?)",
                (time.time(), thread_id, actor, event, json.dumps(detail, ensure_ascii=False, default=str)),
            )

    def audit_events(self, thread_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, actor, event, detail FROM audit WHERE thread_id = ? ORDER BY id", (thread_id,)
            ).fetchall()
        return [{"ts": ts, "actor": a, "event": e, **json.loads(d)} for ts, a, e, d in rows]
