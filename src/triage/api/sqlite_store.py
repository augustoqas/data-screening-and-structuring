"""A SQLite-backed :class:`~triage.api.store.MessageStore`.

Persists every triaged message so results survive a restart and can be audited: each model
attempt is stored in its own row (with its tokens and error), and each review decision is
logged. The rich nested objects (the structured result, the violations) are kept as JSON in
a column, while the fields worth querying in SQL, an attempt's cost and error, are real
columns on the ``attempts`` table, so "how much did retries cost last week?" is a query.

It satisfies the same protocol as the in-memory store, so swapping it in changes nothing in
the service or the routes. One connection is shared across threads (FastAPI runs sync
endpoints in a pool) and guarded by a lock; that serialises access, which is more than fast
enough at this scale and keeps the code obvious.

Schema (created on first use):

* ``messages``          - one row per triaged message, with its outcome and review state.
* ``attempts``          - one row per model call, linked to its message by id.
* ``review_decisions``  - an append-only log of approvals and corrections.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from triage.api.store import MessageRecord, ReviewState

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    message         TEXT NOT NULL,
    status          TEXT NOT NULL,
    result          TEXT,
    review_reason   TEXT,
    rule_violations TEXT NOT NULL,
    error           TEXT,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    latency_ms      REAL NOT NULL,
    review_state    TEXT NOT NULL,
    reviewed_result TEXT,
    reviewed_at     TEXT
);

CREATE TABLE IF NOT EXISTS attempts (
    message_id      TEXT NOT NULL REFERENCES messages(id),
    ordinal         INTEGER NOT NULL,
    status          TEXT NOT NULL,
    error           TEXT,
    rule_violations TEXT NOT NULL,
    raw_output      TEXT,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    latency_ms      REAL NOT NULL,
    PRIMARY KEY (message_id, ordinal)
);

CREATE TABLE IF NOT EXISTS review_decisions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id       TEXT NOT NULL REFERENCES messages(id),
    decision         TEXT NOT NULL,
    corrected_result TEXT,
    decided_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_review_state ON messages(review_state);
"""


def _dumps(value: object) -> str:
    """Serialise a value to a JSON string, preserving pt-BR characters."""
    return json.dumps(value, ensure_ascii=False)


class SQLiteStore:
    """A persistent message store backed by SQLite."""

    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----------------------------------------------------------------------------------
    # Writes
    # ----------------------------------------------------------------------------------

    def add(self, record: MessageRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO messages (
                    id, created_at, idempotency_key, message, status, result,
                    review_reason, rule_violations, error, input_tokens, output_tokens,
                    latency_ms, review_state, reviewed_result, reviewed_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    record.id,
                    record.created_at.isoformat(),
                    record.idempotency_key,
                    record.message,
                    record.status.value,
                    record.result.model_dump_json() if record.result else None,
                    record.review_reason,
                    _dumps([v.model_dump(mode="json") for v in record.rule_violations]),
                    record.error,
                    record.input_tokens,
                    record.output_tokens,
                    record.latency_ms,
                    record.review_state.value,
                    record.reviewed_result.model_dump_json() if record.reviewed_result else None,
                    record.reviewed_at.isoformat() if record.reviewed_at else None,
                ),
            )
            self._conn.executemany(
                """
                INSERT INTO attempts (
                    message_id, ordinal, status, error, rule_violations, raw_output,
                    input_tokens, output_tokens, latency_ms
                ) VALUES (?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        record.id,
                        ordinal,
                        attempt.status.value,
                        attempt.error,
                        _dumps([v.model_dump(mode="json") for v in attempt.rule_violations]),
                        attempt.raw_output,
                        attempt.input_tokens,
                        attempt.output_tokens,
                        attempt.latency_ms,
                    )
                    for ordinal, attempt in enumerate(record.attempts, start=1)
                ],
            )

    def replace(self, record: MessageRecord) -> None:
        """Update a record's review fields and log the decision. Outcome fields do not change."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE messages
                SET review_state = ?, reviewed_result = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (
                    record.review_state.value,
                    record.reviewed_result.model_dump_json() if record.reviewed_result else None,
                    record.reviewed_at.isoformat() if record.reviewed_at else None,
                    record.id,
                ),
            )
            if record.review_state in (ReviewState.APPROVED, ReviewState.CORRECTED):
                self._conn.execute(
                    """
                    INSERT INTO review_decisions
                        (message_id, decision, corrected_result, decided_at)
                    VALUES (?,?,?,?)
                    """,
                    (
                        record.id,
                        record.review_state.value,
                        record.reviewed_result.model_dump_json()
                        if record.reviewed_result
                        else None,
                        record.reviewed_at.isoformat() if record.reviewed_at else None,
                    ),
                )

    # ----------------------------------------------------------------------------------
    # Reads
    # ----------------------------------------------------------------------------------

    def get(self, message_id: str) -> MessageRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if row is None:
                return None
            attempts = self._conn.execute(
                "SELECT * FROM attempts WHERE message_id = ? ORDER BY ordinal", (message_id,)
            ).fetchall()
        return _row_to_record(row, attempts)

    def get_by_idempotency_key(self, key: str) -> MessageRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM messages WHERE idempotency_key = ?", (key,)
            ).fetchone()
        return self.get(row["id"]) if row else None

    def list_pending(self) -> list[MessageRecord]:
        with self._lock:
            ids = [
                row["id"]
                for row in self._conn.execute(
                    "SELECT id FROM messages WHERE review_state = ? ORDER BY created_at",
                    (ReviewState.PENDING.value,),
                ).fetchall()
            ]
        records = [self.get(message_id) for message_id in ids]
        return [r for r in records if r is not None]


def _row_to_record(row: sqlite3.Row, attempts: list[sqlite3.Row]) -> MessageRecord:
    """Rebuild a :class:`MessageRecord` from a message row and its attempt rows."""
    return MessageRecord.model_validate(
        {
            "id": row["id"],
            "created_at": row["created_at"],
            "idempotency_key": row["idempotency_key"],
            "message": row["message"],
            "status": row["status"],
            "result": json.loads(row["result"]) if row["result"] else None,
            "review_reason": row["review_reason"],
            "rule_violations": json.loads(row["rule_violations"]),
            "error": row["error"],
            "attempts": [
                {
                    "status": a["status"],
                    "error": a["error"],
                    "rule_violations": json.loads(a["rule_violations"]),
                    "raw_output": a["raw_output"],
                    "input_tokens": a["input_tokens"],
                    "output_tokens": a["output_tokens"],
                    "latency_ms": a["latency_ms"],
                }
                for a in attempts
            ],
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            "latency_ms": row["latency_ms"],
            "review_state": row["review_state"],
            "reviewed_result": json.loads(row["reviewed_result"])
            if row["reviewed_result"]
            else None,
            "reviewed_at": row["reviewed_at"],
        }
    )
