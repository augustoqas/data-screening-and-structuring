"""Tests for the SQLite-backed store: round-trips, auditability and idempotency lookup.

These exercise the store directly (not through the API), including a raw SQL query against
the ``attempts`` table to show the acceptance criterion holds: every attempt, its cost and
its errors are queryable.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import valid_payload

from triage.api.sqlite_store import SQLiteStore
from triage.api.store import MessageRecord, ReviewState
from triage.schemas import Attempt, Status, TriageResult, Violation


def make_record(**overrides: object) -> MessageRecord:
    result = TriageResult.model_validate(valid_payload(order_ids=[], amounts_brl=[], products=[]))
    base: dict[str, object] = {
        "id": "abc123",
        "created_at": datetime(2026, 12, 2, 10, 0, tzinfo=UTC),
        "message": "meu pedido chegou quebrado",
        "status": Status.NEEDS_REVIEW,
        "result": result,
        "review_reason": "1 unresolved issue after retries: damaged_or_wrong_priority",
        "rule_violations": [
            Violation(
                rule="damaged_or_wrong_priority", severity="warning", message="should be high"
            )
        ],
        "attempts": [
            Attempt(
                status=Status.FAILED,
                error="validation_error: priority: invalid",
                raw_output="{bad",
                input_tokens=100,
                output_tokens=10,
                latency_ms=40.0,
            ),
            Attempt(
                status=Status.SUCCESS,
                rule_violations=[],
                raw_output=result.model_dump_json(),
                input_tokens=120,
                output_tokens=50,
                latency_ms=60.0,
            ),
        ],
        "input_tokens": 220,
        "output_tokens": 60,
        "latency_ms": 100.0,
        "review_state": ReviewState.PENDING,
    }
    base.update(overrides)
    return MessageRecord.model_validate(base)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "triage.db")


def test_add_and_get_round_trip(store: SQLiteStore) -> None:
    record = make_record()
    store.add(record)

    loaded = store.get("abc123")
    assert loaded is not None
    assert loaded == record  # every field, including nested result, violations and attempts


def test_get_missing_returns_none(store: SQLiteStore) -> None:
    assert store.get("nope") is None


def test_every_attempt_is_stored_and_queryable(tmp_path: Path) -> None:
    db = tmp_path / "triage.db"
    SQLiteStore(db).add(make_record())

    # A plain SQL query over a fresh connection: cost and errors per attempt.
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT ordinal, status, error, input_tokens, output_tokens FROM attempts "
        "WHERE message_id = ? ORDER BY ordinal",
        ("abc123",),
    ).fetchall()
    conn.close()

    assert len(rows) == 2
    assert rows[0][1] == "failed" and "validation_error" in rows[0][2]
    assert rows[1][1] == "success" and rows[1][2] is None
    # Total input-token cost is a sum over the attempts table.
    assert sum(r[3] for r in rows) == 220


def test_list_pending_filters_by_review_state(store: SQLiteStore) -> None:
    store.add(make_record(id="p1", review_state=ReviewState.PENDING))
    store.add(make_record(id="done", status=Status.SUCCESS, review_state=ReviewState.AUTO_APPROVED))
    pending = store.list_pending()
    assert [r.id for r in pending] == ["p1"]


def test_replace_updates_review_and_logs_a_decision(tmp_path: Path) -> None:
    db = tmp_path / "triage.db"
    store = SQLiteStore(db)
    store.add(make_record(id="m1"))

    corrected = TriageResult.model_validate(
        valid_payload(priority="high", order_ids=[], amounts_brl=[], products=[])
    )
    reviewed = make_record(
        id="m1",
        review_state=ReviewState.CORRECTED,
        reviewed_result=corrected,
        reviewed_at=datetime(2026, 12, 2, 11, 0, tzinfo=UTC),
    )
    store.replace(reviewed)

    loaded = store.get("m1")
    assert loaded is not None
    assert loaded.review_state is ReviewState.CORRECTED
    assert loaded.reviewed_result is not None and loaded.reviewed_result.priority == "high"

    conn = sqlite3.connect(db)
    decisions = conn.execute(
        "SELECT decision FROM review_decisions WHERE message_id = ?", ("m1",)
    ).fetchall()
    conn.close()
    assert decisions == [("corrected",)]


def test_idempotency_key_lookup(store: SQLiteStore) -> None:
    store.add(make_record(id="k1", idempotency_key="order-42"))
    found = store.get_by_idempotency_key("order-42")
    assert found is not None and found.id == "k1"
    assert store.get_by_idempotency_key("unknown") is None


def test_data_survives_reopening_the_file(tmp_path: Path) -> None:
    db = tmp_path / "triage.db"
    SQLiteStore(db).add(make_record(id="persist"))

    reopened = SQLiteStore(db)  # a brand new store on the same file
    assert reopened.get("persist") is not None
