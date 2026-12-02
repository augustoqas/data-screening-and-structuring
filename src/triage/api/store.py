"""Storage for triaged messages: the record type, a storage protocol, and an in-memory store.

The API needs to keep what it triaged so a result can be fetched later, listed while it
waits for a human, and updated once a human acts on it. :class:`MessageRecord` is that
stored shape: a triage outcome plus an id, a timestamp and a review state.

Storage is expressed as a :class:`MessageStore` protocol with a single in-memory
implementation here. The SQLite implementation (issue #17) will satisfy the same protocol,
so the service and routes never learn where records live. This mirrors the ``LLMClient``
protocol the pipeline already uses: depend on a small interface, not a concrete backend.
"""

from __future__ import annotations

import threading
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field

from triage.schemas import Attempt, Status, TriageResult, Violation


class ReviewState(StrEnum):
    """Where a record sits in the review workflow.

    * ``auto_approved``: the pipeline returned a clean ``success``; no human is needed.
    * ``pending``: the result is flagged (``needs_review``) or failed; it waits in the queue.
    * ``approved``: a human accepted the draft as it was.
    * ``corrected``: a human replaced the draft with a corrected result.
    """

    AUTO_APPROVED = "auto_approved"
    PENDING = "pending"
    APPROVED = "approved"
    CORRECTED = "corrected"


class MessageRecord(BaseModel):
    """One triaged message as the API stores and returns it."""

    id: str
    created_at: datetime
    message: str
    # Set when the client supplied an Idempotency-Key, so a re-submission returns this
    # same record instead of triaging again.
    idempotency_key: str | None = None

    # The pipeline outcome.
    status: Status
    result: TriageResult | None = None
    review_reason: str | None = None
    rule_violations: list[Violation] = Field(default_factory=list)
    error: str | None = None
    # Every model call made for this message (more than one means a retry happened), kept
    # for auditing: each attempt's cost and errors are stored, not just the final total.
    attempts: list[Attempt] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    # The review workflow.
    review_state: ReviewState
    reviewed_result: TriageResult | None = None
    reviewed_at: datetime | None = None

    @property
    def final_result(self) -> TriageResult | None:
        """The result to trust: the human's correction if there is one, else the draft."""
        return self.reviewed_result if self.reviewed_result is not None else self.result


class MessageStore(Protocol):
    """The storage operations the service needs. Any backend may implement it."""

    def add(self, record: MessageRecord) -> None:
        """Store a new record. The id is assumed unique."""
        ...

    def get(self, message_id: str) -> MessageRecord | None:
        """Return the record with this id, or ``None`` if there is none."""
        ...

    def get_by_idempotency_key(self, key: str) -> MessageRecord | None:
        """Return the record stored under this idempotency key, or ``None``."""
        ...

    def list_pending(self) -> list[MessageRecord]:
        """Return the records awaiting human review, oldest first."""
        ...

    def replace(self, record: MessageRecord) -> None:
        """Overwrite an existing record (same id) after it has been reviewed."""
        ...


class InMemoryStore:
    """A :class:`MessageStore` backed by a dict. Lost on restart; fine for tests and demos.

    A lock guards the dict because FastAPI runs synchronous endpoints in a thread pool, so
    two requests can touch the store at once.
    """

    def __init__(self) -> None:
        self._records: dict[str, MessageRecord] = {}
        self._lock = threading.Lock()

    def add(self, record: MessageRecord) -> None:
        with self._lock:
            self._records[record.id] = record

    def get(self, message_id: str) -> MessageRecord | None:
        with self._lock:
            return self._records.get(message_id)

    def get_by_idempotency_key(self, key: str) -> MessageRecord | None:
        with self._lock:
            return next((r for r in self._records.values() if r.idempotency_key == key), None)

    def list_pending(self) -> list[MessageRecord]:
        with self._lock:
            pending = [r for r in self._records.values() if r.review_state is ReviewState.PENDING]
        return sorted(pending, key=lambda r: r.created_at)

    def replace(self, record: MessageRecord) -> None:
        with self._lock:
            self._records[record.id] = record
