"""Application logic for the API: triage a message, store it, and run the review workflow.

The service sits between the HTTP routes and the two things it coordinates: the
:class:`~triage.pipeline.TriagePipeline` (the same one the CLI uses) and a
:class:`~triage.api.store.MessageStore`. Routes stay thin, this holds the rules:

* a clean outcome is auto-approved; a flagged or failed one goes to the pending queue;
* only a pending record can be approved or corrected.

It raises plain exceptions (:class:`RecordNotFound`, :class:`NotPending`) rather than HTTP
errors, so the logic stays independent of FastAPI; the routes translate them into status
codes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from triage.api.store import MessageRecord, MessageStore, ReviewState
from triage.pipeline import TriagePipeline
from triage.schemas import Status, TriageResult


class ServiceError(Exception):
    """Base class for errors the routes translate into HTTP responses."""


class RecordNotFound(ServiceError):
    """No record exists for the given id."""


class NotPending(ServiceError):
    """A review action was attempted on a record that is not awaiting review."""


class TriageService:
    """Triage messages, persist the results, and manage the human-review queue."""

    def __init__(self, pipeline: TriagePipeline, store: MessageStore) -> None:
        self.pipeline = pipeline
        self.store = store

    def triage(self, message: str, idempotency_key: str | None = None) -> MessageRecord:
        """Triage one message, store the record, and return it.

        If ``idempotency_key`` is given and a record was already stored under it, that record
        is returned unchanged and the model is not called again, so a retried or duplicated
        request costs nothing extra.

        Raises:
            ValueError: if the pipeline rejects the message (blank or too long).
        """
        if idempotency_key is not None:
            existing = self.store.get_by_idempotency_key(idempotency_key)
            if existing is not None:
                return existing

        outcome = self.pipeline.run(message)
        record = MessageRecord(
            id=uuid4().hex,
            created_at=_now(),
            message=message,
            idempotency_key=idempotency_key,
            status=outcome.status,
            result=outcome.result,
            review_reason=outcome.review_reason,
            rule_violations=outcome.rule_violations,
            error=outcome.error,
            attempts=outcome.attempts,
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            latency_ms=outcome.latency_ms,
            review_state=_initial_state(outcome.status),
        )
        self.store.add(record)
        return record

    def triage_batch(self, messages: list[str]) -> list[MessageRecord]:
        """Triage several messages in order. One bad message raises before any are stored."""
        return [self.triage(message) for message in messages]

    def get(self, message_id: str) -> MessageRecord:
        """Return a stored record.

        Raises:
            RecordNotFound: if there is no record with this id.
        """
        record = self.store.get(message_id)
        if record is None:
            raise RecordNotFound(message_id)
        return record

    def list_pending(self) -> list[MessageRecord]:
        """Return the records awaiting human review, oldest first."""
        return self.store.list_pending()

    def approve(self, message_id: str) -> MessageRecord:
        """Accept a pending record's draft result as correct.

        Raises:
            RecordNotFound: if there is no record with this id.
            NotPending: if the record is not awaiting review.
        """
        record = self._pending(message_id)
        updated = record.model_copy(
            update={"review_state": ReviewState.APPROVED, "reviewed_at": _now()}
        )
        self.store.replace(updated)
        return updated

    def correct(self, message_id: str, corrected: TriageResult) -> MessageRecord:
        """Replace a pending record's result with a human-corrected one.

        Raises:
            RecordNotFound: if there is no record with this id.
            NotPending: if the record is not awaiting review.
        """
        record = self._pending(message_id)
        updated = record.model_copy(
            update={
                "review_state": ReviewState.CORRECTED,
                "reviewed_result": corrected,
                "reviewed_at": _now(),
            }
        )
        self.store.replace(updated)
        return updated

    def _pending(self, message_id: str) -> MessageRecord:
        record = self.get(message_id)
        if record.review_state is not ReviewState.PENDING:
            raise NotPending(message_id)
        return record


def _initial_state(status: Status) -> ReviewState:
    """A clean success needs no human; anything else waits in the queue."""
    return ReviewState.AUTO_APPROVED if status is Status.SUCCESS else ReviewState.PENDING


def _now() -> datetime:
    return datetime.now(UTC)
