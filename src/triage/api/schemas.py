"""Request bodies for the API.

Responses reuse the stored :class:`~triage.api.store.MessageRecord` and, for corrections,
:class:`~triage.schemas.TriageResult` directly, so there is a single source of truth for
every shape and the OpenAPI docs stay in step with the data. Only the *inputs* need their
own models, defined here with the limits the pipeline enforces, so a bad request is
rejected by validation (HTTP 422) before any work starts.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

from triage.pipeline import MAX_MESSAGE_CHARS

# A customer message: non-empty and within the pipeline's length limit.
MessageText = Annotated[str, Field(min_length=1, max_length=MAX_MESSAGE_CHARS)]


class TriageRequest(BaseModel):
    """Body of ``POST /messages``: one customer message to triage."""

    message: MessageText = Field(description="The raw customer support message, in any language.")


class BatchTriageRequest(BaseModel):
    """Body of ``POST /messages/batch``: several messages to triage in one call."""

    messages: list[MessageText] = Field(
        min_length=1, max_length=100, description="Between 1 and 100 messages to triage."
    )
