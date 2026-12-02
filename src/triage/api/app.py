"""The FastAPI application: the triage pipeline and review queue exposed over HTTP.

Endpoints (interactive docs at ``/docs``):

* ``GET  /health``                 - liveness probe.
* ``POST /messages``               - triage one message.
* ``POST /messages/batch``         - triage several at once.
* ``GET  /messages/{id}``          - fetch a stored record.
* ``GET  /review/pending``         - list records awaiting human review.
* ``POST /review/{id}/approve``    - accept a flagged draft as correct.
* ``POST /review/{id}/correct``    - replace a flagged draft with a corrected result.

The routes are thin: they call :class:`~triage.api.service.TriageService` and translate its
errors into HTTP status codes. The service is supplied by dependency injection
(:func:`get_service`), so tests inject one backed by a fake LLM client and an in-memory
store, while the running server builds a real one lazily on first use (so the app starts,
and ``/docs`` renders, even with no API key configured).
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse

from triage.api.schemas import BatchTriageRequest, TriageRequest
from triage.api.service import NotPending, RecordNotFound, TriageService
from triage.api.sqlite_store import SQLiteStore
from triage.api.store import MessageRecord
from triage.config import get_settings
from triage.llm import OpenAIClient
from triage.pipeline import TriagePipeline
from triage.schemas import TriageResult

DESCRIPTION = (
    "Turns messy e-commerce support messages into validated, structured data, and routes "
    "anything it cannot trust to a human-review queue."
)

# The review console is a single static page that calls the /review endpoints. Read once at
# import (it is packaged alongside this module, like the prompt files).
_REVIEW_HTML = (files("triage.api") / "static" / "review.html").read_text(encoding="utf-8")


def create_app(service: TriageService | None = None) -> FastAPI:
    """Build the application. Pass a ``service`` to inject one (tests do); omit it in production.

    When no service is passed, it is built lazily on the first request that needs it, so the
    app can start and serve ``/health`` and ``/docs`` without an API key.
    """
    app = FastAPI(
        title="E-commerce Support Triage",
        description=DESCRIPTION,
        version="0.1.0",
    )
    app.state.service = service
    _register_routes(app)
    return app


# --------------------------------------------------------------------------------------
# Dependency injection
# --------------------------------------------------------------------------------------


@lru_cache
def _default_service() -> TriageService:
    """Build the production service: a real OpenAI-backed pipeline and a SQLite store.

    Cached so the store connection (and the loaded prompt and schema) are shared across
    requests.
    """
    settings = get_settings()
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set (see .env.example)")
    client = OpenAIClient(
        model=settings.model,
        api_key=settings.openai_api_key.get_secret_value(),
        timeout_s=settings.request_timeout_s,
        temperature=settings.temperature,
        reasoning_effort=settings.reasoning_effort,
    )
    pipeline = TriagePipeline(
        client, prompt_version=settings.prompt_version, max_attempts=settings.max_attempts
    )
    return TriageService(pipeline, SQLiteStore(settings.database_path))


def get_service(request: Request) -> TriageService:
    """Return the app's service, building the default one on first use if none was injected."""
    if request.app.state.service is None:
        try:
            request.app.state.service = _default_service()
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
    return request.app.state.service


# The service, injected into every route. `Annotated` keeps the Depends() out of the
# default value, the modern FastAPI style.
ServiceDep = Annotated[TriageService, Depends(get_service)]


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------


def _register_routes(app: FastAPI) -> None:
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def review_console() -> str:
        """The human-review UI: a static page that drives the /review endpoints."""
        return _REVIEW_HTML

    @app.get("/health", tags=["health"], summary="Liveness probe")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/messages",
        tags=["triage"],
        status_code=status.HTTP_201_CREATED,
        summary="Triage one message",
    )
    def triage_message(
        body: TriageRequest,
        service: ServiceDep,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> MessageRecord:
        return _triage(service, body.message, idempotency_key)

    @app.post(
        "/messages/batch",
        tags=["triage"],
        status_code=status.HTTP_201_CREATED,
        summary="Triage several messages",
    )
    def triage_batch(body: BatchTriageRequest, service: ServiceDep) -> list[MessageRecord]:
        return [_triage(service, message) for message in body.messages]

    @app.get(
        "/messages/{message_id}",
        tags=["triage"],
        summary="Fetch a stored record",
    )
    def get_message(message_id: str, service: ServiceDep) -> MessageRecord:
        return _found(service, message_id)

    @app.get(
        "/review/pending",
        tags=["review"],
        summary="List records awaiting human review",
    )
    def list_pending(service: ServiceDep) -> list[MessageRecord]:
        return service.list_pending()

    @app.post(
        "/review/{message_id}/approve",
        tags=["review"],
        summary="Accept a flagged draft as correct",
    )
    def approve(message_id: str, service: ServiceDep) -> MessageRecord:
        try:
            return service.approve(message_id)
        except RecordNotFound:
            raise _not_found(message_id) from None
        except NotPending:
            raise _not_pending(message_id) from None

    @app.post(
        "/review/{message_id}/correct",
        tags=["review"],
        summary="Replace a flagged draft with a corrected result",
    )
    def correct(message_id: str, corrected: TriageResult, service: ServiceDep) -> MessageRecord:
        try:
            return service.correct(message_id, corrected)
        except RecordNotFound:
            raise _not_found(message_id) from None
        except NotPending:
            raise _not_pending(message_id) from None


def _triage(
    service: TriageService, message: str, idempotency_key: str | None = None
) -> MessageRecord:
    try:
        return service.triage(message, idempotency_key)
    except ValueError as exc:  # the pipeline rejected the message
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _found(service: TriageService, message_id: str) -> MessageRecord:
    try:
        return service.get(message_id)
    except RecordNotFound:
        raise _not_found(message_id) from None


def _not_found(message_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"no message with id {message_id!r}"
    )


def _not_pending(message_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=f"message {message_id!r} is not awaiting review",
    )


# The ASGI app uvicorn serves (``uvicorn triage.api.app:app`` or the ``triage-api`` script).
app = create_app()


def serve() -> None:
    """Run the development server. Entry point for the ``triage-api`` console script."""
    import uvicorn

    uvicorn.run("triage.api.app:app", host="127.0.0.1", port=8000, reload=False)
