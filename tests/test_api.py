"""Tests for the FastAPI service, driven through the in-process test client (no network).

A reusable stub LLM client returns a payload chosen by the message text, so a test can ask
for a clean answer or a flagged one on demand, as many times as the test makes requests.
The service is built with an in-memory store and injected into the app, so every route runs
exactly as in production, just without the real model.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import valid_payload
from fastapi.testclient import TestClient

from triage.api.app import create_app
from triage.api.service import TriageService
from triage.api.store import InMemoryStore
from triage.llm import LLMResponse
from triage.pipeline import TriagePipeline


def clean_payload() -> dict[str, Any]:
    return valid_payload(
        category="product_question",
        requested_action="information",
        priority="low",
        sentiment="neutral",
        order_ids=[],
        amounts_brl=[],
        products=[],
    )


def flagged_payload() -> dict[str, Any]:
    # out_of_scope but urgent: two surviving violations -> needs_review.
    return valid_payload(
        category="out_of_scope",
        requested_action="none",
        priority="urgent",
        order_ids=[],
        amounts_brl=[],
        products=[],
    )


class StubClient:
    """An LLMClient that answers from the message text, reusable for any number of calls."""

    def __init__(self) -> None:
        self.model = "fake-model"
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], json_schema: dict, schema_name: str):
        self.calls += 1
        text = messages[-1]["content"]
        payload = flagged_payload() if "spam" in text else clean_payload()
        return LLMResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=self.model,
            input_tokens=100,
            output_tokens=50,
            latency_ms=12.5,
        )


@pytest.fixture
def client() -> TestClient:
    service = TriageService(TriagePipeline(StubClient(), max_attempts=1), InMemoryStore())
    return TestClient(create_app(service=service))


# --------------------------------------------------------------------------------------
# Health and docs
# --------------------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_review_console_is_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "Triage review queue" in resp.text
    assert "/review/pending" in resp.text  # the page drives the review endpoints


def test_reviewer_can_clear_the_queue(client: TestClient) -> None:
    # Two flagged items land in the queue.
    a = client.post("/messages", json={"message": "spam um"}).json()
    b = client.post("/messages", json={"message": "spam dois"}).json()
    assert len(client.get("/review/pending").json()) == 2

    # The reviewer approves one and corrects the other, both via the endpoints the UI uses.
    assert client.post(f"/review/{a['id']}/approve").status_code == 200
    correction = valid_payload(
        category="out_of_scope",
        requested_action="none",
        priority="low",
        order_ids=[],
        amounts_brl=[],
        products=[],
    )
    assert client.post(f"/review/{b['id']}/correct", json=correction).status_code == 200

    # The queue is now clear, and the decisions persisted (fetch still shows them reviewed).
    assert client.get("/review/pending").json() == []
    assert client.get(f"/messages/{a['id']}").json()["review_state"] == "approved"
    assert client.get(f"/messages/{b['id']}").json()["review_state"] == "corrected"


def test_openapi_lists_every_route(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        "/messages",
        "/messages/batch",
        "/messages/{message_id}",
        "/review/pending",
        "/review/{message_id}/approve",
        "/review/{message_id}/correct",
    } <= set(paths)
    # The interactive docs page itself renders.
    assert client.get("/docs").status_code == 200


# --------------------------------------------------------------------------------------
# Triage
# --------------------------------------------------------------------------------------


def test_clean_message_is_auto_approved_and_retrievable(client: TestClient) -> None:
    resp = client.post("/messages", json={"message": "esse fone tem garantia?"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "success"
    assert body["review_state"] == "auto_approved"
    assert body["result"]["category"] == "product_question"

    fetched = client.get(f"/messages/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == body["id"]


def test_flagged_message_is_pending_with_a_reason(client: TestClient) -> None:
    body = client.post("/messages", json={"message": "spam qualquer"}).json()
    assert body["status"] == "needs_review"
    assert body["review_state"] == "pending"
    assert body["review_reason"] is not None
    assert body["rule_violations"]


def test_batch_triages_each_message(client: TestClient) -> None:
    resp = client.post("/messages/batch", json={"messages": ["esse fone pega wifi?", "spam aqui"]})
    assert resp.status_code == 201
    records = resp.json()
    assert [r["review_state"] for r in records] == ["auto_approved", "pending"]
    # Both were stored.
    for record in records:
        assert client.get(f"/messages/{record['id']}").status_code == 200


@pytest.mark.parametrize("message", ["", "   ", "a" * 6000])
def test_invalid_message_is_rejected(client: TestClient, message: str) -> None:
    assert client.post("/messages", json={"message": message}).status_code == 422


def test_missing_message_is_404(client: TestClient) -> None:
    assert client.get("/messages/does-not-exist").status_code == 404


# --------------------------------------------------------------------------------------
# Review queue
# --------------------------------------------------------------------------------------


def test_pending_lists_only_flagged_records(client: TestClient) -> None:
    client.post("/messages", json={"message": "esse fone tem garantia?"})  # auto_approved
    flagged = client.post("/messages", json={"message": "spam aqui"}).json()

    pending = client.get("/review/pending").json()
    assert [r["id"] for r in pending] == [flagged["id"]]


def test_approve_moves_a_record_out_of_the_queue(client: TestClient) -> None:
    flagged = client.post("/messages", json={"message": "spam aqui"}).json()

    approved = client.post(f"/review/{flagged['id']}/approve")
    assert approved.status_code == 200
    assert approved.json()["review_state"] == "approved"
    assert client.get("/review/pending").json() == []


def test_correct_replaces_the_result(client: TestClient) -> None:
    flagged = client.post("/messages", json={"message": "spam aqui"}).json()
    corrected = valid_payload(
        category="out_of_scope",
        requested_action="none",
        priority="low",  # the human fixes the priority
        order_ids=[],
        amounts_brl=[],
        products=[],
    )
    resp = client.post(f"/review/{flagged['id']}/correct", json=corrected)
    assert resp.status_code == 200
    body = resp.json()
    assert body["review_state"] == "corrected"
    assert body["reviewed_result"]["priority"] == "low"
    # The original draft is kept alongside the correction.
    assert body["result"]["priority"] == "urgent"


def test_review_actions_require_a_pending_record(client: TestClient) -> None:
    auto = client.post("/messages", json={"message": "esse fone tem garantia?"}).json()
    # Auto-approved: not awaiting review.
    assert client.post(f"/review/{auto['id']}/approve").status_code == 409

    flagged = client.post("/messages", json={"message": "spam aqui"}).json()
    assert client.post(f"/review/{flagged['id']}/approve").status_code == 200
    # Already approved: a second action conflicts.
    assert client.post(f"/review/{flagged['id']}/approve").status_code == 409


def test_review_actions_on_a_missing_record_are_404(client: TestClient) -> None:
    assert client.post("/review/nope/approve").status_code == 404
    assert client.post("/review/nope/correct", json=valid_payload()).status_code == 404


def test_correct_rejects_an_invalid_result(client: TestClient) -> None:
    flagged = client.post("/messages", json={"message": "spam aqui"}).json()
    bad = valid_payload(priority="critical")  # not an allowed priority
    assert client.post(f"/review/{flagged['id']}/correct", json=bad).status_code == 422


def test_idempotency_key_returns_the_same_record_without_recomputing() -> None:
    stub = StubClient()
    service = TriageService(TriagePipeline(stub, max_attempts=1), InMemoryStore())
    client = TestClient(create_app(service=service))
    headers = {"Idempotency-Key": "order-42"}

    first = client.post("/messages", json={"message": "esse fone tem garantia?"}, headers=headers)
    second = client.post("/messages", json={"message": "esse fone tem garantia?"}, headers=headers)

    assert first.status_code == 201
    assert first.json()["id"] == second.json()["id"]  # same record returned
    assert stub.calls == 1  # the model was not called a second time


def test_attempts_are_recorded_on_the_record(client: TestClient) -> None:
    body = client.post("/messages", json={"message": "esse fone tem garantia?"}).json()
    assert len(body["attempts"]) == 1
    assert body["attempts"][0]["status"] == "success"
    assert body["attempts"][0]["input_tokens"] == 100


def test_missing_api_key_yields_503(monkeypatch: pytest.MonkeyPatch) -> None:
    # No injected service and no key: the default build fails, surfaced as 503, not a crash.
    import triage.api.app as app_module

    app_module._default_service.cache_clear()
    monkeypatch.setattr(app_module, "get_settings", _settings_without_key)
    unconfigured = TestClient(create_app())
    assert unconfigured.get("/health").status_code == 200  # app still starts
    assert unconfigured.post("/messages", json={"message": "oi"}).status_code == 503
    app_module._default_service.cache_clear()


def _settings_without_key():
    from triage.config import Settings

    return Settings(_env_file=None, openai_api_key=None)  # type: ignore[call-arg]
