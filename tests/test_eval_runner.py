"""Tests for the eval runner, using a deterministic fake client (no network).

The fake here is thread-safe and stateless: it maps a message to a fixed output, so it can
be shared across worker threads and reused across repetitions, unlike the scripted
FakeLLMClient used elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from conftest import valid_payload

from triage.eval.config import EvalConfig
from triage.eval.dataset import GoldenCase
from triage.eval.runner import EvalRun, run_eval, save_run
from triage.llm import LLMError, LLMResponse


class DeterministicClient:
    """Returns a payload chosen by substring match on the message; same input, same output."""

    def __init__(self, model: str, rules: dict[str, Any] | None = None) -> None:
        self.model = model
        self._rules = rules or {}

    def complete(self, messages, json_schema, schema_name) -> LLMResponse:  # noqa: ANN001
        message = messages[-1]["content"]
        for needle, behaviour in self._rules.items():
            if needle in message:
                if isinstance(behaviour, Exception):
                    raise behaviour
                payload = behaviour
                break
        else:
            # Entity-free so it grounds against any message: a clean `success` by default.
            payload = valid_payload(order_ids=[], amounts_brl=[], products=[])
        return LLMResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=f"{self.model}-dated",
            input_tokens=100,
            output_tokens=20,
            latency_ms=5.0,
        )


def make_golden(*ids: str) -> list[GoldenCase]:
    return [
        GoldenCase.model_validate(
            {
                "id": cid,
                "message": f"mensagem do caso {cid}",
                "tags": ["simple"],
                "expected": {
                    "category": "delivery_issue",
                    "requested_action": "delivery_update",
                    "priority": "high",
                    "sentiment": "neutral",
                    "order_ids": [],
                    "products": [],
                    "amounts_brl": [],
                },
            }
        )
        for cid in ids
    ]


def config(**overrides: Any) -> EvalConfig:
    data = {
        "name": "test",
        "variants": [{"name": "A", "model": "gpt-a"}, {"name": "B", "model": "gpt-b"}],
        "repetitions": 2,
        "concurrency": 1,
    }
    data.update(overrides)
    return EvalConfig.model_validate(data)


def factory_for(rules: dict[str, Any] | None = None):
    return lambda variant: DeterministicClient(variant.model, rules)


def test_runs_every_variant_case_and_repetition() -> None:
    golden = make_golden("001", "002")
    run = run_eval(config(), golden=golden, client_factory=factory_for())

    assert len(run.results) == 2 * 2 * 2  # variants x cases x repetitions
    assert run.dataset_size == 2
    # Every (variant, case) pair is repeated exactly `repetitions` times.
    for variant in ("A", "B"):
        for case_id in ("001", "002"):
            reps = [r for r in run.results if r.variant == variant and r.case_id == case_id]
            assert sorted(r.repetition for r in reps) == [1, 2]


def test_results_are_sorted_deterministically() -> None:
    run = run_eval(config(), golden=make_golden("002", "001"), client_factory=factory_for())
    keys = [(r.variant, r.case_id, r.repetition) for r in run.results]
    assert keys == sorted(keys)


def test_result_record_is_self_contained() -> None:
    run = run_eval(
        config(variants=[{"name": "A", "model": "gpt-a"}], repetitions=1),
        golden=make_golden("001"),
        client_factory=factory_for(),
    )
    record = run.results[0]
    assert record.status == "success"
    assert record.expected["category"] == "delivery_issue"  # labels copied in
    assert record.tags == ["simple"]
    assert record.result is not None and record.result["category"] == "damaged_or_defective"
    assert record.model == "gpt-a-dated"  # exact model version returned
    assert (record.input_tokens, record.output_tokens) == (100, 20)


def test_invalid_output_is_recorded_as_failed() -> None:
    rules = {"caso 001": {"category": "not_a_category"}}
    run = run_eval(
        config(variants=[{"name": "A", "model": "gpt-a"}], repetitions=1),
        golden=make_golden("001"),
        client_factory=factory_for(rules),
    )
    assert run.results[0].status == "failed"
    assert run.results[0].result is None


def test_llm_error_is_recorded_as_failed() -> None:
    rules = {"caso 001": LLMError("rate limit")}
    run = run_eval(
        config(variants=[{"name": "A", "model": "gpt-a"}], repetitions=1),
        golden=make_golden("001"),
        client_factory=factory_for(rules),
    )
    assert run.results[0].status == "failed"
    assert "rate limit" in run.results[0].error


def test_concurrency_greater_than_one_works() -> None:
    golden = make_golden(*(f"{i:03d}" for i in range(10)))
    run = run_eval(config(concurrency=4), golden=golden, client_factory=factory_for())
    assert len(run.results) == 2 * 10 * 2


def test_progress_callback_reports_each_completion() -> None:
    seen: list[tuple[int, int]] = []
    run_eval(
        config(repetitions=1),
        golden=make_golden("001"),
        client_factory=factory_for(),
        on_progress=lambda done, total: seen.append((done, total)),
    )
    assert seen[-1] == (2, 2)  # 2 variants x 1 case


def test_save_run_writes_json(tmp_path: Path) -> None:
    run = run_eval(config(repetitions=1), golden=make_golden("001"), client_factory=factory_for())
    path = save_run(run, tmp_path)
    assert path.parent == tmp_path
    reloaded = EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
    assert len(reloaded.results) == len(run.results)
    assert reloaded.config.name == "test"


def test_run_is_reproducible_from_saved_config(tmp_path: Path) -> None:
    """The saved run carries the exact config, so the comparison can be reproduced."""
    original = config()
    run = run_eval(original, golden=make_golden("001"), client_factory=factory_for())
    path = save_run(run, tmp_path)
    saved_config = EvalRun.model_validate_json(path.read_text(encoding="utf-8")).config
    assert saved_config.model_dump() == original.model_dump()
