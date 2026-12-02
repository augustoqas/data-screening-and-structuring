"""Tests for the metrics, checked against numbers computed by hand."""

from __future__ import annotations

import math
from typing import Any

import pytest

from triage.eval.config import EvalConfig
from triage.eval.metrics import (
    accuracy,
    classify_result,
    compute_metrics,
    consistency_rate,
    entity_score,
    is_fully_correct,
    percentile,
)
from triage.eval.prices import PriceTable
from triage.eval.runner import CaseResult, EvalRun

# --- pure helpers --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([10, 20, 30], 50, 20.0),
        ([10, 20, 30], 95, 29.0),  # rank 1.9 -> 20 + 0.9*(30-20)
        ([10, 20, 30], 0, 10.0),
        ([10, 20, 30], 100, 30.0),
        ([42], 95, 42.0),
        ([], 50, 0.0),
        ([30, 10, 20], 50, 20.0),  # unsorted input
    ],
)
def test_percentile(values: list[float], p: float, expected: float) -> None:
    assert percentile(values, p) == pytest.approx(expected)


def test_accuracy() -> None:
    assert accuracy([("a", "a"), ("b", "b"), ("c", "x")]) == pytest.approx(2 / 3)
    assert accuracy([]) == 1.0


def test_entity_score_precision_recall_f1() -> None:
    # predicted {A,B,C} vs expected {B,C,D}: tp=2 (B,C), fp=1 (A), fn=1 (D)
    score = entity_score([(["A", "B", "C"], ["B", "C", "D"])])
    assert (score.true_positives, score.false_positives, score.false_negatives) == (2, 1, 1)
    assert score.precision == pytest.approx(2 / 3)
    assert score.recall == pytest.approx(2 / 3)
    assert score.f1 == pytest.approx(2 / 3)


def test_entity_score_counts_duplicates() -> None:
    # two equal amounts expected, one predicted: tp=1, fn=1
    score = entity_score([([349.9], [349.9, 349.9])])
    assert (score.true_positives, score.false_negatives) == (1, 1)


def test_entity_score_empty_is_perfect() -> None:
    # No predictions and nothing expected: precision and recall are both 1.0, so F1 is 1.0.
    score = entity_score([([], [])])
    assert (score.precision, score.recall, score.f1) == (1.0, 1.0, 1.0)


# --- result-level helpers ------------------------------------------------------------


def result(**overrides: Any) -> CaseResult:
    base: dict[str, Any] = {
        "variant": "A",
        "case_id": "001",
        "repetition": 1,
        "status": "success",
        "result": {
            "category": "delivery_issue",
            "requested_action": "delivery_update",
            "priority": "high",
            "sentiment": "neutral",
            "order_ids": ["55"],
            "products": [],
            "amounts_brl": [],
        },
        "raw_output": "{...}",
        "expected": {
            "category": "delivery_issue",
            "requested_action": "delivery_update",
            "priority": "high",
            "sentiment": "neutral",
            "order_ids": ["55"],
            "products": [],
            "amounts_brl": [],
        },
        "tags": ["simple"],
        "model": "gpt-x",
        "prompt_version": "v1",
        "input_tokens": 1000,
        "output_tokens": 100,
        "latency_ms": 1000.0,
    }
    base.update(overrides)
    return CaseResult.model_validate(base)


def test_is_fully_correct() -> None:
    assert is_fully_correct(result()) is True
    wrong = result(result={**result().result, "priority": "low"})
    assert is_fully_correct(wrong) is False


def test_classify_result() -> None:
    assert classify_result(result()) == "ok"
    # needs_review parsed, so it is structurally valid (ok), just not auto-accepted.
    assert classify_result(result(status="needs_review")) == "ok"
    assert (
        classify_result(result(status="failed", result=None, raw_output='{"bad":1}')) == "invalid"
    )
    assert classify_result(result(status="failed", result=None, raw_output=None)) == "api_error"
    assert classify_result(result(status="error", result=None, raw_output=None)) == "api_error"


def test_needs_review_result_is_still_graded_for_correctness() -> None:
    # A correct-but-flagged result still counts as a correct answer for model accuracy.
    assert is_fully_correct(result(status="needs_review")) is True


def test_consistency_rate() -> None:
    same = [result(repetition=1), result(repetition=2)]
    assert consistency_rate(same) == 1.0
    differ = [
        result(repetition=1),
        result(repetition=2, result={**result().result, "category": "payment_issue"}),
    ]
    assert consistency_rate(differ) == 0.0


# --- end-to-end on a tiny run --------------------------------------------------------


def make_run(results: list[CaseResult], model: str = "gpt-x") -> EvalRun:
    config = EvalConfig.model_validate(
        {"name": "t", "variants": [{"name": "A", "model": model}], "repetitions": 1}
    )
    return EvalRun(
        config=config,
        started_at="t0",
        finished_at="t1",
        dataset_path="x",
        dataset_size=len({r.case_id for r in results}),
        results=results,
    )


PRICES = PriceTable.model_validate(
    {"prices_usd_per_1m_tokens": {"gpt-x": {"input": 1.0, "output": 2.0}}}
)


def test_metrics_on_handmade_run() -> None:
    results = [
        result(case_id="001"),  # fully correct
        result(case_id="002", result={**result().result, "priority": "low"}),  # wrong priority
        result(  # invalid output (model responded, failed validation)
            case_id="003", status="failed", result=None, raw_output='{"bad": 1}'
        ),
        result(  # API error (no response)
            case_id="004",
            status="failed",
            result=None,
            raw_output=None,
            input_tokens=0,
            output_tokens=0,
        ),
    ]
    metrics = compute_metrics(make_run(results), PRICES)[0]

    assert metrics.n_results == 4
    # 2 validated responses (001, 002) out of 3 that got a response (001, 002, 003)
    assert metrics.structural_validity_rate == pytest.approx(2 / 3)
    assert metrics.api_error_rate == pytest.approx(1 / 4)
    # category same for the two ok results; priority wrong on one of two
    assert metrics.field_accuracy["category"] == 1.0
    assert metrics.field_accuracy["priority"] == pytest.approx(1 / 2)
    # only 001 is fully correct, over all 4 results
    assert metrics.exact_match_rate == pytest.approx(1 / 4)

    # cost: three results with 1000 in / 100 out, one with 0/0
    # per call = 1000/1e6*1 + 100/1e6*2 = 0.0012; total = 0.0036
    assert metrics.cost.total_usd == pytest.approx(0.0036)
    assert metrics.cost.per_request_usd == pytest.approx(0.0036 / 4)
    assert metrics.cost.per_correct_usd == pytest.approx(0.0036 / 1)


def test_review_rate_and_structural_validity_count_needs_review() -> None:
    results = [
        result(case_id="001"),  # success, correct
        result(case_id="002", status="needs_review"),  # flagged, still a valid result
        result(case_id="003", status="failed", result=None, raw_output='{"bad":1}'),  # invalid
    ]
    metrics = compute_metrics(make_run(results), PRICES)[0]
    assert metrics.review_rate == pytest.approx(1 / 3)
    # two of three parsed (success + needs_review), over three responses received
    assert metrics.structural_validity_rate == pytest.approx(2 / 3)


def test_hallucinated_entity_rate() -> None:
    # model invents order 99 (not in expected {55}); expected has 55
    r = result(
        result={**result().result, "order_ids": ["55", "99"]},
        expected={**result().expected, "order_ids": ["55"]},
    )
    metrics = compute_metrics(make_run([r]), PRICES)[0]
    # 2 predicted ids, 1 hallucinated
    assert metrics.hallucinated_entity_rate == pytest.approx(1 / 2)


def test_per_correct_cost_is_none_when_nothing_correct() -> None:
    r = result(result={**result().result, "category": "payment_issue"})  # wrong
    metrics = compute_metrics(make_run([r]), PRICES)[0]
    assert metrics.cost.per_correct_usd is None
    assert metrics.exact_match_rate == 0.0


def test_missing_price_is_loud() -> None:
    with pytest.raises(KeyError, match="no price"):
        compute_metrics(make_run([result()], model="unpriced-model"), PRICES)


def test_latency_stats() -> None:
    results = [result(case_id=f"{i:03d}", latency_ms=lat) for i, lat in enumerate([10, 20, 30])]
    metrics = compute_metrics(make_run(results), PRICES)[0]
    assert metrics.latency.mean_ms == pytest.approx(20.0)
    assert metrics.latency.p50_ms == pytest.approx(20.0)
    assert metrics.latency.p95_ms == pytest.approx(29.0)
    assert not math.isnan(metrics.latency.p95_ms)
