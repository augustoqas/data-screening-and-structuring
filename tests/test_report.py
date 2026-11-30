"""Tests for the comparative report: deltas, per-tag breakdown and regression detection."""

from __future__ import annotations

from typing import Any

from triage.eval.config import EvalConfig
from triage.eval.prices import PriceTable
from triage.eval.report import (
    case_correct_rate,
    find_case_regressions,
    find_metric_regressions,
    per_tag_exact_match,
    render_markdown,
    render_terminal,
)
from triage.eval.runner import CaseResult, EvalRun

PRICES = PriceTable.model_validate(
    {
        "prices_usd_per_1m_tokens": {
            "m1": {"input": 1.0, "output": 2.0},
            "m2": {"input": 1.0, "output": 2.0},
        }
    }
)

_OUT = {
    "category": "delivery_issue",
    "requested_action": "delivery_update",
    "priority": "high",
    "sentiment": "neutral",
    "order_ids": ["55"],
    "products": [],
    "amounts_brl": [],
}


def result(variant: str, case_id: str, rep: int, *, correct: bool = True, tags=None) -> CaseResult:
    out = dict(_OUT) if correct else {**_OUT, "category": "payment_issue"}
    return CaseResult.model_validate(
        {
            "variant": variant,
            "case_id": case_id,
            "repetition": rep,
            "status": "success",
            "result": out,
            "raw_output": "{...}",
            "expected": _OUT,
            "tags": tags or ["simple"],
            "model": "m1" if variant == "A" else "m2",
            "prompt_version": "v1",
            "input_tokens": 1000,
            "output_tokens": 100,
            "latency_ms": 1000.0,
        }
    )


def run_with(results: list[CaseResult], variants: list[dict[str, Any]]) -> EvalRun:
    config = EvalConfig.model_validate({"name": "cmp", "variants": variants, "repetitions": 1})
    return EvalRun(
        config=config,
        started_at="t0",
        finished_at="t1",
        dataset_path="x",
        dataset_size=len({r.case_id for r in results}),
        results=results,
    )


def test_case_correct_rate_averages_repetitions() -> None:
    results = [
        result("A", "001", 1, correct=True),
        result("A", "001", 2, correct=False),
        result("A", "002", 1, correct=True),
    ]
    rates = case_correct_rate(results)
    assert rates == {"001": 0.5, "002": 1.0}


def test_find_case_regressions_flags_baseline_wins() -> None:
    # A (baseline) gets 001 right, B gets it wrong; both get 002 right.
    results = [
        result("A", "001", 1, correct=True),
        result("B", "001", 1, correct=False),
        result("A", "002", 1, correct=True),
        result("B", "002", 1, correct=True),
    ]
    run = run_with(results, [{"name": "A", "model": "m1"}, {"name": "B", "model": "m2"}])
    regressions = find_case_regressions(run)
    assert [c.case_id for c in regressions["B"]] == ["001"]
    assert regressions["B"][0].baseline_rate == 1.0
    assert regressions["B"][0].variant_rate == 0.0


def test_no_regressions_for_single_variant() -> None:
    run = run_with([result("A", "001", 1)], [{"name": "A", "model": "m1"}])
    assert find_case_regressions(run) == {}


def test_find_metric_regressions_detects_worse_accuracy() -> None:
    results = [
        result("A", "001", 1, correct=True),  # baseline fully correct
        result("B", "001", 1, correct=False),  # variant wrong on category
    ]
    run = run_with(results, [{"name": "A", "model": "m1"}, {"name": "B", "model": "m2"}])
    from triage.eval.metrics import compute_metrics

    lines = find_metric_regressions(compute_metrics(run, PRICES))
    assert any("category" in line and "B" in line for line in lines)
    assert any("exact match" in line for line in lines)


def test_per_tag_exact_match_splits_by_tag() -> None:
    results = [
        result("A", "001", 1, correct=True, tags=["simple"]),
        result("A", "002", 1, correct=False, tags=["ambiguous"]),
    ]
    run = run_with(results, [{"name": "A", "model": "m1"}])
    table = per_tag_exact_match(run, PRICES)
    assert table["simple"]["A"] == 1.0
    assert table["ambiguous"]["A"] == 0.0


def test_terminal_report_shows_deltas_and_regressions() -> None:
    results = [
        result("A", "001", 1, correct=True),
        result("B", "001", 1, correct=False),
    ]
    run = run_with(results, [{"name": "A", "model": "m1"}, {"name": "B", "model": "m2"}])
    text = render_terminal(run, PRICES)
    assert "A" in text and "B" in text
    assert "REGRESSIONS" in text
    assert "exact match" in text
    assert "pp" in text  # a delta is shown


def test_single_variant_report_says_no_baseline() -> None:
    run = run_with([result("A", "001", 1)], [{"name": "A", "model": "m1"}])
    assert "single variant" in render_terminal(run, PRICES).lower()


def test_markdown_report_has_sections() -> None:
    results = [result("A", "001", 1, correct=True), result("B", "001", 1, correct=False)]
    run = run_with(results, [{"name": "A", "model": "m1"}, {"name": "B", "model": "m2"}])
    md = render_markdown(run, PRICES)
    assert "# Eval report" in md
    assert "## Metrics" in md
    assert "## Exact match by case type" in md
    assert "## Regressions" in md
    assert "regression" in md  # B regressed on at least one metric
