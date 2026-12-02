"""Score the saved results of an eval run into objective metrics, one set per variant.

The hard part of evaluating an LLM is not running it (that is the runner) but deciding
what "good" means. The design choices here:

* **Structural validity is kept separate from availability.** A model that answers with
  invalid JSON is a quality problem; an API error that returns nothing is not. They are
  counted apart, so a flaky network does not look like a bad prompt.
* **Field accuracy is measured only on answers that exist.** You cannot grade a field the
  model never produced, so accuracy is over the responses that validated, while the
  structural-validity and error rates account for the rest.
* **Entities are scored as sets**, with precision and recall, because order does not
  matter and a message can mention several (or none).
* **Correctness is all-or-nothing for the cost metric.** "Cost per correct answer" divides
  the whole spend by the number of fully correct outputs, so a cheap but inaccurate
  variant cannot hide behind a low cost-per-call.

All the maths lives in small pure functions (``accuracy``, ``entity_score``,
``percentile``, ...) that the tests check against hand-computed numbers.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel

from triage.eval.prices import PriceTable
from triage.eval.runner import CaseResult, EvalRun

# Fields scored as single-value classifications, and as entity sets.
CLASS_FIELDS = ("category", "requested_action", "priority", "sentiment")
ENTITY_FIELDS = ("order_ids", "products", "amounts_brl")
# Entities where an invented value is a hallucination (an id or amount not in the message).
GROUNDED_ENTITY_FIELDS = ("order_ids", "amounts_brl")


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested directly)
# --------------------------------------------------------------------------------------


def percentile(values: Sequence[float], p: float) -> float:
    """The ``p``-th percentile (0-100) by linear interpolation between ranks.

    Matches numpy's default method. ``percentile([10, 20, 30], 50) == 20``.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])


def accuracy(pairs: Sequence[tuple[object, object]]) -> float:
    """Fraction of (predicted, expected) pairs that are equal. Empty input scores 1.0."""
    if not pairs:
        return 1.0
    correct = sum(1 for predicted, expected in pairs if predicted == expected)
    return correct / len(pairs)


class EntityScore(BaseModel):
    """Set-based precision, recall and F1 for one entity field, aggregated over cases."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


def _amount_key(value: object) -> object:
    """Round monetary amounts to cents so float noise does not cause false mismatches."""
    return round(float(value), 2) if isinstance(value, (int, float)) else value


def entity_score(pairs: Sequence[tuple[Sequence[object], Sequence[object]]]) -> EntityScore:
    """Precision/recall/F1 over (predicted, expected) entity lists, as multisets.

    Multisets (not plain sets) so duplicates count: two identical charges of R$349,90 are
    two expected amounts, not one.
    """
    tp = fp = fn = 0
    for predicted, expected in pairs:
        pred = Counter(_amount_key(v) for v in predicted)
        exp = Counter(_amount_key(v) for v in expected)
        overlap = pred & exp
        tp += sum(overlap.values())
        fp += sum((pred - exp).values())
        fn += sum((exp - pred).values())
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return EntityScore(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def is_fully_correct(result: CaseResult) -> bool:
    """True if a produced result matches the expected labels on every scored field.

    Measures model accuracy, so it grades any result the model produced, whether it was
    auto-accepted (``success``) or routed to a human (``needs_review``); only a result
    that never parsed cannot be graded.
    """
    if result.result is None:
        return False
    for field in CLASS_FIELDS:
        if result.result.get(field) != result.expected.get(field):
            return False
    for field in ENTITY_FIELDS:
        pred = Counter(_amount_key(v) for v in result.result.get(field, []))
        exp = Counter(_amount_key(v) for v in result.expected.get(field, []))
        if pred != exp:
            return False
    return True


def classify_result(result: CaseResult) -> str:
    """One of 'ok', 'invalid' (model responded but failed validation) or 'api_error'.

    'ok' means the model produced a structurally valid result, whether it was auto-accepted
    (``success``) or flagged for review (``needs_review``): both parsed, so both count as
    structurally valid.
    """
    if result.status in ("success", "needs_review"):
        return "ok"
    if result.status == "failed" and result.raw_output is not None:
        return "invalid"
    return "api_error"  # LLMError (no response) or an unexpected exception


# --------------------------------------------------------------------------------------
# Aggregated metrics
# --------------------------------------------------------------------------------------


class LatencyStats(BaseModel):
    mean_ms: float
    p50_ms: float
    p95_ms: float


class CostStats(BaseModel):
    total_usd: float
    per_request_usd: float
    per_correct_usd: float | None  # None when nothing was fully correct (division undefined)


class VariantMetrics(BaseModel):
    """Every metric for one variant."""

    variant: str
    model: str
    n_results: int
    n_cases: int
    repetitions: int
    # Reliability
    structural_validity_rate: float  # of responses that validated, over responses received
    api_error_rate: float  # of results that got no usable response, over all results
    review_rate: float  # of results routed to a human (needs_review), over all results
    # Accuracy (over responses that validated)
    field_accuracy: dict[str, float]
    entity_scores: dict[str, EntityScore]
    hallucinated_entity_rate: float
    exact_match_rate: float  # fully correct, over all results
    # Consistency, latency, cost
    consistency_rate: float  # agreement across repetitions of the same case
    latency: LatencyStats
    cost: CostStats


def compute_variant_metrics(
    variant_name: str, model: str, results: list[CaseResult], prices: PriceTable
) -> VariantMetrics:
    """Compute every metric for one variant's results."""
    kinds = [classify_result(r) for r in results]
    n_ok = kinds.count("ok")
    n_invalid = kinds.count("invalid")
    n_api_error = kinds.count("api_error")
    n_responses = n_ok + n_invalid

    ok = [r for r in results if classify_result(r) == "ok"]

    field_acc = {
        field: accuracy([(r.result[field], r.expected[field]) for r in ok])  # type: ignore[index]
        for field in CLASS_FIELDS
    }
    entity_scores = {
        field: entity_score([(r.result[field], r.expected[field]) for r in ok])  # type: ignore[index]
        for field in ENTITY_FIELDS
    }

    # Hallucinations: predicted ids/amounts not present in the expected (grounded) set.
    predicted = hallucinated = 0
    for r in ok:
        for field in GROUNDED_ENTITY_FIELDS:
            pred = Counter(_amount_key(v) for v in r.result[field])  # type: ignore[index]
            exp = Counter(_amount_key(v) for v in r.expected[field])
            predicted += sum(pred.values())
            hallucinated += sum((pred - exp).values())
    hallucinated_rate = hallucinated / predicted if predicted else 0.0

    n_correct = sum(1 for r in results if is_fully_correct(r))
    exact_match_rate = n_correct / len(results) if results else 0.0

    n_review = sum(1 for r in results if r.status == "needs_review")
    review_rate = n_review / len(results) if results else 0.0

    latencies = [r.latency_ms for r in results]
    latency = LatencyStats(
        mean_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
    )

    total_cost = sum(prices.cost_usd(model, r.input_tokens, r.output_tokens) for r in results)
    cost = CostStats(
        total_usd=total_cost,
        per_request_usd=total_cost / len(results) if results else 0.0,
        per_correct_usd=total_cost / n_correct if n_correct else None,
    )

    return VariantMetrics(
        variant=variant_name,
        model=model,
        n_results=len(results),
        n_cases=len({r.case_id for r in results}),
        repetitions=max((r.repetition for r in results), default=0),
        structural_validity_rate=n_ok / n_responses if n_responses else 1.0,
        api_error_rate=n_api_error / len(results) if results else 0.0,
        review_rate=review_rate,
        field_accuracy=field_acc,
        entity_scores=entity_scores,
        hallucinated_entity_rate=hallucinated_rate,
        exact_match_rate=exact_match_rate,
        consistency_rate=consistency_rate(results),
        latency=latency,
        cost=cost,
    )


def consistency_rate(results: list[CaseResult]) -> float:
    """Fraction of cases whose repetitions all produced the identical structured output.

    Measures non-determinism: 1.0 means every case gave the same answer each time it ran.
    A case that failed every time counts as consistent (same failure signature).
    """
    by_case: dict[str, list[CaseResult]] = {}
    for r in results:
        by_case.setdefault(r.case_id, []).append(r)
    if not by_case:
        return 1.0
    agreeing = sum(1 for group in by_case.values() if len({_signature(r) for r in group}) == 1)
    return agreeing / len(by_case)


def _signature(result: CaseResult) -> tuple:
    """A hashable summary of a result's structured output, for comparing repetitions."""
    if result.result is None:
        return ("__" + result.status + "__",)
    out = result.result
    return (
        *(out.get(f) for f in CLASS_FIELDS),
        tuple(out.get("order_ids", [])),
        tuple(out.get("products", [])),
        tuple(_amount_key(v) for v in out.get("amounts_brl", [])),
    )


def compute_metrics(run: EvalRun, prices: PriceTable) -> list[VariantMetrics]:
    """Compute metrics for every variant in a run, in the config's order."""
    models = {variant.name: variant.model for variant in run.config.variants}
    metrics = []
    for variant in run.config.variants:
        results = [r for r in run.results if r.variant == variant.name]
        metrics.append(compute_variant_metrics(variant.name, models[variant.name], results, prices))
    return metrics
