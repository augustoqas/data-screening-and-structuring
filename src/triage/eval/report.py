"""Render computed metrics into a comparative report: terminal table and Markdown.

The first variant in the config is the **baseline**; every other variant is shown as a
delta against it. An average can hide a regression (a variant that is better on the whole
but worse on a specific slice or case), so the report calls regressions out explicitly:

* per-metric regressions (a metric that got worse than the baseline),
* per-case-type breakdown (which kinds of case improved or regressed),
* individual case regressions (cases the baseline got right and the variant got wrong).

Rendering functions return strings, so they are easy to test and can go to a terminal or
a file.
"""

from __future__ import annotations

from collections.abc import Callable

from triage.eval.dataset import CaseTag
from triage.eval.metrics import (
    VariantMetrics,
    compute_metrics,
    compute_variant_metrics,
    is_fully_correct,
)
from triage.eval.prices import PriceTable
from triage.eval.runner import CaseResult, EvalRun

# A metric shown in the table: label, how to read it from VariantMetrics, whether higher
# is better, and how to format a value and a delta.
_PCT = ("pct", lambda v: f"{v * 100:.0f}%", lambda d: f"{d * 100:+.0f}pp")
_MS = ("ms", lambda v: f"{v:.0f}ms", lambda d: f"{d:+.0f}ms")
_USD = ("usd", lambda v: f"${v:.6f}", lambda d: f"{d:+.6f}")

MetricRow = tuple[str, Callable[[VariantMetrics], float], bool, tuple]

METRIC_ROWS: list[MetricRow] = [
    ("exact match", lambda m: m.exact_match_rate, True, _PCT),
    ("structural validity", lambda m: m.structural_validity_rate, True, _PCT),
    ("api error rate", lambda m: m.api_error_rate, False, _PCT),
    ("review rate", lambda m: m.review_rate, False, _PCT),
    ("acc: category", lambda m: m.field_accuracy["category"], True, _PCT),
    ("acc: requested_action", lambda m: m.field_accuracy["requested_action"], True, _PCT),
    ("acc: priority", lambda m: m.field_accuracy["priority"], True, _PCT),
    ("acc: sentiment", lambda m: m.field_accuracy["sentiment"], True, _PCT),
    ("F1: order_ids", lambda m: m.entity_scores["order_ids"].f1, True, _PCT),
    ("F1: products", lambda m: m.entity_scores["products"].f1, True, _PCT),
    ("F1: amounts_brl", lambda m: m.entity_scores["amounts_brl"].f1, True, _PCT),
    ("hallucinated entities", lambda m: m.hallucinated_entity_rate, False, _PCT),
    ("consistency", lambda m: m.consistency_rate, True, _PCT),
    ("latency p50", lambda m: m.latency.p50_ms, False, _MS),
    ("latency p95", lambda m: m.latency.p95_ms, False, _MS),
    ("cost / request", lambda m: m.cost.per_request_usd, False, _USD),
]


def _improved(delta: float, higher_is_better: bool) -> bool:
    return (delta > 0) if higher_is_better else (delta < 0)


# --------------------------------------------------------------------------------------
# Regression detection
# --------------------------------------------------------------------------------------


def find_metric_regressions(metrics: list[VariantMetrics], eps: float = 1e-9) -> list[str]:
    """Metrics on which a non-baseline variant is worse than the baseline."""
    if len(metrics) < 2:
        return []
    baseline = metrics[0]
    lines: list[str] = []
    for variant in metrics[1:]:
        for label, read, higher_is_better, _ in METRIC_ROWS:
            delta = read(variant) - read(baseline)
            if abs(delta) > eps and not _improved(delta, higher_is_better):
                lines.append(f"{variant.variant}: {label} worse than {baseline.variant}")
    return lines


def case_correct_rate(results: list[CaseResult]) -> dict[str, float]:
    """For one variant, the fraction of repetitions fully correct, per case id."""
    by_case: dict[str, list[CaseResult]] = {}
    for result in results:
        by_case.setdefault(result.case_id, []).append(result)
    return {
        case_id: sum(is_fully_correct(r) for r in group) / len(group)
        for case_id, group in by_case.items()
    }


class CaseRegression:
    """A case the baseline handled better than another variant."""

    def __init__(self, case_id: str, tags: list[str], baseline_rate: float, variant_rate: float):
        self.case_id = case_id
        self.tags = tags
        self.baseline_rate = baseline_rate
        self.variant_rate = variant_rate

    def __repr__(self) -> str:
        return f"CaseRegression({self.case_id}, {self.baseline_rate:.2f}->{self.variant_rate:.2f})"


def find_case_regressions(run: EvalRun) -> dict[str, list[CaseRegression]]:
    """Per variant, the cases the baseline got more right than that variant.

    Keyed by variant name. Empty for a single-variant run.
    """
    variants = [v.name for v in run.config.variants]
    if len(variants) < 2:
        return {}
    baseline = variants[0]
    tags_by_case = {r.case_id: r.tags for r in run.results}
    baseline_rates = case_correct_rate([r for r in run.results if r.variant == baseline])

    regressions: dict[str, list[CaseRegression]] = {}
    for variant in variants[1:]:
        rates = case_correct_rate([r for r in run.results if r.variant == variant])
        found = [
            CaseRegression(
                case_id, tags_by_case.get(case_id, []), base_rate, rates.get(case_id, 0.0)
            )
            for case_id, base_rate in baseline_rates.items()
            if base_rate > rates.get(case_id, 0.0)
        ]
        regressions[variant] = sorted(found, key=lambda c: c.variant_rate - c.baseline_rate)
    return regressions


def per_tag_exact_match(run: EvalRun, prices: PriceTable) -> dict[str, dict[str, float]]:
    """Exact-match rate per case tag (rows) and variant (columns)."""
    table: dict[str, dict[str, float]] = {}
    for tag in CaseTag:
        tagged = [r for r in run.results if tag.value in r.tags]
        if not tagged:
            continue
        row: dict[str, float] = {}
        for variant in run.config.variants:
            rows = [r for r in tagged if r.variant == variant.name]
            if rows:
                metrics = compute_variant_metrics(variant.name, variant.model, rows, prices)
                row[variant.name] = metrics.exact_match_rate
        table[tag.value] = row
    return table


# --------------------------------------------------------------------------------------
# Terminal rendering
# --------------------------------------------------------------------------------------


def render_terminal(run: EvalRun, prices: PriceTable) -> str:
    """A fixed-width table of metrics, with deltas against the baseline variant."""
    metrics = compute_metrics(run, prices)
    names = [m.variant for m in metrics]
    baseline = metrics[0]

    # Render every cell first, then size the columns to the widest cell, so long cells
    # (a value plus its delta and marker) never overflow into the next column.
    cells: list[list[str]] = []
    for _label, read, higher_is_better, (_, fmt_value, fmt_delta) in METRIC_ROWS:
        row_cells = []
        for i, variant in enumerate(metrics):
            cell = fmt_value(read(variant))
            if i > 0:
                delta = read(variant) - read(baseline)
                marker = (
                    "" if delta == 0 else (" +" if _improved(delta, higher_is_better) else " !")
                )
                cell = f"{cell} ({fmt_delta(delta)}){marker}"
            row_cells.append(cell)
        cells.append(row_cells)

    label_w = max(len(label) for label, *_ in METRIC_ROWS) + 1
    widest_cell = max((len(c) for row in cells for c in row), default=0)
    col_w = max(widest_cell, max(len(n) for n in names)) + 2

    lines = [
        f"Report: {run.config.name}   ({metrics[0].n_cases} cases x "
        f"{metrics[0].repetitions} repetitions)",
        "",
        "metric".ljust(label_w) + "".join(n.rjust(col_w) for n in names),
        "-" * (label_w + col_w * len(names)),
    ]
    for (label, *_), row_cells in zip(METRIC_ROWS, cells, strict=True):
        lines.append(label.ljust(label_w) + "".join(c.rjust(col_w) for c in row_cells))

    cpc = [
        f"{m.variant}=${m.cost.per_correct_usd:.6f}"
        if m.cost.per_correct_usd is not None
        else f"{m.variant}=n/a"
        for m in metrics
    ]
    lines += ["", "cost / correct answer: " + "  ".join(cpc)]
    lines += _render_regressions_text(run, metrics)
    return "\n".join(lines)


def _render_regressions_text(run: EvalRun, metrics: list[VariantMetrics]) -> list[str]:
    if len(metrics) < 2:
        return ["", "(single variant: no baseline to compare against)"]
    lines = ["", "REGRESSIONS vs baseline (" + metrics[0].variant + "):"]
    metric_regressions = find_metric_regressions(metrics)
    if metric_regressions:
        lines += ["  metrics:"] + [f"    - {line}" for line in metric_regressions]
    case_regressions = find_case_regressions(run)
    for variant, cases in case_regressions.items():
        if cases:
            lines.append(f"  cases where {variant} is worse:")
            for c in cases:
                lines.append(
                    f"    - {c.case_id} [{','.join(c.tags)}]: "
                    f"{c.baseline_rate:.0%} -> {c.variant_rate:.0%}"
                )
    if not metric_regressions and not any(case_regressions.values()):
        lines.append("  none")
    return lines


# --------------------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------------------


def render_markdown(run: EvalRun, prices: PriceTable) -> str:
    """A Markdown report: summary table, per-tag breakdown and regressions."""
    metrics = compute_metrics(run, prices)
    names = [m.variant for m in metrics]
    baseline = metrics[0]

    out = [
        f"# Eval report: {run.config.name}",
        "",
        f"- Dataset: `{run.dataset_path}` ({run.dataset_size} cases)",
        f"- {metrics[0].repetitions} repetition(s) per case",
        f"- Variants: {', '.join(f'`{m.variant}` ({m.model})' for m in metrics)}",
        "",
        "## Metrics",
        "",
        "| metric | " + " | ".join(names) + " |",
        "|" + "---|" * (len(names) + 1),
    ]
    for label, read, higher_is_better, (_, fmt_value, fmt_delta) in METRIC_ROWS:
        cells = []
        for i, variant in enumerate(metrics):
            cell = fmt_value(read(variant))
            if i > 0:
                delta = read(variant) - read(baseline)
                if delta != 0:
                    mark = "good" if _improved(delta, higher_is_better) else "regression"
                    cell = f"{cell} ({fmt_delta(delta)}, {mark})"
            cells.append(cell)
        out.append(f"| {label} | " + " | ".join(cells) + " |")

    out += [
        "",
        "## Exact match by case type",
        "",
        "| tag | " + " | ".join(names) + " |",
        "|" + "---|" * (len(names) + 1),
    ]
    for tag, row in per_tag_exact_match(run, prices).items():
        cells = [f"{row[name] * 100:.0f}%" if name in row else "-" for name in names]
        out.append(f"| {tag} | " + " | ".join(cells) + " |")

    out += ["", "## Regressions"]
    if len(metrics) < 2:
        out += ["", "Single variant: nothing to compare against."]
        return "\n".join(out) + "\n"

    metric_regressions = find_metric_regressions(metrics)
    out += ["", "**Metrics worse than the baseline:**"]
    out += [f"- {line}" for line in metric_regressions] if metric_regressions else ["- none"]

    out += ["", "**Cases the baseline got right and a variant got wrong:**"]
    case_regressions = find_case_regressions(run)
    any_case = False
    for variant, cases in case_regressions.items():
        for c in cases:
            any_case = True
            out.append(
                f"- `{variant}` case {c.case_id} [{', '.join(c.tags)}]: "
                f"{c.baseline_rate:.0%} -> {c.variant_rate:.0%}"
            )
    if not any_case:
        out.append("- none")
    return "\n".join(out) + "\n"
