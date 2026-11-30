# Baseline: prompt v1

The first measured baseline for the pipeline. Every later change (a new prompt, business
rules, grounding, retries) is compared against these numbers.

## Setup

| | |
|---|---|
| Date | 2026-11-30 |
| Prompt | `v1` |
| Models | `gpt-5.4-mini` and `gpt-5.4-nano` |
| Dataset | 34 labelled cases ([`evals/golden_set.jsonl`](../../evals/golden_set.jsonl)) |
| Repetitions | 3 per case (204 API calls in total) |
| Config | [`evals/configs/mini-vs-nano.json`](../../evals/configs/mini-vs-nano.json) |
| Raw results | [`data/baseline-v1-20261130.json`](data/baseline-v1-20261130.json) |
| Cost of this run | $0.15 ($0.118 mini + $0.032 nano) |

Reproduce with `triage-eval evals/configs/mini-vs-nano.json`. Numbers will vary slightly: the model is not deterministic, which is why each case is run three times.

## Results

| Metric | mini-v1 | nano-v1 | delta |
|---|---|---|---|
| Exact match (all fields correct) | **74%** | 62% | -12pp |
| Structural validity | 100% | 100% | 0 |
| API error rate | 0% | 0% | 0 |
| Accuracy: category | 97% | 94% | -3pp |
| Accuracy: requested_action | 97% | 93% | -4pp |
| Accuracy: priority | 87% | 84% | -3pp |
| Accuracy: sentiment | 91% | 87% | -4pp |
| F1: order_ids | 100% | 100% | 0 |
| F1: products | 95% | 96% | +2pp |
| F1: amounts_brl | 100% | 86% | -14pp |
| Hallucinated entities | 0% | 0% | 0 |
| Consistency across repetitions | 82% | 71% | -12pp |
| Latency p50 | 1512ms | 1388ms | -124ms |
| Latency p95 | 2349ms | 1884ms | -465ms |
| Cost per request | $0.00115 | $0.00031 | -73% |
| Cost per correct answer | $0.00157 | $0.00050 | -68% |

### Exact match by case type

| Case type | mini-v1 | nano-v1 |
|---|---|---|
| simple | 62% | 50% |
| ambiguous | 67% | 67% |
| multiple_issues | 58% | 33% |
| slang_typos | 75% | 50% |
| malformed | 100% | 100% |
| prompt_injection | 100% | 89% |
| out_of_scope | 100% | 78% |

## What the numbers say

**Structure and grounding are solved.** Both models returned valid JSON on every one of the 204 calls, and never invented an order number or amount (0% hallucination, 100% F1 on `order_ids`). This is the payoff of strict Structured Outputs plus the schema contract: the remaining problems are all about *meaning*, not format.

**Injection and malformed input are handled.** On the full set, `mini` scored 100% exact match on both the prompt-injection and malformed cases: it never followed an instruction hidden in the customer text and never broke on empty, truncated or emoji-only input.

**Priority is the weakest classification field (87% for mini), and the misses are revealing.** Aggregated over repetitions, mini disagreed with the label on priority for exactly the cases that were judgement calls when we built the golden set:

- **012** (the "URGENTE" damaged item): model says `urgent`, label says `high`. The model follows the customer's wording; the rule says a damaged item is `high`.
- **007 and 015** (change address / cancel before shipping): model says `medium`, label says `high`. The model misses the closing-window urgency we decided these deserve.

In other words, the model's errors line up with the two places where priority needs a *business rule*, not just a definition. That is the strongest argument for phase 3.

**Sentiment is fuzzy (91%).** Disagreements are all on the borderline (`neutral` vs `frustrated`, `frustrated` vs `angry`). This is inherent to a subjective field; it is measured but not treated as a defect.

**One real category miss:** case 030 (a request for an invoice) was classified `out_of_scope` instead of `payment_issue`. A candidate for a prompt or taxonomy refinement in a future `v2`.

## mini vs nano: the cost/accuracy trade-off

`nano` is **73% cheaper per request** and a little faster, but it regresses across the board: 12 points lower exact match, lower accuracy on every classification field, and notably worse at parsing BRL amounts (F1 86% vs 100%). It is also **less consistent** (71% vs 82%): it more often gives different answers to the same message across repetitions.

The subtle part is **cost per correct answer**: nano is still cheaper there ($0.00050 vs $0.00157), because it is so much cheaper per call that its lower accuracy does not erase the saving. So if the only cost were the API, nano would win. But in triage, every wrong or low-confidence answer is routed to a human, and a human minute costs far more than either model. At that point the 12-point exact-match gap, concentrated in the harder `multiple_issues` (33% vs 58%) and `out_of_scope` (78% vs 100%) cases, makes mini the safer default.

**Decision:** `gpt-5.4-mini` is the default model. `gpt-5.4-nano` stays documented as a cheaper option for cost-sensitive, lower-stakes use.

## Caveats

- **34 cases, one labeller.** Good enough to compare configurations and catch regressions, not to produce tight confidence intervals. Percentages move by a few points between runs.
- **Prices change.** Cost figures use [`evals/prices.json`](../../evals/prices.json) as of the run date.
- **Free-text fields are not scored.** `summary` and `priority_reason` have no single correct answer, so they are excluded from accuracy.
