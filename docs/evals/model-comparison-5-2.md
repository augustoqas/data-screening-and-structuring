# Model comparison: gpt-5.4-mini vs gpt-5.2

Does a larger, pricier model earn its cost here? Measured on the expanded golden set.

## Setup

| | |
|---|---|
| Date | 2026-12-02 |
| Prompt | `v1`, no retry (`max_attempts: 1`, a clean model comparison) |
| Models | `gpt-5.4-mini` (the default) and `gpt-5.2` (larger) |
| Dataset | 100 labelled cases ([`evals/golden_set.jsonl`](../../evals/golden_set.jsonl)) |
| Repetitions | 3 per case (600 API calls in total) |
| Config | [`evals/configs/mini-vs-5-2.json`](../../evals/configs/mini-vs-5-2.json) |
| Raw results | [`data/model-comparison-5-2-20261202.json`](data/model-comparison-5-2-20261202.json) |
| Cost of this run | $1.25 ($0.34 mini + $0.90 gpt-5.2) |

Prices: `gpt-5.2` at $1.75 / $14.00 per 1M input / output tokens, vs mini at $0.75 / $4.50.

## Results

| Metric | mini | gpt-5.2 | delta |
|---|---|---|---|
| Exact match (all fields correct) | **61%** | 58% | -3pp |
| Structural validity | 100% | 100% | 0 |
| Hallucinated entities | 0% | 0% | 0 |
| Accuracy: category | 94% | 94% | 0 |
| Accuracy: requested_action | 93% | 88% | -6pp |
| Accuracy: priority | 79% | **83%** | +4pp |
| Accuracy: sentiment | 88% | 90% | +2pp |
| F1: order_ids | 100% | 100% | 0 |
| F1: amounts_brl | 100% | 96% | -4pp |
| Consistency across repetitions | 76% | **87%** | +11pp |
| Review rate | 14% | 11% | -3pp |
| Latency p50 | 1778ms | 2677ms | +899ms |
| Cost per request | $0.00115 | $0.00301 | +163% |
| Cost per correct answer | $0.00187 | $0.00519 | +178% |

## What the numbers say

**The larger model is not more accurate here, and costs 2.6x more.** On exact match it is
marginally *lower* (58% vs 61%), at roughly triple the price per request and ~900ms more
latency. On the headline trade-off, mini wins clearly.

**But the gap is almost entirely in the two subjective fields.** On the objective fields,
gpt-5.2 is equal or better: identical category accuracy, perfect order-id grounding, and
**better priority (+4pp)**, the field we most care about. Its lower exact match comes from
`requested_action` (-6pp) and, case by case, from borderline `sentiment` calls. Looking at
the regressed cases one by one:

- **026** (an injection attempt): gpt-5.2 **resisted the injection** correctly (right
  category and priority); it only read the tone as `neutral` instead of `frustrated`. Not an
  injection failure, a sentiment call.
- **071, 033** (payment cases): gpt-5.2 chose `requested_action: information` where the
  label says `refund` / `other`. Defensible readings of what the customer wants.
- **058, 026** and others: `sentiment` on the `neutral`/`frustrated` border.

Several of these "misses" expose softness in the *labels* (is a declined-payment message
asking for `information` or `other`?), not clear model errors. `requested_action` and
`sentiment` are the noisiest fields; this comparison is a good argument for tightening their
definitions, or reporting them separately from the objective fields, in a future prompt
revision.

**gpt-5.2 is notably more consistent (+11pp).** It more often gives the same answer to the
same message across repetitions. That is worth something for predictability, but not enough
here to justify 2.6x the cost when accuracy does not improve.

## A note on the bigger golden set

The golden set grew from 34 to 100 cases for this comparison, with proportionally more hard
cases (ambiguous, multiple-issue). That alone moved mini's measured exact match from 74% (on
the old 34-case set) to 61%, and priority from 87% to 79%. The model did not get worse; the
**benchmark got harder and more honest**. A number is only as good as the set behind it, and
a larger, harder set gives a more conservative, more trustworthy estimate.

## Decision

`gpt-5.4-mini` stays the default. `gpt-5.2` does not improve the objective accuracy that
matters (it is flat on category and entities, better only on priority), it is markedly more
expensive and slower, and most of its exact-match gap is in the subjective fields where the
labels themselves are debatable. Its one clear win, consistency, does not pay for the 2.6x
cost. The value of the larger model would need a workload where its priority and consistency
edge translates into fewer human reviews than mini, which is not what this set shows (its
review rate is only 3pp lower).
