# Model comparison: gpt-5.4-mini vs gpt-6.1-sol

A newer, stronger model arrived. Does it triage better? Measured on the same 100-case
golden set as the [gpt-5.2 comparison](model-comparison-5-2.md).

## Setup

| | |
|---|---|
| Date | 2026-12-14 |
| Prompt | `v1`, no retry (`max_attempts: 1`, a clean model comparison) |
| Models | `gpt-5.4-mini` (the default) and `gpt-6.1-sol` (newer, larger) |
| Dataset | 100 labelled cases ([`evals/golden_set.jsonl`](../../evals/golden_set.jsonl)) |
| Repetitions | 3 per case (600 API calls in total) |
| Config | [`evals/configs/mini-vs-6-1-sol.json`](../../evals/configs/mini-vs-6-1-sol.json) |
| Raw results | [`data/model-comparison-6-1-sol-20261214.json`](data/model-comparison-6-1-sol-20261214.json) |
| Cost of this run | $1.19 ($0.35 mini + $0.85 gpt-6.1-sol) |

Prices: `gpt-6.1-sol` at $2.00 / $10.00 per 1M input / output tokens, vs mini at $0.75 / $4.50.

## Results

| Metric | mini | gpt-6.1-sol | delta |
|---|---|---|---|
| Exact match (all fields correct) | **63%** | 30% | -33pp |
| Structural validity | 100% | 100% | 0 |
| Hallucinated entities | 0% | 0% | 0 |
| Accuracy: category | 94% | **98%** | +4pp |
| Accuracy: requested_action | **93%** | 62% | -31pp |
| Accuracy: priority | **82%** | 78% | -4pp |
| Accuracy: sentiment | **89%** | 70% | -19pp |
| F1: order_ids | 100% | 100% | 0 |
| F1: products | 88% | **89%** | +1pp |
| F1: amounts_brl | **100%** | 93% | -7pp |
| Consistency across repetitions | 77% | **81%** | +4pp |
| Review rate | **14%** | 17% | +3pp |
| Latency p50 | **1501ms** | 2958ms | +1457ms |
| Cost per request | **$0.00115** | $0.00283 | +146% |

Read the headline number and the case is closed: the newer model is half as accurate. Read
the error breakdown and it is a different story.

## The exact-match collapse is two systematic disagreements, not 70 mistakes

Exact match requires all seven scored fields to be right at once, so a single field that is
systematically off drags it down everywhere. Grouping `gpt-6.1-sol`'s errors by
(expected, predicted) pair shows almost all of them sit on two axes:

**1. `requested_action`: it collapses to `none` (74 of its 113 errors, 65%).**

| Expected | Predicted | Count |
|---|---|---|
| `replacement` | `none` | 37 |
| `delivery_update` | `none` | 19 |
| `refund` | `none` | 14 |
| `refund` | `other` | 13 |

mini makes this mistake twice in 300 calls. The model is not failing to understand the
message; it is reading the taxonomy literally. `none` is defined as *"nothing is requested
(complaint only)"*, and the golden set's own [labelling guideline 4](../../evals/README.md#labelling-guidelines)
says the action is `none` when the customer "only describes a problem without asking for
anything". Case `011` is exactly that:

> *"o produto que chegou não é bem o que tava no anúncio, a cor é diferente e ainda tem um arranhão"*

Labelled `replacement`; `gpt-6.1-sol` answered `none`. The customer never asks for anything.
By the written rule the model is right and **the label is wrong**. Same shape in case `001`
(*"meu pedido 10233 ainda não chegou e já passou da data prevista"*), labelled
`delivery_update` for a message that asks no question.

The labels infer the *implied* action; the newer model refuses to infer and reports only
what was asked. mini happens to infer the way the labeller did. That is prompt and taxonomy
underspecification being scored as model error.

**2. `sentiment`: `frustrated` read as `neutral` (72 of its 91 errors, 79%).**

The taxonomy defines `frustrated` as *"unhappy but calm"* and `neutral` as *"factual, no
strong emotion"*. Those overlap for most support messages: a customer calmly reporting a
broken product is both. Case `003`:

> *"recebi a cafeteira hoje mas a jarra veio trincada, queria uma troca por favor"*

Labelled `frustrated`, answered `neutral`. The message is polite and factual about an
annoying situation. Neither answer is indefensible; the boundary is simply not drawn.
`sentiment` was already flagged as the noisiest field in the gpt-5.2 comparison, and 45 of
the 100 cases carry the `frustrated` label, so one boundary reading costs ~25pp of exact
match on its own.

## Where the fields are objective, the newer model is better

On **category**, the field with the sharpest definitions, `gpt-6.1-sol` makes **5 errors in
300 calls against mini's 18** (98% vs 94%), including the `payment_issue` / `out_of_scope`
confusions mini keeps making. It is also more **consistent** (81% vs 77%) and never
hallucinated an entity. Its weak spots outside the two axes above are real but small:
`amounts_brl` F1 drops 7pp, and `priority` is 4pp lower, with the same dominant error as
mini (`high` read as `medium`: 46 times vs mini's 37).

So the ranking inverts depending on the field: better where the spec is tight, worse where
the spec is loose and the labels encode one person's reading.

## What this run actually measured

**It measured prompt fit, not model quality.** Prompt `v1` and the golden set labels were
written against mini's behaviour, and the stronger model is being penalised for applying the
written rules more strictly than the rules' own author did. A benchmark can only be as sharp
as its definitions, and this run found the blunt edges: `requested_action` on implied intent,
and the `neutral` / `frustrated` boundary.

This is the most useful result the harness has produced so far, and it is not a number in the
table. A model swap surfaced a labelling bug that 600 calls against mini never would have.

## Decision

`gpt-5.4-mini` **stays the default**. It is 2.5x cheaper, ~1.5s faster, and fits the current
prompt and labels. Nothing here justifies a swap today.

But `gpt-6.1-sol` is **not rejected on accuracy**, and this comparison should not be cited as
evidence that it is worse at triage. The honest reading is that the comparison is
inconclusive until two things are fixed:

1. **Decide whether `requested_action` means the stated request or the implied one**, write
   it into the taxonomy and prompt `v1` -> `v2`, and relabel the affected cases. Guideline 4
   and the `delivery_update` / `replacement` labels currently contradict each other.
2. **Draw the `neutral` / `frustrated` boundary** with an explicit test (an unhappiness marker
   in the text, rather than the reader's impression of the situation).

Then re-run this config. Until then the comparable number is **category accuracy, where
`gpt-6.1-sol` leads 98% to 94%**.
