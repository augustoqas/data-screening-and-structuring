# Human-review queue: the accuracy / review-rate trade-off

The last resilience step decides what to do with an answer the automatic checks still
distrust. The rule: only a parsed, grounded, policy-consistent answer is `success` and
auto-accepted. Anything with a surviving violation becomes `needs_review` (a usable draft a
human confirms), and anything that never parsed is `failed`. **Nothing invalid reaches
`success`.**

The question this note answers: what does routing to a human buy, and what does it cost?

## The trade-off, measured

Recomputing the routing over the committed runs (join each output to its golden message,
re-run the checks, no API calls, via [`scripts/analyze_review.py`](../../scripts/analyze_review.py)):

| Config | Review rate | Of reviewed, actually wrong | Auto-accept exact match | Overall exact match |
|---|---|---|---|---|
| No retry (`mini-v1` baseline) | 10% | 100% | **85%** | 76% |
| Retry on (`mini-retry`, the default) | 0% | n/a | 78% | 78% |

Reading it:

- **Without retry, the queue earns its cost.** It pulls aside 10% of outputs, and **every
  one of them is genuinely wrong** (100% precision: it never wastes a human on a correct
  answer). Removing them lifts the accuracy of what is kept from 76% to **85%**. That is the
  trade: about one message in ten goes to a person, and the auto-accepted stream gets ~9
  points cleaner.
- **With retry on, the queue is nearly empty**, because retry resolves the violations
  before they ever reach it (on this golden set, all of them). The headline accuracy then
  comes from retry, and the queue becomes the safety net for what retry cannot resolve: a
  parse failure that exhausted its attempts, a violation the model refuses to fix, or
  anything at all when retry is disabled.

## The honest limit: a rule satisfied the wrong way

The two steps interact in a way worth stating plainly. In the no-retry baseline, case 030
(an invoice request the model mislabelled `out_of_scope` while still setting action
`information`) was caught, because that pair is self-contradictory, and sent to review,
where a human would fix it. With retry on, the model resolved the contradiction by changing
the *action* to `none` instead of fixing the *category* to `payment_issue`. The violation is
gone, so the answer is now auto-accepted, still wrong.

This is the ceiling of rule-based reliability: the pipeline can only catch what a rule
encodes, and a consistency rule can be satisfied from either side. Retry turned an
incidental catch into a silent error. The robust fix for a `out_of_scope`-vs-`payment_issue`
category mistake is not another rule but a better prompt or taxonomy (a future `v2`) or a
model confidence signal, not something the review queue can recover on its own. It is
documented here rather than hidden, because knowing where a reliability system stops is the
point of measuring it.

## What routes to review

The signals, all deterministic:

- a surviving grounding violation (an invented order id or amount);
- a surviving business-rule violation (a policy inconsistency);
- by extension, retries that ran out with violations still present.

Disagreement across repeated runs was listed as an optional signal. It is deliberately not
used online: it would multiply every call's cost, and the retry loop already spends a second
call where it is most likely to help. The eval harness measures run-to-run consistency
instead, offline, where repetition is cheap.

## Metrics

`review_rate` (the share of outputs sent to a human) is now part of the eval metrics and the
comparative report, alongside structural validity and the accuracy fields. `needs_review`
counts as structurally valid (it parsed) and its result is still graded for accuracy, so
routing a draft to a human never hides whether the model was right.

## Takeaway

With the three phase-3 steps in place, an answer is detected (grounding and rules), given
one automatic chance to fix itself (retry), and, if it still cannot be trusted, handed to a
person instead of a database. On the v1 golden set the queue sends only wrong answers to
humans and, with retry off, lifts auto-accepted accuracy from 76% to 85%. The one error it
cannot stop is the one no rule describes, which is exactly what the measurement makes
visible.
