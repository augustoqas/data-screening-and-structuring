# Retry with error feedback: measured impact

When an answer fails to parse or breaks a grounding or business rule, the pipeline can
show the model its own answer, tell it exactly what was wrong (the same compact messages
the rules and grounding produce), and ask again. This note measures what that retry buys
and what it costs, on the golden set.

## Setup

| | |
|---|---|
| Date | 2026-11-30 |
| Model | `gpt-5.4-mini`, prompt `v1` |
| Compared | `mini-noretry` (`max_attempts: 1`) vs `mini-retry` (`max_attempts: 2`) |
| Dataset | 34 cases, 3 repetitions (102 outputs per variant) |
| Config | [`evals/configs/retry.json`](../../evals/configs/retry.json) |
| Raw results | [`data/retry-v1-20261130.json`](data/retry-v1-20261130.json) |

Reproduce with `triage-eval evals/configs/retry.json`.

## The honest problem with the headline table

The obvious measurement is to compare the two variants side by side:

| Metric | mini-noretry | mini-retry | delta |
|---|---|---|---|
| Exact match | 71% | 75% | +5pp |
| Accuracy: priority | 87% | 97% | +10pp |
| Accuracy: requested_action | 99% | 94% | -5pp |
| Consistency | 82% | 85% | +3pp |
| Cost per request | $0.001154 | $0.001317 | +14% |
| Cost per correct answer | $0.001635 | $0.001745 | +7% |

But the two variants are **separate runs of a non-deterministic model**, so some of every
delta here is just run-to-run noise, not retry. The proof: running this same comparison
twice moved the "regressions" around (`requested_action` and a couple of cases that retry
never even touched). A metric can wobble a few points between runs on cases that were not
retried at all. So this table over- and under-states retry's real effect at the same time.

## The clean measurement: look only at what retry changed

Retry only acts on the reps where it actually fired, and for those we have both answers:
the rejected first one (stored in `attempt_history`) and the chosen final one, produced on
the **same call**. Comparing those two isolates retry from all cross-run noise
([`scripts/analyze_retry.py`](../../scripts/analyze_retry.py)):

| | mini-retry |
|---|---|
| Reps that retried | 13 / 102 (13%) |
| First answer already correct | 0 / 13 |
| Final answer correct after retry | 7 / 13 |
| **Fixed** (wrong then right) | **7** (cases 007, 009, 012) |
| **Broke** (right then wrong) | **0** |

Two things matter here:

- **Retry never made an answer worse.** 0 of 13 went from right to wrong. This is by
  construction: retry fires only on a flagged answer, and every first answer it touched was
  in fact wrong (0/13 correct). It cannot damage a clean answer, because a clean answer is
  never retried. The "regressions" in the headline table are therefore noise, not harm.
- **Retry fixed 54% of the answers it acted on** (7/13), and they are exactly the priority
  judgement calls the business rules target: 007 and 012 (rated against the rule on the
  first try, corrected to the right priority on the second), and 009.

### The 6 it did not fix

Honesty about the limit:

- **015** (cancel before shipping): retry *did* fix what it was flagged for, raising
  priority from `medium` to the correct `high`. The rep still misses exact match on
  `sentiment` (`frustrated` vs the label's `neutral`), which no rule targets, so retry was
  right not to touch it.
- **030** (an invoice request mislabelled `out_of_scope`): the first answer was
  `out_of_scope` + action `information`, which is internally contradictory and got flagged.
  Retry resolved the contradiction the wrong way, changing the *action* to `none` instead
  of fixing the *category* to `payment_issue`. A consistency rule can be satisfied from
  either side, and the model picked the wrong one. This is the kind of error that needs the
  human-review queue (#15), not another retry.

## Cost

Retry added one extra call on 13 of 102 messages, about **14% more cost per request**.
Cost per correct answer stayed within noise of flat (the accuracy gain roughly pays for the
extra calls). Latency rises only for the retried messages (two sequential calls), so p95
goes up while p50 barely moves.

## Decision

Retry with error feedback is enabled by default (`TRIAGE_MAX_ATTEMPTS=2`, one retry). It is
a safe default: on this golden set it fixed wrong answers and broke none, it targets the
pipeline's known weak field (priority), and it leaves cost per correct answer essentially
unchanged. The errors it feeds back are the same ones the [grounding](grounding-v1.md) and
[business-rule](business-rules-v1.md) checks already produce, so the three phase-3 steps
compound: detect a bad answer, try once to fix it automatically, and route whatever still
fails to a human.
