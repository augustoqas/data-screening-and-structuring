# Business-rule validation: measured impact

Schema validation proves an output has the right *shape*. It cannot prove the output is
*coherent with the triage policy*: `out_of_scope` with priority `urgent`, or a damaged
item rated `urgent` instead of `high`, is valid JSON and a wrong record. The
business-rule engine ([`src/triage/rules.py`](../../src/triage/rules.py)) encodes that
policy as a set of small rules and flags any result that breaks one.

This note measures the engine two ways: that it never flags a correct answer, and how
much of the model's real error it catches.

## The rules

Each rule reads a validated `TriageResult` and returns a violation or stays silent. Every
rule cites a line of the [taxonomy](../taxonomy.md).

| Rule | Severity | Fires when |
|---|---|---|
| `out_of_scope_priority` | error | `out_of_scope` is not `low` priority |
| `out_of_scope_action` | error | `out_of_scope` requests an action other than `none` |
| `urgent_is_reserved` | warning | `urgent` priority on a category other than `payment_issue` |
| `refund_issue_priority` | warning | `refund_issue` is not `high` |
| `refund_issue_action` | warning | `refund_issue` does not request `refund` |
| `damaged_or_wrong_priority` | warning | a `damaged_or_defective` or `wrong_item` is not `high` |
| `order_change_priority` | warning | `order_change` (closing window before shipping) is not `high` |

`error` means the record contradicts the taxonomy and is wrong as it stands. `warning`
means it is likely miscalibrated and worth a human's glance, but a rare legitimate
exception exists (a legal threat can make anything `urgent`, and we cannot see that in the
fields). Violations are recorded on the outcome's `rule_violations`; they never fail it,
because the data is still usable and only needs review.

## Precision: no rule fires on a correct answer

A detector that cries wolf is worse than none. Two checks, both passing:

- **Against the labels.** Every one of the 34 golden labels satisfies every rule: zero
  violations. This is enforced by a test (`test_no_rule_fires_on_any_golden_label`), so a
  future rule or label that breaks the agreement fails CI. The labels and the rules are
  two encodings of the same policy and must not drift apart.
- **Against the model's real outputs.** Running the engine over the 204 outputs of the
  [v1 baseline](baseline-v1.md): **every output it flagged was genuinely wrong** on a
  classification field. 100% precision on both models, 0 false positives.

## Recall: how much error the engine catches

Measured over the baseline run (`mini-v1`, 102 outputs, 3 repetitions of 34 cases):

| | mini-v1 | nano-v1 |
|---|---|---|
| Outputs flagged | 10 / 102 (10%) | 8 / 102 (8%) |
| Of those, actually wrong | 10 / 10 (100%) | 8 / 8 (100%) |
| Priority errors in the run | 13 | 16 |
| Priority errors the engine caught | 9 / 13 (69%) | 6 / 16 (38%) |

The engine catches **69% of mini's priority errors** deterministically, for free, before a
human or a retry is involved. The caught cases are exactly the judgement calls we argued
about when building the golden set:

- **012** damaged item rated `urgent` (should be `high`): caught by `urgent_is_reserved`
  and `damaged_or_wrong_priority`.
- **007 and 015** change / cancel before shipping rated `medium` (should be `high`):
  caught by `order_change_priority`.

It also caught two self-contradictions that schema validation let through: an output that
labelled a message `out_of_scope` while still requesting an action.

### What it does not catch, and why that is correct

The four priority errors the engine misses are, honestly, the ones no deterministic rule
should claim:

- **019** a delivery question the model rated `medium` instead of `low`;
- **031** an account-access issue rated `low` instead of `medium`.

`delivery_issue` and `account_access` have no fixed priority in the taxonomy: a late
delivery is `high`, a pre-sale delivery question is `low`, and only the situation decides.
Writing a rule to force one of them would break the precision the engine depends on. These
genuinely situational errors are the job of the next phases, retry with error feedback
(#14) and the human-review route (#15), not of a hard rule.

## Takeaway

The rules turn a documented weakness of the v1 baseline (priority on judgement-call cases)
into a signal the pipeline raises on its own, at 100% precision, with no API cost. They
cover the policy-encodable errors and leave the situational ones clearly marked for the
resilience steps that follow. Reproduce the numbers above with
[`scripts/analyze_rule_impact.py`](../../scripts/analyze_rule_impact.py).
