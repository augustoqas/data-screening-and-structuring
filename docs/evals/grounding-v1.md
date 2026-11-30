# Grounding check: measured impact

An extracted `order_id` or `amount_brl` is the one piece of output a downstream system
acts on literally: it looks up *that* order and refunds *that* amount. A hallucinated value
there is the most dangerous failure the pipeline can produce, because nothing downstream
can tell a fabricated order number from a real one.

The grounding check ([`src/triage/grounding.py`](../../src/triage/grounding.py)) verifies,
for every output, that each extracted order id and amount actually appears in the customer
message, allowing for the schema's normalisation (`#` and spaces removed) and Brazilian
money formatting (`"R$ 1.299,90"` is the amount `1299.9`). `products` are not grounded:
the taxonomy asks for a paraphrased short name that need not appear verbatim. A value that
is not found is flagged as an `error` violation and left on the outcome, not silently
dropped, so a fabrication becomes visible evidence rather than a quiet correction.

## Why grounding, when the baseline already shows 0% hallucination?

The [v1 baseline](baseline-v1.md) reported 0% hallucinated entities, and the grounding
check confirms it independently below. So this is not fixing a fire. It is insurance:

- the "0%" was measured against the golden labels on 34 cases; grounding checks *every*
  output against its *own* message, with no label needed, so it works in production;
- it holds even if the model regresses, the prompt changes, or a cheaper and weaker model
  is swapped in (`nano` already scores lower on amount parsing);
- it is deterministic and free, so there is no reason not to run it on every message.

## Measurement

Run over the committed baseline (`scripts/analyze_grounding.py`), which joins each stored
output back to its golden message and checks the extracted entities:

| | mini-v1 | nano-v1 |
|---|---|---|
| Entities extracted | 63 | 60 |
| Live hallucinations (ungrounded, before the check acts) | 0 (0%) | 0 (0%) |
| Adversarial recall (injected fabrications caught) | 204/204 (100%) | 204/204 (100%) |

**Before:** without the check, a fabricated entity flows straight through schema
validation (an invented order id is still a valid string) into the final record.

**After:** the live rate on real traffic is 0% (the model is not currently inventing
entities, and grounding proves it per message, not just in aggregate). To show the check
would actually catch a fabrication, the measurement injects one fake order id and one fake
amount into every one of the 204 outputs: grounding catches **100%** of them. A hallucinated
entity cannot pass undetected.

## Precision: it never flags a real extraction

A grounding check that flags correct values would be worse than none, because it would
teach reviewers to ignore it. Two guards:

- every amount format in the golden set parses correctly (`"349,90"` to `349.9`,
  `"3.499,90"` to `3499.9`, `"1.500"` read as both `1.5` and `1500`), so a legitimately
  extracted amount is never flagged;
- a test (`test_grounding_passes_every_golden_label`) asserts zero violations across all 34
  labelled answers, so a future parser change that breaks grounding fails CI.

## Takeaway

Grounding closes the gap schema validation cannot: a value can be well-formed and still
invented. It catches 100% of fabricated entities, deterministically and for free, and
never flags a real one. Combined with the [business rules](business-rules-v1.md), the
pipeline now raises both kinds of silent error, a wrong value and an invented one, on its
own and before a human sees the record.
