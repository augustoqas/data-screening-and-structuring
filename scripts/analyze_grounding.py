"""Measure the grounding check against a saved eval run, without any API calls.

The run stores each output but not the customer message, so this joins the run to the
golden set by case id to recover the text each output was produced from, then reports two
numbers that together answer "does grounding work?":

* the **live hallucination rate**: of the entities the model actually extracted, how many
  are not present in the message (what grounding would flag on real traffic);
* the **adversarial recall**: inject one fabricated order id and one fabricated amount into
  every output and confirm grounding catches them (it must be 100%, or the check has a
  blind spot).

Usage::

    python scripts/analyze_grounding.py docs/evals/data/baseline-v1-20261130.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from triage.eval.dataset import load_golden_set
from triage.grounding import check_grounding
from triage.schemas import TriageResult

# A value that will not occur in a real message, used to forge entities for the recall test.
_FAKE_ORDER_ID = "ZX9Q7W3"
_FAKE_AMOUNT = 918273.45


def analyze(run_path: Path) -> None:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    messages = {case.id: case.message for case in load_golden_set()}
    results = [r for r in run["results"] if r["status"] == "success"]
    variants = sorted({r["variant"] for r in results})

    print(f"Grounding on {run_path.name}\n")
    for variant in variants:
        rows = [r for r in results if r["variant"] == variant]
        entities = ungrounded = 0
        forged = caught = 0

        for row in rows:
            message = messages[row["case_id"]]
            result = TriageResult.model_validate(row["result"])

            entities += len(result.order_ids) + len(result.amounts_brl)
            ungrounded += len(check_grounding(message, result))

            # Adversarial: add one fake id and one fake amount, then re-check.
            tampered = result.model_copy(
                update={
                    "order_ids": [*result.order_ids, _FAKE_ORDER_ID],
                    "amounts_brl": [*result.amounts_brl, _FAKE_AMOUNT],
                }
            )
            forged += 2
            new_hits = {v.rule for v in check_grounding(message, tampered)}
            caught += ("ungrounded_order_id" in new_hits) + ("ungrounded_amount" in new_hits)

        print(f"== {variant}  ({len(rows)} outputs)")
        print(f"   entities extracted:    {entities}")
        print(f"   live hallucinations:   {ungrounded} ({_pct(ungrounded, entities)})")
        print(f"   adversarial recall:    {caught}/{forged} ({_pct(caught, forged)})\n")


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python scripts/analyze_grounding.py <run.json>", file=sys.stderr)
        return 2
    analyze(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
