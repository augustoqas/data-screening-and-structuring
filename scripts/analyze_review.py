"""Measure the accuracy / review-rate trade-off of the human-review queue, offline.

The review router sends any schema-valid answer that still has a grounding or business-rule
violation to a human instead of auto-accepting it. This recomputes that routing over a
saved run (joining each output to its golden message to re-run the checks, no API calls) and
reports the trade-off it buys:

* **review rate**: the share of outputs sent to a human;
* **auto-accept accuracy**: exact match among the outputs kept as `success`;
* **overall accuracy**: exact match over every output, for comparison.

Run it on the no-retry baseline and on the retry run to see how retry lowers the review rate
(it fixes some flagged answers before they ever reach the queue):

    python scripts/analyze_review.py docs/evals/data/baseline-v1-20261130.json mini-v1
    python scripts/analyze_review.py docs/evals/data/retry-v1-20261130.json mini-retry
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from triage.eval.dataset import load_golden_set
from triage.grounding import check_grounding
from triage.rules import check_business_rules
from triage.schemas import TriageResult

CLASS_FIELDS = ("category", "requested_action", "priority", "sentiment")


def _correct(result: dict, expected: dict) -> bool:
    fields_ok = all(result[f] == expected[f] for f in CLASS_FIELDS)
    order_ok = sorted(result["order_ids"]) == sorted(expected["order_ids"])
    amounts_ok = sorted(map(float, result["amounts_brl"])) == sorted(
        map(float, expected["amounts_brl"])
    )
    return fields_ok and order_ok and amounts_ok


def analyze(run_path: Path, variant: str) -> None:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    messages = {case.id: case.message for case in load_golden_set()}
    rows = [r for r in run["results"] if r["variant"] == variant and r["result"] is not None]

    total = len(rows)
    reviewed = auto = auto_correct = overall_correct = reviewed_wrong = 0
    for row in rows:
        result = TriageResult.model_validate(row["result"])
        message = messages[row["case_id"]]
        violations = check_grounding(message, result) + check_business_rules(result)
        correct = _correct(row["result"], row["expected"])
        overall_correct += correct
        if violations:
            reviewed += 1
            reviewed_wrong += not correct
        else:
            auto += 1
            auto_correct += correct

    print(f"Review routing for '{variant}' in {run_path.name}\n")
    print(f"  outputs:                {total}")
    print(f"  review rate:            {reviewed}/{total} ({_pct(reviewed, total)})")
    print(
        f"  of reviewed, wrong:     {reviewed_wrong}/{reviewed} ({_pct(reviewed_wrong, reviewed)})"
    )
    print(f"  overall exact match:    {_pct(overall_correct, total)}")
    print(f"  auto-accept exact match:{_pct(auto_correct, auto)}  (over {auto} kept outputs)")


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print("usage: python scripts/analyze_review.py <run.json> <variant>", file=sys.stderr)
        return 2
    analyze(Path(args[0]), args[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
