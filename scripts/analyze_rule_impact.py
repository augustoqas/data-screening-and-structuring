"""Measure the business-rule engine against a saved eval run, without any API calls.

Treats the rule engine as a wrong-answer detector and reports, per variant:

* how many model outputs it flagged,
* its precision (flagged outputs that are actually wrong on a classification field),
* how many of the run's priority errors it caught (recall on priority).

This is the measurement documented in ``docs/evals/business-rules-v1.md``. It reads a run
file produced by ``triage-eval`` (which stores each output alongside its golden label), so
it spends nothing.

Usage::

    python scripts/analyze_rule_impact.py docs/evals/data/baseline-v1-20261130.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from triage.rules import check_business_rules
from triage.schemas import TriageResult

CLASS_FIELDS = ("category", "requested_action", "priority", "sentiment")


def analyze(run_path: Path) -> None:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    results = [r for r in run["results"] if r["status"] == "success"]
    variants = sorted({r["variant"] for r in results})

    print(f"Rule-engine impact on {run_path.name}\n")
    for variant in variants:
        rows = [r for r in results if r["variant"] == variant]
        flagged = flagged_wrong = prio_errors = prio_errors_flagged = 0
        by_rule: Counter[str] = Counter()

        for row in rows:
            got, expected = row["result"], row["expected"]
            violations = check_business_rules(TriageResult.model_validate(got))
            priority_wrong = got["priority"] != expected["priority"]
            class_wrong = any(got[f] != expected[f] for f in CLASS_FIELDS)

            if priority_wrong:
                prio_errors += 1
            if violations:
                flagged += 1
                by_rule.update(v.rule for v in violations)
                if class_wrong:
                    flagged_wrong += 1
                if priority_wrong:
                    prio_errors_flagged += 1

        n = len(rows)
        print(f"== {variant}  ({n} outputs)")
        print(f"   flagged:          {flagged}/{n} ({_pct(flagged, n)})")
        print(f"   precision:        {flagged_wrong}/{flagged} ({_pct(flagged_wrong, flagged)})")
        print(
            f"   priority recall:  {prio_errors_flagged}/{prio_errors} "
            f"({_pct(prio_errors_flagged, prio_errors)})"
        )
        print(f"   by rule:          {dict(by_rule)}\n")


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python scripts/analyze_rule_impact.py <run.json>", file=sys.stderr)
        return 2
    analyze(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
