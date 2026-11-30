"""Isolate what retry actually did, from a saved run, without any API calls.

Comparing a no-retry variant to a retry variant across two separate runs mixes retry's
effect with the model's run-to-run nondeterminism: a case that was never retried can still
move a few points between runs. To measure retry cleanly, this looks *inside* the retry
variant at the reps that actually retried, and compares the **first** answer (stored in
``attempt_history``) to the **chosen** one on the same call. No cross-run noise can leak in.

It reports, over the retried reps:

* how often the first answer was already correct (should be low: retry only fires on a
  flagged answer);
* how many retries turned a wrong answer right (fixed), and how many turned a right answer
  wrong (broke) - the number that matters for whether retry is safe to enable.

Usage::

    python scripts/analyze_retry.py docs/evals/data/retry-v1-20261130.json mini-retry
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CLASS_FIELDS = ("category", "requested_action", "priority", "sentiment")


def _correct(result: dict | None, expected: dict) -> bool:
    """Exact match: every classification field and every extracted entity agrees."""
    if result is None:
        return False
    fields_ok = all(result[f] == expected[f] for f in CLASS_FIELDS)
    order_ok = sorted(result["order_ids"]) == sorted(expected["order_ids"])
    amounts_ok = sorted(map(float, result["amounts_brl"])) == sorted(
        map(float, expected["amounts_brl"])
    )
    return fields_ok and order_ok and amounts_ok


def analyze(run_path: Path, variant: str) -> None:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    rows = [r for r in run["results"] if r["variant"] == variant]
    retried = [r for r in rows if r["attempts"] > 1]

    first_ok = final_ok = 0
    fixed: list[str] = []
    broke: list[str] = []
    for row in retried:
        expected = row["expected"]
        first_raw = row["attempt_history"][0]["raw_output"]
        first = json.loads(first_raw) if first_raw else None
        f_ok = _correct(first, expected)
        final = _correct(row["result"], expected)
        first_ok += f_ok
        final_ok += final
        if not f_ok and final:
            fixed.append(row["case_id"])
        elif f_ok and not final:
            broke.append(row["case_id"])

    n = len(retried)
    print(f"Retry effect on '{variant}' in {run_path.name}\n")
    print(f"  reps retried:          {n} / {len(rows)} ({_pct(n, len(rows))})")
    print(f"  first answer correct:  {first_ok} / {n}")
    print(f"  final answer correct:  {final_ok} / {n}")
    print(f"  fixed (wrong -> right): {len(fixed)}  {sorted(fixed)}")
    print(f"  broke (right -> wrong): {len(broke)}  {sorted(broke)}")


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print("usage: python scripts/analyze_retry.py <run.json> <variant>", file=sys.stderr)
        return 2
    analyze(Path(args[0]), args[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
