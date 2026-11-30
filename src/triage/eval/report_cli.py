"""Render a report from a saved run, without spending any tokens: ``triage-report <run.json>``.

Examples::

    triage-report runs/baseline-v1-mini-20261130-151549.json
    triage-report runs/mini-vs-nano-v1-*.json --markdown report.md

Reads a run file produced by ``triage-eval``, computes the metrics and prints the
comparative table. With ``--markdown`` it also writes the full Markdown report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from triage.eval.prices import load_price_table
from triage.eval.report import render_markdown, render_terminal
from triage.eval.runner import EvalRun


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="triage-report", description="Render a comparative report from a saved eval run."
    )
    parser.add_argument("run", help="path to a run JSON file saved by triage-eval")
    parser.add_argument(
        "--prices", help="path to the price table JSON (default: evals/prices.json)"
    )
    parser.add_argument("--markdown", metavar="FILE", help="also write the Markdown report here")
    args = parser.parse_args(argv)

    try:
        run = EvalRun.model_validate_json(Path(args.run).read_text(encoding="utf-8"))
        prices = load_price_table(Path(args.prices) if args.prices else None)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        print(render_terminal(run, prices))
        if args.markdown:
            Path(args.markdown).write_text(render_markdown(run, prices), encoding="utf-8")
            print(f"\nMarkdown report written to {args.markdown}")
    except KeyError as exc:  # a model with no price in the table
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
