"""Command-line entry point for the eval runner: ``triage-eval <config.json>``.

Examples::

    triage-eval evals/configs/baseline.json
    triage-eval evals/configs/baseline.json --limit 3   # first 3 cases only (cheap smoke run)

Runs every golden case against every variant in the config, ``repetitions`` times, saves
the raw results under ``runs/`` and prints a short summary. Scoring the results into
metrics is a separate command (coming in a later task).

This command calls the real OpenAI API and spends tokens. Use ``--limit`` while iterating.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from triage.config import get_settings
from triage.eval.config import load_eval_config
from triage.eval.dataset import load_golden_set
from triage.eval.runner import run_eval, save_run


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the comparison and save the results."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="triage-eval", description="Run the golden set against the variants in a config."
    )
    parser.add_argument("config", help="path to the eval config JSON file")
    parser.add_argument(
        "--limit", type=int, metavar="N", help="use only the first N golden cases (cheap smoke run)"
    )
    parser.add_argument(
        "--output-dir", default="runs", help="where to save the run (default: runs/)"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if settings.openai_api_key is None:
        print("error: OPENAI_API_KEY is not set (see .env.example)", file=sys.stderr)
        return 2

    try:
        config = load_eval_config(Path(args.config))
        golden = load_golden_set(config.golden_set)
    except (ValidationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.limit is not None:
        golden = golden[: args.limit]

    total_calls = len(config.variants) * len(golden) * config.repetitions
    print(
        f"Running '{config.name}': {len(config.variants)} variant(s) x {len(golden)} case(s) "
        f"x {config.repetitions} repetition(s) = {total_calls} API calls",
        file=sys.stderr,
    )

    run = run_eval(config, golden=golden, settings=settings, on_progress=_progress)
    print(file=sys.stderr)  # end the progress line

    path = save_run(run, Path(args.output_dir))
    _print_summary(run)
    print(f"\nSaved {len(run.results)} results to {path}")
    return 0


def _progress(done: int, total: int) -> None:
    print(f"\r  {done}/{total} calls", end="", file=sys.stderr, flush=True)


def _print_summary(run) -> None:  # noqa: ANN001 - EvalRun, kept loose to avoid import cycle in typing
    """Print a per-variant count of outcomes. Accuracy metrics come in a later task."""
    print("\nOutcome counts per variant:")
    for variant in run.config.variants:
        rows = [r for r in run.results if r.variant == variant.name]
        succeeded = sum(1 for r in rows if r.status == "success")
        failed = sum(1 for r in rows if r.status == "failed")
        errored = sum(1 for r in rows if r.status == "error")
        print(f"  {variant.name:16} success={succeeded}  failed={failed}  error={errored}")


if __name__ == "__main__":
    raise SystemExit(main())
