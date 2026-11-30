"""Run the golden set against each configured variant and save the raw results.

This module only *produces and stores* results; scoring them into metrics is the next
task (#9). Each result record is self-contained (it carries the expected labels and the
case tags), so the metrics step can work from a saved run alone, even if the golden set
changes later.

The runner calls the real API only through a client factory, which tests replace with a
fake. Nothing here imports the OpenAI SDK directly beyond the default factory.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from triage.config import Settings, get_settings
from triage.eval.config import EvalConfig, Variant
from triage.eval.dataset import DEFAULT_GOLDEN_SET, GoldenCase, load_golden_set
from triage.llm import LLMClient, OpenAIClient
from triage.pipeline import TriagePipeline
from triage.schemas import Attempt

ClientFactory = Callable[[Variant], LLMClient]


class CaseResult(BaseModel):
    """The outcome of running one case, under one variant, one time."""

    variant: str
    case_id: str
    repetition: int
    status: str  # "success", "failed", or "error" (an unexpected exception)
    error: str | None = None
    result: dict[str, Any] | None = None  # the TriageResult, when success
    raw_output: str | None = None
    expected: dict[str, Any]  # the golden labels, copied in for self-containment
    tags: list[str]
    model: str
    prompt_version: str
    attempts: int = 1  # model calls made (more than one means a retry happened)
    # The full per-call history, stored only when a retry happened (otherwise it is just
    # the single final attempt). Lets an analysis compare the first answer to the chosen one.
    attempt_history: list[Attempt] = []
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class EvalRun(BaseModel):
    """Everything produced by one invocation of the runner."""

    config: EvalConfig
    started_at: str
    finished_at: str
    dataset_path: str
    dataset_size: int
    results: list[CaseResult]


def default_client_factory(settings: Settings) -> ClientFactory:
    """Build the real OpenAI client for a variant, using process settings for the key."""

    def factory(variant: Variant) -> LLMClient:
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return OpenAIClient(
            variant.model,
            api_key=api_key,
            timeout_s=settings.request_timeout_s,
            temperature=variant.temperature,
            reasoning_effort=variant.reasoning_effort,
        )

    return factory


def run_eval(
    config: EvalConfig,
    *,
    golden: list[GoldenCase] | None = None,
    client_factory: ClientFactory | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> EvalRun:
    """Run every case, for every variant, ``repetitions`` times, and return the results.

    Args:
        config: which variants to compare and how.
        golden: the cases to run; defaults to the project golden set.
        client_factory: builds an LLM client for a variant; defaults to the real OpenAI
            client. Tests pass a factory that returns a fake.
        settings: process settings (API key, timeout); read from the environment if omitted.
        on_progress: called as ``(done, total)`` after each case completes.
    """
    settings = settings or get_settings()
    dataset_path = config.golden_set or DEFAULT_GOLDEN_SET
    golden = golden or load_golden_set(config.golden_set)
    factory = client_factory or default_client_factory(settings)

    # One pipeline per variant, reused across cases and repetitions. OpenAIClient is
    # thread-safe, so a single client per variant is shared by the worker threads.
    pipelines = {
        variant.name: TriagePipeline(
            factory(variant),
            prompt_version=variant.prompt_version,
            max_attempts=variant.max_attempts,
        )
        for variant in config.variants
    }

    tasks = [
        (variant, case, repetition)
        for variant in config.variants
        for case in golden
        for repetition in range(1, config.repetitions + 1)
    ]

    started_at = _now()
    results: list[CaseResult] = []
    done = 0
    with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
        for result in pool.map(lambda task: _run_one(pipelines[task[0].name], *task), tasks):
            results.append(result)
            done += 1
            if on_progress is not None:
                on_progress(done, len(tasks))
    finished_at = _now()

    # Deterministic order, independent of completion order, so saved runs diff cleanly.
    results.sort(key=lambda r: (r.variant, r.case_id, r.repetition))
    return EvalRun(
        config=config,
        started_at=started_at,
        finished_at=finished_at,
        dataset_path=str(dataset_path),
        dataset_size=len(golden),
        results=results,
    )


def _run_one(
    pipeline: TriagePipeline, variant: Variant, case: GoldenCase, repetition: int
) -> CaseResult:
    """Run one case once and build its record. Never raises: an unexpected error is recorded."""
    base = {
        "variant": variant.name,
        "case_id": case.id,
        "repetition": repetition,
        "expected": case.expected.model_dump(mode="json"),
        "tags": [tag.value for tag in case.tags],
        "prompt_version": variant.prompt_version,
    }
    try:
        outcome = pipeline.run(case.message)
    except Exception as exc:  # e.g. a malformed message the pipeline rejects
        return CaseResult(
            status="error", error=f"{type(exc).__name__}: {exc}", model=variant.model, **base
        )

    return CaseResult(
        status=outcome.status.value,
        error=outcome.error,
        result=outcome.result.model_dump(mode="json") if outcome.result else None,
        raw_output=outcome.raw_output,
        model=outcome.model,
        attempts=len(outcome.attempts),
        attempt_history=outcome.attempts if len(outcome.attempts) > 1 else [],
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        latency_ms=outcome.latency_ms,
        **base,
    )


def save_run(run: EvalRun, output_dir: Path) -> Path:
    """Write the run as JSON to ``<output_dir>/<name>-<timestamp>.json`` and return the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    path = output_dir / f"{run.config.name}-{stamp}.json"
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return path


def _now() -> str:
    """Current UTC time as an ISO 8601 string."""
    return dt.datetime.now(dt.UTC).isoformat()
