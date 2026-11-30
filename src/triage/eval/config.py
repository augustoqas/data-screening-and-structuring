"""Configuration for an eval run: which variants to compare and how.

A *variant* is one configuration of the pipeline (a model, a prompt version, optional
sampling settings). An :class:`EvalConfig` lists the variants to compare on the same
golden set, so a run answers questions like "does v2 beat v1?" or "is nano good enough
to replace mini?".

Configs are plain JSON files (see ``evals/configs/``) so a run is reproducible: the file
is saved inside the run output, and re-reading it reproduces the same comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ReasoningEffort = Literal["minimal", "low", "medium", "high"]


class Variant(BaseModel):
    """One pipeline configuration to evaluate."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Short label used in reports and filenames")
    model: str = Field(min_length=1, description="Model id, e.g. gpt-5.4-mini")
    prompt_version: str = "v1"
    temperature: float | None = Field(default=None, ge=0, le=2)
    reasoning_effort: ReasoningEffort | None = None
    max_attempts: int = Field(
        default=1, ge=1, description="Model calls per message; >1 retries on a bad answer"
    )


class EvalConfig(BaseModel):
    """A full comparison: the variants, how many times to repeat, and how to run them."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1, description="Name of the comparison; used in the output filename"
    )
    variants: list[Variant] = Field(min_length=1)
    repetitions: int = Field(
        default=3, ge=1, description="Runs per case, to expose non-determinism"
    )
    concurrency: int = Field(default=5, ge=1, description="Maximum simultaneous API calls")
    golden_set: Path | None = Field(
        default=None, description="Path to the JSONL golden set; default is the project's"
    )

    @model_validator(mode="after")
    def unique_variant_names(self) -> EvalConfig:
        names = [variant.name for variant in self.variants]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"variant names must be unique; repeated: {sorted(duplicates)}")
        return self


def load_eval_config(path: Path) -> EvalConfig:
    """Load and validate an eval config from a JSON file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return EvalConfig.model_validate(data)
