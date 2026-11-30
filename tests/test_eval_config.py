"""Tests for the eval config: validation and loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from triage.eval.config import EvalConfig, load_eval_config

MINIMAL = {"name": "c", "variants": [{"name": "a", "model": "gpt-x"}]}


def test_minimal_config_has_defaults() -> None:
    config = EvalConfig.model_validate(MINIMAL)
    assert config.repetitions == 3
    assert config.concurrency == 5
    assert config.golden_set is None
    assert config.variants[0].prompt_version == "v1"


def test_duplicate_variant_names_are_rejected() -> None:
    data = {"name": "c", "variants": [{"name": "a", "model": "m1"}, {"name": "a", "model": "m2"}]}
    with pytest.raises(ValidationError, match="unique"):
        EvalConfig.model_validate(data)


def test_empty_variants_are_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({"name": "c", "variants": []})


@pytest.mark.parametrize("field,value", [("repetitions", 0), ("concurrency", 0)])
def test_positive_integers_required(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({**MINIMAL, field: value})


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({**MINIMAL, "oops": 1})


def test_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps(MINIMAL), encoding="utf-8")
    assert load_eval_config(path).name == "c"


def test_load_invalid_json_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_eval_config(path)


def test_shipped_config_files_are_valid() -> None:
    for path in Path("evals/configs").glob("*.json"):
        load_eval_config(path)  # raises if any shipped example is broken
