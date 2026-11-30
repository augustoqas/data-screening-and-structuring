"""Tests for the price table."""

from __future__ import annotations

from pathlib import Path

import pytest

from triage.eval.prices import PriceTable, load_price_table

TABLE = PriceTable.model_validate(
    {"prices_usd_per_1m_tokens": {"m": {"input": 0.75, "output": 4.5}}}
)


def test_cost_is_tokens_times_price() -> None:
    # 1000 input * 0.75/1e6 + 100 output * 4.5/1e6
    assert TABLE.cost_usd("m", 1000, 100) == pytest.approx(0.00075 + 0.00045)


def test_zero_tokens_cost_zero() -> None:
    assert TABLE.cost_usd("m", 0, 0) == 0.0


def test_unknown_model_raises() -> None:
    with pytest.raises(KeyError, match="no price for model"):
        TABLE.cost_usd("other", 100, 100)


def test_shipped_price_table_loads_and_prices_default_model() -> None:
    table = load_price_table(Path("evals/prices.json"))
    assert table.cost_usd("gpt-5.4-mini", 1_000_000, 0) == pytest.approx(0.75)
