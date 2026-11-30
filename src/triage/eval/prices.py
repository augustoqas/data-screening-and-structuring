"""Token prices, loaded from a file so cost numbers are not baked into the code.

Prices change often, so they live in ``evals/prices.json`` and are looked up by model.
A cost is only as trustworthy as that file.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PRICES = Path(__file__).resolve().parents[3] / "evals" / "prices.json"


class ModelPrice(BaseModel):
    """Price of one model, in USD per 1,000,000 tokens."""

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)


class PriceTable(BaseModel):
    """A lookup from model id to its price."""

    model_config = ConfigDict(extra="ignore")  # ignore "_comment" and similar

    prices_usd_per_1m_tokens: dict[str, ModelPrice]

    def cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Cost of one call. ``model`` is the configured alias (e.g. ``gpt-5.4-mini``).

        Raises ``KeyError`` if the model has no price, so a missing entry is loud rather
        than a silent zero.
        """
        if model not in self.prices_usd_per_1m_tokens:
            raise KeyError(f"no price for model {model!r}; add it to the price table")
        price = self.prices_usd_per_1m_tokens[model]
        return input_tokens / 1e6 * price.input + output_tokens / 1e6 * price.output


def load_price_table(path: Path | None = None) -> PriceTable:
    """Load the price table from a JSON file."""
    path = path or DEFAULT_PRICES
    data = json.loads(path.read_text(encoding="utf-8"))
    return PriceTable.model_validate(data)
