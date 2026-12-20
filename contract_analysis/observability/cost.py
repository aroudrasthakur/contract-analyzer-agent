"""Clearly-labelled *estimated* cost from a static list-price table.

OpenAI does not return a per-request cost, so every value produced here is an
estimate based on published list prices (USD per 1M tokens) and may drift from
actual billing (discounts, cached-input pricing, price changes). Unknown models
yield ``None`` rather than a guess.

Cached input tokens are already included in provider ``prompt_tokens``. When a
cached-input price is configured, uncached input is billed at the input rate
and cached tokens at the cached rate. Reasoning tokens are recorded separately
and are not added on top of output tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

COST_SOURCE = "estimated:static_openai_list_prices_2025"


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens. ``cached_input`` is omitted when no published cached price is configured."""

    input: float
    output: float
    cached_input: float | None = None


# Published OpenAI list prices used by this application. Do not invent entries.
_PRICES_PER_1M: dict[str, ModelPrice] = {
    "gpt-4.1": ModelPrice(2.00, 8.00, 0.50),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60, 0.10),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40, 0.025),
    "gpt-4o": ModelPrice(2.50, 10.00, 1.25),
    "gpt-4o-mini": ModelPrice(0.15, 0.60, 0.075),
    "gpt-5.4-mini": ModelPrice(0.75, 4.50, 0.075),
}


def resolve_model_price(model: str | None) -> ModelPrice | None:
    if not model:
        return None
    name = model.strip().lower()
    if name in _PRICES_PER_1M:
        return _PRICES_PER_1M[name]
    # Dated snapshots such as ``gpt-4.1-mini-2025-04-14``: longest prefix wins.
    candidates = [key for key in _PRICES_PER_1M if name.startswith(key + "-")]
    if not candidates:
        return None
    return _PRICES_PER_1M[max(candidates, key=len)]


def _resolve(model: str | None) -> tuple[float, float] | None:
    price = resolve_model_price(model)
    if price is None:
        return None
    return price.input, price.output


def price_assumptions(model: str | None) -> dict[str, object]:
    """Record the model and the prices used for an estimate, or that pricing is unknown."""
    price = resolve_model_price(model)
    if price is None:
        return {
            "model": model,
            "pricing_available": False,
            "cost_source": None,
            "input_usd_per_1m": None,
            "cached_input_usd_per_1m": None,
            "output_usd_per_1m": None,
        }
    return {
        "model": model,
        "pricing_available": True,
        "cost_source": COST_SOURCE,
        "input_usd_per_1m": price.input,
        "cached_input_usd_per_1m": price.cached_input,
        "output_usd_per_1m": price.output,
    }


def estimate_cost_usd(
    model: str | None,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None = None,
) -> float | None:
    price = resolve_model_price(model)
    if price is None or input_tokens is None:
        return None
    cached = cached_input_tokens or 0
    if cached < 0:
        cached = 0
    if cached > input_tokens:
        cached = input_tokens
    uncached = input_tokens - cached
    cached_rate = price.cached_input if price.cached_input is not None else price.input
    total = (
        uncached * price.input
        + cached * cached_rate
        + (output_tokens or 0) * price.output
    ) / 1_000_000
    return round(total, 8)
