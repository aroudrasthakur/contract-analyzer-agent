"""Clearly-labelled *estimated* cost from a static list-price table.

OpenAI does not return a per-request cost, so every value produced here is an
estimate based on published list prices (USD per 1M tokens) and may drift from
actual billing (discounts, cached-input pricing, price changes). Unknown models
yield ``None`` rather than a guess.
"""

from __future__ import annotations

COST_SOURCE = "estimated:static_openai_list_prices_2025"

# (input_usd_per_1m_tokens, output_usd_per_1m_tokens)
_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


def _resolve(model: str | None) -> tuple[float, float] | None:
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


def estimate_cost_usd(
    model: str | None,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    prices = _resolve(model)
    if prices is None or input_tokens is None:
        return None
    in_price, out_price = prices
    total = (input_tokens * in_price + (output_tokens or 0) * out_price) / 1_000_000
    return round(total, 8)
