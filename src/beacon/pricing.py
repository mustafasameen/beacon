"""What model calls cost, priced from a table of US dollars per million tokens.

The table is keyed by the model as it is named with its route (``anthropic:<id>``):

    {"anthropic:claude-opus-5": {"input": 5, "output": 25, "cache_read": 0.5, "cache_write": 6.25}}

A missing cache price is charged at the input price. A call whose response reported no token
counts is unpriced: its cost is unknown, never zero, and it is counted as such.
"""

from __future__ import annotations

import json
from pathlib import Path

#: Token counts as the runtime records them, and the price-table entry each is charged at.
PRICE_OF = {
    "input_tokens": "input",
    "output_tokens": "output",
    "cache_read_input_tokens": "cache_read",
    "cache_creation_input_tokens": "cache_write",
}


def load_prices(path: str | Path) -> dict[str, dict[str, float]]:
    table = json.loads(Path(path).read_text())
    return check_prices(table, origin=str(path))


def check_prices(table: object, *, origin: str = "price table") -> dict[str, dict[str, float]]:
    if not isinstance(table, dict):
        raise ValueError(f"{origin}: the price table must map each model to its prices")
    for model, price in table.items():
        if not isinstance(price, dict) or not all(
            isinstance(price.get(k), (int, float)) for k in ("input", "output")
        ):
            raise ValueError(
                f"{origin}: {model!r} needs numeric 'input' and 'output' prices, in US dollars "
                "per million tokens"
            )
    return table


def call_cost(call: dict[str, int], price: dict[str, float]) -> float | None:
    """One call's cost in US dollars, or ``None`` when it reported no token counts."""
    if not any(key in call for key in PRICE_OF):
        return None
    total = 0.0
    for count, entry in PRICE_OF.items():
        rate = price.get(entry, price["input"]) if entry.startswith("cache") else price[entry]
        total += float(call.get(count, 0)) * float(rate) / 1_000_000
    return round(total, 6)


def run_cost(usage: list[dict[str, int]], price: dict[str, float] | None) -> float | None:
    """What the priced calls among ``usage`` cost, or ``None`` with no price to charge."""
    if price is None:
        return None
    return round(sum(call_cost(call, price) or 0.0 for call in usage), 6)


def unpriced_calls(usage: list[dict[str, int]]) -> int:
    """Model calls whose response reported no token counts, so their cost is unknown."""
    return sum(1 for call in usage if not any(key in call for key in PRICE_OF))


def token_totals(usage: list[dict[str, int]]) -> dict[str, int]:
    totals = {count: sum(int(call.get(count, 0)) for call in usage) for count in PRICE_OF}
    totals["calls"] = len(usage)
    totals["unpriced_calls"] = unpriced_calls(usage)
    return totals
