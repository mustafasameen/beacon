"""Trade-off analysis: the Pareto frontier, the weighted sweep, and what stays stable.

Re-exports the public surface of :mod:`beacon.analysis.tradeoff` so a caller writes
``from beacon.analysis import pareto_front`` rather than reaching into the submodule.
"""

from __future__ import annotations

from beacon.analysis.tradeoff import (
    SweepPoint,
    pareto_front,
    record_operating_weight,
    stability,
    weight_sweep,
)

__all__ = [
    "SweepPoint",
    "pareto_front",
    "record_operating_weight",
    "stability",
    "weight_sweep",
]
