"""The trade-off curve for an agent run, when the analysis declared competing objectives.

:mod:`beacon.analysis.tradeoff` has implemented the non-dominated set, the weight sweep and the
switch-point summary since the pipeline days, tested and unused on this path: it was reachable
from ``stages/s06_analyze.py`` and from nothing under ``agent/``. The challenge text names the
capability twice -- "Pareto optimization across competing priorities" in its encouraged-HITL list,
and a trade-off analysis again in the Results section it prescribes -- so a system that had it
built and unwired was claiming it on the strength of code the entry point could not reach. This
module is the wire.

**Deterministic, like the sweep, and for the same reason.** The agent declares which columns are
in tension; everything after that is computed. Asking the model to produce a frontier would put a
generated artefact where a checkable one belongs, and the frontier is exactly the object a reader
would want to recompute. This mirrors how sensitivity already works here: the agent records the
choice, the deterministic layer measures it.

**The frontier answers a different question from the ranking.** A ranking says which units score
highest under one weighting. The frontier says which units cannot be dismissed under *any*
weighting, and the sweep says where the answer changes as the balance moves. Reporting only the
ranking presents one position in a disagreement as though it were the resolution -- which is the
thing this system exists to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from beacon.analysis.tradeoff import SweepPoint, pareto_front, stability, weight_sweep


@dataclass
class TradeOff:
    """What the competing objectives imply, over and above the ranking."""

    #: As declared by the analysis: name, column and direction per objective.
    objectives: list[dict[str, Any]]
    #: Units no weighting can dismiss -- non-dominated across every objective.
    frontier: list[str]
    #: One point per weighting tried. Empty when there are not exactly two objectives, since a
    #: single weight only ever describes a balance between two things.
    sweep: list[SweepPoint] = field(default_factory=list)
    #: Invariant set, contested set and switch points; empty when ``sweep`` is.
    stability: dict[str, Any] = field(default_factory=dict)
    #: Reported so a reader can tell a small frontier from a small candidate pool.
    candidates: int = 0

    @property
    def has_curve(self) -> bool:
        """Whether there is a curve to draw, as opposed to a frontier only."""
        return len(self.sweep) > 1


def compute(objectives_frame: Any, declared: list[dict[str, Any]], k: int) -> TradeOff | None:
    """Build the trade-off for one run, or ``None`` when it does not apply.

    ``None`` means the analysis declared no objectives, which is the ordinary case: most
    requests measure one thing and have nothing to trade. It is not a failure and callers
    should not report it as one.

    A unit missing a value on any objective is dropped before the comparison rather than
    compared on a partial record, and the count that remains is carried on the result so a
    thin frontier can be told from a thin candidate pool.
    """
    if objectives_frame is None or declared is None or len(declared) < 2:
        return None

    names = [str(o["name"]) for o in declared]
    if "unit" not in getattr(objectives_frame, "columns", []):
        return None
    if any(name not in objectives_frame.columns for name in names):
        return None

    usable = objectives_frame.dropna(subset=names)
    if usable.empty:
        return TradeOff(objectives=list(declared), frontier=[], candidates=0)

    candidates = {
        str(row["unit"]): {name: float(row[name]) for name in names}
        for _, row in usable.iterrows()
    }
    directions = {str(o["name"]): str(o["direction"]) for o in declared}

    frontier = pareto_front(candidates, directions)

    sweep: list[SweepPoint] = []
    summary: dict[str, Any] = {}
    if len(names) == 2:
        # budget_k is the ranking's own cut, so the curve answers the question the run already
        # asked -- "who are the top k" -- rather than a differently sized one a reader would
        # have to reconcile against the delivered ranking.
        budget = max(1, min(int(k), len(candidates)))
        sweep = weight_sweep(candidates, directions, budget_k=budget)
        summary = stability(sweep)

    return TradeOff(
        objectives=list(declared),
        frontier=frontier,
        sweep=sweep,
        stability=summary,
        candidates=len(candidates),
    )


def summarise(trade: TradeOff, unit_word: str = "units") -> list[str]:
    """Report lines for the run's report, in plain language.

    Written as the answer to "what did the weighting buy or cost", because that is the question
    a person adjusting it is actually asking.
    """
    if not trade.objectives:
        return []

    names = [str(o["name"]) for o in trade.objectives]
    lines = [
        f"The analysis balances {' against '.join(names)}. "
        f"Of {trade.candidates} {unit_word} with values on both, "
        f"**{len(trade.frontier)}** sit on the non-dominated frontier: no weighting of these "
        f"objectives can dismiss them in favour of another unit that is better on everything."
    ]

    if not trade.has_curve:
        if len(names) > 2:
            lines.append(
                f"No weight curve is drawn: {len(names)} objectives are in play, and a single "
                "weight only describes a balance between two. The frontier above covers all of "
                "them."
            )
        return lines

    invariant = trade.stability.get("invariant_set") or []
    contested = trade.stability.get("contested_set") or []
    switches = trade.stability.get("switch_points") or []

    lines.append(
        f"Across every weighting tried, **{len(invariant)}** {unit_word} are selected at all of "
        f"them and **{len(contested)}** move in or out depending on the balance. The first group "
        "is not worth arguing about; the second is what the weighting actually decides."
    )
    if switches:
        where = ", ".join(f"{float(s.get('to_weight', 0)):.2f}" for s in switches[:6])
        more = "" if len(switches) <= 6 else f", and {len(switches) - 6} more"
        lines.append(
            f"The selection changes at {len(switches)} point(s) on the curve — crossing weight "
            f"{where}{more} on {names[0]}. Between those points the answer is the same however "
            "the slider is set."
        )
    else:
        lines.append(
            "The selection never changes across the sweep: these two objectives agree closely "
            "enough here that the weighting does not decide anything. That is a finding about "
            "this county and this pair, not a general one."
        )
    return lines
