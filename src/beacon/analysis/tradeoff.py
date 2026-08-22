"""Trade-off analysis across competing objectives.

A fixed budget and two defensible objectives that both want it produce a real conflict, not
a modeling error to be optimized away. Money spent where people would die in the next hours
goes to different places than money spent where people would struggle to rebuild afterward,
and the two sets of places overlap far less than intuition suggests. Collapsing that conflict
into one ranked list hides the value judgement that produced it; this module keeps the
conflict visible instead, so the list a person eventually acts on carries a record of what it
cost to get there.

Three functions do the work. :func:`pareto_front` asks which units can only be preferred by
actively trading something away, independent of how the two objectives are weighed against
each other. :func:`weight_sweep` asks the question an operator actually has, which is what a
given balance of priorities buys, by tracing the selected top-k set across every balance from
one objective to the other. :func:`stability` reads that trace back to find what never needed
the value judgement at all (the invariant set), what did (the contested set), and exactly
where the balance had to tip before the selected set changed (the switch points).

A weighting between two value-laden objectives is not something a measurement can settle, by
the same logic :mod:`beacon.manifest` applies to any other choice of that kind.
:func:`record_operating_weight` is how a chosen weight enters the run's record: as a
:class:`~beacon.manifest.Choice` carrying every weight the sweep considered as an alternative,
so a later reader can see what was not chosen and why.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.measure.sensitivity import jaccard_shift

__all__ = [
    "SweepPoint",
    "pareto_front",
    "weight_sweep",
    "stability",
    "record_operating_weight",
]


# --------------------------------------------------------------------------------------
# shared validation
# --------------------------------------------------------------------------------------


def _check_directions(objectives: dict[str, str]) -> None:
    """Reject a direction that is neither ``"max"`` nor ``"min"``.

    Nothing about a raw score says whether higher or lower is better; the caller must say
    so for every objective. Hard-coding an assumption about direction is exactly how a
    frontier or a sweep ends up inverted without anyone noticing, so a typo here fails
    loudly instead of quietly ranking the wrong way.
    """
    for name, direction in objectives.items():
        if direction not in ("max", "min"):
            raise ValueError(
                f"objective {name!r} must be declared 'max' or 'min', got {direction!r}"
            )


def _check_candidates_cover_objectives(
    candidates: dict[str, dict[str, float]], objectives: dict[str, str]
) -> None:
    """Fail closed on a missing score rather than compare a unit on a partial record.

    A unit silently missing one objective would otherwise raise a confusing KeyError deep
    inside the comparison loop, or worse, be compared as though the missing value were
    zero. Neither is acceptable when the comparison decides where a fixed budget goes.
    """
    for unit_id, scores in candidates.items():
        missing = [objective for objective in objectives if objective not in scores]
        if missing:
            raise ValueError(f"candidate {unit_id!r} is missing objective(s) {missing}")


# --------------------------------------------------------------------------------------
# 1 - pareto frontier
# --------------------------------------------------------------------------------------


def pareto_front(
    candidates: dict[str, dict[str, float]], objectives: dict[str, str]
) -> list[str]:
    """Return the non-dominated units under the given objectives and directions.

    ``candidates`` maps a unit identifier to its score on each objective; ``objectives``
    maps each objective name to ``"max"`` or ``"min"``, because not every objective is
    maximised and hard-coding a direction is how a frontier ends up inverted without
    anyone noticing. A unit is dominated when another unit is at least as good on every
    objective and strictly better on at least one; a dominated unit can only be preferred
    by ignoring an objective it does strictly worse on, which is a weaker position than
    the frontier offers for the same or lower cost.

    The comparison is the direct O(n^2) reading of that definition: every unit is checked
    against every other. That is fast enough at the scale of a county's census tracts,
    and unlike a sorted sweep over the objectives it is easy to check by eye against the
    definition of domination above and confirm it has not been accidentally inverted.

    Ties are not domination. Two units with identical scores on every objective, or a
    pair that agree on one objective and differ on the other with neither strictly ahead,
    are both kept: the frontier is the set of units nothing can be preferred over without
    an explicit trade, and a tie is not a trade.
    """
    if not candidates:
        return []
    _check_directions(objectives)
    _check_candidates_cover_objectives(candidates, objectives)

    def dominates(a: str, b: str) -> bool:
        at_least_as_good = True
        strictly_better = False
        for objective, direction in objectives.items():
            va, vb = candidates[a][objective], candidates[b][objective]
            better = va > vb if direction == "max" else va < vb
            worse = va < vb if direction == "max" else va > vb
            if worse:
                at_least_as_good = False
            if better:
                strictly_better = True
        return at_least_as_good and strictly_better

    units = list(candidates)
    frontier = []
    for unit in units:
        if not any(dominates(other, unit) for other in units if other != unit):
            frontier.append(unit)
    return frontier


# --------------------------------------------------------------------------------------
# 2 - weighted sweep
# --------------------------------------------------------------------------------------


@dataclass
class SweepPoint:
    """One weighting on the trade-off curve.

    ``weight`` is the share of the combined score given to the first objective named in
    the ``objectives`` mapping passed to :func:`weight_sweep`; the second objective gets
    ``1 - weight``. ``achieved`` is the sum of each objective's raw score over
    ``selected``, not the mean: a fixed budget of ``budget_k`` units buys a total amount
    of risk addressed or recovery capacity funded, and the sum is the quantity that total
    represents. The mean would answer a different question, namely how good the average
    chosen unit is, which is not what a fixed budget spends.
    """

    weight: float
    selected: list[str]
    achieved: dict[str, float]


def _normalize(
    candidates: dict[str, dict[str, float]], objectives: dict[str, str]
) -> dict[str, dict[str, float]]:
    """Rescale every objective to [0, 1], with 1.0 always meaning better.

    Objectives measured in incompatible units, such as a population count and a dollar
    figure, cannot be combined with a single weight until they are on a common scale;
    without this step the objective with the larger raw magnitude would simply dominate
    at every weight, and the weight would not control anything. A ``"min"`` objective is
    scaled from its high end down, so that after normalization a larger value always
    means a weight of 1 favours it, regardless of which raw direction was better.

    An objective that does not vary across the candidate set (its max equals its min)
    carries no information to trade off, so every candidate is given the neutral value
    0.5 on it. A constant shifts every candidate's combined score by the same amount and
    so cannot change the ranking, which is the correct effect for an objective that
    cannot discriminate between candidates.
    """
    normalized: dict[str, dict[str, float]] = {unit: {} for unit in candidates}
    for objective, direction in objectives.items():
        values = [candidates[unit][objective] for unit in candidates]
        lo, hi = min(values), max(values)
        span = hi - lo
        for unit in candidates:
            raw = candidates[unit][objective]
            if span == 0:
                normalized[unit][objective] = 0.5
            elif direction == "max":
                normalized[unit][objective] = (raw - lo) / span
            else:
                normalized[unit][objective] = (hi - raw) / span
    return normalized


def weight_sweep(
    candidates: dict[str, dict[str, float]],
    objectives: dict[str, str],
    *,
    budget_k: int,
    steps: int = 21,
) -> list[SweepPoint]:
    """Trace the top-k selection across every balance between two objectives.

    This is the object a trade-off curve is drawn from: plot ``achieved`` on one
    objective against ``achieved`` on the other across the returned points and the curve
    is the trade-off. It is also what makes a weight panel in an interface a real
    interaction rather than a slider connected to nothing, because every position on the
    slider maps to a concrete, precomputed selection instead of a value recomputed on
    the fly.

    Exactly two objectives are compared, because a single weight only ever describes a
    balance between two things; :func:`pareto_front` is the tool for more than two.
    ``steps`` points are placed evenly across the closed interval [0, 1], so the two
    single-objective rankings are always included as the endpoints of the curve. Ties in
    the combined score are broken by unit identifier, so that a sweep run twice over the
    same input produces the same output; that matters both for the tests in this module
    and for anyone trying to reproduce a reported curve later.
    """
    if len(objectives) != 2:
        raise ValueError(
            f"weight_sweep compares exactly two objectives, got {len(objectives)}: "
            f"{sorted(objectives)}; use pareto_front for more than two"
        )
    if budget_k < 1:
        raise ValueError(f"budget_k must be at least 1, got {budget_k}")
    if steps < 2:
        raise ValueError(f"steps must be at least 2 to cover both endpoints, got {steps}")
    _check_directions(objectives)

    if not candidates:
        points = []
        for step in range(steps):
            weight = step / (steps - 1)
            achieved = {objective: 0.0 for objective in objectives}
            points.append(SweepPoint(weight=weight, selected=[], achieved=achieved))
        return points

    _check_candidates_cover_objectives(candidates, objectives)
    first_objective, second_objective = list(objectives)
    normalized = _normalize(candidates, objectives)

    points = []
    for step in range(steps):
        weight = step / (steps - 1)
        combined = {}
        for unit in candidates:
            a = normalized[unit][first_objective]
            b = normalized[unit][second_objective]
            combined[unit] = weight * a + (1 - weight) * b
        selected = sorted(combined, key=lambda unit: (-combined[unit], unit))[:budget_k]
        achieved = {
            objective: sum(candidates[unit][objective] for unit in selected)
            for objective in objectives
        }
        points.append(SweepPoint(weight=weight, selected=selected, achieved=achieved))
    return points


# --------------------------------------------------------------------------------------
# 3 - stability across the sweep
# --------------------------------------------------------------------------------------


def stability(sweep: list[SweepPoint]) -> dict[str, Any]:
    """Summarise what a sweep shows about the choice of weight.

    The invariant set is selected at every weight tried, so it is the part of the answer
    nobody has to argue about: whatever a person eventually decides about the balance
    between the two objectives, these units do not move. The contested set is the rest of
    what was ever selected: the part a weight panel lets someone explore. The switch
    points are the weights at which the selected set actually changed, each reported with
    its size measured by :func:`~beacon.measure.sensitivity.jaccard_shift` between the two
    adjacent selections.

    A sweep can legitimately produce no switch points at all, when the two objectives are
    aligned closely enough that no weighting in the sweep changes who is in the top-k.
    That is reported as an empty list rather than papered over: a manufactured switch
    point would misrepresent the sweep as more decision-relevant than it actually is.
    """
    if not sweep:
        return {"invariant_set": [], "contested_set": [], "switch_points": []}

    selections = [set(point.selected) for point in sweep]
    invariant = set.intersection(*selections)
    ever_selected = set.union(*selections)
    contested = ever_selected - invariant

    # Order by first appearance in the sweep, so the result reads in the same order a
    # person scanning the curve from weight 0 to weight 1 would encounter each unit.
    seen_order = list(dict.fromkeys(unit for point in sweep for unit in point.selected))
    invariant_set = [unit for unit in seen_order if unit in invariant]
    contested_set = [unit for unit in seen_order if unit in contested]

    switch_points = []
    for before, after in zip(sweep, sweep[1:]):
        shift = jaccard_shift(before.selected, after.selected)
        if shift > 0:
            switch_points.append(
                {"from_weight": before.weight, "to_weight": after.weight, "shift": shift}
            )

    return {
        "invariant_set": invariant_set,
        "contested_set": contested_set,
        "switch_points": switch_points,
    }


# --------------------------------------------------------------------------------------
# 4 - recording the weighting as a choice
# --------------------------------------------------------------------------------------


def record_operating_weight(
    manifest: Manifest,
    candidates: dict[str, dict[str, float]],
    objectives: dict[str, str],
    *,
    budget_k: int,
    chosen_weight: float = 0.5,
    steps: int = 21,
    settled_by: Settlement = Settlement.DEFAULT,
    rationale: str = "default midpoint weight; no operator has chosen one yet",
    stage: str = "tradeoff",
    name: str = "operating_weight",
) -> tuple[Choice, list[SweepPoint]]:
    """Run a sweep and record the operating weight it was read off of.

    A weighting between two value-laden objectives, such as immediate life safety
    against long-term recovery, is not something a measurement can settle: no amount of
    data says how much of one to give up for the other, only a person deciding what they
    are trying to protect does. The choice is recorded with ``kind=ChoiceKind.VALUE``,
    which :class:`~beacon.manifest.Choice` refuses to let be settled by measurement. The
    two legitimate ways to settle it are a person choosing (``Settlement.HUMAN``, with
    ``chosen_weight`` set to what they picked and ``rationale`` explaining it) or an
    explicit, reported default (``Settlement.DEFAULT``, the setting used here when
    nobody has picked one yet).

    The recorded alternatives are every weight the sweep considered other than the one
    taken, so a later reader can see the road not taken and not only the destination.
    Returning the sweep alongside the choice lets the caller draw the curve or compute
    :func:`stability` without recomputing it.
    """
    sweep = weight_sweep(candidates, objectives, budget_k=budget_k, steps=steps)
    alternatives = [
        point.weight
        for point in sweep
        if not math.isclose(point.weight, chosen_weight, abs_tol=1e-9)
    ]
    choice = Choice(
        stage=stage,
        name=name,
        taken=chosen_weight,
        alternatives=alternatives,
        kind=ChoiceKind.VALUE,
        settled_by=settled_by,
        rationale=rationale,
    )
    manifest.record_choice(choice)
    return choice, sweep
