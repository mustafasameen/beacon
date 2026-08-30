"""How far the priority set moves, and what moves it.

Two quantities come out of this stage.

**The noise floor.** Resample every input variable within its own published margin of error,
recompute the priority set, and record how far it moved. No analytic choice is changed. What
remains is the movement the data's uncertainty produces by itself, and it is the bar any
claimed effect has to clear. American Community Survey estimates ship margins of error for
exactly this purpose and they are large at tract level, so the floor is usually not small.

**The effect of each choice.** Vary the recorded choices *together* rather than one at a
time. One-at-a-time variation only ever recovers the first-order term, so a choice that is
inert on its own and large in combination with another is reported as harmless. The gap
between a choice's first-order and total-effect index is precisely that hidden interaction,
and reporting only the first is the standard failure of sensitivity analyses in practice.

The metric on the priority set is a Jaccard shift over a fixed-size top-k, which is the set
an operator actually acts on. Rank correlation over all units answers a different and less
relevant question, because it is dominated by the many units nobody was ever going to touch.

SALib is not used here: every one of its samplers (Sobol', FAST, Morris, fractional factorial,
HDMR) estimates indices from a designed or random sample of a continuous input space, while this
module enumerates the complete Cartesian product of categorical choice levels and computes the
indices exactly by conditional averaging over it (see :func:`exact_sobol_indices`), which none
of them do.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from beacon.manifest import Choice, Manifest
from beacon.contracts import Effect, Sensitivity


def jaccard_shift(a: Iterable[str], b: Iterable[str]) -> float:
    """One minus the Jaccard index of two priority sets.

    Zero means the two sets are identical; one means they are disjoint. For two sets of the
    same size ``k`` differing in ``c`` members the value is ``2c / (k + c)``, so it grows
    faster than the raw share of places changed, which is the intended behaviour: swapping
    members of a small acted-on set matters more than the count alone suggests.
    """
    left, right = set(a), set(b)
    union = left | right
    if not union:
        return 0.0
    return 1.0 - len(left & right) / len(union)


def noise_floor(
    baseline: Sequence[str],
    resample: Callable[[int], Sequence[str]],
    *,
    draws: int = 1000,
    statistic: str = "mean",
) -> dict[str, float]:
    """Establish what the priority set does when only the input data is perturbed.

    ``resample`` takes a draw index and returns the top-k priority set recomputed from inputs
    redrawn within their published margins of error. Nothing about the analysis changes
    between draws.

    Returns the distribution of the shift. **The mean is the default floor, not the median.**
    The obvious choice is wrong here.

    The number of places that change is an integer, so the shift ``2c/(k+c)`` takes discrete
    values. The median is an order statistic that lands on one of them, and when the
    distribution straddles a boundary it flips between adjacent values on the random seed. On
    Harris County the probability of eight or fewer places changing is 0.49, essentially a coin
    toss, and across forty seeds of a thousand draws the median floor took **three distinct
    values spanning 0.049** while the mean spanned **0.009**. A gate threshold that moves by
    0.05 depending on the seed is not a threshold.

    The upper quantiles are still reported, because a floor given as one number hides how heavy
    the tail is, and a caller wanting a conservative threshold should use p90 rather than a
    recomputed median.
    """
    shifts = np.array([jaccard_shift(baseline, resample(i)) for i in range(draws)])
    return {
        "draws": float(draws),
        "floor": float(shifts.mean() if statistic == "mean" else np.quantile(shifts, 0.5)),
        "floor_statistic": statistic,
        "mean": float(shifts.mean()),
        "p50": float(np.quantile(shifts, 0.50)),
        "p90": float(np.quantile(shifts, 0.90)),
        "p95": float(np.quantile(shifts, 0.95)),
        "max": float(shifts.max()),
        "identical_share": float((shifts == 0).mean()),
    }


def per_choice_movement(
    design: Sequence[Sequence[Any]],
    selections: Sequence[Iterable[str]],
    factor_names: Sequence[str],
) -> dict[str, float]:
    """How far the priority set moves when one choice changes and nothing else does.

    This is the quantity the noise floor is a threshold for, and it is not the same quantity as
    a Sobol index. A variance share answers "what fraction of the movement in this sweep is
    attributable to this factor" and is normalised by the sweep's own total variance, so it is
    large whenever a factor dominates a quiet sweep and small whenever it competes with a louder
    one. The floor answers "how far does the set move when only the data is redrawn", which is
    an absolute distance. Comparing the two puts a share against a distance: both land in [0, 1],
    so the comparison runs and reads plausibly, and it is not a comparison of like with like.

    Measured the same way as the floor, so the two are commensurable: the mean Jaccard shift over
    every pair of configurations that differ in this factor alone. Holding the other factors fixed
    within a pair is what makes it attributable, exactly as holding every analytic choice fixed is
    what makes the floor attributable to the data.

    Returns a mapping from factor name to mean shift. A factor with one level cannot be varied
    and is absent from the mapping rather than reported as zero, because "pinned" and "varied and
    did not move" are different findings and a caller must be able to tell them apart.
    """
    sets = [set(s) for s in selections]
    movements: dict[str, float] = {}
    for f, name in enumerate(factor_names):
        buckets: dict[str, list[int]] = {}
        for i, row in enumerate(design):
            key = "\x1f".join(_level_id(row[j]) for j in range(len(factor_names)) if j != f)
            buckets.setdefault(key, []).append(i)
        shifts = [
            jaccard_shift(sets[a], sets[b])
            for rows in buckets.values()
            for x, a in enumerate(rows)
            for b in rows[x + 1 :]
        ]
        if shifts:
            movements[name] = float(np.mean(shifts))
    return movements


def membership_matrix(selections: Sequence[Iterable[str]]) -> tuple[np.ndarray, list[str]]:
    """Turn a list of priority sets into a universes-by-units 0/1 matrix.

    Each column is one unit's membership across every configuration. A unit selected in every
    configuration, or in none, has zero variance and therefore cannot be moved by any choice;
    those columns are kept here and weighted out later rather than dropped, so the count of
    units that never move stays reportable.
    """
    units = sorted({u for sel in selections for u in sel})
    index = {u: j for j, u in enumerate(units)}
    matrix = np.zeros((len(selections), len(units)), dtype=np.float64)
    for i, sel in enumerate(selections):
        for u in sel:
            matrix[i, index[u]] = 1.0
    return matrix, units


def design_is_complete(design: Sequence[Sequence[Any]],
                       factor_names: Sequence[str] | None = None) -> tuple[bool, str]:
    """Whether ``design`` is the full Cartesian product of the levels it contains.

    The exactness of the decomposition below rests on this and on nothing else, so it is worth
    checking rather than assuming. It is assumed on the agent path in particular: a replay
    configuration whose analysis crashes is excluded, for a good reason -- scoring a crash as an
    empty priority set would make a broken alternative look like a dramatic effect -- and the
    exclusion silently leaves an incomplete product behind.

    ``factor_names`` is optional and only affects the message, but a warning naming
    ``exposure_construct`` is actionable where one naming ``factor 0`` is not.

    Returns the verdict and, when it fails, which factors carry the imbalance, because that is
    what decides whether the numbers can still be read: an effect reported for a factor with
    equal cell counts is on firmer ground than one reported for a factor missing a quarter of
    its cells.
    """
    if not design:
        return False, "no configurations at all"
    levels = [sorted({_level_id(row[f]) for row in design}) for f in range(len(design[0]))]
    expected = 1
    for column in levels:
        expected *= len(column)
    distinct = {tuple(_level_id(value) for value in row) for row in design}
    if expected == len(design) and len(distinct) == len(design):
        return True, ""

    lopsided = []
    for f, column in enumerate(levels):
        counts = {level: sum(1 for row in design if _level_id(row[f]) == level) for level in column}
        if len(set(counts.values())) > 1:
            named = factor_names[f] if factor_names and f < len(factor_names) else f"factor {f}"
            lopsided.append(f"{named} ({'/'.join(str(counts[l]) for l in column)})")
    detail = "; ".join(lopsided) if lopsided else "cells missing without unbalancing any factor"
    return False, f"{len(design)} of {expected} configurations present -- {detail}"


def exact_sobol_indices(
    design: Sequence[Sequence[Any]],
    outcomes: np.ndarray,
    factor_names: Sequence[str],
) -> list[Effect]:
    """Decompose the variance of ``outcomes`` over a complete factorial ``design``.

    Because the design is a complete Cartesian product of categorical factors, the Sobol
    indices are computed **exactly** by conditional averaging rather than estimated by
    sampling. There is no estimator error and no convergence question, which is the whole
    reason for enumerating the product instead of drawing from it.

    **That holds only while the product is complete**, and a caller that drops configurations
    leaves an incomplete one. This function still computes indices over what it is given --
    unbalanced conditional averages beat no measurement -- but the exactness is gone, and
    :func:`design_is_complete` is how a caller finds out before reporting the numbers as exact.

    Two numbers per factor. The **first-order** index is the share of variance the factor
    explains alone. The **total-effect** index is the share it explains including every
    interaction it takes part in. A one-at-a-time analysis only ever recovers the first, so a
    factor that is inert alone and large in combination is reported as harmless by the method
    most sensitivity analyses use.

    ``outcomes`` is a universes-by-units matrix of 0/1 membership. Indices are computed per
    unit and then combined weighted by each unit's own variance, so units that never move
    contribute nothing rather than diluting the result toward zero. A plain average over units
    would be dominated by the many tracts nobody was ever going to act on.
    """
    n_universes = outcomes.shape[0]
    if n_universes != len(design):
        raise ValueError(
            f"design has {len(design)} rows but outcomes has {n_universes}; the decomposition "
            "is only exact when every configuration in the product is present exactly once"
        )

    levels = np.asarray(
        [[_level_id(row[f]) for f in range(len(factor_names))] for row in design], dtype=object
    )
    total_var = outcomes.var(axis=0)
    live = total_var > 0
    if not live.any():
        return [Effect(choice=n, first_order=0.0, total_effect=0.0) for n in factor_names]
    weights = total_var[live]
    weights = weights / weights.sum()

    effects: list[Effect] = []
    for f, name in enumerate(factor_names):
        column = levels[:, f]
        first = _conditional_variance_share(outcomes[:, live], column, total_var[live])
        complement = np.array(
            ["\x1f".join(map(str, row)) for row in np.delete(levels, f, axis=1)], dtype=object
        )
        residual = _conditional_variance_share(outcomes[:, live], complement, total_var[live])
        effects.append(
            Effect(
                choice=name,
                first_order=float(np.dot(weights, first)),
                total_effect=float(np.dot(weights, 1.0 - residual)),
            )
        )
    return effects


def _level_id(value: Any) -> str:
    """A stable, hashable label for a factor level.

    Levels arrive as whatever the choice recorded: a string, an integer, a dict of weights.
    Grouping needs equality, and a dict is not hashable, so everything is normalised to its
    repr rather than assuming the caller passed something convenient.
    """
    if isinstance(value, dict):
        return repr(sorted(value.items()))
    return repr(value)


def _conditional_variance_share(
    outcomes: np.ndarray, grouping: np.ndarray, total_var: np.ndarray
) -> np.ndarray:
    """Var over group means of ``outcomes``, divided by total variance, per unit."""
    groups: dict[Any, list[int]] = {}
    for i, key in enumerate(grouping):
        groups.setdefault(key, []).append(i)
    means = np.stack([outcomes[idx].mean(axis=0) for idx in groups.values()])
    sizes = np.array([len(idx) for idx in groups.values()], dtype=np.float64)
    weights = sizes / sizes.sum()
    grand = np.dot(weights, means)
    between = np.dot(weights, (means - grand) ** 2)
    return np.clip(between / total_var, 0.0, 1.0)


def run(
    score: Callable[[dict[str, Any]], Iterable[str]],
    choices: Sequence[Choice],
    *,
    resample: Callable[[int], Iterable[str]] | None = None,
    draws: int = 500,
    manifest: Manifest | None = None,
) -> Sensitivity:
    """Measure the noise floor and every recorded choice's effect on the priority set.

    ``score`` maps a configuration, one level per choice, to the resulting priority set.
    ``resample`` redraws the input data within its published margins of error and returns the
    priority set, with no analytic choice changed; when it is omitted the floor is zero and
    the result says so, because a floor that was never measured must not be reported as a
    small one.

    The full Cartesian product of the recorded alternatives is enumerated, so the indices are
    exact. ``converged`` is set because an exhaustive design has nothing to converge to.
    """
    configurations = [
        dict(zip([c.name for c in choices], levels))
        for levels in itertools.product(*[[c.taken, *c.alternatives] for c in choices])
    ]
    selections = [score(config) for config in configurations]
    matrix, _ = membership_matrix(selections)
    design = [[config[c.name] for c in choices] for config in configurations]
    effects = exact_sobol_indices(design, matrix, [c.name for c in choices])
    movements = per_choice_movement(design, selections, [c.name for c in choices])
    for effect in effects:
        effect.movement = movements.get(effect.choice)

    floor = 0.0
    floor_detail: dict[str, float] = {}
    if resample is not None:
        baseline = selections[0]
        floor_detail = noise_floor(baseline, resample, draws=draws)
        floor = floor_detail["floor"]
    elif manifest is not None:
        manifest.note(
            "measure: no noise floor was computed because no resampler was supplied, so every "
            "effect below is reported against a floor of zero and none of them has been shown "
            "to exceed the data's own uncertainty"
        )

    if manifest is not None:
        for choice in choices:
            for effect in effects:
                if effect.choice == choice.name:
                    choice.first_order = effect.first_order
                    choice.total_effect = effect.total_effect
                    choice.movement = effect.movement
        manifest.note(
            f"measure: {len(configurations)} configurations enumerated exactly over "
            f"{len(choices)} recorded choices; noise floor {floor:.3f}"
        )

    # Complete by construction on this path: the product is enumerated and every configuration
    # is scored, so nothing can be missing without ``score`` having raised, which propagates.
    # Stated rather than left to the default, because the agent path reaches the same
    # decomposition through a filter and cannot say this.
    sensitivity = Sensitivity(noise_floor=floor, effects=effects, converged=True,
                              complete_design=True)
    sensitivity.floor_detail = floor_detail  # type: ignore[attr-defined]
    return sensitivity
