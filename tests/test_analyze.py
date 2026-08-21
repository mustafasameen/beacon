"""Tests for beacon.stages.s06_analyze: one ranking per definition of "at risk", and
the core they agree on.

State objects are built in memory from plain pandas DataFrames; nothing here touches a
real pipeline run, a real dataset, or the network. Where a specific number matters, the
fixture is constructed so the expected ranking follows by hand from how the columns
were built, not from whatever the code happens to produce.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beacon.manifest import ChoiceKind, Manifest, Settlement
from beacon.stages.contracts import Frame, Ranking, State
from beacon.stages.s06_analyze import (
    ECONOMIC_LOSS_COL,
    ELEVATION_PREFIX,
    FLOOD_EXPOSURE_COL,
    SOCIAL_VULNERABILITY_COL,
    MissingColumnError,
    exactly_one_of,
    pairwise_overlap,
    robust_core_of,
    run,
)

#: The alignment stage names this column after the statistic it took. These fixtures use a
#: minimum, which is the statistic that stage actually takes for flood.
_ELEV_COL = ELEVATION_PREFIX + "min_m"

# --------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------


def _frame() -> Frame:
    return Frame(objective="prioritize flood mitigation", hazard="flood", region="Test County")


def _manifest() -> Manifest:
    return Manifest(prompt="rank census tracts by flood risk")


def _state(units: pd.DataFrame) -> State:
    return State(layers={}, units=units, epsg=5070)


def _monotone_units(n: int, *, loss_aligned: bool) -> pd.DataFrame:
    """Build an n-tract frame where vulnerability, mapped flood share, and inverted
    elevation all increase strictly with the tract index.

    ``loss`` either increases with the index too (``loss_aligned=True``), or decreases
    with it (``loss_aligned=False``). Every definition in s06_analyze is a monotonic
    combination of these columns, so this one knob is enough to force all four
    rankings into either full agreement or a guaranteed split between the
    vulnerability-led and loss-led definitions, which is what the aligned and opposed
    tests below rely on.
    """
    n_minus_1 = n - 1
    idx = np.arange(n, dtype=float)
    vulnerability = idx / n_minus_1
    flood_share = idx / n_minus_1
    elevation = n_minus_1 - idx  # decreasing, so inverted-elevation susceptibility rises with idx
    if loss_aligned:
        loss = 1_000.0 + idx * 10_000.0
    else:
        loss = 1_000.0 + (n_minus_1 - idx) * 10_000.0
    return pd.DataFrame(
        {
            SOCIAL_VULNERABILITY_COL: vulnerability,
            ECONOMIC_LOSS_COL: loss,
            FLOOD_EXPOSURE_COL: flood_share,
            _ELEV_COL: elevation,
        },
        index=[f"T{i:04d}" for i in range(n)],
    )


# --------------------------------------------------------------------------------------
# structural properties of a run
# --------------------------------------------------------------------------------------


def test_run_produces_four_distinct_rankings():
    """If a definition were dropped, merged with another, or produced under a
    duplicate name, downstream code expecting one ranking per reading of "at risk"
    would silently see fewer than four."""
    state = _state(_monotone_units(60, loss_aligned=False))
    analysis = run(state, _frame(), _manifest())

    assert len(analysis.rankings) == 4
    assert len({r.definition for r in analysis.rankings}) == 4


def test_robust_core_is_a_subset_of_every_rankings_top_k():
    """If the robust core ever included a unit missing from even one definition's
    top-k, it would misrepresent something as agreed upon that one definition actually
    rejected, which is the one property the robust core must never violate."""
    state = _state(_monotone_units(60, loss_aligned=False))
    analysis = run(state, _frame(), _manifest())

    for ranking in analysis.rankings:
        assert set(analysis.robust_core) <= set(ranking.top_k)


# --------------------------------------------------------------------------------------
# the robust core under constructed agreement and disagreement
# --------------------------------------------------------------------------------------


def test_perfectly_aligned_signals_give_a_robust_core_equal_to_the_whole_top_k():
    """When vulnerability, loss, flood exposure, and elevation all favour the same
    tracts, every definition is a monotonic function of the same underlying order, so
    all four top-k lists must coincide and the robust core must equal that shared
    top-k exactly, not some smaller intersection of it."""
    n, k = 40, 10
    state = _state(_monotone_units(n, loss_aligned=True))
    analysis = run(state, _frame(), _manifest(), top_k=k)

    expected_top = {f"T{i:04d}" for i in range(n - k, n)}
    for ranking in analysis.rankings:
        assert len(ranking.top_k) == k
        assert set(ranking.top_k) == expected_top
    assert set(analysis.robust_core) == expected_top


def test_opposed_signals_give_an_empty_robust_core():
    """When loss favours the tracts every other signal disfavours, the
    vulnerability-first and loss-first top-k sets are disjoint by construction, and
    since the robust core requires agreement across all four definitions it is a
    subset of that disjoint intersection, so it must come out empty."""
    n, k = 40, 10
    state = _state(_monotone_units(n, loss_aligned=False))
    analysis = run(state, _frame(), _manifest(), top_k=k)

    by_name = {r.definition: r for r in analysis.rankings}
    vulnerability_first = set(by_name["social_vulnerability_first"].top_k)
    loss_first = set(by_name["economic_loss_first"].top_k)

    assert vulnerability_first.isdisjoint(loss_first)
    assert analysis.robust_core == []


# --------------------------------------------------------------------------------------
# failure modes
# --------------------------------------------------------------------------------------


def test_missing_column_raises_a_clear_error_not_a_bare_key_error():
    """A dropped input column must fail at the boundary with a named, actionable
    message; if this regressed to a plain dict lookup, the failure would instead
    surface as a KeyError from deep inside a normalization formula, which
    MissingColumnError (a ValueError, never a KeyError) cannot be mistaken for."""
    units = _monotone_units(20, loss_aligned=True).drop(columns=[FLOOD_EXPOSURE_COL])
    state = _state(units)

    with pytest.raises(MissingColumnError, match=FLOOD_EXPOSURE_COL):
        run(state, _frame(), _manifest())


# --------------------------------------------------------------------------------------
# recorded choices
# --------------------------------------------------------------------------------------


def test_stakeholder_weighting_is_recorded_as_a_default_settled_value_choice():
    """If the stakeholder weighting were ever recorded as TECHNICAL, or settled by
    measurement instead of DEFAULT, an unelicited illustrative weighting would be
    reported as though evidence, rather than an unreviewed placeholder, had set it."""
    state = _state(_monotone_units(30, loss_aligned=False))
    manifest = _manifest()

    run(state, _frame(), manifest)

    choice = next(c for c in manifest.choices if c.name == "stakeholder_weighting")
    assert choice.kind is ChoiceKind.VALUE
    assert choice.settled_by is Settlement.DEFAULT


# --------------------------------------------------------------------------------------
# normalization actually matters
# --------------------------------------------------------------------------------------


def test_normalization_changes_the_equal_weighted_ranking():
    """Hand-computed: unit A has the single highest raw loss and the lowest possible
    vulnerability; unit B has the second-highest loss and the highest possible
    vulnerability, only $100,000 of loss behind A. Combined raw, loss's ~10,000,000
    magnitude swamps vulnerability's [0, 1] range entirely (vulnerability can move a
    raw combination by at most 0.5, far less than the gap between any two of these
    loss values), so an unnormalized average, like economic_loss_first, ranks A on
    top. Once both columns are rescaled to [0, 1] before combining, A and B are close
    on normalized loss (1.0 vs 0.9897) but B's vulnerability advantage (1.0 vs 0.0, the
    whole normalized range) dominates, and B overtakes A. If equal_weighted_composite
    combined raw values instead of normalizing first, it would match
    economic_loss_first exactly instead of disagreeing with it here."""
    units = pd.DataFrame(
        {
            SOCIAL_VULNERABILITY_COL: [0.0, 1.0, 0.5, 0.5, 0.5, 0.5],
            ECONOMIC_LOSS_COL: [
                10_000_000.0,
                9_900_000.0,
                5_000_000.0,
                4_000_000.0,
                1_000_000.0,
                320_000.0,
            ],
            FLOOD_EXPOSURE_COL: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            _ELEV_COL: [20.0, 20.0, 20.0, 20.0, 20.0, 20.0],
        },
        index=["A", "B", "C", "D", "E", "F"],
    )
    state = _state(units)

    analysis = run(state, _frame(), _manifest(), top_k=1)
    by_name = {r.definition: r for r in analysis.rankings}

    assert by_name["economic_loss_first"].top_k == ["A"]
    assert by_name["equal_weighted_composite"].top_k == ["B"]


# --------------------------------------------------------------------------------------
# the set-combination helpers, exercised directly
# --------------------------------------------------------------------------------------


def test_robust_core_exactly_one_and_pairwise_overlap_on_hand_built_rankings():
    """Exercises the three set-combination helpers directly against hand-built top-k
    lists, independent of run(), so a break in any one of them shows up on its own
    instead of only being visible indirectly through a full pipeline run. u1 sits in
    all four top-k lists, u2 in three of the four, and u3 through u7 each in exactly
    one, which is enough to pin down robust_core_of, exactly_one_of, and every
    interesting cell of pairwise_overlap by hand."""
    rankings = [
        Ranking(definition="d1", scores={}, top_k=["u1", "u2", "u3"]),
        Ranking(definition="d2", scores={}, top_k=["u1", "u2", "u4"]),
        Ranking(definition="d3", scores={}, top_k=["u1", "u2", "u5"]),
        Ranking(definition="d4", scores={}, top_k=["u1", "u6", "u7"]),
    ]

    assert robust_core_of(rankings) == ["u1"]
    assert set(exactly_one_of(rankings)) == {"u3", "u4", "u5", "u6", "u7"}

    overlap = pairwise_overlap(rankings)
    assert overlap["d1"]["d1"] == 3  # a ranking fully overlaps itself
    assert overlap["d1"]["d2"] == 2  # u1 and u2 shared
    assert overlap["d1"]["d4"] == 1  # only u1 shared
    assert overlap["d1"]["d2"] == overlap["d2"]["d1"]  # the table is symmetric
