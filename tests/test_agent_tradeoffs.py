"""The frontier and weight curve on the agent path.

`beacon.analysis.tradeoff` is tested on its own in test_tradeoff.py. What is tested here is the
wiring: that a run which declared competing objectives gets a frontier, that one which did not is
not treated as having failed, and that a partial or degenerate declaration produces something a
reader can interpret rather than a confident-looking artefact.
"""

from __future__ import annotations

import pandas as pd

from beacon.agent import tradeoffs

LOSS = {"name": "economic loss", "column": "eal", "direction": "max"}
VULN = {"name": "social vulnerability", "column": "svi", "direction": "max"}


def _frame() -> pd.DataFrame:
    # a dominates c on both; b and a each win one, so the frontier is a and b.
    return pd.DataFrame(
        {
            "unit": ["a", "b", "c", "d"],
            "economic loss": [500.0, 10.0, 50.0, 100.0],
            "social vulnerability": [0.2, 0.9, 0.1, 0.5],
        }
    )


def test_no_objectives_returns_none_rather_than_an_empty_result():
    """The ordinary case. A caller must be able to tell "nothing to trade" from "trade failed"."""
    assert tradeoffs.compute(None, [], k=2) is None
    assert tradeoffs.compute(_frame(), [], k=2) is None
    assert tradeoffs.compute(_frame(), [LOSS], k=2) is None


def test_the_frontier_holds_what_no_weighting_can_dismiss():
    trade = tradeoffs.compute(_frame(), [LOSS, VULN], k=2)

    assert trade is not None
    assert set(trade.frontier) == {"a", "b", "d"}
    # c loses to a on both and is on nobody's answer.
    assert "c" not in trade.frontier
    assert trade.candidates == 4


def test_two_objectives_produce_a_curve_with_both_extremes():
    trade = tradeoffs.compute(_frame(), [LOSS, VULN], k=1)

    assert trade.has_curve
    weights = [point.weight for point in trade.sweep]
    assert min(weights) == 0.0 and max(weights) == 1.0
    # All weight on loss picks the highest loss; all weight on vulnerability picks the highest.
    assert trade.sweep[-1].selected == ["a"]
    assert trade.sweep[0].selected == ["b"]


def test_three_objectives_get_a_frontier_but_no_curve():
    """A single weight only describes a balance between two things.

    Reported as a frontier rather than refused: the non-dominated set is still exactly the right
    answer over three objectives, and it is the curve alone that does not generalise.
    """
    frame = _frame().assign(**{"road access": [1.0, 2.0, 3.0, 4.0]})
    third = {"name": "road access", "column": "road", "direction": "min"}

    trade = tradeoffs.compute(frame, [LOSS, VULN, third], k=2)

    assert trade is not None
    assert trade.frontier
    assert trade.sweep == []
    assert not trade.has_curve
    assert "single weight only describes a balance between two" in " ".join(
        tradeoffs.summarise(trade)
    )


def test_units_missing_a_value_are_dropped_not_compared_on_a_partial_record():
    """Comparing a unit as though a missing value were zero decides a budget on a guess."""
    frame = _frame()
    frame.loc[frame["unit"] == "b", "social vulnerability"] = None

    trade = tradeoffs.compute(frame, [LOSS, VULN], k=2)

    assert trade.candidates == 3
    assert "b" not in trade.frontier


def test_no_usable_rows_is_reported_as_such_rather_than_as_no_objectives():
    """Declared objectives that no unit has values on is a problem worth seeing.

    Returning None here would make it indistinguishable from a run that never declared any.
    """
    frame = _frame()
    frame["social vulnerability"] = None

    trade = tradeoffs.compute(frame, [LOSS, VULN], k=2)

    assert trade is not None
    assert trade.candidates == 0
    assert trade.frontier == []


def test_the_summary_says_what_the_weighting_decides_not_what_it_is():
    trade = tradeoffs.compute(_frame(), [LOSS, VULN], k=2)
    text = " ".join(tradeoffs.summarise(trade, unit_word="tracts"))

    assert "economic loss against social vulnerability" in text
    assert "non-dominated frontier" in text
    # The invariant/contested split is the part a person adjusting a weight acts on.
    assert "selected at all of them" in text


def test_objectives_naming_columns_absent_from_the_frame_yield_nothing():
    """Defensive: the frame is written by one function and read by another, so they can drift."""
    assert tradeoffs.compute(_frame(), [LOSS, {**VULN, "name": "not here"}], k=2) is None
