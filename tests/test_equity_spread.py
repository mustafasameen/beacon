"""Whether a group is served should not depend on which defensible reading the run happened to take.

These tests build sweeps whose answer is known by construction: a set of units, a set of groups
with populations placed deliberately, and configurations that select different units. What is
checked is that a group whose reach the configurations move is reported as moved, and a group
whose reach they leave alone is not.
"""

from __future__ import annotations

import pandas as pd
import pytest

from beacon.measure.equity_spread import EquitySpread, GroupSpread, measure, report


def _units() -> pd.DataFrame:
    """Four tracts. Group A is concentrated in the first two, group B is spread evenly."""
    return pd.DataFrame(
        {
            "GEOID": ["t1", "t2", "t3", "t4"],
            "group_a": [50, 50, 0, 0],
            "group_b": [25, 25, 25, 25],
            "group_absent": [0, 0, 0, 0],
        }
    )


def test_a_group_the_configurations_move_is_reported_as_moved():
    """One configuration selects where group A lives, the other selects where it does not."""
    spread = measure(
        _units(),
        [["t1", "t2"], ["t3", "t4"]],
        unit_column="GEOID",
        group_columns=["group_a", "group_b"],
    )

    a = next(g for g in spread.groups if g.group == "group_a")
    b = next(g for g in spread.groups if g.group == "group_b")

    assert (a.lowest, a.highest) == (0.0, 1.0)   # fully reached, then missed entirely
    assert a.spread == 1.0
    assert b.spread == 0.0                        # evenly spread: both halves reach half of it
    assert spread.widest.group == "group_a"


def test_a_group_no_configuration_moves_is_not_reported_as_moved():
    """Every configuration reaches the same share, so nothing about this group was decided."""
    spread = measure(
        _units(),
        [["t1", "t3"], ["t2", "t4"], ["t1", "t4"]],
        unit_column="GEOID",
        group_columns=["group_b"],
    )

    assert spread.groups[0].spread == 0.0
    assert spread.exceeding(0.0) == []


def test_exclusion_is_weighted_by_population_rather_than_by_unit_count():
    """A tract holding most of a group must count for more than one holding almost none."""
    units = pd.DataFrame(
        {"GEOID": ["t1", "t2"], "group_a": [900, 100]}
    )

    spread = measure(units, [["t1"], ["t2"]], unit_column="GEOID", group_columns=["group_a"])

    assert spread.groups[0].lowest == pytest.approx(0.10)   # selecting t1 misses 10%
    assert spread.groups[0].highest == pytest.approx(0.90)  # selecting t2 misses 90%


def test_the_delivered_answer_is_placed_inside_the_range_it_could_have_taken():
    spread = measure(
        _units(),
        [["t1", "t2"], ["t3", "t4"]],
        unit_column="GEOID",
        group_columns=["group_a"],
        delivered=["t1", "t2"],
    )

    group = spread.groups[0]
    assert group.delivered == 0.0
    assert group.delivered_is_favourable is True


def test_a_delivered_answer_at_the_bad_end_of_its_range_is_reported_as_such():
    spread = measure(
        _units(),
        [["t1", "t2"], ["t3", "t4"]],
        unit_column="GEOID",
        group_columns=["group_a"],
        delivered=["t3", "t4"],
    )

    assert spread.groups[0].delivered_is_favourable is False


def test_a_group_with_nobody_in_it_is_named_rather_than_reported_as_perfectly_served():
    """Dividing by an empty population would make an absent group look fully reached."""
    spread = measure(
        _units(),
        [["t1"], ["t3"]],
        unit_column="GEOID",
        group_columns=["group_a", "group_absent"],
    )

    assert spread.undefined == ["group_absent"]
    assert [g.group for g in spread.groups] == ["group_a"]
    assert "group_absent" in report(spread)


def test_the_margin_comes_from_the_caller_so_the_floor_can_be_the_runs_own():
    spread = measure(
        _units(),
        [["t1", "t2"], ["t3", "t4"]],
        unit_column="GEOID",
        group_columns=["group_a", "group_b"],
    )

    assert [g.group for g in spread.exceeding(0.5)] == ["group_a"]
    assert spread.exceeding(1.5) == []


def test_a_configuration_that_selected_nothing_is_left_out_of_the_range():
    """A failed replay selects nothing, which is not a targeting decision that excluded anyone."""
    spread = measure(
        _units(),
        [["t1", "t2"], [], ["t1", "t2"]],
        unit_column="GEOID",
        group_columns=["group_a"],
    )

    assert spread.configurations == 2
    assert spread.groups[0].spread == 0.0


def test_a_missing_column_says_which_one_and_what_the_frame_has():
    with pytest.raises(ValueError, match=r"group_c.*GEOID"):
        measure(_units(), [["t1"]], unit_column="GEOID", group_columns=["group_c"])


def test_the_report_orders_groups_by_how_far_their_reach_moved():
    spread = measure(
        _units(),
        [["t1", "t2"], ["t3", "t4"]],
        unit_column="GEOID",
        group_columns=["group_b", "group_a"],
        delivered=["t1", "t2"],
    )

    text = report(spread, margin=0.5)
    assert text.index("group_a") < text.index("group_b")
    assert "decided by the analysis" in text
    assert "0.000" in text  # the delivered column is populated


def test_a_run_where_nothing_moved_says_so_against_the_floor():
    spread = measure(_units(), [["t1", "t3"], ["t2", "t4"]],
                     unit_column="GEOID", group_columns=["group_b"])

    assert "No group's exclusion moved further" in report(spread, margin=0.1)
    assert report(EquitySpread()) == "No groups measured."


def test_spread_of_a_single_configuration_is_zero_rather_than_undefined():
    """One configuration is a description, and it should read as one: nothing was varied."""
    spread = measure(_units(), [["t1"]], unit_column="GEOID", group_columns=["group_a"])

    assert spread.groups[0].spread == 0.0
    assert spread.groups[0].delivered_is_favourable is None
    assert GroupSpread("g", 0.2, 0.2).delivered_is_favourable is None
