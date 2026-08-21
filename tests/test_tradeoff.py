"""Tests for beacon.analysis.tradeoff.

Every fixture is hand-computed in its test's docstring or inline comments, not just asserted
against whatever the code happens to produce, so a change in behaviour shows up as a wrong
number rather than a silently updated expectation.
"""

from __future__ import annotations

import pytest

from beacon.analysis.tradeoff import (
    pareto_front,
    record_operating_weight,
    stability,
    weight_sweep,
)
from beacon.manifest import ChoiceKind, Manifest, Settlement

# --------------------------------------------------------------------------------------
# pareto_front
# --------------------------------------------------------------------------------------


def test_pareto_front_staircase_by_inspection():
    """A five-unit staircase frontier must match the hand-computed set, laggard excluded."""
    candidates = {
        "p1": {"a": 10.0, "b": 1.0},
        "p2": {"a": 8.0, "b": 4.0},
        "p3": {"a": 5.0, "b": 5.0},
        "p4": {"a": 1.0, "b": 10.0},
        "p5": {"a": 3.0, "b": 2.0},  # dominated by p3: 5 >= 3 and 5 >= 2, strictly on both
    }
    objectives = {"a": "max", "b": "max"}
    assert set(pareto_front(candidates, objectives)) == {"p1", "p2", "p3", "p4"}


def test_pareto_front_dominated_excluded_tie_kept():
    """A unit dominated by a tie-plus-win must be excluded; the tying winner must be kept."""
    candidates = {
        "t1": {"a": 5.0, "b": 5.0},
        "t2": {"a": 5.0, "b": 8.0},  # ties t1 on a, strictly better on b: dominates t1
        "t3": {"a": 1.0, "b": 1.0},  # strictly behind both: dominated outright
    }
    objectives = {"a": "max", "b": "max"}
    assert pareto_front(candidates, objectives) == ["t2"]


def test_pareto_front_mixed_directions():
    """Mixed max/min directions must both be honoured, not just the maximised one."""
    candidates = {
        "a": {"risk": 10.0, "cost": 5.0},
        "b": {"risk": 8.0, "cost": 3.0},
        "c": {"risk": 6.0, "cost": 6.0},  # dominated: a and b both beat it on risk and cost
        "d": {"risk": 4.0, "cost": 2.0},
        "e": {"risk": 2.0, "cost": 8.0},  # dominated by d: 4 >= 2 and 2 <= 8, strictly both
    }
    objectives = {"risk": "max", "cost": "min"}
    assert set(pareto_front(candidates, objectives)) == {"a", "b", "d"}


def test_pareto_front_empty_input():
    """An empty candidate set returns an empty frontier instead of raising."""
    assert pareto_front({}, {"a": "max"}) == []


def test_pareto_front_single_candidate():
    """The sole candidate can never be dominated and must be the whole frontier."""
    candidates = {"only": {"a": 5.0, "b": 3.0}}
    objectives = {"a": "max", "b": "min"}
    assert pareto_front(candidates, objectives) == ["only"]


def test_pareto_front_all_identical_candidates():
    """Candidates tied on every objective dominate nothing and must all survive."""
    candidates = {
        "x": {"a": 5.0, "b": 5.0},
        "y": {"a": 5.0, "b": 5.0},
        "z": {"a": 5.0, "b": 5.0},
    }
    objectives = {"a": "max", "b": "max"}
    assert pareto_front(candidates, objectives) == ["x", "y", "z"]


def test_pareto_front_rejects_unknown_direction():
    """An unknown direction string must fail loudly instead of ranking silently."""
    candidates = {"a": {"x": 1.0}, "b": {"x": 2.0}}
    with pytest.raises(ValueError):
        pareto_front(candidates, {"x": "sideways"})


# --------------------------------------------------------------------------------------
# weight_sweep
# --------------------------------------------------------------------------------------


def test_weight_sweep_endpoints_match_single_objective_ranking():
    """At weight 0 and weight 1 the sweep must match plain single-objective ranking."""
    candidates = {
        "u1": {"a": 10.0, "b": 1.0},
        "u2": {"a": 1.0, "b": 10.0},
        "u3": {"a": 5.0, "b": 5.0},
        "u4": {"a": 3.0, "b": 3.0},
    }
    objectives = {"a": "max", "b": "max"}
    sweep = weight_sweep(candidates, objectives, budget_k=1, steps=2)
    assert [point.weight for point in sweep] == [0.0, 1.0]
    assert sweep[0].selected == ["u2"]  # weight 0 is pure b: u2 has the top b score
    assert sweep[0].achieved == {"a": 1.0, "b": 10.0}
    assert sweep[1].selected == ["u1"]  # weight 1 is pure a: u1 has the top a score
    assert sweep[1].achieved == {"a": 10.0, "b": 1.0}


def test_weight_sweep_requires_exactly_two_objectives():
    """weight_sweep must reject anything but exactly two objectives."""
    candidates = {"a": {"x": 1.0}, "b": {"x": 2.0}}
    with pytest.raises(ValueError):
        weight_sweep(candidates, {"x": "max"}, budget_k=1)


def test_weight_sweep_empty_candidates_does_not_crash():
    """An empty candidate set must not crash the normalisation step's division."""
    sweep = weight_sweep({}, {"a": "max", "b": "max"}, budget_k=2, steps=3)
    assert len(sweep) == 3
    assert all(point.selected == [] for point in sweep)
    assert all(point.achieved == {"a": 0.0, "b": 0.0} for point in sweep)


# --------------------------------------------------------------------------------------
# stability
# --------------------------------------------------------------------------------------


def test_invariant_set_is_subset_of_every_selection():
    """The invariant set must be a literal subset of every sweep point's selection."""
    candidates = {
        "u0": {"a": 10.0, "b": 10.0},  # dominant on both: expected to be invariant
        "u1": {"a": 9.0, "b": 1.0},
        "u2": {"a": 1.0, "b": 9.0},
        "u3": {"a": 5.0, "b": 5.0},
        "u4": {"a": 2.0, "b": 2.0},
        "u5": {"a": 0.0, "b": 0.0},
    }
    objectives = {"a": "max", "b": "max"}
    sweep = weight_sweep(candidates, objectives, budget_k=2, steps=5)
    result = stability(sweep)

    invariant = set(result["invariant_set"])
    assert invariant, "this fixture was built so u0 is always selected"
    for point in sweep:
        assert invariant <= set(point.selected)

    # hand-computed: selections are {u0,u2},{u0,u2},{u0,u1},{u0,u1},{u0,u1} at
    # weights 0, .25, .5, .75, 1.0, so only u0 survives in every selection.
    assert result["invariant_set"] == ["u0"]
    assert set(result["contested_set"]) == {"u1", "u2"}
    assert len(result["switch_points"]) == 1
    assert result["switch_points"][0]["shift"] == pytest.approx(2 / 3)


def test_aligned_objectives_produce_no_switch_point():
    """Perfectly aligned objectives must yield zero switch points, not an invented one."""
    # recovery is a positive affine transform of safety, so min-max normalisation makes
    # the two objectives identical at every weight and the ranking cannot ever change.
    a_scores = [10.0, 8.0, 6.0, 4.0, 2.0, 0.0]
    candidates = {
        f"v{i}": {"safety": a, "recovery": 2 * a + 5.0} for i, a in enumerate(a_scores)
    }
    objectives = {"safety": "max", "recovery": "max"}
    sweep = weight_sweep(candidates, objectives, budget_k=3, steps=5)

    for point in sweep:
        assert point.selected == ["v0", "v1", "v2"]

    result = stability(sweep)
    assert result["switch_points"] == []
    assert result["invariant_set"] == ["v0", "v1", "v2"]
    assert result["contested_set"] == []


def test_opposed_objectives_produce_a_switch_point():
    """Perfectly opposed objectives must yield at least one full-replacement switch point."""
    # recovery is the mirror image of safety (recovery = 10 - safety), so the top-k
    # favoured near weight 0 is the complete opposite of the top-k favoured near weight 1.
    a_scores = [10.0, 8.0, 6.0, 4.0, 2.0]
    candidates = {f"u{i}": {"safety": a, "recovery": 10.0 - a} for i, a in enumerate(a_scores)}
    objectives = {"safety": "max", "recovery": "max"}
    sweep = weight_sweep(candidates, objectives, budget_k=2, steps=5)
    result = stability(sweep)

    assert len(result["switch_points"]) >= 1
    # hand-computed: {u3,u4} at weights 0 and .25, then {u0,u1} at .5, .75 and 1.0: one
    # fully-disjoint switch between weight .25 and weight .5.
    assert len(result["switch_points"]) == 1
    assert result["switch_points"][0]["shift"] == pytest.approx(1.0)


def test_stability_of_empty_sweep():
    """An empty sweep must report empty results, not raise on an empty intersection."""
    result = stability([])
    assert result == {"invariant_set": [], "contested_set": [], "switch_points": []}


# --------------------------------------------------------------------------------------
# record_operating_weight
# --------------------------------------------------------------------------------------


def test_record_operating_weight_files_a_value_choice():
    """record_operating_weight must file a VALUE choice with the sweep's alternatives."""
    candidates = {
        "a": {"x": 1.0, "y": 2.0},
        "b": {"x": 2.0, "y": 1.0},
        "c": {"x": 0.5, "y": 0.5},
    }
    objectives = {"x": "max", "y": "max"}
    manifest = Manifest(prompt="test run")

    choice, sweep = record_operating_weight(
        manifest, candidates, objectives, budget_k=1, chosen_weight=0.5, steps=3
    )

    assert len(sweep) == 3
    assert choice.kind is ChoiceKind.VALUE
    assert choice.settled_by is Settlement.DEFAULT
    assert choice.taken == 0.5
    assert choice.alternatives == [0.0, 1.0]
    assert manifest.choices == [choice]


def test_record_operating_weight_rejects_measurement_settlement():
    """A value-laden weighting settled by measurement must raise, not be silently allowed."""
    candidates = {"a": {"x": 1.0, "y": 2.0}, "b": {"x": 2.0, "y": 1.0}}
    objectives = {"x": "max", "y": "max"}
    manifest = Manifest(prompt="test run")
    with pytest.raises(ValueError):
        record_operating_weight(
            manifest, candidates, objectives, budget_k=1, settled_by=Settlement.MEASUREMENT
        )
