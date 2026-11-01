"""The exact variance decomposition, checked against cases with known closed-form answers.

The design is a complete Cartesian product of categorical factors, so the Sobol indices are
exact rather than estimated. That means these tests can assert equality rather than a
tolerance, and any drift is a real defect rather than sampling noise.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.measure.sensitivity import (
    per_choice_movement,
    exact_sobol_indices,
    jaccard_shift,
    membership_matrix,
    noise_floor,
)
from beacon.measure import sensitivity


def _indices(fn, levels):
    design = [list(c) for c in itertools.product(*levels)]
    outcomes = np.array([[float(fn(*row))] for row in design])
    effects = exact_sobol_indices(design, outcomes, [f"X{i + 1}" for i in range(len(levels))])
    return {e.choice: (e.first_order, e.total_effect) for e in effects}


def test_single_driver_takes_all_the_variance():
    """If a factor that solely determines the outcome did not score 1.0, the decomposition
    would understate every real effect."""
    got = _indices(lambda a, b: a, [[0, 1], [0, 1]])
    assert got["X1"] == pytest.approx((1.0, 1.0))
    assert got["X2"] == pytest.approx((0.0, 0.0))


def test_pure_interaction_is_invisible_first_order_and_total_at_one():
    """The reason this stage exists. Under exclusive-or neither factor moves the outcome on
    its own, so a one-at-a-time analysis reports both as harmless, while together they decide
    it completely. First-order must be 0 and total-effect must be 1; if this ever regresses,
    the audit silently reverts to the method it was built to replace."""
    got = _indices(lambda a, b: a ^ b, [[0, 1], [0, 1]])
    assert got["X1"] == pytest.approx((0.0, 1.0))
    assert got["X2"] == pytest.approx((0.0, 1.0))


def test_additive_factors_have_no_interaction_gap():
    """With no interaction, first-order and total-effect must coincide and the first-order
    shares must sum to one. A gap here would invent interactions that do not exist."""
    got = _indices(lambda a, b: a + b, [[0, 1], [0, 1]])
    assert got["X1"] == pytest.approx((0.5, 0.5))
    assert got["X2"] == pytest.approx((0.5, 0.5))
    assert got["X1"][0] + got["X2"][0] == pytest.approx(1.0)


def test_an_inert_factor_scores_zero_on_both():
    """A choice nothing depends on must be reported as harmless, or the routing gate would
    escalate decisions that do not need a person."""
    got = _indices(lambda a, b, c: a, [[0, 1], [0, 1, 2], [0, 1]])
    assert got["X2"] == pytest.approx((0.0, 0.0))
    assert got["X3"] == pytest.approx((0.0, 0.0))


def test_a_constant_outcome_yields_no_effects():
    """Zero total variance must not divide by zero or manufacture an effect."""
    got = _indices(lambda a, b: 1, [[0, 1], [0, 1]])
    assert got["X1"] == pytest.approx((0.0, 0.0))


def test_design_and_outcome_length_mismatch_raises():
    """The decomposition is only exact over a complete product. Accepting a partial design
    would return numbers that look exact and are not."""
    with pytest.raises(ValueError, match="only exact when every configuration"):
        exact_sobol_indices([[0], [1]], np.zeros((3, 1)), ["X1"])


def test_units_that_never_move_do_not_dilute_the_result():
    """Weighting by each unit's own variance is what keeps the indices interpretable. A plain
    average over units would be dominated by the many tracts nobody was ever going to act on,
    dragging every index toward zero."""
    design = [[a] for a in (0, 1)]
    # unit 0 is decided by the factor; units 1 and 2 are always selected and never move.
    outcomes = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    effects = exact_sobol_indices(design, outcomes, ["X1"])
    assert effects[0].first_order == pytest.approx(1.0)


def test_dict_valued_levels_group_correctly():
    """Weightings are recorded as dicts, which are unhashable. If they failed to group, every
    configuration would look distinct and the factor would appear to explain everything."""
    design = [[{"a": w}] for w in (0.1, 0.1, 0.9, 0.9)]
    outcomes = np.array([[0.0], [0.0], [1.0], [1.0]])
    effects = exact_sobol_indices(design, outcomes, ["weights"])
    assert effects[0].first_order == pytest.approx(1.0)


def test_membership_matrix_shape_and_content():
    """Selections become the outcome matrix. A wrong orientation here would decompose the
    variance across units instead of across configurations."""
    matrix, units = membership_matrix([{"a", "b"}, {"b", "c"}])
    assert units == ["a", "b", "c"]
    assert matrix.shape == (2, 3)
    assert matrix[0].tolist() == [1.0, 1.0, 0.0]


def test_run_enumerates_the_full_product_and_records_effects_on_choices():
    """run() must enumerate taken plus alternatives for every choice. Missing a level makes
    the design incomplete and the indices only approximate, with nothing saying so."""
    choices = [
        Choice(stage="t", name="a", taken=0, alternatives=[1], kind=ChoiceKind.TECHNICAL,
               settled_by=Settlement.DEFAULT, rationale="test"),
        Choice(stage="t", name="b", taken=0, alternatives=[1], kind=ChoiceKind.TECHNICAL,
               settled_by=Settlement.DEFAULT, rationale="test"),
    ]
    seen = []

    def score(config):
        seen.append(config)
        return {"unit"} if config["a"] ^ config["b"] else set()

    manifest = Manifest(prompt="test")
    result = sensitivity.run(score, choices, manifest=manifest)
    assert len(seen) == 4
    assert result.converged is True
    assert result.noise_floor == 0.0
    assert {e.choice: round(e.total_effect, 6) for e in result.effects} == {"a": 1.0, "b": 1.0}
    assert choices[0].total_effect == pytest.approx(1.0)
    assert any("no noise floor was computed" in n for n in manifest.notes)


def test_noise_floor_of_a_stable_resampler_is_zero():
    """If perturbing the inputs never moved the answer, every effect would clear the floor
    and the gate would escalate everything."""
    base = [f"t{i}" for i in range(14)]
    out = noise_floor(base, lambda i: base, draws=50)
    assert out["floor"] == 0.0
    assert out["identical_share"] == 1.0


def test_jaccard_shift_matches_the_closed_form():
    """shift = 2c/(k+c) for equal-size sets differing in c members."""
    a = [f"t{i}" for i in range(20)]
    b = a[:19] + ["x"]
    assert jaccard_shift(a, b) == pytest.approx(2 / 21)


# ---------------------------------------------------------------------------
# The exactness rests on the design being the whole product, and the agent path drops any
# configuration whose analysis crashed. These check that the loss is noticed.
# ---------------------------------------------------------------------------

def test_a_complete_product_is_reported_complete():
    from beacon.measure.sensitivity import design_is_complete

    full = [[a, b] for a in ("area", "loss") for b in ("quartile", "decile")]

    assert design_is_complete(full) == (True, "")


def test_a_product_missing_a_cell_names_the_factors_that_lost_it():
    """The 26 Aug case: 48 of 384 configurations shared three levels and failed together, and
    nothing recorded that the three factors carrying the imbalance were the three largest
    reported effects."""
    from beacon.measure.sensitivity import design_is_complete

    full = [[a, b] for a in ("area", "loss") for b in ("quartile", "decile")]
    short = [row for row in full if row != ["area", "decile"]]

    assert design_is_complete(short) == (
        False, "3 of 4 configurations present -- factor 0 (1/2); factor 1 (1/2)")
    # named, which is the difference between a warning someone can act on and one they cannot
    assert design_is_complete(short, ["construct", "threshold"]) == (
        False, "3 of 4 configurations present -- construct (1/2); threshold (1/2)")


def test_an_incomplete_design_is_a_warning_and_not_a_block():
    """An incomplete design is a real measurement over fewer universes. Refusing the run would
    throw away the only evidence there is, so it warns; the convergence check is what blocks."""
    from beacon.check import critic
    from beacon.contracts import Sensitivity

    incomplete = Sensitivity(noise_floor=0.1, converged=True, complete_design=False,
                             design_gap="336 of 384 configurations present -- factor 0 (144/192)")

    findings = critic._check_design_completeness(incomplete)

    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert "144/192" in findings[0].message
    assert "sample size" not in findings[0].remedy   # the remedy the convergence check gives
    assert critic._check_design_completeness(Sensitivity(noise_floor=0.1)) == []


def test_an_incomplete_design_that_is_not_converged_warns_and_does_not_block_on_convergence():
    """The replay path now marks an incomplete design unconverged. The convergence check says
    "increase the sample size", which is wrong for an enumerated product, so it leaves that case
    to the completeness warning; non-convergence from any other cause still blocks."""
    from beacon.check import critic
    from beacon.contracts import Sensitivity

    gappy = Sensitivity(noise_floor=0.1, converged=False, complete_design=False,
                        design_gap="3 of 4 configurations present -- factor 0 (1/2)")
    stalled = Sensitivity(noise_floor=0.1, converged=False, complete_design=True)

    assert gappy.incomplete_design is True and stalled.incomplete_design is False
    assert critic._check_convergence(gappy) == []
    (warning,) = critic._check_design_completeness(gappy)
    assert warning.severity == "warning" and "not marked converged" in warning.message
    assert [f.code for f in critic._check_convergence(stalled)] == ["not_converged"]


def test_movement_is_measured_in_the_floors_units_not_as_a_variance_share():
    """A Sobol index is a share of this sweep's variance; the floor is a distance.

    Both land in [0, 1], so comparing them runs and prints a plausible number. They answer
    different questions, and in a quiet sweep they disagree about the routing: a choice that
    swaps one unit out of twenty takes the whole variance share, because it is the only thing
    moving, while the set itself barely moved at all. Routing on the share prints "the
    alternatives disagree by more than the data's own uncertainty" about a disagreement well
    below the floor.
    """
    base = {f"t{i}" for i in range(20)}
    alt = (base - {"t19"}) | {"t99"}
    design, selections = [], []
    for a in ("a1", "a2"):
        for b in ("b1", "b2"):
            design.append([a, b])
            selections.append(base if a == "a1" else alt)

    movements = per_choice_movement(design, selections, ["A", "B"])
    matrix, _ = membership_matrix(selections)
    effects = {e.choice: e for e in exact_sobol_indices(design, matrix, ["A", "B"])}

    assert effects["A"].total_effect == pytest.approx(1.0), "A explains all of the variance"
    assert movements["A"] == pytest.approx(2 / 21, abs=1e-6), "and moves the set by one of 21"

    floor = 0.15
    assert movements["A"] < floor, "the set moved less than resampling the data would"
    assert effects["A"].total_effect > floor, "but the share is above it"


def test_a_factor_that_never_varies_has_no_movement_rather_than_a_zero():
    """Pinned and varied-but-inert are different findings and must stay distinguishable."""
    design = [["a1", "b1"], ["a2", "b1"]]
    selections = [{"t1"}, {"t2"}]

    movements = per_choice_movement(design, selections, ["A", "B"])

    assert "A" in movements and movements["A"] == pytest.approx(1.0)
    assert "B" not in movements, "one level means it was never varied, which is not the same as inert"


def test_movement_holds_the_other_choices_fixed_within_each_pair():
    """Attribution requires the pair to differ in one factor only, as the floor holds all fixed."""
    design, selections = [], []
    for a in ("a1", "a2"):
        for b in ("b1", "b2"):
            design.append([a, b])
            # B decides the answer entirely; A is inert. A naive all-pairs mean would blame both.
            selections.append({"t1", "t2"} if b == "b1" else {"t3", "t4"})

    movements = per_choice_movement(design, selections, ["A", "B"])

    assert movements["A"] == pytest.approx(0.0), "A never moved the set"
    assert movements["B"] == pytest.approx(1.0), "B moved it entirely"
