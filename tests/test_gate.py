"""Tests for beacon.check.gate: the routing gate that turns a recorded choice
into settle, span, or ask.

This is the highest-stakes file in the suite: get the routing wrong and the run either
hides a real disagreement by settling it, or escalates a settled convention for no
reason, or -- worst -- lets measurement resolve something only a person should decide.
Choice and Sensitivity objects are built by hand throughout; nothing here touches a
real pipeline run.
"""

from __future__ import annotations


from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.contracts import Sensitivity
from beacon.check.gate import route_choice, run


def _choice(
    kind: ChoiceKind,
    *,
    name: str = "choice",
    total_effect: float | None = None,
    movement: float | None = None,
    settled_by: Settlement | None = None,
) -> Choice:
    """Build a minimal, valid Choice of the given kind for routing tests."""
    if settled_by is None:
        # Matches what the agent's own record_choice writes (beacon.agent.tools). A VALUE choice
        # it records is DEFAULT -- nobody has settled it yet, which is precisely the state the
        # gate exists to escalate. This defaulted to HUMAN, which meant "a person already
        # answered" while the tests asked whether the gate would put it to a person.
        settled_by = {
            ChoiceKind.RULE: Settlement.RULE,
            ChoiceKind.VALUE: Settlement.DEFAULT,
            ChoiceKind.TECHNICAL: Settlement.MEASUREMENT,
        }[kind]
    return Choice(
        stage="frame",
        name=name,
        taken="alternative_a",
        alternatives=["alternative_b"],
        kind=kind,
        settled_by=settled_by,
        rationale="test rationale",
        total_effect=total_effect,
        movement=movement,
    )


def test_rule_choice_routes_to_settle_even_with_a_large_effect():
    """A published standard settles a choice regardless of how far the alternative
    would move the answer; if size overrode kind, a settled convention would be
    escalated for no reason."""
    choice = _choice(ChoiceKind.RULE, total_effect=0.9)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    decision = route_choice(choice, sensitivity)

    assert decision.route == "settle"
    assert decision.basis


def test_value_choice_routes_to_ask_even_with_a_tiny_effect():
    """A value-laden choice must be escalated no matter how small its measured effect
    is, because measurement is not the kind of thing that can settle what it encodes."""
    choice = _choice(ChoiceKind.VALUE, total_effect=0.001)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    decision = route_choice(choice, sensitivity)

    assert decision.route == "ask"
    assert decision.basis


def test_technical_choice_below_noise_floor_settles():
    """A technical choice that moves the answer less than the measured floor must settle,
    or the run would report resampling noise as if it were a real effect.

    Routed on movement, not on the Sobol share: the share is normalised by this sweep's own
    variance, so a choice that dominates a quiet sweep carries a large share while barely
    moving the set at all.
    """
    choice = _choice(ChoiceKind.TECHNICAL, movement=0.02, total_effect=0.99)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    decision = route_choice(choice, sensitivity)

    assert decision.route == "settle"
    assert decision.basis


def test_technical_choice_above_noise_floor_spans():
    """A technical choice that moves the answer past the floor must be spanned: the
    alternatives disagree by more than the data's own uncertainty explains.

    The Sobol share is set low here on purpose. The two quantities disagree in both directions,
    and the route must follow the distance the floor is measured in.
    """
    choice = _choice(ChoiceKind.TECHNICAL, movement=0.5, total_effect=0.01)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    decision = route_choice(choice, sensitivity)

    assert decision.route == "span"
    assert decision.basis


def test_technical_choice_with_no_measured_effect_routes_to_ask():
    """A technically contested choice that was never measured cannot be shown
    harmless, so it must be escalated rather than silently defaulted to settle."""
    choice = _choice(ChoiceKind.TECHNICAL, total_effect=None)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    decision = route_choice(choice, sensitivity)

    assert decision.route == "ask"
    assert decision.basis


def test_an_unconverged_run_still_asks_the_value_questions():
    """A value-laden choice must reach a person whether or not the sweep converged.

    Requiring convergence to route anything meant an unconverged measurement silently
    withheld exactly the questions a person most needs to answer. Only a technical choice
    depends on a measured effect.
    """
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_choice(_choice(ChoiceKind.VALUE, name="weighting"))
    manifest.record_choice(_choice(ChoiceKind.RULE, name="geojson_crs"))
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=False)

    routes = {d.choice: d.route for d in run(manifest, sensitivity)}
    assert routes["weighting"] == "ask"
    assert routes["geojson_crs"] == "settle"


def test_an_unmeasured_technical_choice_is_asked_rather_than_settled():
    """Without a converged effect there is no evidence that varying a technical choice is
    harmless, so it must escalate rather than be quietly settled."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_choice(_choice(ChoiceKind.TECHNICAL, name="zonal_statistic",
                                   total_effect=0.5))
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=False)

    routes = {d.choice: d.route for d in run(manifest, sensitivity)}
    assert routes["zonal_statistic"] == "ask"


def test_a_value_choice_a_person_already_answered_is_not_asked_again():
    """Two asking paths, one decision: ask_person settles it, then the gate escalated it anyway.

    Observed live in the browser: one hospitals-and-earthquakes run put the same question to a
    person three times -- once at the preflight gate, once because a second declared question had
    already been settled by the first answer, and once here, after verify. The record then held
    the same decision twice, and report.md warned that a value-laden choice was "settled by
    default rather than a person" for a question the person had answered.
    """
    choice = _choice(ChoiceKind.VALUE, settled_by=Settlement.HUMAN, total_effect=0.9)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    decision = route_choice(choice, sensitivity)

    assert decision.route == "settle"
    assert "a person answered this" in decision.basis


def test_a_value_choice_nobody_has_answered_is_still_asked():
    """The other half: an unanswered value choice must still reach a person."""
    choice = _choice(ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, total_effect=0.9)
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)

    assert route_choice(choice, sensitivity).route == "ask"


def test_a_technical_choice_within_the_floors_uncertainty_is_spanned():
    """A movement within two standard errors of the floor cannot be told apart from it, so the
    data cannot show that varying the choice is harmless: it is reported across its alternatives."""
    sensitivity = Sensitivity(noise_floor=0.30, effects=[], converged=True, noise_floor_se=0.01)

    assert route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.27), sensitivity).route == "settle"
    at_floor = route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.31), sensitivity)
    assert at_floor.route == "span" and "uncertainty" in at_floor.basis
    assert route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.40), sensitivity).route == "span"
    assert [sensitivity.floor_verdict(m) for m in (0.27, 0.31, 0.40, None)] == [
        "below", "at the floor", "above", "not measured"]


def test_with_no_standard_error_the_floor_is_the_old_threshold():
    """A floor without a standard error (not measured by resampling) settles a movement equal to
    it and spans anything larger, exactly as a plain threshold does."""
    sensitivity = Sensitivity(noise_floor=0.30, effects=[], converged=True)

    assert route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.30), sensitivity).route == "settle"
    assert route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.3001), sensitivity).route == "span"
    assert sensitivity.floor_verdict(0.30) == "below"


def test_with_no_floor_measured_a_technical_choice_that_moved_the_set_is_asked():
    """No floor was measured, so there is nothing for a movement to be compared with.

    The placeholder zero used to be compared against as if it were a measured floor: any movement
    "exceeded the measured noise floor 0.000" and was spanned, a sentence about a measurement that
    was never taken. A choice that moved the priority set at all is now put to a person, with the
    basis saying no floor was measured, and the verdict a report reads still says "no floor".
    """
    sensitivity = Sensitivity(
        noise_floor=0.0, effects=[], converged=True, noise_floor_measured=False
    )

    moved = route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.2), sensitivity)

    assert moved.route == "ask"
    assert "no floor measured" in moved.basis
    assert "measured noise floor" not in moved.basis
    assert [sensitivity.floor_verdict(m) for m in (0.0, 0.2, None)] == [
        "no floor", "no floor", "not measured"]


def test_with_no_floor_measured_a_technical_choice_that_moved_nothing_is_settled_as_inert():
    """Exactly zero movement needs no floor: nothing moved, so nothing can be below noise.

    The basis says what was established (inert on this data) and that no floor was measured, not
    that a measured floor was not exceeded.
    """
    sensitivity = Sensitivity(
        noise_floor=0.0, effects=[], converged=True, noise_floor_measured=False
    )

    inert = route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.0), sensitivity)
    tiny = route_choice(_choice(ChoiceKind.TECHNICAL, movement=1e-12), sensitivity)

    assert inert.route == "settle"
    assert "inert on this data, no floor measured" in inert.basis
    assert tiny.route == "ask"      # "exactly 0" means exactly: a sliver of movement is movement


def test_a_measured_floor_of_zero_still_settles_by_the_floor():
    """The new rule is for an unmeasured floor only. A floor that was measured and came out zero
    is a threshold, and routes as before (equal to it settles, above it spans)."""
    sensitivity = Sensitivity(noise_floor=0.0, effects=[], converged=True)

    assert route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.0), sensitivity).route == "settle"
    assert route_choice(_choice(ChoiceKind.TECHNICAL, movement=0.2), sensitivity).route == "span"
