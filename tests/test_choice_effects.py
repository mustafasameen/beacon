"""choice_effects.json: one entry per recorded choice, with the gate's route as it was decided.

The runs here are invented. The entries are built from a hand-made manifest, sensitivity and
sweep, so each expected value follows from how the fixture was constructed, and one test drives a
real (scripted) run through ``write_outputs`` to read the file back from disk.
"""

from __future__ import annotations

import pytest

import json

import pandas as pd

from beacon.agent.orchestrate import FullRun, choice_effects, write_outputs
from beacon.agent.replay import ReplayResult, Sweep
from beacon.agent.verify import VerifiedRun
from beacon.check import gate
from beacon.contracts import Effect, Sensitivity
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from tests.test_run_everything import QUANTITY, RANKING, _run

ENTRY_KEYS = [
    "name", "kind", "settled_by", "answered_by", "movement", "first_order", "total", "floor",
    "floor_standard_error", "floor_verdict", "route", "converged", "incomplete_design",
    "replay_equality", "replay_mismatch",
]


def _choice(name, kind, settled_by, *, answered_by="", taken="a", alternatives=("b",)):
    return Choice(
        stage="analysis", name=name, taken=taken, alternatives=list(alternatives), kind=kind,
        settled_by=settled_by, rationale="made up", answered_by=answered_by,
    )


def _manifest() -> Manifest:
    manifest = Manifest(prompt="rank some made-up units")
    manifest.record_choice(_choice("join", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT))
    manifest.record_choice(_choice("buffer", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT))
    manifest.record_choice(_choice("edge", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT))
    manifest.record_choice(_choice("projection", ChoiceKind.RULE, Settlement.RULE))
    manifest.record_choice(_choice(
        "weighting", ChoiceKind.VALUE, Settlement.DEFAULT, answered_by="batch-default"
    ))
    manifest.record_choice(_choice("equity", ChoiceKind.VALUE, Settlement.HUMAN))
    return manifest


def _sweep(*pinned: str) -> Sweep:
    """Every choice at two levels, except the ones named, which only ever ran at one."""
    names = ["join", "buffer", "edge", "projection", "weighting", "equity"]
    levels = [["a"] if name in pinned else ["a", "b"] for name in names]
    design = [[]]
    for options in levels:
        design = [row + [option] for row in design for option in options]
    results = [
        ReplayResult(assignment=dict(zip(names, row)), ranking=pd.DataFrame(), ok=True)
        for row in design
    ]
    return Sweep(factor_names=names, design=design, results=results)


def _sensitivity(**kwargs) -> Sensitivity:
    """A floor of 0.10 with a standard error of 0.01: clears above 0.12, inside up to 0.12."""
    effects = [
        Effect("join", first_order=0.40, total_effect=0.55, movement=0.30),
        Effect("buffer", first_order=0.02, total_effect=0.03, movement=0.11),
        Effect("edge", first_order=0.01, total_effect=0.01, movement=0.02),
        Effect("projection", first_order=0.0, total_effect=0.0, movement=0.0),
        Effect("weighting", first_order=0.30, total_effect=0.35, movement=0.25),
        Effect("equity", first_order=0.0, total_effect=0.0, movement=None),
    ]
    return Sensitivity(
        noise_floor=0.10, noise_floor_se=0.01, effects=effects, converged=True,
        **kwargs,
    )


def _run_of(sensitivity: Sensitivity, sweep: Sweep | None = None, manifest=None) -> FullRun:
    manifest = manifest or _manifest()
    verified = VerifiedRun(
        sensitivity=sensitivity,
        decisions=gate.run(manifest, sensitivity),
        consequences={},
        robust_core=[],
        contested=[],
        k=3,
        floor_measured=sensitivity.noise_floor_measured,
    )
    return FullRun(
        analyst=None, sweep=sweep or _sweep(), verified=verified, manifest=manifest,
        workspace=None, analysis_code="",
    )


def _by_name(entries):
    return {entry["name"]: entry for entry in entries}


def test_every_entry_has_the_same_keys_in_the_same_order():
    entries = choice_effects(_run_of(_sensitivity()))

    assert [e["name"] for e in entries] == [
        "join", "buffer", "edge", "projection", "weighting", "equity"
    ]
    assert all(list(e) == ENTRY_KEYS for e in entries)


def test_a_technical_choice_above_the_floor_is_spanned_and_says_so():
    join = _by_name(choice_effects(_run_of(_sensitivity())))["join"]

    assert join == {
        "name": "join", "kind": "technical", "settled_by": "measurement", "answered_by": None,
        "movement": 0.30, "first_order": 0.40, "total": 0.55, "floor": 0.10,
        "floor_standard_error": 0.01, "floor_verdict": "above", "route": "span",
        "converged": True, "incomplete_design": False, "replay_equality": "not checked",
        "replay_mismatch": None,
    }


def test_inside_covers_a_movement_at_the_floor_and_one_below_it():
    entries = _by_name(choice_effects(_run_of(_sensitivity())))

    # 0.11 is within two standard errors of 0.10, so the gate spans it; 0.02 is below the floor
    # by more than that, so the gate settles it. Neither clears the floor.
    assert (entries["buffer"]["floor_verdict"], entries["buffer"]["route"]) == ("inside", "span")
    assert (entries["edge"]["floor_verdict"], entries["edge"]["route"]) == ("inside", "settle")


def test_the_verdict_is_the_gates_own_comparison():
    sensitivity = _sensitivity()
    run = _run_of(sensitivity)
    for entry in choice_effects(run):
        choice = next(c for c in run.manifest.choices if c.name == entry["name"])
        movement = gate.effect_for(choice, sensitivity)
        if movement is None:
            continue
        assert (entry["floor_verdict"] == "above") == sensitivity.clears_floor(movement)


def test_the_route_is_the_decision_verification_left_not_a_new_one():
    """Verification can change a decision after the gate made it, so the file takes the list."""
    run = _run_of(_sensitivity())
    weighting = next(d for d in run.verified.decisions if d.choice == "weighting")
    assert weighting.route == "ask"
    weighting.route = "settle"
    weighting.basis = "changed after the gate ran"

    entries = _by_name(choice_effects(run))

    assert entries["weighting"]["route"] == "settle"
    assert entries["join"]["route"] == "span"


def test_a_choice_without_a_decision_has_no_route():
    run = _run_of(_sensitivity())
    run.verified.decisions = [d for d in run.verified.decisions if d.choice != "edge"]

    assert _by_name(choice_effects(run))["edge"]["route"] is None


def test_a_rule_choice_keeps_the_movement_the_run_measured_for_it():
    projection = _by_name(choice_effects(_run_of(_sensitivity())))["projection"]

    assert projection["route"] == "settle" and projection["movement"] == 0.0
    assert projection["floor_verdict"] == "inside"


# -- the floor --------------------------------------------------------------------------------


def test_a_run_with_no_measured_floor_writes_no_floor_and_says_so():
    sensitivity = _sensitivity(noise_floor_measured=False)
    sensitivity.noise_floor, sensitivity.noise_floor_se = 0.0, 0.0

    entries = _by_name(choice_effects(_run_of(sensitivity)))

    for name in ("join", "buffer", "edge"):
        assert entries[name]["floor"] is None and entries[name]["floor_standard_error"] is None
        assert entries[name]["floor_verdict"] == "no floor"
    # With no floor the gate asks about a technical choice that moved the set, and says why.
    assert entries["join"]["route"] == "ask"


# -- no movement ------------------------------------------------------------------------------


def test_a_choice_with_no_movement_has_null_movement_and_the_gates_not_measured():
    equity = _by_name(choice_effects(_run_of(_sensitivity())))["equity"]

    assert equity["movement"] is None
    assert equity["floor_verdict"] == "not measured"
    assert equity["floor"] == 0.10, "the floor is on every entry"


def test_a_choice_that_never_ran_at_a_second_level_has_null_shares_and_is_not_varied():
    run = _run_of(_sensitivity(), sweep=_sweep("edge"))

    edge = _by_name(choice_effects(run))["edge"]

    assert (edge["movement"], edge["first_order"], edge["total"]) == (None, None, None)
    assert edge["floor_verdict"] == "not varied"
    # The others are untouched by it.
    assert _by_name(choice_effects(run))["join"]["movement"] == 0.30


def test_a_single_number_answer_has_shares_but_no_movement():
    sensitivity = _sensitivity()
    for effect in sensitivity.effects:
        effect.movement = None

    join = _by_name(choice_effects(_run_of(sensitivity)))["join"]

    assert join["movement"] is None and join["floor_verdict"] == "not measured"
    assert (join["first_order"], join["total"]) == (0.40, 0.55)


def test_a_value_that_is_not_finite_is_written_as_null():
    sensitivity = _sensitivity()
    sensitivity.effects[0].movement = float("nan")
    sensitivity.effects[0].first_order = float("inf")

    join = _by_name(choice_effects(_run_of(sensitivity)))["join"]

    assert join["movement"] is None and join["first_order"] is None
    json.dumps(join, allow_nan=False)


# -- who answered -----------------------------------------------------------------------------


def test_answered_by_names_a_person_an_automatic_answerer_or_nobody():
    entries = _by_name(choice_effects(_run_of(_sensitivity())))

    assert entries["equity"]["answered_by"] == "human"
    assert entries["weighting"]["answered_by"] == "batch-default"
    assert entries["join"]["answered_by"] is None
    assert entries["projection"]["answered_by"] is None


def test_a_person_settling_a_choice_wins_over_an_earlier_automatic_label():
    manifest = _manifest()
    weighting = next(c for c in manifest.choices if c.name == "weighting")
    weighting.settled_by = Settlement.HUMAN

    assert _by_name(choice_effects(_run_of(_sensitivity(), manifest=manifest)))["weighting"][
        "answered_by"
    ] == "human"


# -- the file ---------------------------------------------------------------------------------


def test_write_outputs_writes_the_file_with_the_runs_own_decisions(tmp_path):
    run = _run(tmp_path, RANKING)
    written = write_outputs(run, tmp_path / "out", model="a-model")

    path = tmp_path / "out" / "choice_effects.json"
    entries = json.loads(path.read_text())

    assert written["choice_effects"] == path
    assert [e["name"] for e in entries] == [c.name for c in run.manifest.choices]
    assert all(list(e) == ENTRY_KEYS for e in entries)
    # An ordinary run compares its replay at the taken values with what it delivered.
    assert all(e["replay_equality"] == "pass" and e["replay_mismatch"] is None for e in entries)
    decided = {d.choice: d.route for d in run.verified.decisions}
    assert {e["name"]: e["route"] for e in entries} == decided
    weighting = entries[0]
    assert weighting["kind"] == "technical" and weighting["movement"] is not None
    # This run measured no floor, so there is nothing to compare the movement with.
    assert weighting["floor"] is None and weighting["floor_verdict"] == "no floor"


def test_a_single_number_run_writes_null_movements(tmp_path):
    run = _run(tmp_path, QUANTITY)
    write_outputs(run, tmp_path / "out", model="a-model")

    (weighting,) = json.loads((tmp_path / "out" / "choice_effects.json").read_text())

    assert weighting["movement"] is None and weighting["floor_verdict"] == "not measured"
    assert weighting["total"] is not None


def test_an_answer_recorded_after_verification_is_in_the_file_and_the_route_stays_put(tmp_path):
    """The settlement is read when the file is written; the route is what the gate decided."""
    run = _run(tmp_path, RANKING)
    choice = run.manifest.choices[0]
    choice.settled_by = Settlement.HUMAN

    write_outputs(run, tmp_path / "out", model="a-model")

    (entry,) = json.loads((tmp_path / "out" / "choice_effects.json").read_text())
    assert (entry["settled_by"], entry["answered_by"]) == ("human", "human")
    assert entry["route"] == run.verified.decisions[0].route


def test_a_failure_to_build_the_entries_is_noted_and_loses_nothing(tmp_path, monkeypatch):
    from beacon.agent import orchestrate

    run = _run(tmp_path, RANKING)

    def broken(_run):
        raise ValueError("made up")

    monkeypatch.setattr(orchestrate, "choice_effects", broken)
    with pytest.raises(orchestrate.OutputsIncomplete) as failed:
        write_outputs(run, tmp_path / "out", model="a-model")

    written = failed.value.written
    assert "choice_effects" not in written and "report" in written and "manifest" in written
    assert [f["part"] for f in failed.value.failures] == ["choice_effects"]
    assert "ValueError: made up" in failed.value.failures[0]["traceback"]
    assert any(n.startswith("outputs: choice_effects could not be written")
               for n in run.manifest.notes)


# -- the decomposition and the replay check ---------------------------------------------------


def test_an_incomplete_design_is_not_converged_and_the_entries_say_so():
    sensitivity = _sensitivity(complete_design=False, design_gap="3 of 4 configurations present")
    sensitivity.converged = False

    entries = choice_effects(_run_of(sensitivity))

    assert all(e["converged"] is False and e["incomplete_design"] is True for e in entries)


def test_a_failed_replay_equality_is_on_every_entry_with_what_differed():
    from beacon.agent.replay import ReplayEquality

    run = _run_of(_sensitivity())
    run.verified.replay_equality = ReplayEquality(
        "fail", 3, "the replay at the taken values selects a different priority set",
        only_delivered=["t1"], only_replayed=["t9"],
    )

    entries = choice_effects(run)

    assert all(e["replay_equality"] == "fail" for e in entries)
    assert all(e["replay_mismatch"]["only_delivered"] == ["t1"] for e in entries)
    assert all(e["replay_mismatch"]["only_replayed"] == ["t9"] for e in entries)


def test_a_run_whose_replay_differs_from_what_it_delivered_says_so_in_every_record(tmp_path):
    """End to end: the delivered ranking is altered after the agent loop, so the replay of the
    same code at the taken values cannot reproduce it. The mismatch is on the manifest, in the
    notes, in choice_effects.json and as a failed check in the review."""
    run = _run(tmp_path, RANKING)
    assert run.verified.replay_equality.passed
    # Re-verify against a delivered ranking that is not what the code computes.
    from beacon.agent.verify import verify

    altered = run.analyst.ranking.copy()
    altered["unit"] = ["not-" + str(u) for u in altered["unit"]]
    run.verified = verify(
        sweep=run.sweep, manifest=run.manifest, k=run.verified.k, delivered_ranking=altered,
        analysis_code=run.analysis_code,
    )
    write_outputs(run, tmp_path / "out", model="a-model")

    entries = json.loads((tmp_path / "out" / "choice_effects.json").read_text())
    manifest = json.loads(next((tmp_path / "out").glob("manifest-*.json")).read_text())
    review = json.loads((tmp_path / "out" / "review.json").read_text())

    assert all(e["replay_equality"] == "fail" for e in entries)
    assert all(e["replay_mismatch"]["only_delivered"] for e in entries)
    assert manifest["replay_equality"]["verdict"] == "fail"
    assert any(n.startswith("replay equality: FAILED") for n in manifest["notes"])
    checks = {c["id"]: c for c in review["checks"]}
    assert checks["compute.replay_equality"]["verdict"] == "fail"
