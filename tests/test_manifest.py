"""Tests for beacon.manifest: the run record, and the two rules it enforces --

a choice with no alternatives cannot be varied and must not be recorded, and a run
missing a required source must not be readable as a complete result.
"""

from __future__ import annotations

import json

import pytest

from beacon.errors import ManifestIncomplete
from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement


def test_choice_without_alternatives_raises():
    """A choice recorded with no alternatives cannot be varied and would silently drop
    out of the sensitivity analysis; construction must refuse it outright."""
    with pytest.raises(ValueError):
        Choice(
            stage="frame",
            name="definition",
            taken="fema_individual_assistance",
            alternatives=[],
            kind=ChoiceKind.RULE,
            settled_by=Settlement.RULE,
            rationale="only one definition was ever considered",
        )


def test_value_choice_cannot_be_settled_by_measurement():
    """A value-laden choice settled by measurement would let a position about what
    matters be smuggled in and reported as a fact; construction must refuse it."""
    with pytest.raises(ValueError):
        Choice(
            stage="frame",
            name="priority_weighting",
            taken="life_safety_first",
            alternatives=["long_term_recovery_first"],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.MEASUREMENT,
            rationale="the priority set barely moved under either weighting",
        )


def test_failures_ignores_optional_sources():
    """If an optional source's failure counted toward `failures`, a run would be
    blocked by a source it never actually needed."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_fetch(Fetch(source="census_acs", url="https://a", ok=False, seconds=0.1))
    manifest.record_fetch(
        Fetch(source="extra_context", url="https://b", ok=False, seconds=0.1, optional=True)
    )
    manifest.record_fetch(Fetch(source="fema_nfhl", url="https://c", ok=True, seconds=0.2))

    assert [f.source for f in manifest.failures] == ["census_acs"]


def test_require_complete_raises_when_a_required_fetch_failed():
    """A run missing a required source is not a run with slightly worse data; reading
    its result as whole would misattribute an answer nothing actually supports."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_fetch(
        Fetch(source="census_acs", url="https://a", ok=False, seconds=0.1, error="timed out")
    )

    with pytest.raises(ManifestIncomplete):
        manifest.require_complete()


def test_require_complete_passes_when_all_required_fetches_succeeded():
    """A run whose required sources all arrived, with only an optional source missing,
    must not be blocked from being read as complete."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_fetch(Fetch(source="census_acs", url="https://a", ok=True, seconds=0.1))
    manifest.record_fetch(
        Fetch(source="extra_context", url="https://b", ok=False, seconds=0.1, optional=True)
    )

    manifest.require_complete()  # must not raise


def test_to_dict_serialises_enums_as_strings():
    """If the enum members leaked into the dict unconverted, json.dumps would raise on
    write, and any consumer reading the dict directly would get an Enum, not a string."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_choice(
        Choice(
            stage="frame",
            name="definition",
            taken="fema_individual_assistance",
            alternatives=["hud_cdbg_dr"],
            kind=ChoiceKind.RULE,
            settled_by=Settlement.RULE,
            rationale="FEMA's published definition applies to this hazard type",
        )
    )

    data = manifest.to_dict()
    kind = data["choices"][0]["kind"]
    settled_by = data["choices"][0]["settled_by"]

    assert kind == "rule" and isinstance(kind, str)
    assert settled_by == "rule" and isinstance(settled_by, str)
    json.dumps(data)  # must not raise


def test_write_round_trips_through_json(tmp_path):
    """A manifest written to disk must read back with the same run id, prompt, and
    choice fields, including through a parent directory that does not exist yet."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_choice(
        Choice(
            stage="frame",
            name="definition",
            taken="fema_individual_assistance",
            alternatives=["hud_cdbg_dr"],
            kind=ChoiceKind.RULE,
            settled_by=Settlement.RULE,
            rationale="FEMA's published definition applies to this hazard type",
        )
    )

    out_path = manifest.write(tmp_path / "nested" / "manifest.json")

    assert out_path.exists()
    reloaded = json.loads(out_path.read_text())
    assert reloaded["run_id"] == manifest.run_id
    assert reloaded["prompt"] == manifest.prompt
    assert reloaded["choices"][0]["name"] == "definition"
    assert reloaded["choices"][0]["kind"] == "rule"
    assert reloaded["choices"][0]["settled_by"] == "rule"


def test_one_decision_recorded_under_two_names_is_counted_once():
    """ask_person names it from the question; the code binds its own name; both got recorded.

    Appended blindly that is two sweep factors for one decision, so the design doubles and each
    effect is measured against a partner that is really itself. Seen live on 21 Aug: a run
    carried both `asked_which_measure_of_earthquake_risk` and `risk_metric`.
    """
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    manifest = Manifest(run_id="t", prompt="rank hospitals")
    common = dict(
        stage="analyst", taken="ERQK_EALT", alternatives=["ERQK_EALB"],
        kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT, rationale="because",
    )
    manifest.record_choice(Choice(name="asked_which_measure_of_earthquake_risk", **common))
    manifest.record_choice(Choice(name="risk_metric", **common))

    assert len(manifest.choices) == 1, "one decision must be one factor in the sweep"
    assert manifest.choices[0].name == "risk_metric", "the name the code binds is the one kept"
    assert any("counted once" in n for n in manifest.notes), "the merge must be on the record"


def test_two_genuinely_different_decisions_are_both_kept():
    """Collapsing must key on the decision, not merely on there being two of them."""
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(Choice(
        stage="analyst", name="risk_metric", taken="ERQK_EALT", alternatives=["ERQK_EALB"],
        kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT, rationale="because"))
    manifest.record_choice(Choice(
        stage="analyst", name="capacity_weighting", taken="beds", alternatives=["none"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN, rationale="because"))

    assert len(manifest.choices) == 2
    assert {c.name for c in manifest.choices} == {"risk_metric", "capacity_weighting"}


def test_re_recording_the_same_name_replaces_rather_than_duplicates():
    """The agent re-records a choice after fixing its code; that is one decision, not two."""
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(Choice(
        stage="analyst", name="weight", taken="0.5", alternatives=["0.2"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, rationale="because"))
    manifest.record_choice(Choice(
        stage="analyst", name="weight", taken="0.5", alternatives=["0.2", "0.8"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, rationale="because"))

    assert len(manifest.choices) == 1
    assert set(manifest.choices[0].alternatives) == {"0.2", "0.8"}, "the later record wins"


def test_merging_never_loses_that_a_person_decided_it():
    """The agent re-records what a person answered; the answer must survive the merge.

    Caught on a live run 21 Aug: both choices came back `settled_by=default` -- "nobody was
    asked" -- on a run where a person had answered both questions. The merge kept the later
    record wholesale, and the later record is the agent's own. A run that cannot show a person
    decided something has lost the one thing the human-in-the-loop record exists for.
    """
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(Choice(
        stage="analyst", name="asked_which_measure_of_earthquake", taken="ERQK_EALT",
        alternatives=["ERQK_EALB"], kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN,
        rationale="a planner chose this", question="Which measure of earthquake risk?"))
    manifest.record_choice(Choice(
        stage="analyst", name="risk_metric", taken="ERQK_EALT", alternatives=["ERQK_EALB"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, rationale="my own pick"))

    only = manifest.choices[0]
    assert len(manifest.choices) == 1
    assert only.name == "risk_metric", "the name the code binds is kept"
    assert only.settled_by is Settlement.HUMAN, "a person decided this and the record must say so"
    assert only.question == "Which measure of earthquake risk?", "the words they saw survive"


def test_an_agent_default_does_not_get_promoted_to_human():
    """The guard runs one way only: it preserves a human answer, never invents one."""
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(Choice(
        stage="analyst", name="asked_something", taken="a", alternatives=["b"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, rationale="nobody answered"))
    manifest.record_choice(Choice(
        stage="analyst", name="metric", taken="a", alternatives=["b"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, rationale="my own pick"))

    assert manifest.choices[0].settled_by is Settlement.DEFAULT


def _asked(name, *, taken="a", answered_by="", settled_by=Settlement.DEFAULT):
    return Choice(
        stage="analyst", name=name, taken=taken, alternatives=["b"], kind=ChoiceKind.VALUE,
        settled_by=settled_by, rationale="made up", answered_by=answered_by,
    )


def test_who_answered_a_choice_is_written_to_the_manifest_and_defaults_to_nobody(tmp_path):
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_asked("weighting", answered_by="batch-default"))
    manifest.record_choice(_asked("tie_rule"))

    written = json.loads(manifest.write(tmp_path / "manifest.json").read_text())

    assert [c["answered_by"] for c in written["choices"]] == ["batch-default", ""]


def test_an_automatic_answer_survives_the_same_value_being_recorded_again_by_the_agent():
    """The agent re-records, under the name its code binds, a value an answerer picked."""
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_asked("asked_how_much_weight", answered_by="batch-default"))
    manifest.record_choice(_asked("weighting"))

    (only,) = manifest.choices
    assert only.name == "weighting" and only.answered_by == "batch-default"

    manifest.record_choice(_asked("weighting"))
    assert manifest.choices[0].answered_by == "batch-default", "the same name, the same value"


def test_an_automatic_answer_is_not_kept_for_a_value_the_agent_changed():
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_asked("weighting", taken="a", answered_by="batch-default"))
    manifest.record_choice(_asked("weighting", taken="b"))

    assert manifest.choices[0].taken == "b" and manifest.choices[0].answered_by == ""


def test_a_person_settling_a_choice_does_not_inherit_an_automatic_label():
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_asked("weighting", answered_by="batch-default"))
    manifest.record_choice(_asked("weighting", settled_by=Settlement.HUMAN))

    only = manifest.choices[0]
    assert only.settled_by is Settlement.HUMAN and only.answered_by == ""


# -- a person's first answer is final within a run -----------------------------------------------


def _answered(name, taken, alternatives, *, question="", stage="analyst"):
    return Choice(
        stage=stage, name=name, taken=taken, alternatives=list(alternatives),
        kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN, rationale="a person chose",
        question=question,
    )


def test_a_second_record_by_a_person_cannot_replace_the_first_answer():
    """Protected against a later non-human record already; a second human-labelled one replaced it.

    The record then said a person chose the second value, though what the person chose first was
    the answer the analysis was given. The first answer is final and the attempt is recorded.
    """
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_answered("risk_metric", "ERQK_EALT", ["ERQK_EALB"], question="Which?"))

    stored = manifest.record_choice(_answered("risk_metric", "ERQK_EALB", ["ERQK_EALT"]))

    only = manifest.choices[0]
    assert len(manifest.choices) == 1
    assert (only.taken, only.alternatives, only.question) == ("ERQK_EALT", ["ERQK_EALB"], "Which?")
    assert only.settled_by is Settlement.HUMAN
    assert stored.taken == "ERQK_EALT", "the caller is handed the answer that stands"
    rejection = [n for n in manifest.notes if "second record by a person" in n]
    assert len(rejection) == 1
    assert "'ERQK_EALT'" in rejection[0] and "'ERQK_EALB'" in rejection[0]
    assert "rejected" in rejection[0] and "final within a run" in rejection[0]


def test_a_second_person_record_under_the_name_the_code_binds_keeps_the_first_answer_and_that_name():
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_answered("asked_which_measure", "A", ["B"], question="Which measure?"))

    manifest.record_choice(_answered("risk_metric", "A", ["B"]))

    (only,) = manifest.choices
    assert only.name == "risk_metric" and only.taken == "A"
    assert only.question == "Which measure?", "the words the person saw are not overwritten"
    assert any("second record by a person" in n for n in manifest.notes)


def test_a_second_person_record_with_the_same_answer_is_ignored_and_noted():
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_answered("w", "a", ["b"]))
    manifest.record_choice(_answered("w", "a", ["b"]))

    assert len(manifest.choices) == 1
    assert any("same answer was ignored" in n for n in manifest.notes)


def test_a_person_answering_over_a_default_is_still_accepted():
    """Check the checker: the first answer a person gives lands, over the agent's own default."""
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(Choice(
        stage="analyst", name="w", taken="a", alternatives=["b"], kind=ChoiceKind.VALUE,
        settled_by=Settlement.DEFAULT, rationale="my own pick"))

    manifest.record_choice(_answered("w", "b", ["a"]))

    (only,) = manifest.choices
    assert (only.taken, only.settled_by) == ("b", Settlement.HUMAN)
    assert not [n for n in manifest.notes if "second record" in n]


def test_a_later_non_human_record_still_leaves_the_person_answer_with_its_note():
    manifest = Manifest(run_id="t", prompt="rank hospitals")
    manifest.record_choice(_answered("w", "a", ["b"]))
    manifest.record_choice(Choice(
        stage="analyst", name="w", taken="b", alternatives=["a"], kind=ChoiceKind.VALUE,
        settled_by=Settlement.DEFAULT, rationale="my own pick"))

    assert manifest.choices[0].taken == "a" and manifest.choices[0].settled_by is Settlement.HUMAN
    assert any("was not applied, and the person's answer stands" in n for n in manifest.notes)


def test_the_replay_equality_record_is_written_only_when_there_is_one(tmp_path):
    manifest = Manifest(run_id="t", prompt="p")
    assert "replay_equality" not in manifest.to_dict()

    manifest.replay_equality = {"verdict": "fail", "reason": "differs"}

    assert json.loads(manifest.write(tmp_path / "m.json").read_text())["replay_equality"][
        "verdict"] == "fail"
