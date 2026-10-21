"""The claim audit: every verdict of every rule, on synthetic run directories.

Every run, column, definition and number here is invented for the test. The field dictionary is
built in the test from made-up sources, because the real one is generated from the publishers'
documentation elsewhere and nothing in the audit may name a real column.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from beacon.check.claims_audit import (
    LinkedClaim,
    audit_answer_label,
    audit_choice_labels,
    audit_claim,
    column_kinds,
    label_kinds,
)
from beacon.check.field_dictionary import FieldDefinition, FieldDictionary


def _entry(definition: str, unit: str, quantity: str) -> dict:
    return {
        "definition": definition,
        "unit": unit,
        "quantity": quantity,
        "documented_at": "https://example.invalid/made-up-docs",
    }


DICTIONARY = FieldDictionary.from_mapping({
    "made_up_hazard": {
        "LOSS_X": _entry("Expected yearly loss to buildings", "USD", "money"),
        "LOSS_SCORE": _entry("Percentile of expected yearly loss", "", "score"),
        "POP_N": _entry("Residents counted in the unit", "persons", "count"),
        "POOR_PCT": _entry("Share of residents below a made-up line", "percent", "percentage"),
        "VULN_IDX": _entry("A made-up composite of exposure measures", "", "index"),
        "LAND_A": _entry("Land area of the unit", "square kilometers", "area"),
        "BLDG_N": _entry("Buildings in the unit", "buildings", "count"),
        "DENS": _entry("Residents per unit of land", "persons per square mile", "density"),
        "RATE_X": _entry("Events per head", "per 100,000 people", ""),
        "MYSTERY": _entry("A made-up coded category", "", "category"),
        "TWICE": _entry("Defined as money here", "USD", "money"),
    },
    "made_up_survey": {
        "TWICE": _entry("Defined as a score here", "", "score"),
    },
})


def _write_csv(path: Path, rows: list[dict]) -> None:
    columns: list[str] = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _run(
    tmp_path: Path,
    *,
    kind: str = "ranking",
    source_score: str | None = "LOSS_X",
    value: float | None = None,
    sweep: list[dict] | None = None,
    floor: dict | None = None,
    ranking: list[dict] | None = None,
    choices: list[dict] | None = None,
    fetched: tuple[str, ...] = (),
) -> Path:
    """A delivered run directory with only the files the audit reads."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    answer = {
        "kind": kind,
        "score_column": "score" if kind == "ranking" else None,
        "source_score_column": source_score if kind == "ranking" else None,
        "what": "a made-up measure",
        "units": "units",
        "headline": "a made-up headline",
    }
    if kind == "number":
        answer["value"] = value
    (run / "answer.json").write_text(json.dumps(answer))
    (run / "manifest-abc123.json").write_text(json.dumps({
        "run_id": "abc123",
        "choices": choices or [],
        "fetches": [{"source": s, "ok": True} for s in fetched],
        "notes": [],
    }))
    if sweep is not None:
        _write_csv(run / "sweep.csv", sweep)
    if floor is not None:
        (run / "noise_floor.json").write_text(json.dumps(floor))
    _write_csv(run / "ranking.csv", ranking or [
        {"unit": "U01", "score": 0.9134}, {"unit": "U02", "score": 0.5},
        {"unit": "U03", "score": 0.25},
    ])
    (run / "report.md").write_text("# made-up report\n")
    return run


def _claim(kind: str, referent: str, text: str, stated: float | None = None) -> LinkedClaim:
    return LinkedClaim("c1", text, kind, referent, stated)


def _verdict(run: Path, claim: LinkedClaim) -> str:
    return audit_claim(run, claim, DICTIONARY).verdict


# -- metric_label ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "label"),
    [
        ("LOSS_X", "expected annual loss in dollars"),
        ("LOSS_SCORE", "expected loss percentile"),
        ("POP_N", "number of residents"),
        ("POP_N", "count of units"),
        ("POOR_PCT", "percentage of residents below the line"),
        ("VULN_IDX", "vulnerability score"),           # an index and a score are equivalent
        ("LAND_A", "land area in square miles"),
        ("DENS", "population density"),                # persons per square mile is people
        ("RATE_X", "event rate"),                      # per a bare number is a rate
    ],
)
def test_a_label_naming_the_columns_kind_is_consistent(tmp_path, column, label):
    run = _run(tmp_path)

    assert _verdict(run, _claim("metric_label", column, label)) == "consistent"


@pytest.mark.parametrize(
    ("column", "label"),
    [
        ("LOSS_SCORE", "expected annual loss"),         # a score labelled as dollars
        ("LOSS_X", "loss score"),                       # dollars labelled as a score
        ("POOR_PCT", "residents below the line"),       # a share labelled as people
        ("POP_N", "share of residents"),                # people labelled as a share
        ("BLDG_N", "number of residents"),              # buildings labelled as people
        ("LAND_A", "population"),
    ],
)
def test_a_label_naming_another_kind_of_quantity_is_inconsistent(tmp_path, column, label):
    result = audit_claim(_run(tmp_path), _claim("metric_label", column, label), DICTIONARY)

    assert result.verdict == "inconsistent"
    assert result.evidence["column"] == column
    assert result.evidence["definitions"][0]["documented_at"].startswith("https://")


def test_the_answer_label_is_checked_against_the_score_columns_own_name(tmp_path):
    run = _run(tmp_path, source_score="LOSS_SCORE")

    assert _verdict(run, _claim("metric_label", "answer", "ranked by dollar loss")) == (
        "inconsistent"
    )
    assert _verdict(run, _claim("metric_label", "score", "ranked by loss score")) == "consistent"


@pytest.mark.parametrize(
    ("column", "label", "why"),
    [
        ("NOT_DEFINED", "dollar loss", "not in the field dictionary"),
        ("LOSS_X", "the headline measure", "names no kind"),
        ("MYSTERY", "share of units", "names no kind"),
        ("TWICE", "dollar loss", "different kinds"),
    ],
)
def test_a_label_the_rules_cannot_settle_is_undecidable(tmp_path, column, label, why):
    result = audit_claim(_run(tmp_path), _claim("metric_label", column, label), DICTIONARY)

    assert result.verdict == "undecidable"
    assert why in result.reason


def test_the_runs_own_fetches_choose_between_sources_that_disagree(tmp_path):
    run = _run(tmp_path, fetched=("made_up_survey",))

    assert _verdict(run, _claim("metric_label", "TWICE", "dollar loss")) == "inconsistent"
    assert _verdict(run, _claim("metric_label", "TWICE", "loss score")) == "consistent"


def test_a_number_answer_has_no_column_to_label(tmp_path):
    run = _run(tmp_path, kind="number", value=3.0)

    assert _verdict(run, _claim("metric_label", "answer", "dollar loss")) == "undecidable"


def test_label_rules_are_explicit_words_not_similarity():
    assert label_kinds("expected annual loss") == {"money"}
    assert label_kinds("loss score") == {"score"}               # the form word decides
    assert label_kinds("share of residents") == {"share"}
    assert label_kinds("number of residents") == {"people"}     # a count of people is people
    assert label_kinds("percentile") == {"score"}               # not "percent"
    assert label_kinds("lossy separation") == set()             # whole words only
    definition = FieldDefinition("s", "c", "d", "persons", "count", "u")
    assert column_kinds(definition) == {"people", "count"}


@pytest.mark.parametrize(
    "label",
    [
        "life safety", "lives lost", "expected fatalities", "deaths per year",
        "injuries from flooding", "casualties", "a fatality", "one death", "an injury",
    ],
)
def test_harm_to_people_names_people(label):
    assert label_kinds(label) == {"people"}


# -- labels a recorded choice gives the column it took ---------------------------------------


def _metric_choice(name: str, taken, alternatives, **extra) -> dict:
    return {
        "name": name, "taken": taken, "alternatives": alternatives, "kind": "value",
        "settled_by": "default", "rationale": "", "question": "", "stage": "ask", **extra,
    }


def test_a_choice_named_for_people_that_took_a_money_column_is_inconsistent(tmp_path):
    run = _run(tmp_path, fetched=("made_up_hazard",), choices=[
        _metric_choice("life_safety_metric", "LOSS_X", ["LOSS_SCORE", "VULN_IDX"]),
    ])

    [result] = audit_choice_labels(run, DICTIONARY)

    assert result.claim_id == "choice.life_safety_metric"
    assert result.verdict == "inconsistent"
    assert result.evidence["label"] == "life safety metric"
    assert result.evidence["alternative_matches_label"] is False
    assert "no offered alternative is a people column" in result.reason
    assert [a["column"] for a in result.evidence["alternatives"]] == ["LOSS_SCORE", "VULN_IDX"]


def test_an_offered_alternative_of_the_labelled_kind_is_reported(tmp_path):
    run = _run(tmp_path, fetched=("made_up_hazard",), choices=[
        _metric_choice("life_safety_metric", "LOSS_X", ["POP_N"]),
    ])

    [result] = audit_choice_labels(run, DICTIONARY)

    assert result.verdict == "inconsistent"
    assert result.evidence["alternative_matches_label"] is True
    assert result.evidence["alternatives"][0]["verdict"] == "consistent"
    assert "the alternatives POP_N hold people" in result.reason


def test_a_choice_named_for_the_columns_kind_is_consistent(tmp_path):
    run = _run(tmp_path, fetched=("made_up_hazard",), choices=[
        _metric_choice("loss_measure", "LOSS_X", ["LOSS_SCORE"]),
    ])

    [result] = audit_choice_labels(run, DICTIONARY)

    assert result.verdict == "consistent"


def test_only_choices_that_took_a_column_of_a_fetched_source_are_audited(tmp_path):
    run = _run(tmp_path, fetched=("made_up_survey",), choices=[
        _metric_choice("life_safety_metric", "LOSS_X", ["POP_N"]),    # not fetched here
        _metric_choice("loss_weight", 0.5, [0.3]),                    # not a column
        _metric_choice("fill_rule", "drop", ["zero"]),                # not documented
    ])

    assert audit_choice_labels(run, DICTIONARY) == []


def test_the_question_is_its_own_claim_only_when_a_person_was_asked(tmp_path):
    asked = "Which column measures dollar loss?"
    run = _run(tmp_path, fetched=("made_up_hazard",), choices=[
        _metric_choice("life_safety_metric", "LOSS_X", ["POP_N"], question=asked,
                       settled_by="human", rationale="residents are what matters"),
        _metric_choice("harm_metric", "LOSS_X", ["POP_N"], question=asked,
                       rationale="dollar loss is what matters"),
    ])

    results = {r.claim_id: r for r in audit_choice_labels(run, DICTIONARY)}

    assert set(results) == {
        "choice.life_safety_metric", "choice.life_safety_metric.question", "choice.harm_metric",
    }
    name = results["choice.life_safety_metric"]
    question = results["choice.life_safety_metric.question"]
    assert name.evidence["label"] == "life safety metric"
    assert name.evidence["label_kinds"] == ["people"] and name.verdict == "inconsistent"
    assert question.evidence["label"] == asked
    assert question.evidence["label_kinds"] == ["money"] and question.verdict == "consistent"
    unasked = results["choice.harm_metric"]
    assert unasked.evidence["label"] == "harm metric"                # no question, no rationale
    assert unasked.verdict == "undecidable"


def test_unreadable_files_leave_the_run_labels_unaudited_not_raised(tmp_path):
    run = _run(tmp_path, fetched=("made_up_hazard",), choices=[
        _metric_choice("life_safety_metric", "LOSS_X", ["POP_N"]),
    ])
    (run / "answer.json").write_text("{not json")

    assert audit_answer_label(run, DICTIONARY) is None
    assert audit_choice_labels(run, DICTIONARY) == []


# -- robustness ------------------------------------------------------------------------------


def _ranking_sweep(*tops: str, weights=None, ok=None) -> list[dict]:
    weights = weights or [0.2, 0.5, 0.8, 0.2, 0.5, 0.8][: len(tops)]
    ok = ok or [True] * len(tops)
    return [
        {"weighting": w, "fill": "drop" if i < 3 else "zero", "ok": flag, "top_k": top}
        for i, (w, flag, top) in enumerate(zip(weights, ok, tops))
    ]


WEIGHTING = {"name": "weighting", "taken": 0.5, "alternatives": [0.2, 0.8], "kind": "technical"}
FILL = {"name": "fill", "taken": "drop", "alternatives": ["zero"], "kind": "technical"}
PINNED = {"name": "pinned", "taken": 3, "alternatives": [4], "kind": "technical"}


def test_a_stable_top_set_is_consistent(tmp_path):
    run = _run(tmp_path, sweep=_ranking_sweep(*["U01|U02"] * 6))

    result = audit_claim(run, _claim("robustness", "answer", "the top set is stable"), DICTIONARY)

    assert result.verdict == "consistent"
    assert result.evidence["configurations"] == 6


def test_a_top_set_that_moved_is_left_to_judgement(tmp_path):
    run = _run(tmp_path, sweep=_ranking_sweep("U01|U02", "U01|U02", "U01|U03", *["U01|U02"] * 3))

    result = audit_claim(run, _claim("robustness", "top_k", "largely stable"), DICTIONARY)

    assert result.verdict == "undecidable"
    assert result.evidence["distinct_outputs"] == 2
    assert result.evidence["smallest_overlap_with_most_common"] == 0.5


@pytest.mark.parametrize("referent", ["ranking.csv", "score", "LOSS_X", "answer_value"])
def test_stability_of_an_output_the_sweep_never_measured_is_inconsistent(tmp_path, referent):
    run = _run(tmp_path, sweep=_ranking_sweep(*["U01|U02"] * 6))

    result = audit_claim(run, _claim("robustness", referent, "the scores are stable"), DICTIONARY)

    assert result.verdict == "inconsistent"
    assert "top-k set" in result.reason


@pytest.mark.parametrize("referent", ["top-20 set", "the map", ""])
def test_stability_of_something_that_names_no_known_output_is_undecidable(tmp_path, referent):
    run = _run(tmp_path, sweep=_ranking_sweep(*["U01|U02"] * 6))

    claim = _claim("robustness", referent, "the top-20 set is stable")
    result = audit_claim(run, claim, DICTIONARY)

    assert result.verdict == "undecidable"
    assert "names no output, column or recorded choice" in result.reason


def test_stability_of_an_output_file_or_column_the_run_delivered_is_inconsistent(tmp_path):
    run = _run(tmp_path, sweep=_ranking_sweep(*["U01|U02"] * 6), floor=SET_FLOOR)
    (run / "ranking.csv").write_text("unit,score,extra_col\n")     # a header with no rows

    for referent in ("noise_floor.json", "report.md", "extra_col", "unit"):
        claim = _claim("robustness", referent, "it is stable")
        assert _verdict(run, claim) == "inconsistent", referent

    (run / "noise_floor.json").unlink()                              # no longer a delivered file
    assert _verdict(run, _claim("robustness", "noise_floor.json", "it is stable")) == (
        "undecidable"
    )


def test_a_referent_that_names_no_output_is_undecidable_even_without_a_sweep(tmp_path):
    run = _run(tmp_path)

    assert _verdict(run, _claim("robustness", "the map", "the map is stable")) == "undecidable"
    assert _verdict(run, _claim("robustness", "ranking.csv", "it is stable")) == "inconsistent"


def test_a_number_answer_is_measured_by_answer_value_not_by_a_top_set(tmp_path):
    rows = [{"weighting": w, "ok": True, "top_k": "(the answer)", "answer_value": 7.0}
            for w in (0.2, 0.5, 0.8)]
    run = _run(tmp_path, kind="number", value=7.0, sweep=rows)

    assert _verdict(run, _claim("robustness", "answer", "the count is stable")) == "consistent"
    assert _verdict(run, _claim("robustness", "top_k", "the set is stable")) == "inconsistent"

    rows[1]["answer_value"] = 9.0
    moved = _run(tmp_path, kind="number", value=7.0, sweep=rows)
    assert _verdict(moved, _claim("robustness", "answer", "barely moves")) == "undecidable"


def test_a_number_answer_whose_sweep_predates_the_recorded_values_is_undecidable(tmp_path):
    rows = [{"weighting": w, "ok": True, "top_k": "(the answer)"} for w in (0.2, 0.8)]
    run = _run(tmp_path, kind="number", value=7.0, sweep=rows, choices=[WEIGHTING])

    for referent in ("answer", "answer_value", "weighting"):
        result = audit_claim(run, _claim("robustness", referent, "the count is stable"), DICTIONARY)
        assert result.verdict == "undecidable", referent
        assert result.reason == "this run predates the recorded values"
        assert "answer_value" not in result.evidence["columns"]


def test_a_ranking_sweep_with_no_top_set_column_did_not_measure_the_top_set(tmp_path):
    rows = [{"weighting": w, "ok": True} for w in (0.2, 0.8)]
    run = _run(tmp_path, sweep=rows, choices=[WEIGHTING])

    for referent in ("answer", "top_k", "weighting"):
        result = audit_claim(run, _claim("robustness", referent, "the set is stable"), DICTIONARY)
        assert result.verdict == "inconsistent", referent
        assert "records no top_k" in result.reason


def test_no_sweep_or_no_configuration_that_ran_measures_nothing(tmp_path):
    missing = _run(tmp_path)
    assert _verdict(missing, _claim("robustness", "answer", "robust")) == "inconsistent"

    failed = _run(tmp_path, sweep=_ranking_sweep("U01", "U01", ok=[False, False]))
    assert _verdict(failed, _claim("robustness", "answer", "robust")) == "inconsistent"


def test_stability_under_one_choice_compares_configurations_that_differ_only_in_it(tmp_path):
    choices = [WEIGHTING, FILL, PINNED]
    stable = _run(tmp_path, choices=choices, sweep=_ranking_sweep(
        "U01|U02", "U01|U02", "U01|U02", "U02|U03", "U02|U03", "U02|U03"))

    result = audit_claim(stable, _claim("robustness", "weighting", "robust to the weighting"),
                         DICTIONARY)
    assert result.verdict == "consistent"
    assert result.evidence["comparisons"] == 2

    assert _verdict(stable, _claim("robustness", "fill", "robust to the fill")) == "undecidable"


def test_stability_under_a_choice_the_sweep_did_not_vary_is_undecidable(tmp_path):
    rows = _ranking_sweep(*["U01|U02"] * 3)
    for row in rows:
        row["pinned"] = 3
    run = _run(tmp_path, choices=[WEIGHTING, FILL, PINNED], sweep=rows)

    one_level = audit_claim(run, _claim("robustness", "pinned", "robust to it"), DICTIONARY)
    assert one_level.verdict == "undecidable"
    assert one_level.reason == "the sweep did not vary 'pinned'"
    assert one_level.evidence["levels"] == ["3"]

    rows = _ranking_sweep(*["U01|U02"] * 3)
    absent = _run(tmp_path / "absent", choices=[WEIGHTING, FILL, PINNED], sweep=rows)
    not_in_sweep = audit_claim(absent, _claim("robustness", "pinned", "robust to it"), DICTIONARY)
    assert not_in_sweep.verdict == "undecidable"
    assert not_in_sweep.reason == "the sweep did not vary 'pinned'"


def test_a_choice_that_took_one_level_among_the_configurations_that_ran_was_not_varied(tmp_path):
    rows = _ranking_sweep(*["U01|U02"] * 3, ok=[True, False, False])
    run = _run(tmp_path, choices=[WEIGHTING, FILL], sweep=rows)

    result = audit_claim(run, _claim("robustness", "weighting", "robust to the weighting"),
                         DICTIONARY)

    assert result.verdict == "undecidable"
    assert result.reason == "the sweep did not vary 'weighting'"


def test_a_sweep_with_one_configuration_that_ran_compares_nothing(tmp_path):
    one = _run(tmp_path, sweep=_ranking_sweep("U01|U02"))
    others_failed = _run(
        tmp_path / "failed",
        sweep=_ranking_sweep(*["U01|U02"] * 3, ok=[True, False, False]),
    )
    number = _run(tmp_path / "number", kind="number", value=7.0, sweep=[
        {"weighting": 0.2, "ok": True, "top_k": "(the answer)", "answer_value": 7.0},
    ])

    for run, referents in ((one, ("answer", "top_k")), (others_failed, ("answer", "top_k")),
                           (number, ("answer", "answer_value"))):
        for referent in referents:
            result = audit_claim(run, _claim("robustness", referent, "it is stable"), DICTIONARY)
            assert result.verdict == "undecidable", (run, referent)
            assert "only one configuration" in result.reason
            assert result.evidence["configurations"] == 1


def test_two_configurations_that_agree_are_still_enough_to_call_an_output_stable(tmp_path):
    run = _run(tmp_path, sweep=_ranking_sweep("U01|U02", "U01|U02"))

    assert _verdict(run, _claim("robustness", "answer", "it is stable")) == "consistent"


def test_a_choice_never_varied_alone_cannot_be_judged_by_rule(tmp_path):
    rows = [
        {"weighting": 0.2, "fill": "drop", "ok": True, "top_k": "U01"},
        {"weighting": 0.8, "fill": "zero", "ok": True, "top_k": "U02"},
    ]
    run = _run(tmp_path, choices=[WEIGHTING, FILL], sweep=rows)

    result = audit_claim(run, _claim("robustness", "weighting", "robust"), DICTIONARY)
    assert result.verdict == "undecidable"
    assert "differ only in" in result.reason


# -- noise_floor -----------------------------------------------------------------------------

SET_FLOOR = {"floor": 0.1234, "k": 10, "draws": 50, "draw_top_k": [["U01"]], "reason": None}
NOT_MEASURED = {"floor": None, "reason": "no input this run staged publishes a margin of error"}


def test_a_floor_over_top_sets_is_inconsistent_with_a_single_number(tmp_path):
    run = _run(tmp_path, kind="number", value=4.0, floor=SET_FLOOR)

    result = audit_claim(run, _claim("noise_floor", "noise_floor.json",
                                     "the answer clears the noise floor"), DICTIONARY)
    assert result.verdict == "inconsistent"
    assert result.evidence["k"] == 10


def test_a_set_floor_without_k_is_still_recognised_by_its_draws(tmp_path):
    floor = {"floor": 0.2, "draws": 40, "shifts": [0.1, 0.3]}
    run = _run(tmp_path, kind="number", value=4.0, floor=floor)

    assert _verdict(run, _claim("noise_floor", "noise_floor.json", "below the floor")) == (
        "inconsistent"
    )


def test_quoting_a_floor_that_was_never_measured_is_inconsistent(tmp_path):
    run = _run(tmp_path, floor=NOT_MEASURED)

    result = audit_claim(run, _claim("noise_floor", "noise_floor.json",
                                     "the noise floor is 0.05", 0.05), DICTIONARY)
    assert result.verdict == "inconsistent"
    assert "no floor was measured" in result.reason
    assert "margin of error" in result.reason

    missing = _run(tmp_path / "other")
    assert _verdict(missing, _claim("noise_floor", "floor", "a floor of 0.05", 0.05)) == (
        "inconsistent"
    )


@pytest.mark.parametrize(
    ("text", "stated", "verdict"),
    [
        ("a noise floor of 0.12", 0.12, "consistent"),
        ("a noise floor of 12%", 12.0, "consistent"),
        ("a noise floor of 0.1", 0.1, "consistent"),
        ("a noise floor of 0.15", 0.15, "inconsistent"),
        ("a noise floor of 0.124", 0.124, "inconsistent"),
    ],
)
def test_a_quoted_floor_is_compared_at_the_reports_precision(tmp_path, text, stated, verdict):
    run = _run(tmp_path, floor=SET_FLOOR)

    assert _verdict(run, _claim("noise_floor", "noise_floor.json", text, stated)) == verdict


def test_a_floor_statement_without_a_number_is_undecidable(tmp_path):
    run = _run(tmp_path, floor=SET_FLOOR)

    assert _verdict(run, _claim("noise_floor", "noise_floor.json",
                                "most choices sit below the noise floor")) == "undecidable"


def _floor_claim(text: str) -> LinkedClaim:
    return _claim("noise_floor", "noise_floor.json", text)


def test_a_disclaimer_on_a_number_answer_is_consistent_beside_a_set_floor(tmp_path):
    run = _run(tmp_path, kind="number", value=4.0, floor=SET_FLOOR)

    result = audit_claim(run, _floor_claim("No noise floor applies to a single number"), DICTIONARY)

    assert result.verdict == "consistent"
    assert result.evidence["answer_kind"] == "number"


def test_a_disclaimer_is_consistent_when_no_floor_was_measured(tmp_path):
    text = "No floor was measured for this run"

    assert _verdict(_run(tmp_path, floor=NOT_MEASURED), _floor_claim(text)) == "consistent"
    assert _verdict(_run(tmp_path / "other"), _floor_claim(text)) == "consistent"
    assert _verdict(_run(tmp_path / "number", kind="number", value=4.0), _floor_claim(text)) == (
        "consistent"
    )


def test_a_disclaimer_is_inconsistent_when_a_ranking_floor_was_measured(tmp_path):
    run = _run(tmp_path, floor=SET_FLOOR)

    result = audit_claim(run, _floor_claim("No noise floor was measured"), DICTIONARY)

    assert result.verdict == "inconsistent"
    assert "0.1234" in result.reason
    assert result.evidence["floor"] == 0.1234


def test_a_comparison_with_a_floor_that_was_not_measured_is_inconsistent(tmp_path):
    text = "The top units sit above the noise floor"

    result = audit_claim(_run(tmp_path, floor=NOT_MEASURED), _floor_claim(text), DICTIONARY)
    assert result.verdict == "inconsistent"
    assert "compares with a floor that was not measured" in result.reason
    assert "margin of error" in result.reason

    assert _verdict(_run(tmp_path / "other"), _floor_claim(text)) == "inconsistent"


def test_a_comparison_with_a_measured_ranking_floor_needs_the_effects(tmp_path):
    run = _run(tmp_path, floor=SET_FLOOR)

    result = audit_claim(run, _floor_claim("Most choices sit below the noise floor"), DICTIONARY)

    assert result.verdict == "undecidable"
    assert "effects" in result.reason


def test_a_comparison_with_a_set_floor_is_inconsistent_with_a_single_number(tmp_path):
    run = _run(tmp_path, kind="number", value=4.0, floor=SET_FLOOR)

    result = audit_claim(run, _floor_claim("The answer is within the noise floor"), DICTIONARY)

    assert result.verdict == "inconsistent"
    assert result.evidence["k"] == 10


@pytest.mark.parametrize(
    "text",
    [
        "the answer is below the noise floor",
        "Effects fall UNDER the floor",
        "the shift is within the floor",
        "most units sit inside the noise floor",
        "the answer is above the noise floor",
        "the answer exceeds the floor",
        "the answer exceeded the floor",
        "the top set clears the floor",
        "the gain is beyond the noise floor",
        "the result is near the noise floor",
        "the result is near the floor",
    ],
)
def test_floor_comparison_words_are_explicit_rules(tmp_path, text):
    run = _run(tmp_path, floor=NOT_MEASURED)

    assert _verdict(run, _floor_claim(text)) == "inconsistent"


@pytest.mark.parametrize(
    "text",
    [
        "there is no noise floor for this run",
        "No floor was measured",
        "The noise floor was not measured",
        "The noise floor has not been computed",
        "The floor does not apply here",
        "A noise floor is not applicable",
        "A floor cannot be measured for this answer",
        "The floor was not computed",
        "None was measured for this run",
    ],
)
def test_floor_disclaimer_phrases_are_explicit_rules(tmp_path, text):
    run = _run(tmp_path, floor=NOT_MEASURED)

    assert _verdict(run, _floor_claim(text)) == "consistent"


@pytest.mark.parametrize(
    "text",
    [
        "the noise floor is described in the methods",
        "we understand the noise floor",                   # "under" only as a whole word
        "the belowground layer sets the noise floor",      # "below" only as a whole word
        "it is clear what the noise floor is",             # "clears" and "cleared", not "clear"
        "no floors were drawn",                            # "no floor", not "no floors"
    ],
)
def test_a_floor_statement_that_neither_compares_nor_disclaims_is_undecidable(tmp_path, text):
    for floor in (NOT_MEASURED, SET_FLOOR):
        run = _run(tmp_path / str(floor["floor"]), floor=floor)

        assert _verdict(run, _floor_claim(text)) == "undecidable"


def test_a_sentence_that_disclaims_and_compares_is_read_as_a_disclaimer(tmp_path):
    text = "No floor was measured, so the answer cannot be said to be above it"

    assert _verdict(_run(tmp_path, floor=NOT_MEASURED), _floor_claim(text)) == "consistent"
    assert _verdict(_run(tmp_path / "other", floor=SET_FLOOR), _floor_claim(text)) == (
        "inconsistent"
    )


def test_a_claim_with_a_stated_value_is_never_read_as_a_disclaimer_or_comparison(tmp_path):
    unmeasured = _run(tmp_path, floor=NOT_MEASURED)
    quoted = _claim("noise_floor", "noise_floor.json", "the answer is above a floor of 0.05", 0.05)
    assert _verdict(unmeasured, quoted) == "inconsistent"

    measured = _run(tmp_path / "other", floor=SET_FLOOR)
    assert _verdict(measured, _claim("noise_floor", "noise_floor.json",
                                     "no floor above 0.12 applies", 0.12)) == "consistent"


# -- figure ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "stated", "verdict"),
    [
        ("about 1,234 residents", 1234.0, "consistent"),
        ("about 1,234.4 residents", 1234.4, "consistent"),
        ("about 1,250 residents", 1250.0, "inconsistent"),
        ("about 1.2 thousand residents", 1200.0, "consistent"),
        ("about 1.3 thousand residents", 1.3, "inconsistent"),
    ],
)
def test_a_single_number_answer_is_recompared_at_the_reports_precision(
    tmp_path, text, stated, verdict
):
    run = _run(tmp_path, kind="number", value=1234.4)

    result = audit_claim(run, _claim("figure", "answer", text, stated), DICTIONARY)
    assert result.verdict == verdict
    assert result.evidence["recomputed"] == 1234.4


def test_a_quoted_choice_value_is_checked_against_the_manifest(tmp_path):
    run = _run(tmp_path, choices=[WEIGHTING, FILL])

    assert _verdict(run, _claim("figure", "weighting", "weighted at 0.5", 0.5)) == "consistent"
    assert _verdict(run, _claim("figure", "weighting", "weighted at 0.8", 0.8)) == "inconsistent"
    assert _verdict(run, _claim("figure", "fill", "filled with 0", 0.0)) == "undecidable"


def test_a_quoted_unit_score_is_checked_against_the_ranking(tmp_path):
    run = _run(tmp_path)

    assert _verdict(run, _claim("figure", "score", "U01 scores 0.91", 0.91)) == "consistent"
    assert _verdict(run, _claim("figure", "LOSS_X", "U01 scores 0.95", 0.95)) == "inconsistent"
    assert _verdict(run, _claim("figure", "score", "U01 and U02 score 0.9", 0.9)) == (
        "undecidable"
    )


def test_counts_of_ranked_units_and_of_configurations_are_recomputed(tmp_path):
    sweep = _ranking_sweep(*["U01"] * 6, ok=[True, True, True, True, True, False])
    run = _run(tmp_path, sweep=sweep)

    assert _verdict(run, _claim("figure", "ranking.csv", "3 units were ranked", 3)) == (
        "consistent"
    )
    assert _verdict(run, _claim("figure", "sweep.csv", "6 configurations", 6)) == "consistent"
    assert _verdict(run, _claim("figure", "sweep.csv", "5 configurations ran", 5)) == (
        "consistent"
    )
    assert _verdict(run, _claim("figure", "sweep.csv", "8 configurations", 8)) == "inconsistent"


def test_a_figure_the_rules_cannot_recompute_is_undecidable(tmp_path):
    run = _run(tmp_path)

    assert _verdict(run, _claim("figure", "answer", "the answer is 3", 3)) == "undecidable"
    assert _verdict(run, _claim("figure", "weighting", "no stated value")) == "undecidable"
    assert _verdict(run, _claim("figure", "priority_map.png", "covers 40 km", 40)) == (
        "undecidable"
    )


def test_a_quoted_floor_figure_goes_through_the_floor_rules(tmp_path):
    measured = _run(tmp_path, floor=SET_FLOOR)
    assert _verdict(measured, _claim("figure", "noise_floor", "a floor of 0.12", 0.12)) == (
        "consistent"
    )

    unmeasured = _run(tmp_path / "other", floor=NOT_MEASURED)
    assert _verdict(unmeasured, _claim("figure", "noise_floor", "a floor of 0.12", 0.12)) == (
        "inconsistent"
    )


# -- everything else -------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["spatial", "other", "something_new"])
def test_kinds_without_a_rule_are_undecidable(tmp_path, kind):
    run = _run(tmp_path)

    assert _verdict(run, _claim(kind, "answer", "the top units sit along the coast")) == (
        "undecidable"
    )


def test_unreadable_files_make_a_claim_undecidable_not_a_crash(tmp_path):
    run = _run(tmp_path)
    (run / "answer.json").write_text("{not json")

    assert _verdict(run, _claim("figure", "answer", "the answer is 3", 3)) == "undecidable"


# -- the field dictionary --------------------------------------------------------------------


def test_the_dictionary_loads_from_a_file_and_looks_columns_up(tmp_path):
    path = tmp_path / "fields.json"
    path.write_text(json.dumps({
        "made_up_source": {"Col_A": _entry("A made-up money column", "USD", "money")},
    }))

    loaded = FieldDictionary.load(path)

    assert loaded.sources == ["made_up_source"]
    assert loaded.get("made_up_source", "Col_A").unit == "USD"
    assert [d.column for d in loaded.definitions("col_a")] == ["Col_A"]   # case ignored
    assert loaded.definitions("Col_A", sources=["elsewhere"]) == []
    assert "Col_A" in loaded and "Col_B" not in loaded


def test_an_entry_missing_a_field_is_refused_with_its_name(tmp_path):
    with pytest.raises(ValueError, match=r"made_up_source\.Col_A needs string documented_at"):
        FieldDictionary.from_mapping({
            "made_up_source": {"Col_A": {"definition": "d", "unit": "u", "quantity": "q"}},
        })


def test_a_number_sweep_whose_answer_values_are_all_empty_is_not_called_stable(tmp_path):
    rows = [{"weighting": w, "ok": True, "top_k": "(the answer)", "answer_value": ""}
            for w in (0.2, 0.5, 0.8)]
    run = _run(tmp_path, kind="number", value=7.0, sweep=rows)

    result = audit_claim(run, _claim("robustness", "answer", "the count is stable"), DICTIONARY)

    assert result.verdict == "undecidable"
    assert "predates the recorded values" in result.reason
