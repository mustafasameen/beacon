"""What the reliability review must catch, and what it must not claim.

The tests are written against failures observed in live runs rather than against the code's
branches. Three of them -- the mislabelled result columns, the near-total unit loss through a
join, and the fabricated score column -- reproduce a single Sonoma County wildfire run that the
existing critic passed with two benign warnings.
"""

from __future__ import annotations

import pandas as pd
import pytest

from beacon.check import review
from beacon.contracts import Effect, Sensitivity
from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement

PROMPT = "Which census tracts in Sonoma County, California are most exposed to wildfire?"
RESOLVED = "region resolved: Sonoma County, CA (state_fips=06, county_fips=097, fips=06097)"


def _manifest(prompt: str = PROMPT, *, resolved: bool = True) -> Manifest:
    manifest = Manifest(prompt=prompt)
    if resolved:
        manifest.note(RESOLVED)
    return manifest


def _ok_fetch(manifest: Manifest, source: str = "fema_nri_tract", records: int = 121) -> None:
    manifest.record_fetch(
        Fetch(source=source, url="https://example.test", ok=True, seconds=2.0, n_records=records)
    )


def _ranking(n: int = 121) -> pd.DataFrame:
    """A well-formed ranking: irregular scores, descending, one row per tract."""
    return pd.DataFrame(
        {
            "GEOID": [f"06097{i:06d}" for i in range(n)],
            "WFIR_EALT": [round(9_000_000 / (i + 1.7), 2) for i in range(n)],
        }
    )


META = {
    "unit_column": "GEOID",
    "score_column": "WFIR_EALT",
    "what": "expected annual loss from wildfire in dollars",
    "units": "census tracts",
}
LAYERS = {"nri": {"rows": 121, "fields": ["GEOID", "WFIR_EALT", "STCOFIPS"]}}


def _verdict(result: review.Review, check_id: str) -> str:
    for check in result.checks:
        if check.id == check_id:
            return check.verdict
    raise AssertionError(f"no check {check_id!r} ran; ids were {[c.id for c in result.checks]}")


# --------------------------------------------------------------------------------------
# A clean run
# --------------------------------------------------------------------------------------


def test_a_clean_run_is_released():
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = _ranking()
    result = review.run(
        manifest,
        ranking=ranking,
        result_meta=META,
        layers=LAYERS,
        top_k=list(ranking["GEOID"][:20]),
    )
    assert result.release == "release"
    assert not result.failures
    assert _verdict(result, "task.region_matches_prompt") == "pass"
    assert _verdict(result, "task.hazard_matches_prompt") == "pass"
    assert _verdict(result, "compute.sort_direction") == "pass"


def test_every_dimension_is_reported_even_when_nothing_was_checked():
    """Silence must never be ambiguous between "clean" and "never looked at"."""
    result = review.run(_manifest())
    verdicts = result.dimension_verdicts()
    assert set(verdicts) == set(review.DIMENSIONS)
    assert verdicts["external_evidence"] == "not_checked"


# --------------------------------------------------------------------------------------
# Task alignment
# --------------------------------------------------------------------------------------


def test_the_wrong_hazard_is_caught_even_though_the_ranking_is_well_formed():
    """A flood ranking answering a wildfire request looks perfect from the numbers alone."""
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = _ranking().rename(columns={"WFIR_EALT": "RFLD_EALT"})
    meta = dict(META, score_column="RFLD_EALT", what="expected annual loss from riverine flooding")
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers={})
    assert _verdict(result, "task.hazard_matches_prompt") == "fail"
    assert result.release == "hold_for_expert"


def test_the_wrong_geographic_resolution_is_caught():
    """County GEOIDs answering a tract request: five characters where eleven were asked for."""
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = pd.DataFrame({"GEOID": ["06097", "06055", "06033"], "WFIR_EALT": [30.0, 20.0, 10.0]})
    result = review.run(manifest, ranking=ranking, result_meta=META, layers={})
    assert _verdict(result, "task.unit_matches_prompt") == "fail"


def test_a_dropped_second_clause_is_flagged():
    prompt = (
        "Which census tracts in Miami-Dade County, Florida are most exposed to hurricane "
        "flooding, and which of those have the least capacity to recover?"
    )
    manifest = Manifest(prompt=prompt)
    manifest.note("region resolved: Miami-Dade County, FL (state_fips=12, county_fips=086, fips=12086)")
    _ok_fetch(manifest)
    ranking = _ranking().rename(columns={"WFIR_EALT": "HRCN_EALT"})
    meta = dict(META, score_column="HRCN_EALT", what="expected annual loss from hurricane")
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers={})
    assert _verdict(result, "task.clauses_addressed") == "warning"


def test_a_heuristic_check_is_labelled_as_one():
    """An expert must be able to tell a measured fact from a string match."""
    manifest = _manifest()
    _ok_fetch(manifest)
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    by_id = {c.id: c for c in result.checks}
    assert by_id["task.hazard_matches_prompt"].basis == "heuristic"
    assert by_id["data.fetch_failures"].basis == "deterministic"
    assert by_id["external.triangulation"].basis == "deferred"


# --------------------------------------------------------------------------------------
# Data validity
# --------------------------------------------------------------------------------------


def test_units_lost_in_a_join_are_reported():
    """The live failure: 121 tracts staged, five delivered, and nothing said so."""
    manifest = _manifest()
    _ok_fetch(manifest)
    result = review.run(manifest, ranking=_ranking(5), result_meta=META, layers=LAYERS)
    assert _verdict(result, "data.unit_coverage") == "fail"


def test_a_required_source_that_never_arrived_holds_the_run():
    manifest = _manifest()
    manifest.record_fetch(
        Fetch(
            source="tigerweb_census_tracts",
            url="https://example.test",
            ok=False,
            seconds=1.0,
            error="AcquisitionError: 400",
        )
    )
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    assert _verdict(result, "data.fetch_failures") == "fail"
    assert result.release == "hold_for_expert"


# --------------------------------------------------------------------------------------
# Computational correctness
# --------------------------------------------------------------------------------------


def test_an_inverted_ranking_is_caught():
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = _ranking().sort_values("WFIR_EALT").reset_index(drop=True)
    result = review.run(manifest, ranking=ranking, result_meta=META, layers=LAYERS)
    assert _verdict(result, "compute.sort_direction") == "fail"


def test_a_result_that_does_not_match_its_own_metadata_is_a_failure_not_a_silence():
    """The live failure: declared TRACTFIPS, delivered ``unit,score``.

    Before this check the mismatch made every column-keyed check report ``not_checked``, so a
    broken result read as an unverified one.
    """
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = pd.DataFrame({"unit": ["06097000100"], "score": [1000.0]})
    meta = dict(META, unit_column="TRACTFIPS")
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers=LAYERS)
    assert _verdict(result, "compute.declared_columns_exist") == "fail"


def test_fabricated_scores_are_flagged_as_implausible():
    """A perfectly even sequence of round numbers is what invention looks like."""
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = pd.DataFrame(
        {"unit": [f"0609700{i:04d}" for i in range(5)], "score": [1000.0, 800.0, 600.0, 400.0, 200.0]}
    )
    meta = dict(META, unit_column="unit", score_column="score")
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers=LAYERS)
    assert _verdict(result, "compute.score_plausibility") == "warning"


def test_real_looking_scores_are_not_flagged():
    """The plausibility check must not cry wolf on ordinary measured data."""
    manifest = _manifest()
    _ok_fetch(manifest)
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    assert _verdict(result, "compute.score_plausibility") == "pass"


def test_duplicated_units_are_caught():
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = pd.DataFrame(
        {"GEOID": ["06097000100", "06097000100", "06097000200"], "WFIR_EALT": [30.0, 20.0, 10.0]}
    )
    result = review.run(manifest, ranking=ranking, result_meta=META, layers=LAYERS)
    assert _verdict(result, "compute.duplicate_units") == "fail"


# --------------------------------------------------------------------------------------
# Spatial consistency
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "score_column,what,expected",
    [
        ("WFIR_EALT", "expected annual loss in dollars", "extensive"),
        ("RPL_THEMES", "social vulnerability percentile rank", "intensive"),
    ],
)
def test_quantities_are_classified_for_the_transformation_rules(score_column, what, expected):
    assert review._classify_quantity(score_column, what) == expected


def test_summing_an_intensive_quantity_violates_the_approved_rule():
    """Summing a percentile produces a number that looks entirely reasonable."""
    manifest = _manifest()
    _ok_fetch(manifest)
    manifest.record_choice(
        Choice(
            stage="analysis",
            name="aggregation_method",
            taken="sum",
            alternatives=["sum", "population_weighted"],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.RULE,
            rationale="totalled the vulnerability ranks",
        )
    )
    meta = dict(META, score_column="RPL_THEMES", what="social vulnerability percentile rank")
    ranking = _ranking().rename(columns={"WFIR_EALT": "RPL_THEMES"})
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers=LAYERS)
    assert _verdict(result, "spatial.transformation_rule") == "fail"


def test_layers_at_different_resolutions_are_flagged():
    manifest = _manifest()
    _ok_fetch(manifest)
    layers = {
        "tracts": {"rows": 121, "fields": ["GEOID", "TRACT"]},
        "counties": {"rows": 1, "fields": ["COUNTYFP", "STATE"]},
    }
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=layers)
    assert _verdict(result, "spatial.resolution_agreement") == "warning"


# --------------------------------------------------------------------------------------
# Uncertainty and escalation
# --------------------------------------------------------------------------------------


def test_a_value_choice_settled_by_default_holds_the_run():
    """No measurement settles a value judgement, so a defaulted one goes to a person."""
    manifest = _manifest()
    _ok_fetch(manifest)
    manifest.record_choice(
        Choice(
            stage="analysis",
            name="what_counts_as_exposure",
            taken="building loss",
            alternatives=["building loss", "population loss"],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT,
            rationale="nobody was asked",
        )
    )
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    assert _verdict(result, "uncertainty.value_choices_defaulted") == "fail"
    assert result.release == "hold_for_expert"
    assert any(c.id == "uncertainty.value_choices_defaulted" for c in result.expert_actions)


def test_a_zero_noise_floor_is_not_treated_as_a_passing_threshold():
    manifest = _manifest()
    _ok_fetch(manifest)
    sensitivity = Sensitivity(noise_floor=0.0, effects=[], converged=True)
    result = review.run(
        manifest, ranking=_ranking(), result_meta=META, layers=LAYERS, sensitivity=sensitivity
    )
    assert _verdict(result, "uncertainty.floor_measured") == "warning"


def test_effects_above_the_floor_reach_the_uncertainty_statement():
    manifest = _manifest()
    _ok_fetch(manifest)
    sensitivity = Sensitivity(
        noise_floor=0.1,
        effects=[Effect(choice="exposure_metric", first_order=0.4, total_effect=0.5, movement=0.6)],
        converged=True,
    )
    result = review.run(
        manifest, ranking=_ranking(), result_meta=META, layers=LAYERS, sensitivity=sensitivity
    )
    assert "exposure_metric" in result.uncertainty_statement


# --------------------------------------------------------------------------------------
# Output contract
# --------------------------------------------------------------------------------------


def test_the_existing_critic_still_runs_underneath():
    """Nothing reported before this module existed stops being reported."""
    manifest = _manifest()
    manifest.record_fetch(
        Fetch(source="cdc_svi_tract", url="u", ok=False, seconds=0.5, error="boom")
    )
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    assert any(c.id.startswith("critic.") for c in result.checks)


def test_every_check_carries_a_slot_for_an_expert_verdict():
    """The calibration pass needs somewhere to record agree/disagree, per finding."""
    manifest = _manifest()
    _ok_fetch(manifest)
    payload = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS).to_dict()
    assert payload["checks"]
    for check in payload["checks"]:
        assert check["expert_agrees"] is None
        assert check["id"] and check["dimension"] and check["verdict"]


def test_check_ids_are_unique_within_a_review():
    """Stable per-failure-type calibration needs one row per check, not collisions."""
    manifest = _manifest()
    manifest.record_fetch(Fetch(source="a", url="u", ok=False, seconds=0.1, error="x"))
    manifest.record_fetch(Fetch(source="b", url="u", ok=False, seconds=0.1, error="y"))
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    ids = [c.id for c in result.checks]
    assert len(ids) == len(set(ids))


def test_findings_for_is_a_drop_in_replacement_for_the_critic():
    manifest = _manifest()
    _ok_fetch(manifest)
    findings = review.findings_for(manifest)
    assert all(hasattr(f, "severity") and hasattr(f, "message") for f in findings)


def test_the_markdown_names_the_recommendation_and_the_expert_decisions():
    manifest = _manifest()
    _ok_fetch(manifest)
    manifest.record_choice(
        Choice(
            stage="analysis",
            name="what_counts",
            taken="a",
            alternatives=["a", "b"],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT,
            rationale="",
        )
    )
    text = review.run(
        manifest, ranking=_ranking(), result_meta=META, layers=LAYERS
    ).to_markdown()
    assert "HOLD FOR EXPERT REVIEW" in text
    assert "Decisions for a human expert" in text
    assert "no repair loop" in text
