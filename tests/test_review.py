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



@pytest.mark.parametrize(
    ("function", "identifier"),
    [
        ("_check_computation", "compute.raised"),
        ("_check_sentinel_propagation", "data.sentinel_propagation"),
    ],
)
def test_a_check_that_raises_is_reported_as_not_checked(monkeypatch, function, identifier):
    def broken(*_args, **_kwargs):
        raise RuntimeError("a made-up failure inside one check")

    monkeypatch.setattr(review, function, broken)
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = _ranking()

    result = review.run(manifest, ranking=ranking, result_meta=META, layers=LAYERS,
                        top_k=list(ranking["GEOID"][:20]))

    raised = [c for c in result.checks if c.id == identifier]
    assert len(raised) == 1 and raised[0].verdict == "not_checked"
    assert raised[0].finding == "RuntimeError: a made-up failure inside one check"
    assert _verdict(result, "task.region_matches_prompt") == "pass"   # the rest still ran


def test_a_critic_that_raises_does_not_end_the_review(monkeypatch):
    def broken(*_args, **_kwargs):
        raise KeyError("made_up_field")

    monkeypatch.setattr(review.legacy_critic, "run", broken)

    result = review.run(_manifest())

    assert _verdict(result, "critic.raised") == "not_checked"
    assert set(result.dimension_verdicts()) == set(review.DIMENSIONS)


# --------------------------------------------------------------------------------------
# Task alignment
# --------------------------------------------------------------------------------------


def test_the_wrong_hazard_is_caught_even_though_the_ranking_is_well_formed():
    """A flood ranking answering a wildfire request looks perfect from the numbers alone.

    Surfaced, and surfaced as a warning: what the check actually has is the absence of a word,
    and that is not enough to stop a result being released.
    """
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = _ranking().rename(columns={"WFIR_EALT": "RFLD_EALT"})
    meta = dict(META, score_column="RFLD_EALT", what="expected annual loss from riverine flooding")
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers={})
    check = {c.id: c for c in result.checks}["task.hazard_matches_prompt"]
    assert check.verdict == "warning"
    assert check.capped_by_basis
    assert check.expert_action
    assert result.release == "release_with_caveats"


def test_a_compound_hazard_request_answered_from_one_hazard_is_not_held():
    """The case that decided the cap.

    Prompt R2 of the evaluation set, verbatim, asks about "hurricane flooding". The hazard
    check reads two hazards out of it, and a run answering it from the FEMA flood zones has
    evidence named for flood and nothing named for hurricane -- and that run is correct. A
    word match must not be what holds it.
    """
    prompt = (
        "Which hospitals in Miami-Dade County, Florida are most exposed to hurricane flooding?"
    )
    manifest = Manifest(prompt=prompt)
    manifest.note("region resolved: Miami-Dade County, FL (state_fips=12, county_fips=086, fips=12086)")
    _ok_fetch(manifest, source="fema_nfhl_flood_zones")
    # The fixture is the tract ranking used throughout this file. This check reads the prompt
    # against the names of the result columns and the fetched sources, so what the rows are is
    # not what is under test here.
    ranking = _ranking().rename(columns={"WFIR_EALT": "RFLD_EALT"})
    meta = dict(META, score_column="RFLD_EALT", what="expected annual loss from riverine flooding")
    result = review.run(manifest, ranking=ranking, result_meta=meta, layers=LAYERS)
    assert _verdict(result, "task.hazard_matches_prompt") == "warning"
    assert result.release != "hold_for_expert"
    assert not result.failures


def test_the_wrong_geographic_resolution_is_caught():
    """County GEOIDs answering a tract request: five characters where eleven were asked for."""
    manifest = _manifest()
    _ok_fetch(manifest)
    ranking = pd.DataFrame({"GEOID": ["06097", "06055", "06033"], "WFIR_EALT": [30.0, 20.0, 10.0]})
    result = review.run(manifest, ranking=ranking, result_meta=META, layers={})
    check = {c.id: c for c in result.checks}["task.unit_matches_prompt"]
    assert check.verdict == "warning"
    assert check.capped_by_basis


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
# Only a measurement holds a run
# --------------------------------------------------------------------------------------


def test_no_heuristic_check_can_fail_however_it_is_constructed():
    """The rule holds for a check written later by somebody who has not read the module."""
    check = review.Check(
        id="task.invented",
        dimension="task_alignment",
        title="A check that is sure of itself",
        verdict="fail",
        finding="a word was missing",
        basis="heuristic",
    )
    assert check.verdict == "warning"
    assert check.capped_by_basis


def test_a_deterministic_check_still_fails():
    """The cap must not soften the checks that measure something."""
    check = review.Check(
        id="data.counted",
        dimension="data_validity",
        title="A check that counted",
        verdict="fail",
        finding="116 of 121 units were lost",
    )
    assert check.verdict == "fail"
    assert not check.capped_by_basis


@pytest.mark.parametrize(
    "kwargs",
    [
        # Every run shape the review is asked about: a clean one, one whose prompt disagrees
        # with the result, and one whose result disagrees with its own metadata.
        {"ranking": _ranking(), "result_meta": META, "layers": LAYERS},
        {"ranking": _ranking(3), "result_meta": dict(META, unit_column="TRACTFIPS"), "layers": LAYERS},
        {"ranking": None, "result_meta": {}, "layers": {}},
    ],
)
def test_a_hold_always_rests_on_something_that_was_measured(kwargs):
    """No report may tell an expert not to release on the strength of a word match."""
    manifest = _manifest("Which tracts in Sonoma County face hurricane flooding and wildfire?")
    _ok_fetch(manifest)
    result = review.run(manifest, **kwargs)
    assert all(c.basis == "deterministic" for c in result.failures)
    if result.release == "hold_for_expert":
        assert result.failures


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
    check = {c.id: c for c in result.checks}["spatial.transformation_rule"]
    assert check.verdict == "warning"
    assert check.capped_by_basis
    assert "sum" in check.finding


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


def test_the_same_value_choice_answered_by_a_person_releases():
    """The two run shapes the team is about to produce, told apart by one field.

    A batch run has nobody sitting at it, so the agent's default settles the value questions
    and every one of those runs is held -- that is what holds them, and it is the point. The
    demo runs, where a person answered the same question, release.
    """
    manifest = _manifest()
    _ok_fetch(manifest)
    manifest.record_choice(
        Choice(
            stage="analysis",
            name="what_counts_as_exposure",
            taken="building loss",
            alternatives=["building loss", "population loss"],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.HUMAN,
            rationale="answered during the run",
        )
    )
    ranking = _ranking()
    result = review.run(
        manifest,
        ranking=ranking,
        result_meta=META,
        layers=LAYERS,
        top_k=list(ranking["GEOID"][:20]),
    )
    assert _verdict(result, "uncertainty.value_choices_defaulted") == "pass"
    assert result.release == "release"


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
    """Nothing reported before this module existed stops being reported.

    The cache finding is the case to pin: this module warns about a cached input only once it
    is a day old, the critic warns about any cache hit at all, and a fresh cache hit is
    therefore reported by the critic alone.
    """
    manifest = _manifest()
    manifest.record_fetch(
        Fetch(
            source="fema_nri_tract", url="u", ok=True, seconds=2.0,
            from_cache=True, cache_age_seconds=600,
        )
    )
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    assert _verdict(result, "critic.cached_data") == "warning"
    assert _verdict(result, "data.cache_freshness") == "pass"


def test_an_inherited_finding_is_named_for_what_it_is_not_for_where_it_landed():
    """``critic.00`` renames itself whenever an earlier finding does not fire.

    Two runs, the second with one extra problem ahead of the shared one in the critic's own
    ordering. The id of the shared problem has to survive that, or a calibration sheet
    aggregating agree/disagree by id is adding up different things.
    """
    def _review(*, also_cached: bool) -> review.Review:
        manifest = _manifest()
        manifest.record_fetch(
            Fetch(source="tigerweb_census_tracts", url="u", ok=True, seconds=2.0, attempts=4)
        )
        if also_cached:
            # A warning, which the critic sorts ahead of the note above.
            manifest.record_fetch(
                Fetch(source="census_acs", url="u", ok=True, seconds=2.0, from_cache=True)
            )
        return review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)

    expected = "critic.retry_storm:tigerweb_census_tracts"
    assert expected in {c.id for c in _review(also_cached=False).checks}
    assert expected in {c.id for c in _review(also_cached=True).checks}


def test_one_check_firing_twice_keeps_one_row_per_subject():
    """Two flaky sources are two rows, told apart by subject rather than by position."""
    manifest = _manifest()
    for source in ("tigerweb_census_tracts", "census_acs"):
        manifest.record_fetch(Fetch(source=source, url="u", ok=True, seconds=2.0, attempts=4))
    result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
    ids = {c.id for c in result.checks}
    assert "critic.retry_storm:tigerweb_census_tracts" in ids
    assert "critic.retry_storm:census_acs" in ids


def test_a_problem_this_module_checks_itself_is_reported_once():
    """The defaulted value choice is this module's own check; the inherited copy goes.

    Two rows for one judgement collects two agree/disagree verdicts from an expert who made
    one, and reads like two independent checks agreeing.
    """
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
    manifest.record_fetch(
        Fetch(source="cdc_svi_tract", url="u", ok=False, seconds=0.5, error="boom")
    )
    sensitivity = Sensitivity(
        noise_floor=0.0, effects=[], converged=True, complete_design=False,
        design_gap="2 of 8 configurations raised",
    )
    result = review.run(
        manifest, ranking=_ranking(), result_meta=META, layers=LAYERS, sensitivity=sensitivity
    )
    ids = {c.id for c in result.checks}
    assert not [i for i in ids if i.startswith("critic.value_choices_defaulted")]
    assert not [i for i in ids if i.startswith("critic.incomplete_design")]
    assert not [i for i in ids if i.startswith("critic.required_source_missing")]
    assert not [i for i in ids if i.startswith("critic.zero_noise_floor")]
    # Each problem is still reported, by the check here that covers it.
    assert _verdict(result, "uncertainty.value_choices_defaulted") == "fail"
    assert _verdict(result, "uncertainty.decomposition_quality") == "warning"
    assert _verdict(result, "data.fetch_failures") == "fail"
    assert _verdict(result, "uncertainty.floor_measured") == "warning"
    assert result.release == "hold_for_expert"


def test_an_inherited_finding_survives_when_the_check_that_would_cover_it_did_not_report():
    """A check that passed, or looked at nothing, covers nothing.

    The cache pair is the live case, and the two checks deliberately disagree about where the
    line is: past a day both warn and the run shows one row, inside the day this module passes
    and the critic's finding is the only mention of the cache hit. Dropping it against a check
    that found nothing would turn a reported problem into silence.
    """
    def _ids(*, age_seconds: int) -> set[str]:
        manifest = _manifest()
        manifest.record_fetch(
            Fetch(
                source="fema_nri_tract", url="u", ok=True, seconds=2.0,
                from_cache=True, cache_age_seconds=age_seconds,
            )
        )
        result = review.run(manifest, ranking=_ranking(), result_meta=META, layers=LAYERS)
        return {c.id for c in result.checks if c.verdict in ("fail", "warning")}

    fresh = _ids(age_seconds=600)
    assert "critic.cached_data" in fresh
    assert "data.cache_freshness" not in fresh

    stale = _ids(age_seconds=200_000)
    assert "critic.cached_data" not in stale
    assert "data.cache_freshness" in stale


def test_an_unconverged_decomposition_is_still_blocked_by_the_critic():
    """Convergence is deliberately not superseded: this module only warns about it."""
    manifest = _manifest()
    _ok_fetch(manifest)
    sensitivity = Sensitivity(noise_floor=0.2, effects=[], converged=False)
    result = review.run(
        manifest, ranking=_ranking(), result_meta=META, layers=LAYERS, sensitivity=sensitivity
    )
    assert "critic.not_converged" in {c.id for c in result.checks}
    assert result.release == "hold_for_expert"


def test_a_finding_with_no_code_says_its_id_is_a_position():
    """An unstable id must look unstable rather than pass for a failure type."""
    from beacon.contracts import Finding

    manifest = _manifest()
    _ok_fetch(manifest)
    result = review.run(
        manifest,
        ranking=_ranking(),
        result_meta=META,
        layers=LAYERS,
        extra_findings=[Finding(severity="warning", stage="verify", message="from somewhere else")],
    )
    assert "verify.uncoded.00" in {c.id for c in result.checks}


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



def test_a_score_outside_its_own_declared_range_fails_the_run():
    """The description is the analysis's promise about its numbers; a -699 in a 0-1 score is
    the sentinel that one live run carried through, and it holds the run."""
    import pandas as pd
    from beacon.manifest import Manifest
    from beacon.check import review

    ranking = pd.DataFrame({"unit": list("abcde"), "score": [0.9, 0.7, 0.5, 0.1, -699.3]})
    meta = {"unit_column": "unit", "score_column": "score",
            "what": "combined priority score (0-1, higher = higher priority)"}

    assessment = review.run(Manifest(prompt="p"), ranking=ranking, result_meta=meta)

    check = next(c for c in assessment.checks if c.id == "compute.score_within_declared_range")
    assert check.verdict == "fail" and check.basis == "deterministic"
    assert "1 of 5" in check.finding and assessment.release == "hold_for_expert"

    fine = review.run(
        Manifest(prompt="p"), ranking=ranking[ranking.score >= 0], result_meta=meta,
    )
    assert next(c for c in fine.checks if c.id == "compute.score_within_declared_range").verdict == "pass"

    undeclared = review.run(
        Manifest(prompt="p"), ranking=ranking, result_meta={**meta, "what": "expected annual loss in dollars"},
    )
    assert next(c for c in undeclared.checks if c.id == "compute.score_within_declared_range").verdict == "not_checked"



def test_a_quantity_result_has_no_unit_coverage_to_check():
    """Nine hospitals in the floodplain is one number; the 13,765 flood zones it was counted
    against are inputs, not units that were lost."""
    import pandas as pd
    from beacon.manifest import Manifest
    from beacon.check import review

    ranking = pd.DataFrame({"unit": ["(the answer)"], "score": [9.0]})
    meta = {"unit_column": "unit", "score_column": "score", "kind": "number", "what": "hospitals inside the floodplain"}
    layers = {"flood_zones": {"rows": 13765, "fields": ["FLD_ZONE"], "epsg": 4326, "source": "fema"}}

    assessment = review.run(Manifest(prompt="p"), ranking=ranking, result_meta=meta, layers=layers)

    check = next(c for c in assessment.checks if c.id == "data.unit_coverage")
    assert check.verdict == "not_checked" and "single quantity" in check.finding


def test_resolution_categories_and_blend_weights_are_not_aggregation_methods():
    """Would fail by reporting "aggregated by units, lookup, blend_weight=..." to an expert.

    A layer whose alignment only says how it relates to the result's identifiers records no
    method, and a weighting between two objectives is a value choice, not a move between
    resolutions. Observed on a live run: nine of twelve reviews listed exactly that.
    """
    from beacon.contracts import Layer, State

    manifest = _manifest()
    manifest.record_choice(
        Choice(
            stage="analysis",
            name="blend_weight",
            taken="0.3 exposure, 0.7 recovery capacity deficit",
            alternatives=["0.5 exposure, 0.5 recovery capacity deficit"],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.HUMAN,
            rationale="the person chose",
        )
    )
    manifest.record_choice(
        Choice(
            stage="analysis",
            name="aggregation_method",
            taken="population_weighted",
            alternatives=["sum"],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.RULE,
            rationale="a rate is averaged with weights",
        )
    )
    layers = {
        name: Layer(name=name, role="boundary", data=None, kind="vector", epsg=5070,
                    source="x", alignment=alignment)
        for name, alignment in (("tracts", "units"), ("svi", "lookup"), ("zones", "areal interpolation"))
    }
    recorded = review._recorded_alignments(manifest, State(layers=layers, units=None, epsg=5070))
    assert recorded == ["areal interpolation", "aggregation_method=population_weighted"]


def test_an_unmeasured_floor_is_not_read_as_zero_and_the_decomposition_is_still_read():
    manifest = _manifest()
    _ok_fetch(manifest)
    sensitivity = Sensitivity(
        noise_floor=0.0, noise_floor_measured=False, converged=True,
        effects=[Effect(choice="exposure_metric", first_order=0.4, total_effect=0.5, movement=0.6)],
    )
    result = review.run(
        manifest, ranking=_ranking(), result_meta=META, layers=LAYERS, sensitivity=sensitivity
    )
    assert _verdict(result, "uncertainty.floor_measured") == "warning"
    assert _verdict(result, "uncertainty.effects_above_floor") == "not_checked"
    assert _verdict(result, "uncertainty.decomposition_quality") == "pass"
    assert "No noise floor was measured" in result.uncertainty_statement
    assert "exposure_metric" in result.uncertainty_statement
