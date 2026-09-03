"""Tests for stage 8 · CRITIC.

Offline and in memory throughout: no network, no files, synthetic GeoDataFrames built from
shapely primitives. Each test fires or clears exactly one check from ``critic.run``.
Assertions target severity and presence, keyed on a keyword in the message, rather than
exact wording, so a reworded message does not break the suite.
"""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import Polygon

from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement
from beacon.contracts import Analysis, Effect, Finding, Layer, Ranking, Sensitivity, State
from beacon.check.critic import run

# ----------------------------------------------------------------------------------------
# Fixtures and small factories
# ----------------------------------------------------------------------------------------

_ORDER = {"blocking": 0, "warning": 1, "note": 2}


def has_finding(findings: list[Finding], severity: str, keyword: str) -> bool:
    """True if any finding has the given severity and carries ``keyword`` in its message."""
    keyword = keyword.lower()
    return any(f.severity == severity and keyword in f.message.lower() for f in findings)


def make_manifest() -> Manifest:
    return Manifest(prompt="test run")


def make_fetch(
    source: str = "census_acs",
    *,
    ok: bool = True,
    seconds: float = 1.5,
    n_records: int | None = 100,
    from_cache: bool = False,
    attempts: int = 1,
    error: str | None = None,
    optional: bool = False,
    recovered: bool = False,
) -> Fetch:
    return Fetch(
        source=source,
        url=f"https://example.test/{source}",
        ok=ok,
        seconds=seconds,
        n_records=n_records,
        from_cache=from_cache,
        attempts=attempts,
        error=error,
        optional=optional,
        recovered=recovered,
    )


def make_choice(
    stage: str = "align",
    name: str = "join_predicate",
    *,
    alternatives: list[str] | None = None,
    kind: ChoiceKind = ChoiceKind.TECHNICAL,
    settled_by: Settlement = Settlement.RULE,
) -> Choice:
    return Choice(
        stage=stage,
        name=name,
        taken="intersects",
        alternatives=["within", "nearest"] if alternatives is None else alternatives,
        kind=kind,
        settled_by=settled_by,
        rationale="test rationale",
    )


def make_units(n: int = 3, **columns: list) -> gpd.GeoDataFrame:
    geoms = [Polygon([(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]) for i in range(n)]
    data: dict = {"geoid": [f"unit-{i}" for i in range(n)]}
    data.update(columns)
    return gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:5070")


def make_layer(
    name: str = "population",
    *,
    role: str = "population",
    kind: str = "vector",
    epsg: int = 5070,
    n_rows: int = 3,
    data=None,
) -> Layer:
    if data is None:
        geoms = [Polygon([(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]) for i in range(n_rows)]
        data = gpd.GeoDataFrame({"value": list(range(n_rows))}, geometry=geoms, crs="EPSG:5070")
    return Layer(
        name=name,
        role=role,
        data=data,
        kind=kind,
        epsg=epsg,
        source="census_acs",
        alignment="zonal mean",
    )


def clean_state(n: int = 3) -> State:
    units = make_units(n, pct_poverty=[0.1, 0.2, 0.3][:n])
    layer = make_layer(n_rows=n)
    return State(layers={"population": layer}, units=units, epsg=5070)


def clean_analysis() -> Analysis:
    ranking = Ranking(definition="def-a", scores={"unit-0": 1.0}, top_k=["unit-0"])
    return Analysis(rankings=[ranking], robust_core=["unit-0"])


def clean_sensitivity() -> Sensitivity:
    effect = Effect(choice="align.join_predicate", first_order=0.3, total_effect=0.4)
    return Sensitivity(noise_floor=0.05, effects=[effect], converged=True)


# ----------------------------------------------------------------------------------------
# 1 · Required sources missing
# ----------------------------------------------------------------------------------------


def test_missing_required_source_is_blocking() -> None:
    """Would fail to catch a run that reports as whole while a required source is absent."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("fema_nri", ok=False, error="timeout"))
    result = run(manifest)
    assert has_finding(result, "blocking", "fema_nri")


def test_missing_optional_source_is_not_blocking() -> None:
    """Would fail by blocking a run over a source the run never required in the first place."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("nifc_fires", ok=False, error="timeout", optional=True))
    assert run(manifest) == []


def test_recovered_failed_fetch_is_not_blocking() -> None:
    """Would fail by re-blocking a source a later retry already recovered in full."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("fema_nri", ok=False, error="timeout"))
    manifest.mark_recovered("fema_nri")
    assert run(manifest) == []


# ----------------------------------------------------------------------------------------
# 2 · Served from cache
# ----------------------------------------------------------------------------------------


def test_cached_source_is_warning() -> None:
    """Would fail to disclose that a run's result rests on cached rather than live data."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("census_acs", ok=True, from_cache=True))
    result = run(manifest)
    assert has_finding(result, "warning", "census_acs")


def test_live_source_is_not_flagged_for_cache() -> None:
    """Would fail by warning about caching on a run that made a live fetch."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("census_acs", ok=True, from_cache=False))
    assert run(manifest) == []


# ----------------------------------------------------------------------------------------
# 3 · Choices with no alternatives
# ----------------------------------------------------------------------------------------


def test_choice_with_no_alternatives_is_blocking() -> None:
    """Would fail to catch a choice that reached the critic with its alternatives stripped."""
    manifest = make_manifest()
    choice = make_choice()
    choice.alternatives = []  # the constructor forbids this; simulate it built another way
    manifest.record_choice(choice)
    result = run(manifest)
    assert has_finding(result, "blocking", "join_predicate")


def test_choice_with_alternatives_is_not_flagged() -> None:
    """Would fail by blocking every ordinary, validly recorded choice."""
    manifest = make_manifest()
    manifest.record_choice(make_choice())
    assert run(manifest) == []


# ----------------------------------------------------------------------------------------
# 4 · Defaulted choices
# ----------------------------------------------------------------------------------------


def test_defaulted_technical_choice_is_note() -> None:
    """Would fail to surface a technical choice that nothing actually settled."""
    manifest = make_manifest()
    manifest.record_choice(
        make_choice(kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT)
    )
    result = run(manifest)
    assert has_finding(result, "note", "join_predicate")
    assert not has_finding(result, "warning", "join_predicate")


def test_defaulted_value_choice_is_warning() -> None:
    """Would fail to raise severity when a value-laden question was answered by software."""
    manifest = make_manifest()
    manifest.record_choice(
        make_choice(name="equity_weighting", kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT)
    )
    result = run(manifest)
    assert has_finding(result, "warning", "equity_weighting")
    assert not has_finding(result, "note", "equity_weighting")


def test_measurement_settled_choice_is_not_flagged() -> None:
    """Would fail by flagging a choice that measurement, not a default, actually settled."""
    manifest = make_manifest()
    manifest.record_choice(
        make_choice(kind=ChoiceKind.TECHNICAL, settled_by=Settlement.MEASUREMENT)
    )
    assert run(manifest) == []


# ----------------------------------------------------------------------------------------
# 5 · Suspiciously fast fetches
# ----------------------------------------------------------------------------------------


def test_fast_ok_fetch_with_records_is_note() -> None:
    """Would fail to catch an unlabelled cache hit disguised as a live sub-10ms fetch."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("tigerweb", ok=True, seconds=0.001, n_records=50))
    result = run(manifest)
    assert has_finding(result, "note", "tigerweb")


def test_normal_speed_fetch_is_not_flagged() -> None:
    """Would fail by treating an ordinary network round trip as a mislabelled cache hit."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("tigerweb", ok=True, seconds=1.2, n_records=50))
    assert run(manifest) == []


def test_fast_fetch_with_no_records_is_not_flagged() -> None:
    """Would fail by treating a fast empty response (e.g. a 204) as a hidden cache hit."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("tigerweb", ok=True, seconds=0.001, n_records=0))
    assert run(manifest) == []


# ----------------------------------------------------------------------------------------
# 6 · Retry storms
# ----------------------------------------------------------------------------------------


def test_high_attempt_count_is_note() -> None:
    """Would fail to surface endpoint flakiness that a run's own retries papered over."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("nhc_storms", ok=True, attempts=4))
    result = run(manifest)
    assert has_finding(result, "note", "nhc_storms")


def test_low_attempt_count_is_not_flagged() -> None:
    """Would fail by reporting flakiness for a source that succeeded on its first attempt."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("nhc_storms", ok=True, attempts=1))
    assert run(manifest) == []


# ----------------------------------------------------------------------------------------
# 7 · Geographic CRS
# ----------------------------------------------------------------------------------------


def test_geographic_state_epsg_is_blocking() -> None:
    """Would fail to catch area/distance work performed directly on degree coordinates."""
    state = State(layers={}, units=None, epsg=4326)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "blocking", "geographic")


def test_projected_state_epsg_is_not_flagged_geographic() -> None:
    """Would fail by blocking an ordinary, correctly projected analysis CRS."""
    state = State(layers={}, units=None, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "blocking", "geographic")


# ----------------------------------------------------------------------------------------
# 8 · Web Mercator
# ----------------------------------------------------------------------------------------


def test_web_mercator_state_epsg_is_blocking() -> None:
    """Would fail to catch area computed in a conformal frame that inflates area by latitude."""
    state = State(layers={}, units=None, epsg=3857)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "blocking", "mercator")


def test_non_mercator_state_epsg_is_not_flagged() -> None:
    """Would fail by blocking a state that was never in Web Mercator to begin with."""
    state = State(layers={}, units=None, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "blocking", "mercator")


# ----------------------------------------------------------------------------------------
# 9 · Layer CRS disagreement
# ----------------------------------------------------------------------------------------


def test_layer_epsg_mismatch_is_blocking() -> None:
    """Would fail to catch a layer that kept its source CRS instead of being reprojected."""
    layer = make_layer("hazard_layer", epsg=4326)
    state = State(layers={"hazard_layer": layer}, units=None, epsg=5070)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "blocking", "hazard_layer")


def test_layer_epsg_match_is_not_flagged() -> None:
    """Would fail by blocking a layer that was correctly reprojected into the state's CRS."""
    layer = make_layer("hazard_layer", epsg=5070)
    state = State(layers={"hazard_layer": layer}, units=None, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "blocking", "hazard_layer")


# ----------------------------------------------------------------------------------------
# 10 · Row count mismatch
# ----------------------------------------------------------------------------------------


def test_layer_row_count_mismatch_is_blocking() -> None:
    """Would fail to catch a layer that was never reduced onto the analysis units."""
    units = make_units(3)
    layer = make_layer("population", n_rows=7)
    state = State(layers={"population": layer}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "blocking", "population")


def test_layer_row_count_match_is_not_flagged() -> None:
    """Would fail by blocking a layer that was correctly reduced onto the analysis units."""
    units = make_units(3)
    layer = make_layer("population", n_rows=3)
    state = State(layers={"population": layer}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "blocking", "population")


def test_raster_layer_row_count_is_not_checked() -> None:
    """Would fail by crashing or misfiring when a raster layer has no row-count concept."""
    units = make_units(3)
    layer = make_layer("elevation", role="terrain", kind="raster", data=object())
    state = State(layers={"elevation": layer}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "blocking", "elevation")


# ----------------------------------------------------------------------------------------
# 11 · Sentinel values
# ----------------------------------------------------------------------------------------


def test_sentinel_value_is_blocking() -> None:
    """Would fail to catch an unmasked CDC -999 poisoning a mean taken over the column."""
    units = make_units(3, svi_score=[0.4, -999, 0.6])
    state = State(layers={}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "blocking", "svi_score")


def test_no_sentinel_values_is_not_flagged() -> None:
    """Would fail by blocking an ordinary column that never held a placeholder value."""
    units = make_units(3, svi_score=[0.4, 0.5, 0.6])
    state = State(layers={}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "blocking", "svi_score")


def test_sentinel_scan_skips_the_geometry_column() -> None:
    """Would fail by trying to compare geometry objects to sentinel integers and crashing."""
    units = make_units(3, svi_score=[0.4, 0.5, 0.6])
    state = State(layers={}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)  # must not raise
    assert not has_finding(result, "blocking", "geometry")


# ----------------------------------------------------------------------------------------
# 12 · Implausible ranges
# ----------------------------------------------------------------------------------------


def test_share_column_out_of_range_is_warning() -> None:
    """Would fail to catch a pct_-named column holding raw counts instead of a rate."""
    units = make_units(3, pct_poverty=[12.0, 45.0, 340.0])
    state = State(layers={}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "warning", "pct_poverty")


def test_share_column_in_range_is_not_flagged() -> None:
    """Would fail by warning about a share column that holds entirely ordinary percentages."""
    units = make_units(3, pct_poverty=[12.0, 45.0, 60.0])
    state = State(layers={}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "warning", "pct_poverty")


def test_non_share_column_out_of_range_is_not_flagged() -> None:
    """Would fail by treating every large number as an implausible share, not just named ones."""
    units = make_units(3, population_count=[1200.0, 4500.0, 9800.0])
    state = State(layers={}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert not has_finding(result, "warning", "population_count")


# ----------------------------------------------------------------------------------------
# 13 · Empty robust core
# ----------------------------------------------------------------------------------------


def test_empty_robust_core_is_note() -> None:
    """Would fail to report that no unit survives every definition as a finding at all."""
    ranking = Ranking(definition="def-a", scores={"unit-0": 1.0}, top_k=["unit-0"])
    analysis = Analysis(rankings=[ranking], robust_core=[])
    result = run(make_manifest(), analysis=analysis)
    assert has_finding(result, "note", "robust core")


def test_nonempty_robust_core_is_not_flagged() -> None:
    """Would fail by reporting an empty-core note when the core is not actually empty."""
    result = run(make_manifest(), analysis=clean_analysis())
    assert not has_finding(result, "note", "robust core")


# ----------------------------------------------------------------------------------------
# 14 · Effects at or below the noise floor
# ----------------------------------------------------------------------------------------


def test_effect_at_floor_is_note() -> None:
    """Would fail to flag an effect reported as a finding that never cleared the noise floor."""
    effect = Effect(choice="analysis.definition", first_order=0.05, total_effect=0.10, movement=0.10)
    sensitivity = Sensitivity(noise_floor=0.10, effects=[effect], converged=True)
    result = run(make_manifest(), sensitivity=sensitivity)
    assert has_finding(result, "note", "analysis.definition")


def test_effect_above_floor_is_not_flagged() -> None:
    """Would fail by discounting an effect that clearly exceeds the run's own noise floor."""
    effect = Effect(choice="analysis.definition", first_order=0.05, total_effect=0.90, movement=0.90)
    sensitivity = Sensitivity(noise_floor=0.10, effects=[effect], converged=True)
    result = run(make_manifest(), sensitivity=sensitivity)
    assert not has_finding(result, "note", "analysis.definition")


# ----------------------------------------------------------------------------------------
# 15 · A floor of zero
# ----------------------------------------------------------------------------------------


def test_zero_noise_floor_is_warning() -> None:
    """Would fail to distinguish an unmeasured floor from a genuinely small one."""
    sensitivity = Sensitivity(noise_floor=0.0, effects=[], converged=True)
    result = run(make_manifest(), sensitivity=sensitivity)
    assert has_finding(result, "warning", "zero")


def test_nonzero_noise_floor_is_not_flagged() -> None:
    """Would fail by warning about a noise floor that was actually measured as nonzero."""
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)
    result = run(make_manifest(), sensitivity=sensitivity)
    assert not has_finding(result, "warning", "zero")


# ----------------------------------------------------------------------------------------
# 16 · Non-convergence
# ----------------------------------------------------------------------------------------


def test_nonconvergence_is_blocking() -> None:
    """Would fail to block a sensitivity result whose variance decomposition never converged."""
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=False)
    result = run(make_manifest(), sensitivity=sensitivity)
    assert has_finding(result, "blocking", "converge")


def test_convergence_is_not_flagged() -> None:
    """Would fail by blocking a sensitivity result that converged normally."""
    sensitivity = Sensitivity(noise_floor=0.05, effects=[], converged=True)
    result = run(make_manifest(), sensitivity=sensitivity)
    assert not has_finding(result, "blocking", "converge")


# ----------------------------------------------------------------------------------------
# Cross-cutting: ordering and end-to-end behaviour
# ----------------------------------------------------------------------------------------


def test_findings_ordered_most_severe_first() -> None:
    """Would fail if a caller had to sort the output itself to find the blocking issues."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("fema_nri", ok=False, error="timeout"))  # blocking
    manifest.record_fetch(make_fetch("census_acs", ok=True, from_cache=True))  # warning
    manifest.record_choice(
        make_choice(kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT)  # note
    )
    result = run(manifest)
    severities = [f.severity for f in result]
    assert severities == ["blocking", "warning", "note"]


def test_run_with_only_manifest_does_not_crash() -> None:
    """Would fail if the critic could not run before the state/analysis/sensitivity stages do."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("census_acs"))
    result = run(manifest)
    assert isinstance(result, list)


def test_clean_run_has_no_findings() -> None:
    """Would fail if the critic raised a false positive somewhere on an unremarkable run."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("census_acs", ok=True))
    manifest.record_choice(make_choice(kind=ChoiceKind.TECHNICAL, settled_by=Settlement.RULE))
    result = run(
        manifest,
        state=clean_state(),
        analysis=clean_analysis(),
        sensitivity=clean_sensitivity(),
    )
    assert result == []


def test_every_finding_names_a_remedy() -> None:
    """Would fail if any check reported a problem without saying what would clear it."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("fema_nri", ok=False, error="timeout"))
    manifest.record_fetch(make_fetch("census_acs", ok=True, from_cache=True))
    manifest.record_choice(
        make_choice(kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, name="equity")
    )
    state = State(layers={}, units=None, epsg=4326)
    sensitivity = Sensitivity(noise_floor=0.0, effects=[], converged=False)
    result = run(manifest, state=state, sensitivity=sensitivity)
    assert result
    assert all(f.remedy for f in result)


def test_every_finding_names_the_check_that_produced_it() -> None:
    """Would fail if a check reported a problem with no stable name for it.

    The review folds these findings into its own report, and its ids used to be positions in
    this list -- ``critic.00``, ``critic.01`` -- so a finding was renamed whenever an earlier
    one happened not to fire. Several people are going to mark agree/disagree on finished runs,
    and that only aggregates per failure type if the same problem carries the same name in
    every run.
    """
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("fema_nri", ok=False, error="timeout"))
    manifest.record_fetch(make_fetch("census_acs", ok=True, from_cache=True))
    manifest.record_choice(
        make_choice(kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, name="equity")
    )
    state = State(layers={}, units=None, epsg=4326)
    sensitivity = Sensitivity(noise_floor=0.0, effects=[], converged=False)
    result = run(manifest, state=state, sensitivity=sensitivity)
    assert result
    assert all(f.code for f in result)


def test_a_check_that_fires_twice_in_one_run_names_its_subject() -> None:
    """Two missing sources are two findings, told apart by what they are about."""
    manifest = make_manifest()
    manifest.record_fetch(make_fetch("fema_nri", ok=False, error="timeout"))
    manifest.record_fetch(make_fetch("census_acs", ok=False, error="503"))
    codes = {f.code for f in run(manifest)}
    assert codes == {
        "required_source_missing:fema_nri",
        "required_source_missing:census_acs",
    }



def test_sentinels_in_a_staged_layer_are_named_by_layer_and_column():
    """The analysis reads staged inputs, not only the delivered units. A -999 left in an input
    is what turns into an impossible score downstream, so it is reported where it sits."""
    import pandas as pd
    from beacon.contracts import Layer, State

    svi = pd.DataFrame({"FIPS": ["a", "b", "c"], "RPL_THEMES": [0.2, -999.0, 0.7]})
    state = State(
        layers={"svi": Layer(name="svi", role="population", data=svi, kind="vector", epsg=4326, source="cdc")},
        units=None, epsg=4326,
    )

    from beacon.check import critic as _critic

    findings = _critic.run(Manifest(prompt="p"), state)

    hits = [f for f in findings if f.code == "sentinel_values:svi"]
    assert len(hits) == 1 and hits[0].severity == "warning"
    assert "RPL_THEMES (1)" in hits[0].message and "1 column(s)" in hits[0].message



def test_a_source_that_failed_several_times_is_one_missing_source():
    """Four attempts at one endpoint are one missing source with four errors behind it,
    not four missing sources; the record should read the way the run happened."""
    from beacon.check import critic as _critic

    manifest = Manifest(prompt="p")
    for i in range(3):
        manifest.record_fetch(Fetch(source="fema_nfhl_flood_zones", url="https://x", ok=False,
                                    seconds=1.0, error=f"error {i}"))

    findings = [f for f in _critic.run(manifest) if f.code.startswith("required_source_missing")]

    assert len(findings) == 1
    assert findings[0].code == "required_source_missing:fema_nfhl_flood_zones"
    assert "3 failed fetch(es)" in findings[0].message and "error 2" in findings[0].message


def test_units_dropped_from_a_layer_at_the_result_resolution_is_a_warning() -> None:
    """Would fail by blocking an analysis that left out units with no usable data.

    A layer that shares the result's identifiers and carries five more rows than the result
    delivered is a layer the analysis dropped units from, which is a reason to give, not a
    join that paired the wrong rows.
    """
    units = make_units(3)
    layer = make_layer("svi", n_rows=8)
    layer.alignment = "units"
    state = State(layers={"svi": layer}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "warning", "5 unit(s)")
    assert not has_finding(result, "blocking", "svi")


def test_a_layer_with_fewer_rows_than_the_result_keeps_the_strict_reading() -> None:
    """Would fail by excusing a result that delivers units its own unit layer lacks."""
    units = make_units(5)
    layer = make_layer("svi", n_rows=3)
    layer.alignment = "units"
    state = State(layers={"svi": layer}, units=units, epsg=5070)
    result = run(make_manifest(), state=state)
    assert has_finding(result, "blocking", "svi")
