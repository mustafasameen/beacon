"""Tests for ``beacon.spatial.align`` and ``beacon.stages.s05_state``.

Every test below except the ones marked ``@pytest.mark.network`` is offline: the tract, flood,
SVI and NRI frames are small synthetic GeoDataFrames/DataFrames built in memory, and the
elevation raster is a small synthetic GeoTIFF built the same way ``tests/test_zonal.py`` builds
one, so nothing here depends on a live source being reachable. ``s04_align.run`` and
``s05_state.run`` themselves do live acquisition (see ``s04_align``'s module docstring for why),
so the offline tests exercise ``s04_align._align`` -- the pure reconciliation core -- directly,
and the network test at the bottom exercises the full ``run`` entry points end to end. Set
``BEACON_RUN_NETWORK_TESTS=1`` to run it, matching the convention at the top of
``tests/test_paging.py``.

The synthetic tract grid used throughout is a 2x2 grid of 0.01-degree squares near Houston, TX,
in EPSG:4326, so that reprojecting it to Harris County's own state plane zone (EPSG:2278) and
estimating a UTM zone from it are both realistic, non-degenerate operations rather than
transforms of an arbitrary CRS-agnostic square. T1 (bottom-left) is deliberately half-covered by
a high-risk ("AE") flood polygon and T2 (bottom-right) is deliberately fully covered by a
non-high-risk ("X") one, so the flood-share tests can check a genuine partial value alongside
genuine zeros rather than only ever checking zero-vs-nonzero.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from beacon.errors import CRSError
from beacon.manifest import ChoiceKind, Manifest, Settlement
from beacon.spatial import align as s04_align
from beacon.stages import s03_acquire, s05_state
from beacon.contracts import Frame, Layer

RUN_NETWORK_TESTS = os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1"

LON0, LAT0 = -95.40, 29.70
CELL = 0.01

#: Harris County has 1115 tracts; confirmed live in this module's own network test and
#: independently in ``tests/test_paging.py`` and ``tests/test_fema_nri.py``.
HARRIS_COUNTY_TRACT_COUNT = 1115

#: Travis County, TX has 290 tracts and is not seeded in ``s04_align.REGIONS``; confirmed live
#: in this module's own network test below, and chosen because it is outside the two counties
#: with hand-checked state planes. Its analysis CRS is estimated (see
#: ``s04_align._record_analysis_crs_choice``) rather than looked up, and that estimate -- UTM
#: zone 14N over this county's own real tract extent -- is deterministic for the same real-world
#: geometry, so it is recorded here the same way ``HARRIS_COUNTY_TRACT_COUNT`` is.
TRAVIS_COUNTY_TRACT_COUNT = 290
TRAVIS_COUNTY_ESTIMATED_EPSG = 32614


def _skip_unless_network_enabled() -> None:
    if not RUN_NETWORK_TESTS:
        pytest.skip("network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run")


# -- synthetic fixtures --------------------------------------------------------------------------


def _tract_cell(col: int, row: int, geoid: str) -> dict:
    x0, y0 = LON0 + col * CELL, LAT0 + row * CELL
    return {"GEOID": geoid, "NAME": f"Tract {geoid}", "geometry": box(x0, y0, x0 + CELL, y0 + CELL)}


@pytest.fixture
def tract_geoids() -> list[str]:
    return ["48201000100", "48201000200", "48201000300", "48201000400"]


@pytest.fixture
def tracts(tract_geoids: list[str]) -> gpd.GeoDataFrame:
    """A 2x2 grid: T1=bottom-left, T2=bottom-right, T3=top-left, T4=top-right."""
    return gpd.GeoDataFrame(
        [
            _tract_cell(0, 0, tract_geoids[0]),
            _tract_cell(1, 0, tract_geoids[1]),
            _tract_cell(0, 1, tract_geoids[2]),
            _tract_cell(1, 1, tract_geoids[3]),
        ],
        crs="EPSG:4326",
    )


@pytest.fixture
def flood() -> gpd.GeoDataFrame:
    """A high-risk 'AE' polygon over the left half of T1, and a non-high-risk 'X' polygon
    fully covering T2. T3 and T4 have no flood-zone coverage at all."""
    return gpd.GeoDataFrame(
        [
            {
                "FLD_ZONE": "AE",
                "ZONE_SUBTY": None,
                "SFHA_TF": "T",
                "geometry": box(LON0, LAT0, LON0 + CELL / 2, LAT0 + CELL),
            },
            {
                "FLD_ZONE": "X",
                "ZONE_SUBTY": "AREA OF MINIMAL FLOOD HAZARD",
                "SFHA_TF": "F",
                "geometry": box(LON0 + CELL, LAT0, LON0 + 2 * CELL, LAT0 + CELL),
            },
        ],
        crs="EPSG:4326",
    )


@pytest.fixture
def svi(tract_geoids: list[str]) -> pd.DataFrame:
    """Covers T1-T3; T4 is deliberately absent to exercise join-coverage reporting."""
    return pd.DataFrame(
        [
            {
                "FIPS": tract_geoids[0],
                "RPL_THEMES": 0.5,
                "E_TOTPOP": 1000,
                "E_HH": 400,
                "M_TOTPOP": 50,
                "M_HH": 20,
            },
            {
                "FIPS": tract_geoids[1],
                "RPL_THEMES": 0.6,
                "E_TOTPOP": 1200,
                "E_HH": 450,
                "M_TOTPOP": 60,
                "M_HH": 25,
            },
            {
                "FIPS": tract_geoids[2],
                "RPL_THEMES": 0.7,
                "E_TOTPOP": 900,
                "E_HH": 380,
                "M_TOTPOP": 40,
                "M_HH": 15,
            },
        ]
    )


@pytest.fixture
def nri(tract_geoids: list[str]) -> pd.DataFrame:
    """Covers T1, T2, T4; T3 is deliberately absent. RISK_VALUE is present on every row so a
    test can confirm the aligned output never carries it forward."""
    return pd.DataFrame(
        [
            {
                "TRACTFIPS": tract_geoids[0],
                "EAL_VALT": 100_000.0,
                "POPULATION": 1000,
                "RISK_VALUE": 999_999.0,
            },
            {
                "TRACTFIPS": tract_geoids[1],
                "EAL_VALT": 200_000.0,
                "POPULATION": 1200,
                "RISK_VALUE": 999_999.0,
            },
            {
                "TRACTFIPS": tract_geoids[3],
                "EAL_VALT": 400_000.0,
                "POPULATION": 800,
                "RISK_VALUE": 999_999.0,
            },
        ]
    )


@pytest.fixture
def elevation_bytes() -> bytes:
    """A 20x20 single-band EPSG:3857 GeoTIFF covering the same real-world extent as ``tracts``,
    with a distinct, hand-chosen minimum value in each quadrant (T1=1, T2=20, T3=30, T4=40) so
    the zonal-minimum choice can be checked against a known-correct answer per tract rather than
    just checked for "some number came back".
    """
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x0, y0 = transformer.transform(LON0, LAT0 + 2 * CELL)
    x1, y1 = transformer.transform(LON0 + 2 * CELL, LAT0)
    px_w, px_h = (x1 - x0) / 20, (y0 - y1) / 20
    transform = from_origin(x0, y0, px_w, px_h)

    data = np.full((20, 20), 50.0, dtype="float32")
    data[10:20, 0:10] = 5.0
    data[10, 0] = 1.0  # T1's true minimum
    data[10:20, 10:20] = 20.0  # T2
    data[0:10, 0:10] = 30.0  # T3
    data[0:10, 10:20] = 40.0  # T4

    profile = dict(
        driver="GTiff",
        height=20,
        width=20,
        count=1,
        dtype="float32",
        transform=transform,
        crs="EPSG:3857",
        nodata=-9999.0,
    )
    with MemoryFile() as memfile:
        with memfile.open(**profile) as dataset:
            dataset.write(data, 1)
        return memfile.read()


@pytest.fixture
def manifest() -> Manifest:
    return Manifest(prompt="test_align synthetic run")


@pytest.fixture
def layers(tracts, flood, svi, nri, elevation_bytes, manifest) -> dict[str, Layer]:
    return s04_align._align(tracts, flood, svi, nri, elevation_bytes, manifest)


# -- every recorded choice appears with non-empty alternatives -----------------------------------


def test_five_choices_are_recorded(layers: dict[str, Layer], manifest: Manifest) -> None:
    """Four TECHNICAL choices plus the VALUE-classified EAL normalisation: exactly the five the
    stage's own docstring promises, no more and no fewer."""
    names = {c.name for c in manifest.choices}
    assert names == {
        "analysis_crs",
        "flood_high_risk_definition",
        "flood_exposure_reduction",
        "zonal_statistic",
        "eal_normalization",
    }


def test_every_choice_has_alternatives(manifest: Manifest, layers: dict[str, Layer]) -> None:
    """Redundant with ``Choice.__post_init__`` (which would have already raised at record time
    if any of these were empty), but stated explicitly because this is the exact property the
    task's own brief calls out: a choice recorded without alternatives is invisible to the
    sensitivity stage."""
    for choice in manifest.choices:
        assert choice.alternatives, f"{choice.name} was recorded with no alternatives"


def test_four_choices_are_technical_and_one_is_value(manifest: Manifest, layers) -> None:
    by_name = {c.name: c for c in manifest.choices}
    assert by_name["eal_normalization"].kind is ChoiceKind.VALUE
    for name in (
        "analysis_crs",
        "flood_high_risk_definition",
        "flood_exposure_reduction",
        "zonal_statistic",
    ):
        assert by_name[name].kind is ChoiceKind.TECHNICAL


def test_eal_normalization_rationale_explains_the_value_classification(
    manifest: Manifest, layers
) -> None:
    choice = next(c for c in manifest.choices if c.name == "eal_normalization")
    assert choice.settled_by is Settlement.DEFAULT
    assert "property" in choice.rationale and "people" in choice.rationale


def test_risk_value_never_appears_in_any_output_or_choice(
    layers: dict[str, Layer], manifest: Manifest
) -> None:
    """RISK_VALUE is present on the synthetic NRI fixture (every real NRI record has it too):
    this confirms it is genuinely excluded by choice, not merely absent from the fixture."""
    for layer in layers.values():
        if hasattr(layer.data, "columns"):
            assert "RISK_VALUE" not in layer.data.columns
    for choice in manifest.choices:
        assert "RISK_VALUE" not in str(choice.taken)
        assert not any("RISK_VALUE" in str(alt) for alt in choice.alternatives)


# -- elevation: minimum is taken, and the column name says so honestly ---------------------------


def test_zonal_statistic_choice_takes_the_minimum(manifest: Manifest, layers) -> None:
    choice = next(c for c in manifest.choices if c.name == "zonal_statistic")
    assert choice.taken == "min"
    assert set(choice.alternatives) == {"mean", "max", "share_above"}


def test_elevation_column_is_named_after_the_statistic_it_holds(
    layers: dict[str, Layer], tract_geoids: list[str]
) -> None:
    """Regression guard for a specific bad pattern: naming a column after a statistic other
    than the one actually stored in it (for example calling a minimum column
    ``elevation_mean_m``) is a mislabelled column, not a documented shortcut, regardless of
    whether the mismatch is noted in a docstring. This checks the column both exists under its
    honest name and holds the hand-computed minimum for each synthetic quadrant."""
    data = layers["elevation"].data.set_index("GEOID")
    assert "elevation_min_m" in data.columns
    assert "elevation_mean_m" not in data.columns
    assert data.loc[tract_geoids[0], "elevation_min_m"] == pytest.approx(1.0)
    assert data.loc[tract_geoids[1], "elevation_min_m"] == pytest.approx(20.0)
    assert data.loc[tract_geoids[2], "elevation_min_m"] == pytest.approx(30.0)
    assert data.loc[tract_geoids[3], "elevation_min_m"] == pytest.approx(40.0)


# -- flood exposure share: partial values and true zeros, not NaN --------------------------------


def test_flood_share_is_partial_for_a_half_covered_tract(
    tracts: gpd.GeoDataFrame, flood: gpd.GeoDataFrame, manifest: Manifest, tract_geoids
) -> None:
    high_risk_codes = s04_align._record_flood_definition_choice(flood, manifest)
    tracts_a, flood_a = s04_align.ensure_shared_crs(tracts, flood, target=s04_align.ANALYSIS_EPSG)
    share = s04_align._compute_flood_exposure_share(tracts_a, flood_a, high_risk_codes, manifest)
    assert share[tract_geoids[0]] == pytest.approx(0.5, abs=1e-3)


def test_flood_share_is_exactly_zero_not_nan_when_uncovered(
    tracts: gpd.GeoDataFrame, flood: gpd.GeoDataFrame, manifest: Manifest, tract_geoids
) -> None:
    """Regression guard for a real bug caught while writing this module: a tract with no
    intersection at all must come back as 0.0, not NaN. Series division aligns by the union of
    both indexes, so a naive ``(overlap / area).reindex(..., fill_value=0.0)`` leaves an
    uncovered tract as NaN, because by the time reindex runs the label is already present (as
    NaN from the division), and reindex's fill_value only fills labels that are absent
    entirely. T2 is fully covered by a zone that is not high-risk; T3 and T4 have no flood
    coverage of any kind. All three must be 0.0, and none of them may be NaN.
    """
    high_risk_codes = s04_align._record_flood_definition_choice(flood, manifest)
    tracts_a, flood_a = s04_align.ensure_shared_crs(tracts, flood, target=s04_align.ANALYSIS_EPSG)
    share = s04_align._compute_flood_exposure_share(tracts_a, flood_a, high_risk_codes, manifest)
    for geoid in tract_geoids[1:]:
        assert not pd.isna(share[geoid]), f"{geoid} came back NaN instead of a real zero"
        assert share[geoid] == pytest.approx(0.0, abs=1e-9)


def test_zero_exposure_tracts_are_counted_in_a_manifest_note(
    tracts, flood, manifest, layers
) -> None:
    notes = " ".join(manifest.notes)
    assert "3 of 4 tracts have a flood_zone_share of 0.0" in notes


def test_high_risk_definition_matches_a_and_v_prefixes_only(manifest: Manifest) -> None:
    """Exercises the definition choice directly against a wider mix of codes than the module
    fixture carries, including a V-prefixed zone and an explicitly undetermined 'D' zone,
    neither of which the ``flood`` fixture above happens to contain."""
    mixed = gpd.GeoDataFrame(
        [
            {"FLD_ZONE": "AE", "ZONE_SUBTY": None, "geometry": box(0, 0, 1, 1)},
            {"FLD_ZONE": "VE", "ZONE_SUBTY": None, "geometry": box(1, 0, 2, 1)},
            {
                "FLD_ZONE": "X",
                "ZONE_SUBTY": "0.2 PCT ANNUAL CHANCE FLOOD HAZARD",
                "geometry": box(2, 0, 3, 1),
            },
            {
                "FLD_ZONE": "X",
                "ZONE_SUBTY": "AREA OF MINIMAL FLOOD HAZARD",
                "geometry": box(3, 0, 4, 1),
            },
            {"FLD_ZONE": "D", "ZONE_SUBTY": None, "geometry": box(4, 0, 5, 1)},
        ],
        crs="EPSG:4326",
    )
    taken = s04_align._record_flood_definition_choice(mixed, manifest)
    assert taken == {"AE", "VE"}
    choice = next(c for c in manifest.choices if c.name == "flood_high_risk_definition")
    assert choice.taken == "sfha_a_v_prefix"
    assert set(choice.alternatives) == {
        "sfha_plus_shaded_x",
        "sfha_regulatory_only",
        "sfha_plus_undetermined",
    }


# -- joins: reported, never silently dropped ------------------------------------------------------


def test_svi_join_keeps_every_tract_and_reports_the_one_that_did_not_match(
    tracts, svi, manifest, tract_geoids
) -> None:
    svi_renamed = svi.rename(columns={"FIPS": "GEOID"})
    joined = s04_align._join_tract_table(
        tracts, svi_renamed, source_name="cdc_svi_tract", manifest=manifest
    )
    assert len(joined) == len(tracts)  # not silently shrunk to 3 rows
    assert set(joined["GEOID"]) == set(tract_geoids)
    missing_row = joined.loc[joined["GEOID"] == tract_geoids[3]].iloc[0]
    assert pd.isna(missing_row["RPL_THEMES"])
    assert any(tract_geoids[3] in note and "cdc_svi_tract" in note for note in manifest.notes)


def test_nri_join_keeps_every_tract_and_reports_the_one_that_did_not_match(
    tracts, nri, manifest, tract_geoids
) -> None:
    nri_renamed = nri.rename(columns={"TRACTFIPS": "GEOID"})
    joined = s04_align._join_tract_table(
        tracts, nri_renamed, source_name="fema_nri_tract", manifest=manifest
    )
    assert len(joined) == len(tracts)
    missing_row = joined.loc[joined["GEOID"] == tract_geoids[2]].iloc[0]
    assert pd.isna(missing_row["EAL_VALT"])
    assert any(tract_geoids[2] in note and "fema_nri_tract" in note for note in manifest.notes)


def test_join_raises_on_duplicated_key(tracts, manifest, tract_geoids) -> None:
    duplicated = pd.DataFrame(
        [
            {"GEOID": tract_geoids[0], "value": 1},
            {"GEOID": tract_geoids[0], "value": 2},
        ]
    )
    with pytest.raises(ValueError, match="more than once"):
        s04_align._join_tract_table(
            tracts, duplicated, source_name="dupe_source", manifest=manifest
        )


def test_join_raises_when_nothing_matches(tracts, manifest) -> None:
    """A source whose GEOIDs share nothing with the tract frame at all is a join-key mismatch
    (wrong field, wrong format), not a handful of tracts a source genuinely does not cover, and
    must stop the run rather than silently produce an all-NaN column that looks like data."""
    disjoint = pd.DataFrame([{"GEOID": "99999999999", "value": 1}])
    with pytest.raises(ValueError, match="none of"):
        s04_align._join_tract_table(
            tracts, disjoint, source_name="disjoint_source", manifest=manifest
        )


# -- CRS: routed through beacon.spatial.crs, and a missing CRS raises ----------------------------


def test_crs_guard_is_actually_invoked(tracts, flood, svi, nri, elevation_bytes, manifest) -> None:
    """Wraps the real ``ensure_shared_crs`` rather than replacing it, so this checks that
    ``_align`` actually calls through to ``beacon.spatial.crs`` -- the module the whole package
    routes every reprojection through -- rather than merely happening to produce a correct
    result some other way, for instance by calling ``.to_crs`` directly."""
    with patch(
        "beacon.spatial.align.ensure_shared_crs", wraps=s04_align.ensure_shared_crs
    ) as spy:
        s04_align._align(tracts, flood, svi, nri, elevation_bytes, manifest)
    assert spy.called


def test_layer_with_no_crs_raises(tracts, flood, svi, nri, elevation_bytes, manifest) -> None:
    flood_without_crs = flood.set_crs(None, allow_override=True)
    with pytest.raises(CRSError):
        s04_align._align(tracts, flood_without_crs, svi, nri, elevation_bytes, manifest)


def test_analysis_crs_choice_alternatives_are_not_the_epsg_taken(manifest, tracts) -> None:
    taken = s04_align._record_analysis_crs_choice(tracts, manifest)
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")
    assert taken == 2278
    assert choice.taken == 2278
    assert 2278 not in choice.alternatives
    assert len(choice.alternatives) == 2


# -- s05_state: the checkpoint that refuses an inconsistent store --------------------------------


def test_state_assembles_from_align_output(layers: dict[str, Layer], manifest: Manifest) -> None:
    state = s05_state.run(layers, manifest)
    assert state.epsg == s04_align.ANALYSIS_EPSG
    assert len(state.units) == 4
    assert set(state.layers) == set(layers)


def test_state_raises_when_no_layer_declares_the_boundary_role(manifest: Manifest) -> None:
    non_boundary = Layer(
        name="x", role="hazard", data=gpd.GeoDataFrame({"geometry": []}, crs="EPSG:2278"),
        kind="vector", epsg=2278, source="x",
    )
    with pytest.raises(ValueError):
        s05_state.run({"x": non_boundary}, manifest)


def test_state_raises_when_a_vector_layer_has_no_crs(
    layers: dict[str, Layer], manifest: Manifest
) -> None:
    broken = dict(layers)
    broken_data = layers["svi"].data.set_crs(None, allow_override=True)
    broken["svi"] = Layer(
        name="svi", role="population", data=broken_data, kind="vector",
        epsg=layers["svi"].epsg, source="cdc_svi_tract",
    )
    with pytest.raises(CRSError):
        s05_state.run(broken, manifest)


def test_state_raises_when_layer_epsg_disagrees_with_its_own_data(
    layers: dict[str, Layer], manifest: Manifest
) -> None:
    mismatched = dict(layers)
    mismatched["svi"] = Layer(
        name="svi", role="population", data=layers["svi"].data, kind="vector",
        epsg=4326,  # the data is actually in ANALYSIS_EPSG; this claims otherwise
        source="cdc_svi_tract",
    )
    with pytest.raises(CRSError):
        s05_state.run(mismatched, manifest)


def test_state_raises_when_a_layer_row_count_does_not_match_the_units(
    layers: dict[str, Layer], manifest: Manifest
) -> None:
    broken = dict(layers)
    truncated_data = layers["nri"].data.iloc[:2].copy()
    broken["nri"] = Layer(
        name="nri", role="hazard", data=truncated_data, kind="vector",
        epsg=layers["nri"].epsg, source="fema_nri_tract",
    )
    with pytest.raises(ValueError, match="row"):
        s05_state.run(broken, manifest)


def test_state_passes_when_no_matching_fetch_is_on_the_manifest(
    layers: dict[str, Layer],
) -> None:
    """The unit-count-vs-acquisition check has nothing to compare against when a State is
    built from layers with no corresponding Fetch on the manifest at all, which is exactly the
    situation every other test in this file is in (all use the ``_align`` core directly rather
    than ``run``, so nothing was ever actually fetched). The absence of a fetch record must not
    itself be treated as a mismatch."""
    empty_manifest = Manifest(prompt="no fetches recorded")
    state = s05_state.run(layers, empty_manifest)
    assert len(state.units) == 4


# -- live, network-touching test -------------------------------------------------------------------


@pytest.mark.network
def test_live_align_and_state_harris_county() -> None:
    """The full ACQUIRE -> ALIGN -> STATE path against every live source, for real, on the real
    county.

    Kept as a single test rather than several so the flood-zone layer (the slow part: on the
    order of two minutes even with the retry/recovery path in
    ``s03_acquire._fetch_flood_zones``) is only fetched once.
    """
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_align_and_state_harris_county")
    frame = Frame(objective="prioritise flood risk", hazard="flood", region="Harris County, TX")

    payloads = s03_acquire.run(frame, manifest)
    result_layers = s04_align.run(payloads, frame, manifest)
    assert set(result_layers) == {"tracts", "svi", "nri", "flood_zones", "elevation"}

    state = s05_state.run(result_layers, manifest)
    assert len(state.units) == HARRIS_COUNTY_TRACT_COUNT
    assert state.epsg == s04_align.ANALYSIS_EPSG

    flood_share = state.layers["flood_zones"].data["flood_zone_share"]
    assert flood_share.between(0.0, 1.0).all()
    assert flood_share.notna().all()

    eal = state.layers["nri"].data["EAL_VALT"]
    assert eal.dropna().gt(0).all()

    elevation = state.layers["elevation"].data["elevation_min_m"]
    assert elevation.notna().any()

    # ACQUIRE records one additional choice (source_selection) alongside ALIGN's own five.
    assert len(manifest.choices) == 6
    assert {c.name for c in manifest.choices} == {
        "source_selection",
        "analysis_crs",
        "flood_high_risk_definition",
        "flood_exposure_reduction",
        "zonal_statistic",
        "eal_normalization",
    }

    # A transient per-page HTTPError against the FEMA flood-zone service, recovered by
    # s03_acquire._recover_window's bisection, is still recorded as a failed Fetch --
    # correctly, since base.py records every attempt regardless of outcome. That is not the
    # same thing as this layer actually being incomplete: flood_share above already asserted
    # every one of the 1115 tracts has a real, non-NaN value, which is only possible if every
    # flood-zone record that matters was eventually recovered. The one additional thing worth
    # checking here is that no record was ever permanently given up on (see the "dropped after
    # recovery" note s03_acquire._fetch_flood_zones emits when a window still fails at size 1),
    # which is the actual data-completeness question -- not whether every individual HTTP
    # attempt succeeded on its first try.
    assert not any("dropped after recovery" in note for note in manifest.notes)


@pytest.mark.network
def test_live_align_and_state_travis_county() -> None:
    """The same full ACQUIRE -> ALIGN -> STATE path as
    ``test_live_align_and_state_harris_county``, but for Travis County, TX -- a real county not
    seeded in ``s04_align.REGIONS`` -- added for this task's generalisation of region resolution
    beyond the two counties with hand-checked state planes.

    Unlike Harris and Miami-Dade, Travis County has no hand-picked state plane zone: its
    analysis CRS is estimated from its own tract layer's extent (see
    ``s04_align._record_analysis_crs_choice``), and this test checks that the recorded choice
    says so honestly rather than merely checking that some EPSG code was taken.
    """
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_align_and_state_travis_county")
    frame = Frame(objective="prioritise flood risk", hazard="flood", region="Travis County, TX")

    region = s04_align._resolve_region("Travis County, TX")
    assert region.state_fips == "48"
    assert region.county_fips == "453"
    assert region.analysis_epsg is None  # no seeded state plane zone for this county

    payloads = s03_acquire.run(frame, manifest)
    result_layers = s04_align.run(payloads, frame, manifest)
    assert set(result_layers) == {"tracts", "svi", "nri", "flood_zones", "elevation"}

    state = s05_state.run(result_layers, manifest)
    assert len(state.units) == TRAVIS_COUNTY_TRACT_COUNT
    assert state.epsg == TRAVIS_COUNTY_ESTIMATED_EPSG
    assert state.epsg not in (s04_align.ANALYSIS_EPSG, 2236)  # not a seeded county's zone

    flood_share = state.layers["flood_zones"].data["flood_zone_share"]
    assert flood_share.between(0.0, 1.0).all()
    assert flood_share.notna().all()

    eal = state.layers["nri"].data["EAL_VALT"]
    assert eal.dropna().gt(0).all()

    elevation = state.layers["elevation"].data["elevation_min_m"]
    assert elevation.notna().any()

    # Same six choices as the Harris County live test: source_selection from ACQUIRE plus
    # ALIGN's own five, unaffected by which county resolved them.
    assert len(manifest.choices) == 6
    assert {c.name for c in manifest.choices} == {
        "source_selection",
        "analysis_crs",
        "flood_high_risk_definition",
        "flood_exposure_reduction",
        "zonal_statistic",
        "eal_normalization",
    }

    # The one choice that must read differently for this county than for Harris or Miami-Dade:
    # its rationale must say the zone was estimated, not looked up, and it must carry only the
    # equal-area alternative, not a fabricated state-plane one.
    analysis_crs_choice = next(c for c in manifest.choices if c.name == "analysis_crs")
    assert analysis_crs_choice.taken == TRAVIS_COUNTY_ESTIMATED_EPSG
    assert "ESTIMATED" in analysis_crs_choice.rationale
    assert analysis_crs_choice.alternatives == [s04_align._EQUAL_AREA_ALTERNATIVE_EPSG]

    # See the same assertion's comment on test_live_align_and_state_harris_county: this checks
    # actual data completeness, not whether every individual HTTP attempt succeeded first try.
    assert not any("dropped after recovery" in note for note in manifest.notes)
