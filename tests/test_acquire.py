"""Tests for ``beacon.stages.s03_acquire`` and the ``overrides`` contract it makes possible on
``s04_align.run`` and ``s06_analyze.run``.

Offline throughout: nothing here does a live fetch. The source-selection and fail-closed tests
exercise ``s03_acquire``'s own helpers directly, which need no network access to check. The
override tests build a small synthetic payload dict -- the same 2x2, Houston-area tract grid
``tests/test_align.py`` uses, so a half-covered flood polygon produces a genuine partial value
rather than only ever a zero or a one -- and drive ``s04_align.run`` / ``s06_analyze.run``
through it directly, since ALIGN no longer fetches anything itself and takes those payloads as
an argument instead (see ``s04_align``'s own module docstring for why).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from beacon.errors import AcquisitionError
from beacon.manifest import ChoiceKind, Fetch, Manifest
from beacon.spatial import align as s04_align
from beacon.stages import s03_acquire, s05_state, s06_analyze
from beacon.contracts import Frame

LON0, LAT0 = -95.40, 29.70
CELL = 0.01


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
    """A high-risk 'AE' polygon over exactly the left half of T1; nothing else is covered.

    Deliberately a partial cover, not a full one: ``flood_exposure_reduction`` overridden to
    ``areal_share`` (0.5) against ``binary_any_overlap`` (1.0) only actually differ on a tract
    that is partially, not fully or not at all, covered.
    """
    return gpd.GeoDataFrame(
        [
            {
                "FLD_ZONE": "AE",
                "ZONE_SUBTY": None,
                "SFHA_TF": "T",
                "geometry": box(LON0, LAT0, LON0 + CELL / 2, LAT0 + CELL),
            },
        ],
        crs="EPSG:4326",
    )


@pytest.fixture
def svi(tract_geoids: list[str]) -> pd.DataFrame:
    """Full coverage (unlike ``tests/test_align.py``'s fixture): join-coverage reporting is
    already covered there, so every tract matching here keeps this file focused on overrides."""
    return pd.DataFrame(
        [
            {
                "FIPS": geoid, "RPL_THEMES": 0.4 + 0.1 * i, "E_TOTPOP": 1000, "E_HH": 400,
                "M_TOTPOP": 50, "M_HH": 20,
            }
            for i, geoid in enumerate(tract_geoids)
        ]
    )


@pytest.fixture
def nri(tract_geoids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "TRACTFIPS": geoid, "EAL_VALT": 100_000.0 * (i + 1), "POPULATION": 1000,
                "RISK_VALUE": 999_999.0,
            }
            for i, geoid in enumerate(tract_geoids)
        ]
    )


@pytest.fixture
def elevation_bytes() -> bytes:
    """A 20x20 single-band EPSG:3857 GeoTIFF, one distinct value per quadrant (same construction
    as ``tests/test_align.py``'s own fixture)."""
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
        driver="GTiff", height=20, width=20, count=1, dtype="float32",
        transform=transform, crs="EPSG:3857", nodata=-9999.0,
    )
    with MemoryFile() as memfile:
        with memfile.open(**profile) as dataset:
            dataset.write(data, 1)
        return memfile.read()


@pytest.fixture
def payloads(tracts, flood, svi, nri, elevation_bytes) -> dict:
    """Exactly the payload contract ``s03_acquire.run`` promises and ``s04_align.run`` expects;
    see both modules' docstrings."""
    return {
        "tracts": tracts,
        "flood_zones": flood,
        "svi": svi,
        "nri": nri,
        "elevation_bytes": elevation_bytes,
    }


@pytest.fixture
def frame() -> Frame:
    return Frame(objective="prioritise flood risk", hazard="flood", region="Harris County, TX")


@pytest.fixture
def manifest() -> Manifest:
    return Manifest(prompt="test_acquire synthetic run")


# --------------------------------------------------------------------------------------
# the source-selection choice
# --------------------------------------------------------------------------------------


def test_source_selection_choice_is_recorded_with_alternatives(manifest: Manifest) -> None:
    taken = s03_acquire._record_source_selection_choice(manifest)
    choice = next(c for c in manifest.choices if c.name == "source_selection")

    assert choice.stage == s03_acquire.STAGE
    assert choice.kind is ChoiceKind.TECHNICAL
    assert choice.alternatives  # Choice.__post_init__ already enforces this is non-empty
    assert taken is choice.taken
    assert isinstance(taken, dict)

    # Every thematic role this run actually fetches is named.
    assert taken == {
        "boundary": "tigerweb_census_tracts",
        "vulnerability": "cdc_svi_tract",
        "hazard_loss": "fema_nri_tract",
        "flood_hazard": "fema_nfhl_flood_zones",
        "elevation": "usgs_3dep_elevation_raster",
    }
    # The one alternative actually registered in beacon.sources: ACS in place of SVI for the
    # vulnerability role (see beacon.sources.census_acs.AmericanCommunitySurvey).
    assert any(alt.get("vulnerability") == "census_acs" for alt in choice.alternatives)


# --------------------------------------------------------------------------------------
# fail closed: a required source that never arrives stops the run
# --------------------------------------------------------------------------------------


def test_missing_required_source_fails_closed(manifest: Manifest) -> None:
    manifest.record_fetch(
        Fetch(
            source="tigerweb_census_tracts",
            url="https://example.invalid/query",
            ok=False,
            seconds=0.1,
            error="HTTPError: 500 Server Error",
        )
    )
    with pytest.raises(AcquisitionError, match="tigerweb_census_tracts"):
        s03_acquire._require_payload(None, "tigerweb_census_tracts", manifest)


def test_missing_required_source_error_names_the_last_recorded_failure(manifest: Manifest) -> None:
    """The raised error should surface *why* the source failed, not just that it did, so a
    reader does not have to go re-read the fetch table separately to find out."""
    manifest.record_fetch(
        Fetch(
            source="fema_nfhl_flood_zones", url="https://example.invalid/query", ok=False,
            seconds=1.0, error="ConnectionError: name resolution failed",
        )
    )
    with pytest.raises(AcquisitionError, match="name resolution failed"):
        s03_acquire._require_payload(None, "fema_nfhl_flood_zones", manifest)


def test_a_present_payload_does_not_raise(manifest: Manifest) -> None:
    s03_acquire._require_payload(object(), "tigerweb_census_tracts", manifest)


# --------------------------------------------------------------------------------------
# an unknown override key raises in both ALIGN and ANALYZE
# --------------------------------------------------------------------------------------


def test_unknown_override_key_raises_in_align(payloads, frame, manifest) -> None:
    with pytest.raises(ValueError, match="nonexistent_choice"):
        s04_align.run(payloads, frame, manifest, overrides={"nonexistent_choice": "x"})


def test_unknown_override_key_names_the_known_choices_in_align(payloads, frame, manifest) -> None:
    with pytest.raises(ValueError, match="analysis_crs"):
        s04_align.run(payloads, frame, manifest, overrides={"nonexistent_choice": "x"})


def test_unknown_override_key_raises_in_analyze(payloads, frame, manifest) -> None:
    layers = s04_align.run(payloads, frame, manifest)
    state = s05_state.run(layers, manifest)
    with pytest.raises(ValueError, match="nonexistent_choice"):
        s06_analyze.run(state, frame, manifest, overrides={"nonexistent_choice": "x"})


def test_unknown_override_key_names_the_known_choices_in_analyze(payloads, frame, manifest) -> None:
    layers = s04_align.run(payloads, frame, manifest)
    state = s05_state.run(layers, manifest)
    with pytest.raises(ValueError, match="normalization_method"):
        s06_analyze.run(state, frame, manifest, overrides={"nonexistent_choice": "x"})


def test_a_known_override_key_does_not_raise_in_either_stage(payloads, frame, manifest) -> None:
    layers = s04_align.run(
        payloads, frame, manifest, overrides={"flood_exposure_reduction": "binary_any_overlap"}
    )
    state = s05_state.run(layers, manifest)
    s06_analyze.run(state, frame, manifest, overrides={"normalization_method": "z_score"})


# --------------------------------------------------------------------------------------
# re-running with different overrides recomputes without a second fetch
# --------------------------------------------------------------------------------------


def test_two_different_overrides_give_two_different_results_without_a_second_fetch(
    payloads, frame, manifest, tract_geoids
) -> None:
    """The entire point of splitting ACQUIRE out of ALIGN: the same already-fetched payloads,
    reconciled twice under two different levels of the same choice, give two different answers
    and never touch beacon.manifest.Manifest.fetches, because nothing here fetches at all."""
    assert len(manifest.fetches) == 0

    layers_areal = s04_align.run(
        payloads, frame, manifest, overrides={"flood_exposure_reduction": "areal_share"}
    )
    assert len(manifest.fetches) == 0

    layers_binary = s04_align.run(
        payloads, frame, manifest, overrides={"flood_exposure_reduction": "binary_any_overlap"}
    )
    assert len(manifest.fetches) == 0

    t1 = tract_geoids[0]
    share_areal = layers_areal["flood_zones"].data.set_index("GEOID").loc[t1, "flood_zone_share"]
    share_binary = layers_binary["flood_zones"].data.set_index("GEOID").loc[t1, "flood_zone_share"]

    assert share_areal == pytest.approx(0.5, abs=1e-3)
    assert share_binary == pytest.approx(1.0)
    assert share_areal != share_binary


def test_two_different_overrides_in_analyze_also_change_the_ranking_without_a_second_align(
    payloads, frame, manifest
) -> None:
    """The same property one stage up: ANALYZE re-scored twice from the same State under two
    different levels of physical_exposure_combiner gives two different rankings, and ALIGN
    (which is the only stage in this chain that could fetch anything) runs exactly once."""
    layers = s04_align.run(payloads, frame, manifest)
    assert len(manifest.fetches) == 0
    state = s05_state.run(layers, manifest)

    analysis_max = s06_analyze.run(
        state, frame, manifest, overrides={"physical_exposure_combiner": "max"}
    )
    analysis_mean = s06_analyze.run(
        state, frame, manifest, overrides={"physical_exposure_combiner": "mean"}
    )
    assert len(manifest.fetches) == 0

    scores_max = next(
        r for r in analysis_max.rankings if r.definition == "social_vulnerability_first"
    ).scores
    scores_mean = next(
        r for r in analysis_mean.rankings if r.definition == "social_vulnerability_first"
    ).scores
    assert scores_max != scores_mean


# --------------------------------------------------------------------------------------
# the hazard gate: frame.hazard is read by neither stage anywhere except this guard, so an
# unsupported or unspecified hazard must raise before any fetch is attempted, never fall back
# to the flood pipeline it would otherwise silently run
# --------------------------------------------------------------------------------------


def test_validate_hazard_accepts_the_one_supported_hazard() -> None:
    assert s04_align._validate_hazard("flood") == "flood"


def test_validate_hazard_is_case_and_whitespace_insensitive() -> None:
    assert s04_align._validate_hazard(" Flood ") == "flood"


def test_validate_hazard_rejects_an_unsupported_hazard() -> None:
    with pytest.raises(ValueError, match="earthquake"):
        s04_align._validate_hazard("earthquake")


@pytest.mark.parametrize("hazard", ["hurricane", "wildfire", "tornado"])
def test_validate_hazard_rejects_every_other_named_hazard(hazard: str) -> None:
    with pytest.raises(ValueError, match=hazard):
        s04_align._validate_hazard(hazard)


@pytest.mark.parametrize("hazard", ["", "   ", "unspecified", "UNSPECIFIED", None])
def test_validate_hazard_rejects_unset_or_unspecified(hazard) -> None:
    """The framing stage leaves ``hazard`` unspecified deliberately when the prompt did not
    name one; this must raise rather than silently defaulting to flood, whether ``hazard`` is
    an empty/blank string, ``None``, or the literal sentinel "unspecified" in any case."""
    with pytest.raises(ValueError, match="unspecified"):
        s04_align._validate_hazard(hazard)


def test_validate_hazard_error_names_ask_supported_and_unwired_sources() -> None:
    """The task this guard exists for is explicit about what the message must say: what was
    asked for, what this pipeline actually supports, and that sources for other hazards exist
    but are not wired into the analysis yet. usgs_earthquake_catalog is a source genuinely
    registered in beacon.sources (confirmed via beacon.sources.registry.registered()), so this
    also guards against the message overclaiming a source that was never actually registered."""
    with pytest.raises(ValueError) as excinfo:
        s04_align._validate_hazard("earthquake")
    message = str(excinfo.value)
    assert "earthquake" in message  # what was asked for
    assert "flood" in message  # what is supported
    assert "usgs_earthquake_catalog" in message  # a source that exists
    assert "wired up" in message  # ...but is not wired into the analysis


def test_acquire_run_raises_on_unsupported_hazard_before_any_fetch(manifest: Manifest) -> None:
    frame = Frame(objective="prioritise damage", hazard="earthquake", region="Harris County, TX")
    with pytest.raises(ValueError, match="earthquake"):
        s03_acquire.run(frame, manifest)
    assert len(manifest.fetches) == 0


def test_acquire_run_raises_on_unspecified_hazard_before_any_fetch(manifest: Manifest) -> None:
    frame = Frame(objective="prioritise damage", hazard="unspecified", region="Harris County, TX")
    with pytest.raises(ValueError, match="unspecified"):
        s03_acquire.run(frame, manifest)
    assert len(manifest.fetches) == 0


def test_align_run_raises_on_unsupported_hazard(payloads, manifest: Manifest) -> None:
    frame = Frame(objective="prioritise damage", hazard="wildfire", region="Harris County, TX")
    with pytest.raises(ValueError, match="wildfire"):
        s04_align.run(payloads, frame, manifest)


def test_align_run_raises_on_unspecified_hazard(payloads, manifest: Manifest) -> None:
    frame = Frame(objective="prioritise damage", hazard="", region="Harris County, TX")
    with pytest.raises(ValueError, match="unspecified"):
        s04_align.run(payloads, frame, manifest)


def test_align_run_with_a_supported_hazard_and_empty_hazard_detail_is_unaffected(
    payloads, manifest: Manifest
) -> None:
    """``hazard_detail`` is a new field alongside ``hazard``, defaulted to "" -- exactly what
    every ``Frame`` built before this field existed would carry. A supported hazard must run
    ALIGN end to end exactly as it did before ``hazard_detail`` was added: this field is never
    read for routing (see ``Frame.hazard_detail``'s own docstring and ``_validate_hazard``'s),
    so its mere presence at its default must change nothing about whether, or how, this stage
    runs."""
    frame = Frame(objective="prioritise damage", hazard="flood", region="Harris County, TX")
    assert frame.hazard_detail == ""

    layers = s04_align.run(payloads, frame, manifest)

    assert set(layers) == {"tracts", "svi", "nri", "flood_zones", "elevation"}
