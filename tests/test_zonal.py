"""Tests for :mod:`beacon.spatial.zonal`.

Every test here is offline: the raster is a small synthetic grid built in memory with
``rasterio``, and the polygons are built with ``shapely``/``geopandas``, so nothing here depends
on a third-party endpoint being reachable. There is no live/network counterpart in this file,
unlike ``tests/test_sources.py``'s ``@pytest.mark.network`` tests gated on
``BEACON_RUN_NETWORK_TESTS=1``: ``zonal_stats`` and ``recorded_zonal_stats`` take a raster's
bytes as a plain argument and never perform network access of their own, so there is nothing
about them a live test would exercise that a synthetic one cannot.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from beacon.errors import CRSError
from beacon.manifest import ChoiceKind, Manifest, Settlement
from beacon.spatial.zonal import STATISTICS, recorded_zonal_stats, zonal_stats

#: A projected CRS (UTM zone 15N, meters), the same zone Harris County, TX falls in. Used so the
#: CRS-mismatch test reprojects through a real pyproj transform rather than a toy CRS that might
#: not exercise the same code path a real EPSG:4326-vs-EPSG:3857 mismatch would.
_RASTER_CRS = "EPSG:32615"

#: A 4x4 grid, 10-unit (meter) pixels, with an origin chosen so every pixel's bounds are round
#: numbers and easy to check by hand. Row 2, column 2 is set to the nodata sentinel so nodata
#: exclusion has something real to exclude instead of being trivially true.
_TRANSFORM = from_origin(500000, 3300100, 10, 10)
_DATA = np.array(
    [
        [10.0, 20.0, 30.0, 40.0],
        [50.0, 60.0, 70.0, 80.0],
        [90.0, 100.0, -9999.0, 120.0],
        [130.0, 140.0, 150.0, 160.0],
    ],
    dtype="float32",
)
_NODATA = -9999.0

#: Row 1 (values 50, 60, 70, 80) as a bounding box covering exactly that row's four pixel centers
#: and no others. Used by every hand-computable statistic test below.
_ROW1_BOUNDS = (500000.0, 3300080.0, 500040.0, 3300090.0)

#: Row 2 (values 90, 100, nodata, 120), used by the nodata-exclusion tests.
_ROW2_BOUNDS = (500000.0, 3300070.0, 500040.0, 3300080.0)


def _raster_bytes(*, with_crs: bool = True) -> bytes:
    """Build the 4x4 synthetic DEM above and return it as real GeoTIFF bytes.

    Returns ``bytes``, not an open dataset, because that is the type
    :func:`~beacon.spatial.zonal.zonal_stats` actually takes and what
    :class:`~beacon.sources.usgs_elevation.RasterElevation` actually returns from a live fetch. A
    fixture that instead kept a dataset handle open would not exercise, or catch a bug in, how
    ``zonal_stats`` opens its own input.
    """
    profile = dict(
        driver="GTiff",
        height=_DATA.shape[0],
        width=_DATA.shape[1],
        count=1,
        dtype=str(_DATA.dtype),
        transform=_TRANSFORM,
        nodata=_NODATA,
    )
    if with_crs:
        profile["crs"] = _RASTER_CRS
    with MemoryFile() as memfile:
        with memfile.open(**profile) as dataset:
            dataset.write(_DATA, 1)
        return memfile.read()


def _polygon_frame(
    bounds: tuple[float, float, float, float], *, crs: str | None
) -> gpd.GeoDataFrame:
    """One polygon covering ``bounds``, tagged with ``crs`` (``None`` means no CRS at all)."""
    return gpd.GeoDataFrame({"tract_id": ["T1"]}, geometry=[box(*bounds)], crs=crs)


# -- hand-computable statistics -----------------------------------------------------------------


def test_mean_over_row1() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    result = zonal_stats(polygons, raster, statistic="mean", id_field="tract_id")
    assert result["T1"] == pytest.approx(65.0)  # (50 + 60 + 70 + 80) / 4


def test_min_over_row1() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    result = zonal_stats(polygons, raster, statistic="min", id_field="tract_id")
    assert result["T1"] == pytest.approx(50.0)


def test_max_over_row1() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    result = zonal_stats(polygons, raster, statistic="max", id_field="tract_id")
    assert result["T1"] == pytest.approx(80.0)


def test_share_above_over_row1() -> None:
    """Two of row 1's four pixels (70, 80) exceed 65; the other two (50, 60) do not."""
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    result = zonal_stats(
        polygons, raster, statistic="share_above", id_field="tract_id", threshold=65.0
    )
    assert result["T1"] == pytest.approx(0.5)


def test_share_above_requires_a_threshold() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    with pytest.raises(ValueError, match="threshold"):
        zonal_stats(polygons, raster, statistic="share_above", id_field="tract_id")


def test_unknown_statistic_raises() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    with pytest.raises(ValueError, match="unknown statistic"):
        zonal_stats(polygons, raster, statistic="median", id_field="tract_id")


# -- extent and nodata --------------------------------------------------------------------------


def test_polygon_outside_extent_returns_nan_not_zero() -> None:
    """A tract with no overlapping pixel must come back nan, not a misleadingly real 0.0.

    ``(0, 0, 1, 1)`` is nowhere near the raster's UTM-meter extent around (500000, 3300000), so
    this polygon has zero overlap with it.
    """
    raster = _raster_bytes()
    polygons = _polygon_frame((0.0, 0.0, 1.0, 1.0), crs=_RASTER_CRS)
    result = zonal_stats(polygons, raster, statistic="mean", id_field="tract_id")
    assert np.isnan(result["T1"])


def test_nodata_pixel_excluded_from_mean() -> None:
    """Row 2 is (90, 100, nodata, 120); the nodata cell must not be averaged in as -9999."""
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW2_BOUNDS, crs=_RASTER_CRS)
    result = zonal_stats(polygons, raster, statistic="mean", id_field="tract_id")
    assert result["T1"] == pytest.approx((90.0 + 100.0 + 120.0) / 3)


def test_nodata_pixel_excluded_from_min_and_max() -> None:
    """The nodata sentinel (-9999) is far below every real value; min/max must ignore it."""
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW2_BOUNDS, crs=_RASTER_CRS)
    result_min = zonal_stats(polygons, raster, statistic="min", id_field="tract_id")
    result_max = zonal_stats(polygons, raster, statistic="max", id_field="tract_id")
    assert result_min["T1"] == pytest.approx(90.0)
    assert result_max["T1"] == pytest.approx(120.0)


def test_polygon_covering_only_nodata_returns_nan() -> None:
    """A tract that overlaps the raster but only over its nodata cell has no valid pixels."""
    raster = _raster_bytes()
    # A tight box around just the nodata cell at row 2, column 2: x in [500020, 500030],
    # y in [3300070, 3300080].
    polygons = _polygon_frame((500020.0, 3300070.0, 500030.0, 3300080.0), crs=_RASTER_CRS)
    result = zonal_stats(polygons, raster, statistic="mean", id_field="tract_id")
    assert np.isnan(result["T1"])


# -- CRS handling --------------------------------------------------------------------------------


def test_crs_mismatch_is_reprojected_not_ignored() -> None:
    """Polygons handed in EPSG:4326 against a raster in UTM must still land on the right pixels.

    The row-1 polygon is built directly in the raster's own CRS so the expected mean is known by
    hand, then reprojected to EPSG:4326 through a real pyproj transform (not a synthetic offset)
    to build the actual test input. If ``zonal_stats`` used the polygon's raw coordinates against
    the raster's grid without reprojecting first, EPSG:4326 degree-magnitude coordinates would
    not overlap a raster whose extent is in UTM meters at all, and this would come back ``nan``
    instead of the correct 65.0: a wrong CRS assumption would fail loudly here, not quietly.
    """
    raster = _raster_bytes()
    polygons_native = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    polygons_4326 = polygons_native.to_crs(4326)
    assert polygons_4326.crs.to_epsg() == 4326

    result = zonal_stats(polygons_4326, raster, statistic="mean", id_field="tract_id")
    assert result["T1"] == pytest.approx(65.0)


def test_polygons_with_no_crs_raise() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=None)
    with pytest.raises(CRSError):
        zonal_stats(polygons, raster, statistic="mean", id_field="tract_id")


def test_raster_with_no_crs_raises() -> None:
    """The raster side of the same guard: a GeoTIFF with no embedded reference must also raise."""
    raster_no_crs = _raster_bytes(with_crs=False)
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    with pytest.raises(CRSError):
        zonal_stats(polygons, raster_no_crs, statistic="mean", id_field="tract_id")


# -- id_field / default index -------------------------------------------------------------------


def test_default_id_uses_the_geodataframe_index() -> None:
    raster = _raster_bytes()
    polygons = gpd.GeoDataFrame(geometry=[box(*_ROW1_BOUNDS)], crs=_RASTER_CRS, index=[42])
    result = zonal_stats(polygons, raster, statistic="mean")
    assert result == {"42": pytest.approx(65.0)}


# -- recorded_zonal_stats ------------------------------------------------------------------------


def test_recorded_zonal_stats_matches_plain_zonal_stats() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    manifest = Manifest(prompt="test_recorded_zonal_stats_matches_plain_zonal_stats")

    direct = zonal_stats(polygons, raster, statistic="mean", id_field="tract_id")
    recorded = recorded_zonal_stats(
        polygons,
        raster,
        manifest,
        stage="hazard_exposure",
        statistic="mean",
        id_field="tract_id",
    )
    assert recorded == direct


def test_recorded_zonal_stats_records_a_technical_default_choice() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    manifest = Manifest(prompt="test_recorded_zonal_stats_records_a_technical_default_choice")

    recorded_zonal_stats(
        polygons,
        raster,
        manifest,
        stage="hazard_exposure",
        statistic="mean",
        id_field="tract_id",
    )

    assert len(manifest.choices) == 1
    choice = manifest.choices[0]
    assert choice.stage == "hazard_exposure"
    assert choice.taken == "mean"
    assert choice.kind is ChoiceKind.TECHNICAL
    assert choice.settled_by is Settlement.DEFAULT
    assert choice.alternatives, "empty alternatives would have raised in Choice.__post_init__"
    assert set(choice.alternatives) == set(STATISTICS) - {"mean"}


def test_recorded_zonal_stats_honors_an_explicit_alternatives_list() -> None:
    raster = _raster_bytes()
    polygons = _polygon_frame(_ROW1_BOUNDS, crs=_RASTER_CRS)
    manifest = Manifest(prompt="test_recorded_zonal_stats_honors_an_explicit_alternatives_list")

    recorded_zonal_stats(
        polygons,
        raster,
        manifest,
        stage="hazard_exposure",
        statistic="mean",
        id_field="tract_id",
        alternatives=["max"],
    )

    assert manifest.choices[0].alternatives == ["max"]
