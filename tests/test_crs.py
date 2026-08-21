"""Tests for beacon.spatial.crs: metric operations must fail loudly in a CRS that
cannot support them rather than silently returning a plausible-looking wrong number.

Uses small synthetic GeoDataFrames built in memory with shapely; no files, no network.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from beacon.errors import CRSError
from beacon.spatial.crs import ensure_metric, ensure_shared_crs


def _square(x0: float, y0: float, size: float) -> Polygon:
    return Polygon([(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)])


def test_ensure_metric_raises_without_crs():
    """A layer with no declared CRS must not be treated as usable for a metric
    operation; guessing one is exactly how a whole analysis ends up quietly wrong."""
    frame = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs=None)
    with pytest.raises(CRSError):
        ensure_metric(frame, "area")


def test_ensure_metric_rejects_area_in_web_mercator():
    """Area computed in Web Mercator is inflated by roughly 1/cos(latitude)^2 and the
    result looks entirely plausible while being wrong; this must raise, not compute."""
    frame = gpd.GeoDataFrame({"geometry": [_square(0, 0, 1000)]}, crs="EPSG:3857")
    with pytest.raises(CRSError):
        ensure_metric(frame, "area")


def test_ensure_metric_returns_already_projected_frame_unchanged():
    """A frame already in a usable projected CRS must come back as-is, not be silently
    reprojected a second time."""
    frame = gpd.GeoDataFrame({"geometry": [_square(0, 0, 1000)]}, crs="EPSG:5070")
    result = ensure_metric(frame, "area")
    assert result is frame
    assert result.crs.to_epsg() == 5070


def test_ensure_metric_reprojects_geographic_frame_to_a_utm_zone():
    """A geographic (degree-based) frame handed to a metric operation must come back
    projected in an appropriate local UTM zone, not left in degrees."""
    # A small polygon near Gainesville, FL, which sits in UTM zone 17N (EPSG:32617).
    frame = gpd.GeoDataFrame({"geometry": [_square(-82.35, 29.65, 0.01)]}, crs="EPSG:4326")
    result = ensure_metric(frame, "length")
    assert result.crs is not None
    assert not result.crs.is_geographic
    assert result.crs.to_epsg() == 32617


def test_ensure_shared_crs_raises_when_either_side_has_no_crs():
    """Inferring a missing CRS from the other layer would silently mis-locate every
    feature in the layer that declared none; this must raise instead, for either side."""
    with_crs = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs="EPSG:4326")
    without_crs = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs=None)

    with pytest.raises(CRSError):
        ensure_shared_crs(without_crs, with_crs)
    with pytest.raises(CRSError):
        ensure_shared_crs(with_crs, without_crs)


def test_ensure_shared_crs_reprojects_both_layers_to_one_crs():
    """Overlaying layers in different systems produces an empty or nonsensical result
    rather than an error, so both must come back in the same CRS before that happens."""
    left = gpd.GeoDataFrame({"geometry": [_square(0, 0, 1000)]}, crs="EPSG:5070")
    right = gpd.GeoDataFrame({"geometry": [_square(-82.35, 29.65, 0.01)]}, crs="EPSG:4326")

    left_out, right_out = ensure_shared_crs(left, right)

    assert left_out.crs == right_out.crs
    assert left_out.crs.to_epsg() == 5070  # defaults to the left layer's CRS
