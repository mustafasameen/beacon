"""Coordinate reference systems, enforced rather than assumed.

Area, length, distance and buffer are meaningless in a geographic CRS: the units are
degrees, and a degree of longitude is not a fixed distance. Computing them anyway does not
raise, it returns a number, and that number then flows into a result. This is the most
common silent defect in automated geospatial analysis. It is invisible because nothing
fails.

Every metric operation in this package goes through :func:`ensure_metric`, which raises
unless the frame can support it. Layers are combined only through :func:`ensure_shared_crs`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pyproj import CRS

from beacon.errors import CRSError

if TYPE_CHECKING:  # pragma: no cover
    import geopandas as gpd

#: Common geographic (degree-based) systems. Metric operations in any of these are invalid.
GEOGRAPHIC_EPSG = {4326, 4269, 4267, 4258, 4979}

#: Equal-area systems appropriate for area computation over a large extent.
EQUAL_AREA_EPSG = {5070, 6933, 3035, 102003}

#: Web Mercator. Conformal, so it preserves shape but badly distorts area away from the
#: equator. Valid as a tile display frame and invalid as an analysis frame.
MERCATOR_EPSG = {3857, 900913, 3785}


def is_geographic(crs: Any) -> bool:
    """True when ``crs`` measures in degrees."""
    if crs is None:
        raise CRSError("cannot classify a null CRS; a layer with no declared CRS is not usable")
    return CRS.from_user_input(crs).is_geographic


def describe_crs(crs: Any) -> str:
    """A short human-readable description, for manifests and error messages."""
    parsed = CRS.from_user_input(crs)
    code = parsed.to_epsg()
    kind = "geographic" if parsed.is_geographic else "projected"
    unit = parsed.axis_info[0].unit_name if parsed.axis_info else "unknown"
    return f"EPSG:{code} ({parsed.name}, {kind}, {unit})"


def ensure_metric(frame: gpd.GeoDataFrame, operation: str) -> gpd.GeoDataFrame:
    """Return ``frame`` in a CRS where ``operation`` is meaningful, reprojecting if needed.

    Raises when the frame declares no CRS, because guessing one is how a whole analysis ends
    up quietly wrong. When the frame is geographic, an appropriate UTM zone is estimated from
    its own extent, which keeps distances honest without hard-coding a region.

    Web Mercator is rejected for area specifically. It is conformal, so areas are inflated by
    a factor that grows with latitude, and the resulting numbers look entirely plausible.
    """
    if frame.crs is None:
        raise CRSError(
            f"cannot compute {operation}: the layer declares no CRS. Set one from the "
            "source's documentation rather than assuming a default."
        )

    epsg = frame.crs.to_epsg()

    if operation == "area" and epsg in MERCATOR_EPSG:
        raise CRSError(
            f"cannot compute area in {describe_crs(frame.crs)}. Web Mercator is conformal, "
            "so area is inflated by roughly 1/cos(latitude)^2 and the result will look "
            "reasonable while being wrong. Reproject to an equal-area CRS "
            f"(one of {sorted(EQUAL_AREA_EPSG)}) or a local UTM zone first."
        )

    if not frame.crs.is_geographic:
        return frame

    utm = frame.estimate_utm_crs()
    return frame.to_crs(utm)


def ensure_shared_crs(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
    *,
    target: Any | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Bring two layers into one CRS before they are combined.

    Overlaying layers in different systems produces empty or nonsensical results rather than
    an error, because the geometries simply do not intersect in the numbers. Both layers must
    declare a CRS; a missing one is an error, not something to infer from the other layer.
    """
    if left.crs is None or right.crs is None:
        missing = "left" if left.crs is None else "right"
        raise CRSError(
            f"the {missing} layer declares no CRS, so the two cannot be aligned. Set it from "
            "the source's documentation; inferring it from the other layer would silently "
            "mis-locate every feature."
        )

    if target is None:
        target = left.crs

    return left.to_crs(target), right.to_crs(target)
