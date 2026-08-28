"""USGS earthquake catalog, queried live from the FDSN event web service.

The USGS operates the authoritative catalog of earthquakes detected across its own seismic
networks and those it aggregates from regional networks worldwide. The FDSN event query is the
same catalog behind the USGS's well-known static feed files (for example the rolling
"2.5_day.geojson" feed); querying it directly, rather than one of those fixed files, is what
lets a caller ask for an arbitrary time window, magnitude threshold or bounding box instead of
being limited to the handful of preset windows USGS happens to publish as static files.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar

from beacon.sources.base import Payload, Source
from beacon.sources.registry import register

_QUERY_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


@register
class EarthquakeCatalog(Source):
    """Earthquake events from the USGS FDSN event catalog, as GeoJSON points.

    ``build_request`` accepts ``start_time`` and ``end_time`` (ISO 8601 strings, defaulting to
    the trailing 24 hours), ``min_magnitude`` (default 2.5, matching the threshold USGS uses for
    its own "2.5" feed files), and an optional ``bbox`` of ``(min_lon, min_lat, max_lon,
    max_lat)`` in EPSG:4326. Leaving every parameter at its default queries the last day of
    magnitude-2.5-or-greater events worldwide, small enough to be a reasonable default and large
    enough to almost always return something.

    The response is GeoJSON, so per RFC 7946 its coordinates are EPSG:4326; that is a rule, not
    something this class decided. Each feature's geometry is a point ``[longitude, latitude,
    depth_km]``: the depth rides in the geometry's third coordinate, not as a separate property,
    which is easy to miss if a caller only reads ``properties``.
    """

    name = "usgs_earthquake_catalog"
    description = "USGS earthquake events, queried live from the FDSN event catalog."
    expects = "geojson"
    #: A recent-earthquake window. The request carries the current time, so its cache key
    #: differs on every call, and a day-old catalogue is the wrong answer regardless.
    cacheable: bool = False
    #: A bounding box around Harris County, TX, leaving the default trailing-24-hour window
    #: and magnitude-2.5 threshold in place: both defaults are already small, so the only
    #: thing this probe needs to add is a bbox tight enough that a live, active catalog
    #: cannot return an unexpectedly large body. A count of zero is an expected, valid
    #: answer for a region with little recent seismicity, not a failure.
    probe_params = {"bbox": (-95.97, 29.50, -94.91, 30.17)}

    #: What build_request actually reads from **params. Declared for the same reason as
    #: beacon/sources/cms_hospitals.py::Hospitals.PARAMETERS: without this, describe_source
    #: falls back to introspecting fetch's signature, whose only named parameter is
    #: 'manifest', and an agent choosing how to scope a query gets told nothing truthful about
    #: what this source actually accepts.
    PARAMETERS: ClassVar[dict[str, str]] = {
        "start_time": (
            "ISO 8601 timestamp for the query window's start, e.g. "
            "'2026-08-01T00:00:00'. Defaults to 24 hours before now (UTC) if omitted."
        ),
        "end_time": (
            "ISO 8601 timestamp for the query window's end. Defaults to now (UTC) if "
            "omitted."
        ),
        "min_magnitude": (
            "Minimum event magnitude to include. Defaults to 2.5, matching the threshold "
            "USGS uses for its own public '2.5' static feed files."
        ),
        "bbox": (
            "Bounding box as (min_lon, min_lat, max_lon, max_lat) in EPSG:4326. Omitted by "
            "default, which queries worldwide -- a county- or region-scale analysis should "
            "always supply one, as probe_params above does for Harris County, TX."
        ),
    }

    #: No where clause exists on this endpoint -- it is an FDSN event query, not an ArcGIS
    #: FeatureServer. Narrow by bbox instead, as probe_params above already does for Harris
    #: County, TX (-95.97, 29.50, -94.91, 30.17).
    COUNTY_FILTER_EXAMPLE: str | None = None

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        now = datetime.now(timezone.utc)
        query: dict[str, Any] = {
            "format": "geojson",
            "starttime": params.get("start_time", (now - timedelta(days=1)).isoformat()),
            "endtime": params.get("end_time", now.isoformat()),
            "minmagnitude": params.get("min_magnitude", 2.5),
        }
        bbox = params.get("bbox")
        if bbox is not None:
            min_lon, min_lat, max_lon, max_lat = bbox
            query["minlongitude"] = min_lon
            query["minlatitude"] = min_lat
            query["maxlongitude"] = max_lon
            query["maxlatitude"] = max_lat
        return _QUERY_URL, query

    def parse(self, body: Any, **params: Any) -> Payload:
        features = body.get("features", [])
        return Payload(
            data=body,
            source=self.name,
            url=_QUERY_URL,
            body_type="geojson",
            epsg=4326,
            n_records=len(features),
        )
