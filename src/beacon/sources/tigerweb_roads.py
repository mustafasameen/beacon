"""Road segments from the Census Bureau's TIGERweb Transportation service.

The network counterpart to the area sources (tracts) and the point sources (facilities). A
request about evacuation routes, access to hospitals, or which roads flood first is asking to
score road segments, and until this existed the roster had no line geometry at all -- so a
network-unit analysis had nothing to rank.
"""

from __future__ import annotations

from typing import Any, ClassVar

from beacon.sources.base import ArcGISFeatureSource
from beacon.sources.registry import register

#: Layer index per road class, read from the service's own layer list. The service publishes
#: several generalised copies of the same roads for different map scales (2_1M, 578k, 289_144k,
#: 72_1k); those are cartographic simplifications, not different roads, and are deliberately not
#: offered here -- an analysis wants the full-detail geometry, not the one drawn for a zoom level.
_LAYERS: dict[str, int] = {
    "primary": 2,
    "secondary": 3,
    "local": 8,
    "railroads": 9,
}

#: Observed live over a Harris County, TX bounding box, to make the size difference concrete
#: before a caller fetches one: primary 319 segments, secondary 37, local 127,152. "local" is
#: two orders of magnitude larger than the others and will exceed the fetch tool's row limit on
#: any county-scale request.
_HARRIS_COUNTS: dict[str, int] = {"primary": 319, "secondary": 37, "local": 127_152}


@register
class Roads(ArcGISFeatureSource):
    """Road and rail segments as line geometry, one row per segment.

    ``road_class`` selects the layer and has no default, because which roads a request is about
    is a property of the request: an evacuation-route question is about primary and secondary
    roads, a local-access question is about local streets, and answering one with the other
    silently changes the subject.

    **This layer carries no administrative field at all** -- no county, no state, no FIPS code.
    The fields are the road's own name parts (``BASENAME``, ``NAME``, ``PREDIR``, ``SUFTYP``),
    its MAF/TIGER feature class (``MTFCC``) and its route type (``RTTYP``). Scoping is therefore
    **by bounding box only**, the same constraint ``fema_nfhl_flood_zones`` has, and a caller
    that wants one county must pass that county's box rather than a ``where`` clause.

    **Size, because it decides which class is usable.** Over a Harris County, TX box the service
    returns 319 primary segments, 37 secondary, and 127,152 local. A county-scale request for
    ``local`` will exceed the fetch tool's row limit and should be scoped to a smaller box or
    fetched in pieces; primary and secondary are comfortably county-sized.

    ``MTFCC`` is how a caller tells road types apart within a layer -- S1100 is a primary road,
    S1200 secondary, S1400 local neighbourhood -- and ``RTTYP`` carries the route designation
    (I interstate, U US highway, S state). Neither is a traffic or capacity measure: this service
    publishes geometry and naming, not volumes, so an exposure analysis over segments ranks
    *which roads are affected*, not how many vehicles use them.
    """

    name = "tigerweb_roads"
    description = "Road and rail segments (primary, secondary, local, railroads) as lines."

    LAYERS: ClassVar[dict[str, int]] = _LAYERS
    HARRIS_COUNTS: ClassVar[dict[str, int]] = _HARRIS_COUNTS

    _BASE = (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer"
    )
    service_url = f"{_BASE}/2"

    PARAMETERS: ClassVar[dict[str, str]] = {
        **ArcGISFeatureSource.PARAMETERS,
        "road_class": (
            "Which roads to fetch. Required, with no default. One of: "
            + ", ".join(f"{k} (layer {v})" for k, v in sorted(_LAYERS.items()))
            + ". Over a Harris County-sized box, primary returns ~319 segments and secondary "
            "~37, but local returns ~127,000 and will exceed the fetch row limit."
        ),
        "bbox": (
            "Bounding box (minx, miny, maxx, maxy) in EPSG:4326. This is the ONLY way to scope "
            "this source: the layer carries no county, state or FIPS field."
        ),
        "bbox_epsg": "EPSG code the bbox is given in (default 4326).",
        "where": (
            "SQL filter on the road's own fields -- MTFCC (S1100 primary, S1200 secondary, "
            "S1400 local), RTTYP (I interstate, U US highway, S state), NAME. Cannot scope "
            "geographically; use bbox for that. Defaults to 1=1."
        ),
        "out_fields": "Comma-separated fields to return (default '*').",
        "return_geometry": "Whether to return geometry (default true).",
        "offset": "Row offset, to page a layer past its transfer limit.",
        "page_size": "Rows per page, to page a layer past its transfer limit.",
        "count_only": "Ask how many segments match without fetching them.",
    }

    #: No county field exists on this layer, so there is no county ``where`` clause to give.
    #: Scope with the bounding box in ``probe_params`` instead.
    COUNTY_FILTER_EXAMPLE = None

    probe_params: ClassVar[dict[str, Any]] = {
        "road_class": "primary",
        "bbox": (-95.97, 29.50, -94.91, 30.17),
        "count_only": True,
    }

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        """Point the base class's query builder at the layer this road class lives on."""
        road_class = params.pop("road_class", None)
        if road_class is None:
            raise ValueError(
                f"{self.name}: 'road_class' is required and has no default -- an evacuation-route "
                f"question and a local-access question are about different roads. One of: "
                f"{', '.join(sorted(_LAYERS))}."
            )
        if road_class not in _LAYERS:
            raise ValueError(
                f"{self.name}: unknown road_class {road_class!r}. "
                f"One of: {', '.join(sorted(_LAYERS))}."
            )
        url, query = super().build_request(**params)
        return f"{self._BASE}/{_LAYERS[road_class]}/query", query
