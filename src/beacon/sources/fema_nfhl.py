"""FEMA flood hazard zones from the National Flood Hazard Layer ArcGIS service.

The NFHL is FEMA's authoritative digital record of the flood zones shown on effective Flood
Insurance Rate Maps. It is how a hazard pipeline asks whether a specific parcel or tract falls
inside a mapped Special Flood Hazard Area, and under which zone designation, rather than relying
on elevation alone: a location can be low-lying without being in a mapped zone, and a mapped
zone is a regulatory and insurance fact, not only a physical one.
"""

from __future__ import annotations

from beacon.sources.base import ArcGISFeatureSource
from beacon.sources.registry import register


@register
class FloodHazardZones(ArcGISFeatureSource):
    """Flood hazard zone polygons from layer 28 of FEMA's public NFHL MapServer.

    Layer 28, named "Flood Hazard Zones", carries the zone polygons themselves, distinguished by
    ``FLD_ZONE`` (for example "A", "AE", "X", "VE") and a secondary ``ZONE_SUBTY`` qualifier; the
    layer index was confirmed live against the service's own layer list, not assumed from
    documentation, since the same MapServer publishes over thirty other NFHL layers (panels,
    base flood elevations, cross-sections and more) under other indices.

    This layer is large enough that ``exceededTransferLimit`` is the normal case, not an edge
    case: a single Miami-area bounding-box query has been observed to return on the order of
    3,000 zones, and a county-wide query on the order of 5,000, both comfortably past a typical
    per-request transfer limit. Query a bounding box no larger than a few square miles, or a
    tight ``where`` clause, per request; a caller that needs a full county should issue several
    narrower requests and combine the results rather than widening a single request until it
    stops truncating. See "known limitation" below for why that has to be done by hand.

    The service stores geometry in NAD83 (EPSG:4269) but, because ``ArcGISFeatureSource``
    requests ``outSR=4326`` by default, returns GeoJSON in EPSG:4326.

    Known limitation: when a query does exceed the transfer limit, the base class's error message
    says to page the request with ``resultOffset``, but ``ArcGISFeatureSource.build_request`` has
    no parameter that forwards a ``resultOffset`` (or ``resultRecordCount``) value into the
    outgoing query. Paging is now available: pass ``offset`` and ``page_size`` to walk a
    layer that exceeds the transfer limit, rather than narrowing the filter until the
    response happens to fit.

    Count-only queries work (see
    :meth:`~beacon.sources.base.ArcGISFeatureSource.expected_body_type`); that matters most
    here, since this is the layer large enough to want cheap sizing before any geometry is
    fetched.

    Known quirk, confirmed live: a bounding box that ``returnCountOnly`` reports as small (under
    twenty features, well under the transfer limit) has still been observed to make the server
    return HTTP 500 once the same request asks for GeoJSON, while the identical filter succeeds
    against this layer's native Esri JSON output. Shifting the bounding box by a fraction of a
    degree made the same query succeed, so this reads as a server-side conversion problem with a
    specific feature's geometry or attributes, not a limit on request size or a client mistake. A
    caller whose fetch fails on a small, well-under-limit query should retry against a
    slightly-shifted bounding box before assuming the service itself is down.
    """

    name = "fema_nfhl_flood_zones"
    description = "FEMA National Flood Hazard Layer flood zone polygons."
    service_url = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28"
    #: A Harris County, TX bounding box, count only. This layer's fields carry no state or
    #: county FIPS code, confirmed against the service's own field list, so a bounding box is
    #: the only way to scope it. Count only keeps the probe cheap on a layer large enough that
    #: fetching geometry would not be.
    probe_params = {"bbox": (-95.97, 29.50, -94.91, 30.17), "count_only": True}
    #: Measured on 2026-09-03 against layer 28 over a Miami-Dade tile of 215 polygons: at full
    #: precision every page larger than one feature failed with "Error performing query
    #: operation" or a 500, and a single feature was 39 KB; at five decimals with a 0.0002
    #: degree (about 20 m) tolerance the whole tile returned in two seconds at 315 KB. A
    #: county of five thousand zones is then a few megabytes over a dozen pages, which is
    #: fetched here automatically. The tolerance is far inside a tract's width and a
    #: facility's parcel, and far outside the survey detail the service is drawn at.
    geometry_precision = 5
    simplify_tolerance = 0.0002
    auto_page = True
    default_page_size = 500
    #: No county field exists on this layer (see ``probe_params`` above), so there is no
    #: ``where`` clause to give as an example. This service is scoped with ``bbox`` instead --
    #: use the box in ``probe_params`` as a worked Harris County, TX example.
    COUNTY_FILTER_EXAMPLE = None
