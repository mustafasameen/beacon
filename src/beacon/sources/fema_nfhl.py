"""FEMA flood hazard zones from the National Flood Hazard Layer ArcGIS service.

The NFHL is FEMA's authoritative digital record of the flood zones shown on effective Flood
Insurance Rate Maps. It is how a hazard pipeline asks whether a specific parcel or tract falls
inside a mapped Special Flood Hazard Area, and under which zone designation, rather than relying
on elevation alone: a location can be low-lying without being in a mapped zone, and a mapped
zone is a regulatory and insurance fact, not only a physical one.
"""

from __future__ import annotations

from typing import Any

from beacon.errors import AcquisitionError
from beacon.manifest import Manifest
from beacon.sources import as_of as as_of_filter
from beacon.sources.base import ArcGISFeatureSource, Payload
from beacon.sources.registry import register

FIRM_PANELS_URL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/3"


class _FirmPanels(ArcGISFeatureSource):
    """Layer 3 of the NFHL MapServer, "FIRM Panels": the map panels and their effective dates.

    Only the as-of diagnostic of :class:`FloodHazardZones` uses it. Deliberately not registered,
    so the roster of sources is unchanged, and optional, so a failure to reach it never blocks a
    run. The zone layer (28) has no effective-date field; this layer's ``EFF_DATE`` is the
    effective date of each panel.
    """

    name = "fema_nfhl_firm_panels"
    description = "FEMA NFHL FIRM panels and their effective dates (as-of diagnostic only)."
    optional = True
    service_url = FIRM_PANELS_URL


def _extent(features: list[Any]) -> tuple[float, float, float, float] | None:
    """The bounding box of the geometry a GeoJSON feature list carries, or ``None`` if none."""
    xs: list[float] = []
    ys: list[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            if len(node) >= 2 and all(isinstance(v, (int, float)) for v in node[:2]):
                xs.append(float(node[0]))
                ys.append(float(node[1]))
            else:
                for child in node:
                    walk(child)

    for feature in features:
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
        if geometry:
            walk(geometry.get("coordinates"))
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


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

    #: True while a fetch of this object is already running, so a paged fetch that calls itself
    #: takes the as-of diagnostic once, over the whole response, and not once per page.
    _in_fetch: bool = False

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        return self._diagnosed(manifest, params, lambda: super(FloodHazardZones, self).fetch(
            manifest, **params))

    def fetch_all(self, manifest: Manifest, **params: Any) -> Payload | None:
        return self._diagnosed(manifest, params, lambda: super(FloodHazardZones, self).fetch_all(
            manifest, **params))

    def _diagnosed(self, manifest: Manifest, params: dict[str, Any], run) -> Payload | None:
        """Run a fetch and, in as-of mode, take the effective-date diagnostic over its result.

        The payload is returned exactly as the service sent it. The diagnostic goes on the
        manifest only: this layer is served as currently effective whatever the date, and the
        agent is not told what the count was.
        """
        outermost = not self._in_fetch
        self._in_fetch = True
        try:
            payload = run()
        finally:
            if outermost:
                self._in_fetch = False
        if outermost and payload is not None and self.as_of is not None:
            self._effective_date_diagnostic(manifest, params, payload)
        return payload

    def _effective_date_diagnostic(
        self, manifest: Manifest, params: dict[str, Any], payload: Payload
    ) -> None:
        """Count the FIRM panels in the request whose effective date is on or after the as-of date.

        The flood-hazard-zone layer (28) has no effective-date field, so the zones cannot be dated
        one by one. The FIRM panel layer (3) has ``EFF_DATE`` for each panel; the panels that
        intersect the request's box (or, with no box, the box of the zones returned) are counted.
        A panel effective on or after the as-of date means the zones in it may differ from those
        in force at the date. Recorded once per request, and never allowed to fail the fetch.
        """
        box = params.get("bbox")
        scope = f"box {tuple(box)}" if box is not None else f"where {params.get('where', '1=1')!r}"
        prefix = f"{self.name}: as-of diagnostic ({scope}, as_of {self.as_of.isoformat()}): "
        if any(note.startswith(prefix) for note in manifest.notes):
            return
        try:
            features = payload.data.get("features", []) if isinstance(payload.data, dict) else []
            extent = tuple(box) if box is not None else _extent(features)
            if extent is None:
                raise AcquisitionError("the request has no bounding box and returned no geometry")
            panels = _FirmPanels(
                cache_dir=self.cache_dir, cache_max_age=self.cache_max_age
            ).fetch_all(
                manifest, page_size=1000, bbox=extent, bbox_epsg=params.get("bbox_epsg", 4326),
                out_fields="FIRM_PAN,EFF_DATE", return_geometry=False,
            )
            if panels is None:
                raise AcquisitionError("the FIRM panel layer could not be reached")
            cutoff = as_of_filter.cutoff_instant(self.as_of)
            dated = [
                as_of_filter.to_instant((f.get("properties") or {}).get("EFF_DATE"))
                for f in panels.data.get("features", [])
            ]
            later = sum(1 for d in dated if d is not None and d >= cutoff)
            undated = sum(1 for d in dated if d is None)
            zones = payload.n_records if payload.n_records is not None else len(features)
            manifest.note(
                f"{prefix}this layer is served as currently effective, and its zone polygons "
                "(layer 28) carry no effective date, so the FIRM panel layer (layer 3, field "
                f"EFF_DATE) is used: {later} of {len(dated)} FIRM panels intersecting the "
                f"request have an effective date on or after {self.as_of.isoformat()} "
                f"({undated} with no effective date), so zones within them may differ from "
                f"those in force at the date; {zones} zone polygons were returned. Recorded here "
                "only; the agent was not told"
            )
        except Exception as exc:  # noqa: BLE001 -- a diagnostic never fails the fetch
            manifest.note(
                f"{prefix}could not be taken ({type(exc).__name__}: {exc}); this layer is "
                "still served as currently effective"
            )
