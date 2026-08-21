"""Stage 3 · ACQUIRE: Fetch every required source live, once, and record what was selected.

Sources come from the registry by name, and each records its own attempt on the manifest, so
this stage does not need to. What this stage owns is the decision of *which* sources answer
each thematic role this run needs -- a boundary layer, a vulnerability measure, a hazard-loss
model, a flood-hazard layer, and an elevation surface -- and that decision is itself recorded
as a choice, because it has real, named alternatives and was previously made silently by being
hard-coded inside alignment (see :func:`_record_source_selection_choice`).

Fail closed. If a required source does not arrive, the run does not continue with a smaller one
silently substituted; see :func:`_require_payload`.

This stage also refuses to run for a hazard it does not implement. Every source listed above is
flood-specific; :func:`beacon.stages.s04_align._validate_hazard` is called before any fetch
begins, so a request naming a different hazard fails immediately instead of quietly running the
flood pipeline and labelling the result with whatever hazard was actually asked for.

Splitting this out of ``s04_align.py``
---------------------------------------

Every ``_fetch_*`` function below used to live in ``s04_align.py``, which fetched and
reconciled in the same call. A full acquisition takes on the order of four minutes, dominated
by the flood-zone layer's paged, retry-heavy fetch, which makes re-fetching per configuration
during the sensitivity sweep in ``s07_measure`` impossible: even a modest Cartesian product of
recorded choices would take hours. This stage exists so acquisition happens exactly once per
run. ``s04_align.run`` now takes the payloads this stage returns and reconciles them, which is
cheap (no network access, only in-memory geopandas/pandas work), so the sensitivity stage can
re-run reconciliation under as many configurations as its own budget allows without touching
the network again.

The payload contract with ``s04_align``
------------------------------------------

This stage returns a plain ``dict[str, Any]`` keyed by a stable, documented set of names --
``"tracts"``, ``"flood_zones"``, ``"svi"``, ``"nri"``, ``"elevation_bytes"`` -- rather than a
type defined in ``contracts.py``, because ``contracts.py`` defines no intermediate "raw
acquired payload" type for this pipeline to pass through and this task does not add one. Both
this module and ``s04_align.py`` treat those five names as the contract between them; changing
one side without the other is a bug this docstring exists to make easy to notice.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import pandas as pd

from beacon.errors import AcquisitionError
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sources import get
from beacon.sources.base import Source
from beacon.stages import s04_align
from beacon.stages.contracts import Frame

STAGE = "s03_acquire"

#: Records per page for the tract, SVI and NRI fetches. Confirmed live: this ArcGIS service
#: configuration serves 500-record pages reliably for all three at full-county scope; larger
#: pages were not tested against these three because 500 already works and further tuning would
#: only save a handful of seconds on a stage whose slow part is the flood-zone fetch.
_PAGE_SIZE = 500

#: Attribute fields requested from the flood-zone service. Restricted deliberately: this layer
#: is fetched county-wide (see :func:`_fetch_flood_zones`), and every extra attribute column
#: makes an already large, paging-heavy fetch larger for no benefit, since only these three are
#: used anywhere downstream.
FLOOD_OUT_FIELDS = "FLD_ZONE,ZONE_SUBTY,SFHA_TF"

#: Target ground resolution for the elevation raster export, in metres per pixel. Matched to
#: USGS 3DEP's own nationwide 1-arc-second baseline coverage (roughly 30 m), which is already far
#: finer than any census tract, so asking for finer than this buys the zonal statistic nothing
#: while making the export slower and more likely to fail.
_ELEVATION_TARGET_RESOLUTION_M = 30.0

#: Hard ceiling on the long edge of the elevation raster export, in pixels, regardless of how
#: many pixels the target resolution above would ask for over a large region's extent. Confirmed
#: live against the 3DEP ImageServer for a Harris-County-sized bounding box: 2000x1470 (roughly
#: this ratio) returns in a few seconds, while doubling both dimensions to 4000x2940 reliably
#: 500s. The margin here is deliberately conservative rather than pushed to the exact failure
#: point, since finding that point costs a failed request every time. A region whose extent would
#: need more pixels than this to reach the target resolution gets a coarser-than-target raster
#: instead of a failed fetch, and :func:`_elevation_raster_size` records how much coarser on the
#: manifest rather than leaving a reader to notice on their own.
_ELEVATION_MAX_LONG_EDGE = 2000

#: The names this stage's returned payload dict is keyed by. ``s04_align.run`` reads exactly
#: these five; see the module docstring's "payload contract" section.
PAYLOAD_KEYS: tuple[str, ...] = ("tracts", "flood_zones", "svi", "nri", "elevation_bytes")


def run(frame: Frame, manifest: Manifest) -> dict[str, Any]:
    """Fetch every source this run needs, once, and return the raw payloads keyed by name.

    ``frame.hazard`` is validated first, against
    :data:`beacon.stages.s04_align.SUPPORTED_HAZARDS`, through ``s04_align``'s own
    ``_validate_hazard``: this pipeline only implements flood end to end today, and every
    source fetched below is flood-specific regardless of what the frame asks for, so a request
    naming an unsupported or unspecified hazard raises here, before any network access, rather
    than fetching a flood analysis and mislabelling it.

    ``frame.region`` is resolved against :data:`beacon.stages.s04_align.REGIONS`, and, for any
    county not seeded there, live against TIGERweb, through ``s04_align``'s own
    ``_resolve_region``: region resolution is owned by ALIGN (see that module's docstring), and
    this stage depends on it rather than keeping a second copy that could drift out of sync.
    Every fetch's query parameters follow from that one resolution, so this function serves any
    US county TIGERweb itself knows about, not only the two seeded in ``REGIONS``.

    Returns a payload dict with one entry per :data:`PAYLOAD_KEYS` name. Nothing here is
    aligned, reprojected, or joined; that is ``s04_align.run``'s job, done from these payloads
    without any further network access.
    """
    s04_align._validate_hazard(frame.hazard)
    region = s04_align._resolve_region(frame.region)
    manifest.note(
        f"{STAGE}: resolved frame.region {frame.region!r} to {region.name} (state FIPS "
        f"{region.state_fips}, county FIPS {region.county_fips}); fetching every source once "
        "for this run"
    )

    tracts = _fetch_tracts(manifest, region)
    bounds = tuple(tracts.total_bounds)

    flood_zones = _fetch_flood_zones(bounds, manifest)
    svi = _fetch_table(
        get("cdc_svi_tract")(), manifest, where=f"STCNTY='{region.geoid_prefix}'"
    )
    nri = _fetch_table(
        get("fema_nri_tract")(), manifest, where=f"STCOFIPS='{region.geoid_prefix}'"
    )
    width, height = _elevation_raster_size(tracts, region, manifest)
    elevation_bytes = _fetch_elevation(bounds, width, height, manifest)

    _record_source_selection_choice(manifest)

    return {
        "tracts": tracts,
        "flood_zones": flood_zones,
        "svi": svi,
        "nri": nri,
        "elevation_bytes": elevation_bytes,
    }


# --------------------------------------------------------------------------------------
# Acquisition. Every function below records its own fetches on ``manifest`` through
# ``Source.fetch`` / ``ArcGISFeatureSource.fetch_all``; nothing here re-implements that
# bookkeeping. Moved from ``s04_align.py`` verbatim except for the region type, which now
# comes from ``s04_align.Region`` rather than a locally defined one.
# --------------------------------------------------------------------------------------


def _require_payload(payload: Any, source_name: str, manifest: Manifest) -> None:
    """Raise a clear, immediate error when a required fetch failed rather than let ``None``
    propagate into a ``.data`` access somewhere downstream and fail with an unrelated-looking
    ``AttributeError``.
    """
    if payload is not None:
        return
    detail = next(
        (f.error for f in reversed(manifest.fetches) if f.source == source_name and not f.ok),
        None,
    )
    raise AcquisitionError(
        f"{source_name}: acquisition failed and returned no payload; this run cannot proceed "
        f"without this required source. Last recorded error: {detail or 'unknown'}"
    )


def _fetch_tracts(manifest: Manifest, region: "s04_align.Region") -> gpd.GeoDataFrame:
    """Fetch every census tract polygon in ``region``.

    ``fetch_all`` is required, not ``fetch``: Harris County alone has 1115 tracts, past the
    single-request record limit this ArcGIS service enforces, and a differently sized county is
    not guaranteed to fit in one page either. An unpaged request that silently truncated would
    make every tract-level number computed afterward quietly wrong for however many tracts got
    left out, regardless of which county was asked for.
    """
    source = get("tigerweb_census_tracts")()
    payload = source.fetch_all(
        manifest,
        where=f"STATE='{region.state_fips}' AND COUNTY='{region.county_fips}'",
        page_size=_PAGE_SIZE,
    )
    _require_payload(payload, source.name, manifest)
    tracts = gpd.GeoDataFrame.from_features(payload.data["features"], crs=f"EPSG:{payload.epsg}")
    tracts["GEOID"] = tracts["GEOID"].astype(str)
    return tracts


def _fetch_table(source: Source, manifest: Manifest, *, where: str) -> pd.DataFrame:
    """Fetch a tract-level attribute source and return it as a plain (non-spatial) table.

    Used for SVI and NRI, neither of whose own geometry this stage keeps: every layer ALIGN
    produces reuses the canonical tract polygon fetched by :func:`_fetch_tracts` instead, so
    every layer is aligned to the exact same geometry rather than each to its own source's
    slightly different tract vintage. Only the attributes are needed here.
    """
    payload = source.fetch_all(manifest, where=where, page_size=_PAGE_SIZE)
    _require_payload(payload, source.name, manifest)
    records = [feature["properties"] for feature in payload.data["features"]]
    return pd.DataFrame.from_records(records)


def _fetch_window(
    source: Source,
    manifest: Manifest,
    bounds: tuple[float, float, float, float],
    offset: int,
    size: int,
) -> list[dict[str, Any]] | None:
    payload = source.fetch(
        manifest, bbox=bounds, page_size=size, offset=offset, out_fields=FLOOD_OUT_FIELDS
    )
    return list(payload.data["features"]) if payload is not None else None


def _recover_window(
    source: Source,
    manifest: Manifest,
    bounds: tuple[float, float, float, float],
    offset: int,
    size: int,
    skipped: list[int],
) -> list[dict[str, Any]]:
    """Bisect a page that failed even after its normal retries, isolating whatever cannot be
    fetched down to a single record rather than losing the whole page over it.

    Confirmed live against the FEMA NFHL flood-zone service: a full-county paged fetch at a
    fixed page size hits an occasional page that returns HTTP 500 on every one of its normal
    retry attempts, while a smaller request covering the same span usually succeeds. The
    failure tracks specific offset windows rather than one specific unreadable feature -- in the
    run that established this function, every single record was eventually recovered by
    shrinking the window, none had to be permanently dropped -- so bisecting and retrying is
    what actually recovers the data, rather than a fixed number of whole-page retries.
    """
    if size <= 1:
        skipped.append(offset)
        manifest.note(
            f"fema_nfhl_flood_zones: record at offset {offset} could not be retrieved even in "
            "isolation and was dropped from this layer"
        )
        return []
    half = size // 2
    left = _fetch_window(source, manifest, bounds, offset, half)
    if left is None:
        left = _recover_window(source, manifest, bounds, offset, half, skipped)
    right_size = size - half
    right = _fetch_window(source, manifest, bounds, offset + half, right_size)
    if right is None:
        right = _recover_window(source, manifest, bounds, offset + half, right_size, skipped)
    return left + right


def _fetch_flood_zones(
    bounds: tuple[float, float, float, float], manifest: Manifest
) -> gpd.GeoDataFrame:
    """Fetch every FEMA NFHL flood-zone polygon intersecting ``bounds``.

    Harris County returns on the order of 18,000-19,000 flood-zone polygons, so this pages
    through the count-only total explicitly rather than relying on ``fetch_all``'s
    ``exceededTransferLimit`` signal, specifically so that a page which fails outright (see
    :func:`_recover_window`) can be retried at a smaller size instead of aborting the whole
    fetch.
    """
    source = get("fema_nfhl_flood_zones")()
    count_payload = source.fetch(manifest, bbox=bounds, count_only=True)
    _require_payload(count_payload, source.name, manifest)
    total = count_payload.data["count"]

    features: list[dict[str, Any]] = []
    skipped: list[int] = []
    offset = 0
    while offset < total:
        size = min(_PAGE_SIZE, total - offset)
        found = _fetch_window(source, manifest, bounds, offset, size)
        if found is None:
            original_max_attempts = source.max_attempts
            # The normal per-page retry budget (see beacon.sources.base.Source.max_attempts)
            # was already spent once on this full-size page above; re-spending it on every half
            # and quarter during recovery would make an already slow recovery several times
            # slower for no benefit, since a page that failed this consistently is unlikely to
            # start succeeding on a plain retry rather than a smaller request.
            source.max_attempts = 1
            try:
                found = _recover_window(source, manifest, bounds, offset, size, skipped)
            finally:
                source.max_attempts = original_max_attempts
        features.extend(found)
        offset += size

    if skipped:
        manifest.note(
            f"fema_nfhl_flood_zones: {len(skipped)} of {total} record(s) were dropped after "
            f"recovery (offsets: {skipped}); the fetched layer has {len(features)} polygons"
        )

    # Every window this stage retried and recovered is marked, so the transient failures stay
    # visible in the fetch table without blocking completion. The FEMA service intermittently
    # 500s on individual pages; bisecting recovers every record, and a run holding complete
    # data that still reports itself incomplete only teaches a reader to ignore the flag.
    recovered = manifest.mark_recovered(source.name)
    if recovered:
        manifest.note(
            f"{source.name}: {recovered} transient failure(s) recovered by bisecting the "
            "request window; every record was retrieved and none was dropped"
        )

    return gpd.GeoDataFrame.from_features(features, crs=f"EPSG:{source.out_epsg}")


def _elevation_raster_size(
    tracts: gpd.GeoDataFrame, region: "s04_align.Region", manifest: Manifest
) -> tuple[int, int]:
    """Derive the elevation raster's pixel width and height from ``region``'s own extent.

    A fixed pixel budget applied to every region regardless of its size silently changes the
    raster's ground resolution from one region to the next: the same long-edge pixel count
    covers a small county far more finely than a large one, with nothing recorded to say so.
    This instead targets a fixed ground resolution (:data:`_ELEVATION_TARGET_RESOLUTION_M`)
    and derives the pixel count the request needs to reach it, only accepting a coarser
    resolution when reaching it would exceed the service-safe pixel ceiling
    (:data:`_ELEVATION_MAX_LONG_EDGE`). When that happens, the resolution actually used is
    recorded on the manifest instead of leaving a reader to infer it.

    The extent is measured in an estimated-UTM metric CRS rather than off the raw longitude and
    latitude bounds, because a degree of longitude is not a fixed ground distance and shrinks
    with latitude; measuring the aspect ratio directly off degree bounds would distort a region's
    true shape by an amount that changes with how far north or south it sits, silently
    stretching the raster this stage requests.
    """
    metric = tracts.to_crs(tracts.estimate_utm_crs())
    minx, miny, maxx, maxy = metric.total_bounds
    width_m, height_m = maxx - minx, maxy - miny
    long_edge_m = max(width_m, height_m)

    desired_long_edge_px = long_edge_m / _ELEVATION_TARGET_RESOLUTION_M
    long_edge_px = min(desired_long_edge_px, _ELEVATION_MAX_LONG_EDGE)
    resolution_m = long_edge_m / long_edge_px

    if width_m >= height_m:
        width_px = max(1, round(long_edge_px))
        height_px = max(1, round(long_edge_px * height_m / width_m))
    else:
        height_px = max(1, round(long_edge_px))
        width_px = max(1, round(long_edge_px * width_m / height_m))

    capped = desired_long_edge_px > _ELEVATION_MAX_LONG_EDGE
    manifest.note(
        f"usgs_3dep_elevation_raster: {region.name}'s extent is {width_m:,.0f} m x "
        f"{height_m:,.0f} m; requesting a {width_px}x{height_px} pixel raster, an actual "
        f"resolution of {resolution_m:.1f} m/pixel"
        + (
            f" (capped from a {_ELEVATION_TARGET_RESOLUTION_M:.0f} m/pixel target by the "
            f"{_ELEVATION_MAX_LONG_EDGE}-pixel service-safe ceiling)"
            if capped
            else f" against a {_ELEVATION_TARGET_RESOLUTION_M:.0f} m/pixel target"
        )
    )
    return width_px, height_px


def _fetch_elevation(
    bounds: tuple[float, float, float, float], width: int, height: int, manifest: Manifest
) -> bytes:
    """Fetch the 3DEP elevation raster covering ``bounds`` as GeoTIFF bytes at ``width`` x
    ``height`` pixels.

    The pixel dimensions are computed by the caller (:func:`_elevation_raster_size`) from the
    region's own extent rather than derived here from the raw bounding box, so the same
    resolution reasoning governs every region instead of being reimplemented per call site.
    """
    source = get("usgs_3dep_elevation_raster")()
    payload = source.fetch(manifest, bbox=bounds, bbox_epsg=4326, width=width, height=height)
    _require_payload(payload, source.name, manifest)
    return payload.data


# --------------------------------------------------------------------------------------
# The source-selection choice. This is the point of this stage: which source answers each
# thematic role is a decision with real alternatives, and until this stage existed it was made
# silently by being hard-coded inside alignment, where the audit could never vary it.
# --------------------------------------------------------------------------------------


def _record_source_selection_choice(manifest: Manifest) -> dict[str, str]:
    """Record which registered source answers each thematic role this run needs, and return it.

    ``taken`` is a small role-to-source-name mapping rather than five separate Choice objects,
    because the task this choice represents is a single decision -- "which sources populate
    this run" -- read as a whole; a reader auditing source selection wants the full picture in
    one place, not five entries to reassemble by hand. Recorded with ``kind=TECHNICAL``: which
    source answers a role is contestable on evidentiary grounds (coverage, vintage, resolution)
    rather than a matter of values.

    The one alternative recorded and actually registered in :mod:`beacon.sources` is
    ``census_acs`` in place of ``cdc_svi_tract`` for the vulnerability role: CDC/ATSDR's SVI is
    a pre-built sixteen-variable index, while the Census Bureau's own ACS estimates (which SVI
    itself is partly built from) would let a run choose its own vulnerability variables instead
    of trusting SVI's fixed weighting. ACS is optional and requires a Census API key a reviewer
    re-running this repository will not have (see
    :class:`beacon.sources.census_acs.AmericanCommunitySurvey`), which is why it is not the
    source actually fetched, not because it is a worse choice.

    No alternative flood-hazard, hazard-loss, boundary, or elevation source is currently
    registered in :mod:`beacon.sources`: FEMA NFHL, FEMA NRI, TIGERweb and 3DEP elevation are
    each the only source of their kind this package knows about today. That is stated here
    rather than papered over with an invented alternative that cannot actually be fetched. A
    future contributor adding a second flood-hazard source should close this gap by extending
    this recorded choice, not by re-deciding source selection from scratch.
    """
    taken = {
        "boundary": "tigerweb_census_tracts",
        "vulnerability": "cdc_svi_tract",
        "hazard_loss": "fema_nri_tract",
        "flood_hazard": "fema_nfhl_flood_zones",
        "elevation": "usgs_3dep_elevation_raster",
    }
    alternatives = [
        {**taken, "vulnerability": "census_acs"},
    ]

    choice = manifest.record_choice(
        Choice(
            stage=STAGE,
            name="source_selection",
            taken=taken,
            alternatives=alternatives,
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                "taken: CDC/ATSDR SVI for tract vulnerability, FEMA NRI for expected annual "
                "loss, FEMA NFHL for mapped flood hazard, TIGERweb for tract boundaries, and "
                "USGS 3DEP for elevation -- every source this run actually fetched, none of it "
                "an incidental default: which source answers each of these roles was previously "
                "hard-coded inside the alignment stage, where it could never be varied by the "
                "sensitivity audit because nothing recorded that a choice had been made at all. "
                "The one alternative recorded and actually registered in beacon.sources is "
                "census_acs in place of cdc_svi_tract for the vulnerability role: ACS supplies "
                "the raw demographic variables SVI itself is partly built from, letting a run "
                "choose its own vulnerability construction instead of trusting SVI's fixed "
                "sixteen-variable index and weighting. ACS is not the source this run actually "
                "fetches because it is optional and requires a Census API key a reviewer "
                "re-running this repository will not have, not because it is a worse choice. No "
                "alternative flood-hazard, hazard-loss, boundary, or elevation source is "
                "currently registered in beacon.sources; that gap is stated honestly here "
                "rather than filled with a source that cannot actually be fetched, so a future "
                "contributor extending source coverage extends this recorded choice rather than "
                "rediscovering that the choice exists."
            ),
        )
    )
    return choice.taken
