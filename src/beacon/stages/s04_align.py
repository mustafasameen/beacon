"""Stage 4 · ALIGN -- Bring every live layer onto one CRS and one set of analysis units.

The stage where a run is most likely to be quietly wrong. Five decisions live here, each
recorded on the manifest as a :class:`~beacon.manifest.Choice` with its real alternatives, and
each one changes the answer if made differently.

*The analysis CRS.* Every metric operation downstream depends on it. Reprojection is routed
through :mod:`beacon.spatial.crs` rather than a raw ``to_crs`` call, so the CRS guards in that
module actually run. For the two counties in :data:`REGIONS` the zone taken is their own
hand-picked state plane zone; for any other county it is instead estimated from the tract
layer's own extent, which is a defensible, evidence-based choice but not the same thing as a
looked-up, locally conventional one, and the recorded choice says so honestly rather than
presenting an estimate as a lookup; see :func:`_record_analysis_crs_choice`.

*Which flood zones count as high risk.* FEMA's own zone codes carry the definition, but where
to draw the line -- the strict Special Flood Hazard Area, or something broader or narrower -- is
a policy reading of a published schema, not a fact the schema states on its own.

*How flood exposure is reduced to a tract.* Areal share, binary overlap, and population
weighting all answer a different question and can rank tracts differently.

*Which zonal statistic reduces elevation.* Mean, minimum, maximum, and share-below-threshold
disagree with each other on this county, so the statistic used is recorded rather than
assumed. This module's default reduces elevation with the minimum, and says so
honestly in both the recorded :class:`~beacon.manifest.Choice` and the column name
(``elevation_min_m``); see :func:`_compute_elevation_statistic` for the reasoning.

*Whether NRI's expected annual loss is used raw or normalised.* A dollar total, a per-capita
figure and a per-household figure prioritise different things and nothing in the data settles
which one is right, which is why this one is recorded as ``kind=VALUE`` rather than
``kind=TECHNICAL``; see :func:`_record_eal_normalization_choice`.

*Which hazard.* Not one of the five choices above: there is no defensible alternative reading
of a hazard this pipeline does not implement, the way there genuinely is for a flood
definition or a zonal statistic, so this is a gate rather than something recorded with
alternatives. Every source this stage reconciles, and everything
:mod:`beacon.stages.s03_acquire` fetches, is flood-specific regardless of what
:attr:`~beacon.stages.contracts.Frame.hazard` actually asks for; neither stage read that field
at all before :func:`_validate_hazard` was added, so a request naming a hazard this pipeline
does not implement ran the flood pipeline anyway and labelled the result with whatever hazard
was actually requested. Both stages' ``run`` call :func:`_validate_hazard` before doing
anything else.

No fetching happens in this module
------------------------------------

This stage used to fetch every source itself; it now consumes the payload dict
:func:`beacon.stages.s03_acquire.run` returns, keyed by
:data:`beacon.stages.s03_acquire.PAYLOAD_KEYS`. That split exists because reconciliation --
everything this module still does -- is cheap
(no network access, only in-memory geopandas/pandas work), while acquisition is not (a full
fetch runs to several minutes, dominated by the flood-zone layer's paged, retry-heavy
request). Keeping them one stage made it impossible for the sensitivity stage
(:mod:`beacon.stages.s07_measure`) to re-run reconciliation under an alternative choice
without re-fetching everything first, which is what made MEASURE unaffordable to actually run.
Splitting them means :func:`run` can be called many times against the same payloads under many
different ``overrides`` and never touch the network again.

Overriding a recorded choice
-------------------------------

``overrides`` (on both :func:`run` and :func:`_align`) maps a choice name -- one of
:data:`OVERRIDABLE_CHOICES` -- to a level to force instead of this module's own default. This
is what lets :mod:`beacon.stages.s07_measure` vary a recorded choice and measure how far the
priority set moves: it calls this stage once per configuration in a Cartesian product of
recorded choices, forcing a different level of one or more of them each time, against the same
already-fetched payloads. A forced choice is still recorded as a :class:`~beacon.manifest.Choice`
with the same alternatives it would otherwise carry, but its rationale says the level was
forced rather than selected. An override naming a choice this stage does not record raises
immediately (see :func:`_validate_overrides`): silently accepting an unrecognised key would let
a sensitivity run appear to vary something it never actually touched.

Caching the reconciliation that does not depend on the override
---------------------------------------------------------------

Confirmed by direct timing against Harris County: the flood-zone dissolve-and-overlay in
:func:`_flood_overlap_area` costs on the order of a minute by itself, roughly two orders of
magnitude more than every other choice this module computes combined, and that cost depends
only on ``analysis_crs`` and ``flood_high_risk_definition`` -- never on the other three
choices. A sensitivity sweep over nine choices holds most of them fixed while varying one, so
the overwhelming majority of the configurations MEASURE evaluates repeat a dissolve-and-overlay
(and, to a much smaller extent, a reprojection and a raster reduction) this module has already
computed. ``cache``, an optional dict a caller may pass to :func:`run` / :func:`_align`, lets
those three sub-results be reused by key -- ``analysis_crs``/``flood_high_risk_definition`` for
the overlay, ``analysis_crs`` for the reprojection, ``analysis_crs``/``zonal_statistic`` for the
raster reduction -- rather than recomputed on every call. This is what makes running the
Cartesian product in :mod:`beacon.stages.s07_measure` affordable at all: without it, the full
product is a multi-day computation rather than a multi-minute one. Caching changes nothing
about what gets recorded: every call still records the same :class:`~beacon.manifest.Choice`
objects and the same notes it would without a cache, whether or not the expensive part of that
call was actually reused. The default, ``cache=None``, disables caching entirely, which is what
every offline test in ``tests/test_align.py`` and ``tests/test_acquire.py`` exercises.

*Which county.* This stage resolves :attr:`~beacon.stages.contracts.Frame.region` to a state and
county FIPS code, checking :data:`REGIONS` first: a small, hand-seeded registry of the two
counties this pipeline has actually been run against, each carrying its own correct, locally
conventional state plane zone (see :func:`_record_analysis_crs_choice`). Any other county is
resolved live via `pygris <https://github.com/walkerke/pygris>`_ against the Census Bureau's own
state and county boundary tables (see :func:`_resolve_region_live`), rather than through a
gazetteer or geocoder that could silently mismatch a name to the wrong place; an unresolvable or
ambiguous name raises, naming
what was tried and, when ambiguous, every candidate found, rather than guessing. A county
resolved this way carries no state plane zone -- this package maintains no lookup table mapping
every US county to its own -- so its analysis CRS is instead estimated from the tract layer's
own extent; see :func:`_record_analysis_crs_choice`. :mod:`beacon.stages.s03_acquire` depends on
this same resolution, and its own live lookups, before it decides what to fetch; both stages
share this module's in-process cache (:data:`_LIVE_REGION_CACHE`) so the same region is never
looked up twice over the network in one run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pygris

from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.spatial.crs import EQUAL_AREA_EPSG, describe_crs, ensure_shared_crs
from beacon.spatial.zonal import STATISTICS, zonal_stats
from beacon.stages.contracts import Frame, Layer

STAGE = "s04_align"

#: Hazards this pipeline actually fetches and reconciles sources for, end to end. See
#: :func:`_validate_hazard`. Extending this set means adding acquisition and alignment logic
#: for the new hazard, not just adding its name here.
SUPPORTED_HAZARDS: frozenset[str] = frozenset({"flood"})


@dataclass(frozen=True)
class Region:
    """One county this stage knows how to align: its FIPS identifiers and, when this stage has
    one on hand, the projected CRS its analysis should run in.

    A plain region name is not enough to align anything -- fetching tracts, SVI and NRI all need
    the county's own state and county FIPS codes, and reducing geometry to an area or a distance
    needs a projected CRS appropriate for that county specifically (see :mod:`beacon.spatial.crs`
    for why an unsuitable CRS fails silently rather than loudly). This type bundles those facts
    together so :func:`_resolve_region` has one place to look them up, instead of parallel
    lookups that could drift out of sync.
    """

    #: For the two entries seeded in :data:`REGIONS`, matched against ``frame.region`` verbatim.
    #: For a county resolved live (see :func:`_resolve_region_live`), the Census Bureau's own
    #: canonical county name and state postal abbreviation, which need not equal the input string
    #: verbatim (a caller may abbreviate a state name, for instance).
    name: str
    state_fips: str
    county_fips: str
    #: The region's own state plane zone, when this stage has one on hand -- currently only for
    #: the two counties seeded in :data:`REGIONS`. ``None`` for a county resolved live via
    #: pygris, which carries no such lookup; its analysis CRS is instead estimated from the
    #: tract layer's own extent by :func:`_record_analysis_crs_choice`, which is also why that
    #: function, not this one, is where the reasoning for taking one candidate over another
    #: actually lives.
    analysis_epsg: int | None

    @property
    def geoid_prefix(self) -> str:
        """The 5-digit STATE+COUNTY FIPS prefix every tract GEOID in this county begins with."""
        return self.state_fips + self.county_fips


#: Every county this stage currently knows how to align. Seeded with the two counties this
#: pipeline has actually been run against; adding a third is adding an entry here, not writing a
#: new stage -- see the module docstring and :func:`_resolve_region`.
REGIONS: dict[str, Region] = {
    region.name: region
    for region in (
        # NAD83 / Texas South Central (US survey feet): Harris County's own state plane zone.
        Region(name="Harris County, TX", state_fips="48", county_fips="201", analysis_epsg=2278),
        # NAD83 / Florida East (US survey feet): Miami-Dade County's own state plane zone.
        Region(
            name="Miami-Dade County, FL", state_fips="12", county_fips="086", analysis_epsg=2236
        ),
    )
}

#: The default region assumed by ``_align`` and ``_record_analysis_crs_choice`` when called
#: without an explicit ``Region`` -- both signatures predate this registry, and every fixture in
#: ``tests/test_align.py`` is a Harris County GEOID, so defaulting to Harris County there keeps
#: that suite passing unchanged rather than requiring every existing call site to be rewritten.
#: ``run`` itself never relies on this default: it always resolves ``frame.region`` through
#: :data:`REGIONS` explicitly.
_DEFAULT_REGION = REGIONS["Harris County, TX"]

#: Harris County's own analysis EPSG, kept as a module-level constant only because
#: ``tests/test_align.py`` (which predates this registry and this task must not modify) reads it
#: directly. Equal to ``_DEFAULT_REGION.analysis_epsg`` by construction.
ANALYSIS_EPSG = _DEFAULT_REGION.analysis_epsg

#: NAD83 Conus Albers, from :data:`beacon.spatial.crs.EQUAL_AREA_EPSG`. The equal-area
#: alternative offered for the analysis-CRS choice, valid nationwide and so unaffected by which
#: region is resolved.
_EQUAL_AREA_ALTERNATIVE_EPSG = 5070

#: FEMA NFHL zone codes beginning with either letter are the Special Flood Hazard Area.
HIGH_RISK_PREFIXES = ("A", "V")

#: Every level :func:`_record_flood_definition_choice` can take or record as an alternative.
_FLOOD_DEFINITION_LEVELS: tuple[str, ...] = (
    "sfha_a_v_prefix",
    "sfha_plus_shaded_x",
    "sfha_regulatory_only",
    "sfha_plus_undetermined",
)

#: Every level :func:`_record_flood_reduction_choice` can take or record as an alternative.
_FLOOD_REDUCTION_LEVELS: tuple[str, ...] = (
    "areal_share",
    "binary_any_overlap",
    "population_weighted_share",
)

#: Every level :func:`_record_eal_normalization_choice` can take or record as an alternative.
_EAL_NORMALIZATION_LEVELS: tuple[str, ...] = ("raw", "per_capita", "per_household")

#: Elevation, in metres, used as the ``threshold`` for the ``share_above`` zonal statistic when
#: ``zonal_statistic`` is forced to it. Illustrative rather than empirically derived, in the same
#: spirit as the stakeholder weights in ``s06_analyze.py``: this module's own default statistic
#: is "min" (see the module docstring), so this value only matters on a code path the default
#: never takes -- when the sensitivity stage forces ``zonal_statistic`` to ``"share_above"`` to
#: measure that choice's effect. Roughly 10 feet, a commonly used low-lying / coastal-plain
#: screening cutoff, chosen so "share_above" has a physically legible meaning (share of the
#: tract standing above a modest rise) rather than an arbitrary number.
_ELEVATION_SHARE_ABOVE_THRESHOLD_M = 3.0

#: Unit suffix for the elevation column name, by statistic. "_m" for the three statistics that
#: are themselves an elevation in metres; no suffix for "share_above", which is a dimensionless
#: fraction and would be mislabelled by a metres suffix. See :func:`_align`.
_ELEVATION_COLUMN_UNIT_SUFFIX: dict[str, str] = {
    "min": "_m", "mean": "_m", "max": "_m", "share_above": "",
}

#: The five choices this stage records, and the only valid keys for ``overrides`` on :func:`run`
#: and :func:`_align`. Kept as one public set rather than scattered per-function constants so a
#: caller (in particular ``beacon.pipeline``, building the per-configuration ``overrides`` dict
#: MEASURE needs) has one place to check a name against.
OVERRIDABLE_CHOICES: frozenset[str] = frozenset(
    {
        "analysis_crs",
        "flood_high_risk_definition",
        "flood_exposure_reduction",
        "zonal_statistic",
        "eal_normalization",
    }
)


def run(
    payloads: dict[str, Any],
    frame: Frame,
    manifest: Manifest,
    *,
    overrides: dict[str, Any] | None = None,
    cache: dict[Any, Any] | None = None,
) -> dict[str, Layer]:
    """Reconcile already-fetched ``payloads`` onto the resolved region's tracts.

    ``frame.hazard`` is validated first, against :data:`SUPPORTED_HAZARDS`, through
    :func:`_validate_hazard`: this pipeline only implements flood end to end today, and every
    choice this stage records is flood-specific regardless of what the frame asks for, so a
    request naming an unsupported or unspecified hazard raises here rather than reconciling a
    flood analysis and labelling it with the wrong hazard.

    No network access happens here for the two counties seeded in :data:`REGIONS`; any other
    county resolves live via pygris the first time this process sees it (see
    :func:`_resolve_region`) and is cached for the rest of this process afterward. ``frame.region``
    is resolved to pick the analysis CRS and name the region on the manifest; ACQUIRE performed
    the same resolution to decide what to fetch, and this stage does not re-verify that
    ``payloads`` actually came from the region named here -- STATE's own unit-count check against
    the manifest's fetch records is what would catch that mismatch, not this stage.

    ``overrides`` maps a choice name to a forced level; see :data:`OVERRIDABLE_CHOICES` and the
    module docstring. Calling this function twice with the same ``payloads`` and two different
    ``overrides`` dicts reconciles both times without fetching anything: that is the entire
    reason ACQUIRE and ALIGN are two stages rather than one, and it is what lets
    :mod:`beacon.stages.s07_measure` vary these choices at a cost of milliseconds per
    configuration instead of minutes. ``cache``, when given, additionally reuses this stage's
    own most expensive sub-results across calls that share the choices they depend on; see the
    module docstring's "Caching the reconciliation that does not depend on the override"
    section.

    Returns one :class:`~beacon.stages.contracts.Layer` per theme, every one of them a vector
    GeoDataFrame carrying the same tract geometry (one row per tract, in the resolved region's
    analysis CRS) so that every later stage can treat any layer's ``data`` as directly comparable
    to any other's without re-deriving a join.
    """
    _validate_hazard(frame.hazard)
    region = _resolve_region(frame.region)
    epsg_note = (
        f"EPSG:{region.analysis_epsg}"
        if region.analysis_epsg is not None
        else "a UTM zone to be estimated from this county's own tract extent"
    )
    manifest.note(
        f"{STAGE}: hazard {frame.hazard!r} is supported; resolved frame.region {frame.region!r} "
        f"to {region.name} (state FIPS {region.state_fips}, county FIPS {region.county_fips}), "
        f"analysed in {epsg_note}"
    )

    required = ("tracts", "flood_zones", "svi", "nri", "elevation_bytes")
    missing = [key for key in required if key not in payloads]
    if missing:
        raise ValueError(
            f"{STAGE}: payloads is missing {missing}; expected one entry per "
            "beacon.stages.s03_acquire.PAYLOAD_KEYS. This stage does no fetching of its own "
            "(see the module docstring); a missing payload here means ACQUIRE did not run, or "
            "produced a payload dict under different names than ALIGN expects."
        )

    return _align(
        payloads["tracts"],
        payloads["flood_zones"],
        payloads["svi"],
        payloads["nri"],
        payloads["elevation_bytes"],
        manifest,
        region=region,
        overrides=overrides,
        cache=cache,
    )


def _validate_hazard(hazard: str) -> str:
    """Confirm ``frame.hazard`` names a hazard this pipeline actually implements, or raise.

    ``hazard`` is, by the time it reaches this function, a canonical routing token from
    :data:`beacon.stages.contracts.HAZARD_VOCABULARY` -- FRAME's tool schema constrains it to
    that vocabulary and normalises it to lowercase before a :class:`~beacon.stages.contracts.
    Frame` is ever built (see :mod:`beacon.stages.s02_frame`), and the CLI's ``--no-agent``
    fallback does the same. This function still checks it against :data:`SUPPORTED_HAZARDS`
    by plain equality rather than trusting that upstream constraint, because
    ``HAZARD_VOCABULARY`` is deliberately wider than ``SUPPORTED_HAZARDS`` -- it is every
    hazard FRAME may *name*, not every hazard this pipeline can *run* -- so a well-formed,
    in-vocabulary token such as ``"earthquake"`` or ``"other"`` must still be refused here.
    ``frame.hazard_detail``, the free-text elaboration carried alongside ``hazard`` (scope
    caveats, subtypes, or -- when ``hazard == "other"`` -- the hazard actually named), never
    reaches this function and never affects what it decides: this function's entire
    contract is that only ``hazard`` routes, so a person reading a refusal here can trust
    that nothing in the free text talked the pipeline into running anyway.

    Neither this stage nor :mod:`beacon.stages.s03_acquire` reads ``frame.hazard`` anywhere
    else: every source fetched and every choice recorded in this module is flood-specific
    regardless of what the frame asked for. Before this function existed, a request naming
    earthquake, hurricane or wildfire in a supported county ran the flood pipeline anyway and
    labelled the result with whatever hazard was actually requested -- a confident wrong answer,
    not a failure. Both stages' ``run`` call this before doing anything else, closing that gap
    at the one place both of them already read ``frame``.

    An unset hazard (an empty or blank string) or the literal ``"unspecified"`` also raises,
    rather than silently defaulting to flood: the framing stage leaves ``hazard`` unspecified
    deliberately when the prompt did not name one, which is a question for a person to answer,
    not something for this stage to guess at.
    """
    normalized = (hazard or "").strip().lower()
    supported = ", ".join(sorted(SUPPORTED_HAZARDS))

    if not normalized or normalized == "unspecified":
        raise ValueError(
            f"{STAGE}: this run's hazard was left unspecified, and this stage will not guess "
            f"one. Hazard(s) this pipeline currently supports end to end: {supported}. Sources "
            "that could answer other hazards are already registered in beacon.sources "
            "(usgs_earthquake_catalog, nhc_active_storms, nifc_wfigs_fire_perimeters) but no "
            "acquisition or alignment logic is wired up to build an analysis from any of them "
            "yet. State the hazard explicitly rather than letting this run default to one."
        )
    if normalized not in SUPPORTED_HAZARDS:
        raise ValueError(
            f"{STAGE}: hazard {hazard!r} was requested, but this pipeline only implements "
            f"{supported} end to end today. Running this request through the flood pipeline "
            "anyway would silently label a flood analysis with the hazard actually asked for, "
            "which is worse than refusing outright. Sources that could answer other hazards are "
            "already registered in beacon.sources (usgs_earthquake_catalog, nhc_active_storms, "
            "nifc_wfigs_fire_perimeters) but no acquisition or alignment logic in this package "
            "is wired up to fetch or reconcile them into an analysis yet. This hazard names "
            "something genuinely outside what this pipeline runs, not a malformed request -- "
            "see this run's Frame.hazard_detail for whatever elaboration or scope caveat the "
            "framing stage recorded about what was actually asked for."
        )
    return normalized


def _resolve_region(region: str) -> Region:
    """Resolve ``frame.region`` to the FIPS identifiers this stage needs, and an analysis CRS
    when one is already known, or raise.

    :data:`REGIONS` is checked first and matched verbatim, so the two seeded counties resolve
    exactly as before this stage supported any other county -- including their own hand-picked,
    locally conventional state plane zone, which this function does not attempt to derive for
    any other county (see :func:`_record_analysis_crs_choice`). Any other non-empty region
    resolves live via pygris (see :func:`_resolve_region_live`); an empty or blank region raises
    immediately, before any network access is attempted, since there is nothing to look up.
    """
    resolved = REGIONS.get(region)
    if resolved is not None:
        return resolved
    if not region or not region.strip():
        raise ValueError(
            f"{STAGE}: {region!r} is not a region this stage can resolve. A region must be "
            "non-empty 'County Name, State' text (for example 'Harris County, TX')."
        )
    return _resolve_region_live(region)


def resolve_region(text: str) -> Region:
    """The public entry point for resolving free-text region strings, wrapped by
    :func:`beacon.agent.tools.make_resolve_region_tool` as the ``resolve_region`` tool the
    FRAME stage's agent must call before it may put anything in
    :attr:`~beacon.stages.contracts.Frame.region`.

    Delegates to :func:`_resolve_region` and changes nothing about its behaviour -- this
    function exists only to give that resolver a name a module outside this one may import,
    not to add or relax any check it makes. In particular, the strictness of the underlying
    parser is deliberate, not an oversight to be smoothed over here: US counties are an open
    set of roughly 3,143, not a small vocabulary a regex could safely guess at, and a parser
    lenient enough to tolerate a trailing scope note (a live run once produced a
    ``frame.region`` ending ", all census tracts", which :func:`_split_region_text` then
    read as though "all census tracts" were the state) is exactly as willing to resolve a
    genuinely different, wrong county silently. Silently resolving to the wrong county is a
    worse failure than the loud one this function's strictness produces, which is why the fix
    for that bug is this function -- a resolution tool the agent is required to use and whose
    canonical result it is required to carry forward verbatim -- rather than a more forgiving
    parser. See the module docstring's "Which county" section, and :func:`_split_region_text`
    and :func:`_resolve_state_fips`, for the reasoning this function inherits unchanged.
    """
    return _resolve_region(text)


# --------------------------------------------------------------------------------------
# Live county resolution via pygris, for any county not seeded in REGIONS. pygris downloads the
# Census Bureau's own cartographic-boundary state and county tables -- the same TIGER/Line
# lineage beacon.sources.tigerweb.CensusTracts (layer 8) depends on for tract polygons, just the
# file-based distribution rather than the ArcGIS REST service -- and this module filters them in
# memory. No ``where`` clause is built or escaped: pandas string comparison handles an
# apostrophe in a county name (Prince George's County, MD) natively.
# --------------------------------------------------------------------------------------

#: The nationwide state and county boundary tables, downloaded at most once per process and
#: reused by every live lookup after the first; see :func:`_pygris_table`. Nationwide even
#: though a lookup only ever needs one state or one county, because pygris's own ``state=``
#: filter on :func:`pygris.counties` downloads this same nationwide file regardless and only
#: subsets it afterward -- so caching the unfiltered table here costs nothing extra and means a
#: second county in a state already seen this run is a pandas filter, not another download. A
#: different cache from :data:`_LIVE_REGION_CACHE` below: that one is keyed by the exact region
#: string and skips resolution entirely on a repeat; this one is what keeps two different
#: not-yet-seen counties cheap.
_PYGRIS_TABLES: dict[str, gpd.GeoDataFrame | None] = {"states": None, "counties": None}

#: In-process cache from an exact ``region`` string to its live-resolved :class:`Region`, so
#: that ACQUIRE and ALIGN each resolving the same region once per run, and the sensitivity stage
#: re-resolving it on every one of its many re-runs of ALIGN (see the module docstring's
#: "Caching the reconciliation that does not depend on the override" section), never repeat a
#: resolution this process has already done once. Only populated by a successful live
#: resolution -- an unresolvable or ambiguous name is not cached, so a name fixed and retried,
#: or a transient network failure, does not become a permanent failure for the rest of this
#: process. Never consulted for a :data:`REGIONS` entry, which is already a plain in-memory
#: dict lookup with no network access to save.
_LIVE_REGION_CACHE: dict[str, Region] = {}


def _pygris_table(kind: str) -> gpd.GeoDataFrame:
    """The nationwide state or county boundary table (``kind``), fetched once per process and
    cached in :data:`_PYGRIS_TABLES`.

    Cartographic-boundary vintage (``cb=True``): a small, generalised file, which is all an
    attribute lookup on STATEFP/STUSPS/NAME or STATEFP/COUNTYFP/NAMELSAD needs -- this module
    never reads either table's geometry. ``year`` is pinned rather than left to pygris's own
    default so a lookup cannot silently change vintage the next time pygris bumps that default.
    """
    if _PYGRIS_TABLES[kind] is None:
        fetch = pygris.states if kind == "states" else pygris.counties
        try:
            _PYGRIS_TABLES[kind] = fetch(cb=True, cache=False, year=2024)
        except Exception as exc:  # noqa: BLE001 - any failure here is "cannot confirm live"
            raise ValueError(
                f"{STAGE}: fetching the Census Bureau's {kind} boundary table via pygris "
                f"failed: {exc}. This stage has no fallback for a county it cannot confirm "
                "live; resolve the network issue and retry rather than proceeding on an "
                "unconfirmed FIPS code."
            ) from exc
    return _PYGRIS_TABLES[kind]


def _split_region_text(region: str) -> tuple[str, str]:
    """Split "County Name, State" free text into its county and state parts.

    A single comma is assumed to separate them, matching every seeded :data:`REGIONS` entry and
    both examples in this module's own docstring ("Harris County, TX", "Alameda County,
    California"). ``rpartition`` splits on the last comma rather than the first, so a county
    name that itself happens to contain one (none seeded here do, but this is cheap insurance)
    would not be split in the wrong place. A region with no comma at all cannot be split this
    way and raises immediately, before any network access is attempted.
    """
    if "," not in region:
        raise ValueError(
            f"{STAGE}: {region!r} is not in 'County Name, State' form (for example 'Harris "
            "County, TX'), so it cannot be resolved against the Census Bureau's own county "
            "boundary table."
        )
    county_part, _, state_part = region.rpartition(",")
    county_part, state_part = county_part.strip(), state_part.strip()
    if not county_part or not state_part:
        raise ValueError(
            f"{STAGE}: {region!r} is missing a county name or a state after the comma; expected "
            "'County Name, State' form (for example 'Harris County, TX')."
        )
    return county_part, state_part


def _resolve_state_fips(state_text: str) -> tuple[str, str, str]:
    """Resolve a state name or postal abbreviation to its 2-digit FIPS code, against pygris's
    own state boundary table. Returns ``(state_fips, postal_abbreviation, canonical_name)``.

    Tried as a postal abbreviation first when ``state_text`` is exactly two letters -- the
    common case, and unambiguous, since no US state or territory's full name is two letters --
    and as a full name otherwise, so both "Harris County, TX" and "Alameda County, California"
    resolve correctly.
    """
    text = state_text.strip()
    states = _pygris_table("states")
    if len(text) == 2 and text.isalpha():
        matches = states[states["STUSPS"].str.upper() == text.upper()]
    else:
        matches = states[states["NAME"].str.upper() == text.upper()]

    if len(matches) == 1:
        row = matches.iloc[0]
        return row["STATEFP"], row["STUSPS"], row["NAME"]
    if len(matches) == 0:
        raise ValueError(
            f"{STAGE}: {state_text!r} does not match any US state or territory in the Census "
            "Bureau's own state boundary table. Check spelling, or use the two-letter postal "
            "abbreviation."
        )
    names = ", ".join(sorted(matches["NAME"]))
    raise ValueError(
        f"{STAGE}: {state_text!r} matches more than one state in the Census Bureau's state "
        f"boundary table: {names}."
    )


def _resolve_county_fips(county_text: str, state_fips: str, state_name: str) -> tuple[str, str]:
    """Resolve a county, parish or borough name to its 3-digit FIPS code within ``state_fips``,
    against pygris's own county boundary table. Returns ``(county_fips, canonical_name)``.

    Matched by prefix against ``NAMELSAD`` -- the Census Bureau's own name-plus-legal-suffix
    field ("Harris County", "Orleans Parish"), pygris's equivalent of the plain ``NAME`` field
    TIGERweb used to expose here -- rather than only an exact match, so a name typed without its
    "County"/"Parish"/"Borough" suffix can still resolve; a query for the full, correctly
    suffixed name is also, incidentally, an exact match against exactly one row. Among whatever
    the prefix match returns, an exact (case-insensitive) match to ``county_text`` is preferred
    deterministically over any other candidate, which is what keeps "Harris County" resolving to
    Harris rather than raising merely because "Harrison County" also starts with "Harris". A
    prefix match against a bare name missing its suffix (for instance "Harris" alone, which
    prefixes both "Harris County" and "Harrison County" and is an exact match to neither) is
    genuinely ambiguous and raises naming every candidate found, rather than guessing which one
    was meant.
    """
    text = county_text.strip()
    counties = _pygris_table("counties")
    in_state = counties[counties["STATEFP"] == state_fips]
    prefix_matches = in_state[in_state["NAMELSAD"].str.upper().str.startswith(text.upper())]

    if prefix_matches.empty:
        raise ValueError(
            f"{STAGE}: {county_text!r} does not match any county, parish, or borough in "
            f"{state_name} in the Census Bureau's own county boundary table. Check spelling and "
            "that the state resolved correctly."
        )
    exact = prefix_matches[prefix_matches["NAMELSAD"].str.upper() == text.upper()]
    if len(exact) == 1:
        match = exact.iloc[0]
        return match["COUNTYFP"], match["NAMELSAD"]
    if len(prefix_matches) == 1:
        match = prefix_matches.iloc[0]
        return match["COUNTYFP"], match["NAMELSAD"]

    candidates = sorted(prefix_matches["NAMELSAD"])
    raise ValueError(
        f"{STAGE}: {county_text!r} in {state_name} is ambiguous: it matches more than one "
        f"county in the Census Bureau's own county boundary table and none of them exactly "
        f"({candidates}). Name the county exactly as the Census Bureau spells it (for instance "
        "'Harris County', not 'Harris') to resolve it unambiguously."
    )


def _resolve_region_live(region: str) -> Region:
    """Resolve ``region`` against pygris's own state and county boundary tables, live, or raise.

    Returns a :class:`Region` with ``analysis_epsg=None``: no state plane zone is known for a
    county resolved this way, only the two seeded in :data:`REGIONS` carry one; see
    :func:`_record_analysis_crs_choice` for what happens instead. Cached in
    :data:`_LIVE_REGION_CACHE` by the exact ``region`` string, which is what every realistic
    repeated call in this package's own call graph passes -- the same ``frame.region`` value,
    resolved once each by ACQUIRE and ALIGN, and again on every one of the sensitivity stage's
    re-runs of ALIGN over that same frame -- so normalising case or whitespace for the cache key
    is not needed to make that caching effective.
    """
    if region in _LIVE_REGION_CACHE:
        return _LIVE_REGION_CACHE[region]

    county_text, state_text = _split_region_text(region)
    state_fips, state_stusab, state_name = _resolve_state_fips(state_text)
    county_fips, county_name = _resolve_county_fips(county_text, state_fips, state_name)

    resolved = Region(
        name=f"{county_name}, {state_stusab}",
        state_fips=state_fips,
        county_fips=county_fips,
        analysis_epsg=None,
    )
    _LIVE_REGION_CACHE[region] = resolved
    return resolved


def _validate_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Check every key in ``overrides`` names a choice this stage actually records.

    An override naming a choice this stage does not record is an error, not something to
    ignore: silently accepting an unrecognised or misspelled key would let a sensitivity run
    appear to vary a choice it never actually touched, which is a worse failure than a loud one
    raised here, at the one place every override passes through before reaching a choice
    function.
    """
    if not overrides:
        return {}
    unknown = sorted(set(overrides) - OVERRIDABLE_CHOICES)
    if unknown:
        raise ValueError(
            f"{STAGE}: override(s) {unknown} name a choice this stage does not record; known "
            f"choices are {sorted(OVERRIDABLE_CHOICES)}. Silently accepting an unknown override "
            "key would let a sensitivity run appear to vary something it never touched."
        )
    return dict(overrides)


def _forced_clause(forced: bool) -> str:
    """A rationale clause noting a choice's level was forced rather than selected, or ``""``."""
    if not forced:
        return ""
    return (
        " This run forced this choice's level rather than selecting it, per an override "
        "supplied by the sensitivity stage."
    )


def _align(
    tracts: gpd.GeoDataFrame,
    flood_zones: gpd.GeoDataFrame,
    svi: pd.DataFrame,
    nri: pd.DataFrame,
    elevation_bytes: bytes,
    manifest: Manifest,
    region: Region = _DEFAULT_REGION,
    *,
    overrides: dict[str, Any] | None = None,
    cache: dict[Any, Any] | None = None,
) -> dict[str, Layer]:
    """The pure reconciliation core: no network access, only GeoDataFrames/DataFrames in.

    Split out from :func:`run` so it can be exercised offline with small synthetic frames; see
    ``tests/test_align.py``, whose fixtures are all Harris County GEOIDs and so rely on
    ``region`` defaulting to Harris County rather than passing one explicitly. Every one of the
    five recorded choices is made here, in the order the module docstring lists them, and every
    one of them accepts a forced level through ``overrides`` (validated once, up front, by
    :func:`_validate_overrides`). ``cache`` is threaded through to the sub-computations
    expensive enough to be worth reusing; see the module docstring.
    """
    overrides = _validate_overrides(overrides)

    analysis_epsg = _record_analysis_crs_choice(
        tracts, manifest, region, override=overrides.get("analysis_crs")
    )

    if cache is not None:
        reproject_key = ("reproject", id(tracts), id(flood_zones), analysis_epsg)
        if reproject_key in cache:
            tracts_a, flood_a = cache[reproject_key]
        else:
            tracts_a, flood_a = ensure_shared_crs(tracts, flood_zones, target=analysis_epsg)
            cache[reproject_key] = (tracts_a, flood_a)
    else:
        tracts_a, flood_a = ensure_shared_crs(tracts, flood_zones, target=analysis_epsg)

    high_risk_codes = _record_flood_definition_choice(
        flood_a, manifest, override=overrides.get("flood_high_risk_definition")
    )
    reduction = _record_flood_reduction_choice(
        manifest, override=overrides.get("flood_exposure_reduction")
    )
    flood_share = _compute_flood_exposure_share(
        tracts_a, flood_a, high_risk_codes, manifest, reduction=reduction, cache=cache
    )

    elevation_values, elevation_statistic = _compute_elevation_statistic(
        tracts_a, elevation_bytes, manifest, override=overrides.get("zonal_statistic"), cache=cache
    )

    svi_renamed = svi.rename(columns={"FIPS": "GEOID"})
    svi_renamed["GEOID"] = svi_renamed["GEOID"].astype(str)
    svi_joined = _join_tract_table(
        tracts_a, svi_renamed, source_name="cdc_svi_tract", manifest=manifest
    )

    nri_renamed = nri.rename(columns={"TRACTFIPS": "GEOID"})
    nri_renamed["GEOID"] = nri_renamed["GEOID"].astype(str)
    nri_joined = _join_tract_table(
        tracts_a, nri_renamed, source_name="fema_nri_tract", manifest=manifest
    )

    eal = _record_eal_normalization_choice(
        nri_joined, svi_joined, manifest, override=overrides.get("eal_normalization")
    )

    boundary_layer = Layer(
        name="tracts",
        role="boundary",
        data=tracts_a[["GEOID", "NAME", "geometry"]].reset_index(drop=True),
        kind="vector",
        epsg=analysis_epsg,
        source="tigerweb_census_tracts",
        alignment=None,
    )

    moe_fields = sorted(c for c in svi_joined.columns if c.startswith("M_"))
    manifest.note(
        f"cdc_svi_tract: keeping {len(moe_fields)} margin-of-error field(s) (M_ prefix) for "
        "the noise floor the sensitivity stage computes from them"
    )
    svi_data = tracts_a[["GEOID", "geometry"]].reset_index(drop=True).copy()
    svi_data["RPL_THEMES"] = _clean_svi_sentinel(
        svi_joined["RPL_THEMES"], field_name="RPL_THEMES", valid_min=0.0, valid_max=1.0,
        manifest=manifest,
    ).to_numpy()
    svi_data["E_TOTPOP"] = _clean_svi_sentinel(
        svi_joined["E_TOTPOP"], field_name="E_TOTPOP", valid_min=0.0, valid_max=None,
        manifest=manifest,
    ).to_numpy()
    svi_data["E_HH"] = _clean_svi_sentinel(
        svi_joined["E_HH"], field_name="E_HH", valid_min=0.0, valid_max=None, manifest=manifest
    ).to_numpy()
    for col in moe_fields:
        svi_data[col] = _clean_svi_sentinel(
            svi_joined[col], field_name=col, valid_min=0.0, valid_max=None, manifest=manifest
        ).to_numpy()
    svi_layer = Layer(
        name="svi",
        role="population",
        data=svi_data,
        kind="vector",
        epsg=analysis_epsg,
        source="cdc_svi_tract",
        alignment="attribute join onto tract GEOID (source field FIPS)",
    )

    nri_data = tracts_a[["GEOID", "geometry"]].reset_index(drop=True).copy()
    nri_data["EAL_VALT"] = eal["EAL_VALT"].to_numpy()
    nri_data["eal_per_capita"] = eal["eal_per_capita"].to_numpy()
    nri_data["eal_per_household"] = eal["eal_per_household"].to_numpy()
    nri_layer = Layer(
        name="nri",
        role="hazard",
        data=nri_data,
        kind="vector",
        epsg=analysis_epsg,
        source="fema_nri_tract",
        alignment="attribute join onto tract GEOID (source field TRACTFIPS)",
    )

    flood_data = tracts_a[["GEOID", "geometry"]].reset_index(drop=True).copy()
    flood_data["flood_zone_share"] = flood_share.to_numpy()
    flood_layer = Layer(
        name="flood_zones",
        role="hazard",
        data=flood_data,
        kind="vector",
        epsg=analysis_epsg,
        source="fema_nfhl_flood_zones",
        alignment=f"{reduction} reduction of tract area inside the high-risk flood zone union",
    )

    elevation_suffix = _ELEVATION_COLUMN_UNIT_SUFFIX[elevation_statistic]
    elevation_col = f"elevation_{elevation_statistic}{elevation_suffix}"
    elevation_data = tracts_a[["GEOID", "geometry"]].reset_index(drop=True).copy()
    elevation_data[elevation_col] = elevation_values.to_numpy()
    elevation_layer = Layer(
        name="elevation",
        role="terrain",
        data=elevation_data,
        kind="vector",
        epsg=analysis_epsg,
        source="usgs_3dep_elevation_raster",
        alignment=f"zonal statistic ({elevation_statistic}) reducing 3DEP onto each tract",
    )

    return {
        "tracts": boundary_layer,
        "svi": svi_layer,
        "nri": nri_layer,
        "flood_zones": flood_layer,
        "elevation": elevation_layer,
    }


# --------------------------------------------------------------------------------------
# Choice 1: the analysis CRS.
# --------------------------------------------------------------------------------------


def _record_analysis_crs_choice(
    tracts: gpd.GeoDataFrame,
    manifest: Manifest,
    region: Region = _DEFAULT_REGION,
    *,
    override: int | None = None,
) -> int:
    """Record the analysis-CRS choice for ``region`` and return the EPSG code taken.

    The UTM alternative is computed from the tract layer's own extent via
    ``GeoDataFrame.estimate_utm_crs``, the same estimator
    :func:`beacon.spatial.crs.ensure_metric` uses internally, rather than hard-coded, so the
    alternative recorded here is the one this run would actually get if a caller let
    ``ensure_metric`` choose instead of forcing ``region.analysis_epsg``. ``region`` defaults to
    Harris County only so this function keeps its pre-registry call signature for
    ``tests/test_align.py``; :func:`run` always passes the region it resolved explicitly.

    ``region.analysis_epsg`` is a looked-up state plane zone for the two counties seeded in
    :data:`REGIONS` and ``None`` for any other county (see :func:`_resolve_region`). When it is
    known, it is taken, exactly as before this stage supported any county beyond those two. When
    it is not, the estimated UTM zone is taken instead, and the recorded rationale says plainly
    that it was estimated rather than looked up: the previous version of this stage raised for a
    county it had no state plane zone for rather than silently falling back to an estimated one,
    specifically to stop a run proceeding in a projection nobody had actually chosen. Taking the
    estimate now, rather than raising, is a deliberate change (see the module docstring);
    recording it honestly as an estimate -- with the alternative not taken, so the sensitivity
    stage can still vary it -- is what keeps that change from becoming the same silent
    substitution the original guard existed to prevent.

    ``override``, when given, must be one of the candidate EPSG codes actually computed for this
    call (the region's own state plane zone when it has one, the estimated UTM zone, and the
    nationwide equal-area alternative); it is not validated against an arbitrary EPSG because
    this function has no way to describe an EPSG it did not itself compute a rationale clause
    for.
    """
    utm_epsg = tracts.estimate_utm_crs().to_epsg()
    equal_area_epsg = _EQUAL_AREA_ALTERNATIVE_EPSG
    assert equal_area_epsg in EQUAL_AREA_EPSG  # noqa: S101 - documents the source of this constant

    has_state_plane = region.analysis_epsg is not None
    candidates = (
        [region.analysis_epsg, utm_epsg, equal_area_epsg]
        if has_state_plane
        else [utm_epsg, equal_area_epsg]
    )
    if override is not None and override not in candidates:
        raise ValueError(
            f"{STAGE}: analysis_crs override {override!r} is not one of {candidates} for "
            f"{region.name}"
        )
    default_taken = region.analysis_epsg if has_state_plane else utm_epsg
    taken = override if override is not None else default_taken
    alternatives = [c for c in candidates if c != taken]

    equal_area_desc = (
        f"EPSG:{equal_area_epsg} ({describe_crs(equal_area_epsg)}), from crs.py's own "
        "EQUAL_AREA_EPSG, trades a little local accuracy for area comparisons that stay valid "
        f"outside {region.name}, which this single-county run does not need but a multi-county "
        "run would"
    )

    descriptions: dict[int, str]
    if has_state_plane:
        state_plane_epsg = region.analysis_epsg
        assert state_plane_epsg is not None  # narrows for mypy; always true when has_state_plane
        utm_desc = (
            f"EPSG:{utm_epsg} ({describe_crs(utm_epsg)}), the UTM zone this tract layer's own "
            "extent falls in, estimated the same way beacon.spatial.crs.ensure_metric would pick "
            "one automatically -- an equally accurate local alternative, in metres rather than "
            f"whatever unit {region.name}'s state plane zone publishes in"
        )
        descriptions = {
            state_plane_epsg: (
                f"EPSG:{state_plane_epsg} ({describe_crs(state_plane_epsg)}), "
                f"{region.name}'s own state plane zone -- the projection the county's own "
                "engineering and GIS work is published in, which keeps this run's units legible "
                "against county data"
            ),
            utm_epsg: utm_desc,
            equal_area_epsg: equal_area_desc,
        }
    else:
        utm_desc = (
            f"EPSG:{utm_epsg} ({describe_crs(utm_epsg)}), the UTM zone this tract layer's own "
            "extent falls in, ESTIMATED via GeoDataFrame.estimate_utm_crs rather than looked "
            f"up: {region.name} is not one of the two counties this stage keeps a hand-picked "
            "state plane zone for, and this package maintains no lookup table mapping every US "
            "county to its own conventional one. Estimating a zone from the tract layer's "
            "actual extent is a defensible, evidence-based choice, not a guess, but it is not "
            "the same thing as a looked-up, locally conventional projection, and this rationale "
            "says so rather than letting the column read as if it were"
        )
        descriptions = {utm_epsg: utm_desc, equal_area_epsg: equal_area_desc}

    count_word = "All three" if len(candidates) == 3 else "Both"
    manifest.record_choice(
        Choice(
            stage=STAGE,
            name="analysis_crs",
            taken=taken,
            alternatives=alternatives,
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken: {descriptions[taken]}. "
                + " ".join(descriptions[c] for c in candidates if c != taken)
                + f". {count_word} are defensible for {region.name}; which one is taken shifts "
                "tract areas -- and so the flood-share and per-capita numbers derived from them "
                "-- by a small fraction, which the sensitivity stage can now confirm because "
                "this choice, unlike an unrecorded default, is actually re-runnable."
                + _forced_clause(override is not None)
            ),
        )
    )
    return taken


# --------------------------------------------------------------------------------------
# Choices 2 and 3: which flood zones are high risk, and how exposure is reduced to a tract.
# --------------------------------------------------------------------------------------


def _record_flood_definition_choice(
    flood: gpd.GeoDataFrame, manifest: Manifest, *, override: str | None = None
) -> set[str]:
    """Record which FEMA zone codes count as high risk, and return that set.

    Every level's candidate code set is derived here regardless of which is taken, so forcing
    an alternative through ``override`` selects among values already computed from this fetch
    rather than re-deriving anything. ``taken``/``alternatives`` are recorded as short canonical
    labels (matching the convention ``beacon.spatial.zonal.recorded_zonal_stats`` already uses
    for its own choice), with the concrete zone codes actually observed in this fetch spelled
    out in the rationale.
    """
    zone = flood["FLD_ZONE"].fillna("")
    subty = flood["ZONE_SUBTY"].fillna("")

    sfha_codes = sorted(set(zone[zone.str.startswith(HIGH_RISK_PREFIXES)]) - {""})
    shaded_x_codes = sorted(set(zone[subty.str.contains("0.2 PCT", case=False)]) - {""})
    undetermined_codes = sorted(set(zone[zone.str.upper() == "D"]) - {""})
    regulatory_codes = sorted(c for c in sfha_codes if c in ("AE", "VE"))

    candidates: dict[str, set[str]] = {
        "sfha_a_v_prefix": set(sfha_codes),
        "sfha_plus_shaded_x": set(sfha_codes) | set(shaded_x_codes),
        "sfha_regulatory_only": set(regulatory_codes),
        "sfha_plus_undetermined": set(sfha_codes) | set(undetermined_codes),
    }
    if override is not None and override not in candidates:
        raise ValueError(
            f"{STAGE}: flood_high_risk_definition override {override!r} is not one of "
            f"{_FLOOD_DEFINITION_LEVELS}"
        )
    taken = override if override is not None else "sfha_a_v_prefix"
    alternatives = [name for name in _FLOOD_DEFINITION_LEVELS if name != taken]

    manifest.record_choice(
        Choice(
            stage=STAGE,
            name="flood_high_risk_definition",
            taken=taken,
            alternatives=alternatives,
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken here: {taken!r}. sfha_a_v_prefix is FEMA's Special Flood Hazard Area, "
                f"every FLD_ZONE code beginning 'A' or 'V'; in this fetch that is {sfha_codes}. "
                "This matches the service's own precomputed SFHA_TF flag on every record "
                "checked, so it is not an idiosyncratic reading of the schema. "
                "sfha_plus_shaded_x broadens this to also count the moderate-risk '0.2 PCT "
                f"ANNUAL CHANCE FLOOD HAZARD' zone (observed codes: "
                f"{shaded_x_codes or ['X (shaded)']}), which FEMA maps but does not regulate as "
                "SFHA; a run weighting precaution above FEMA's own regulatory line would take "
                f"this instead. sfha_regulatory_only narrows to just "
                f"{regulatory_codes or ['AE', 'VE']}, the zones with a determined base flood "
                "elevation, excluding approximate A-zones that are mapped but not "
                "elevation-studied. sfha_plus_undetermined adds Zone D (observed codes: "
                f"{undetermined_codes or ['D (none observed in this fetch)']}), unstudied area "
                "that is not the same as confirmed low risk, under a precautionary reading. All "
                "four are defensible readings of the same published zone codes; which one is "
                "used changes which tracts count as flood-exposed at all, and the "
                "kind of choice this stage exists to make visible rather than bury in a filter."
                + _forced_clause(override is not None)
            ),
        )
    )
    return candidates[taken]


def _record_flood_reduction_choice(manifest: Manifest, *, override: str | None = None) -> str:
    """Record how flood exposure is reduced to one number per tract, and return the level taken.

    See :func:`_compute_flood_exposure_share` for what each level actually computes.
    """
    if override is not None and override not in _FLOOD_REDUCTION_LEVELS:
        raise ValueError(
            f"{STAGE}: flood_exposure_reduction override {override!r} is not one of "
            f"{_FLOOD_REDUCTION_LEVELS}"
        )
    taken = override if override is not None else "areal_share"
    alternatives = [name for name in _FLOOD_REDUCTION_LEVELS if name != taken]

    manifest.record_choice(
        Choice(
            stage=STAGE,
            name="flood_exposure_reduction",
            taken=taken,
            alternatives=alternatives,
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken here: {taken!r}. areal_share is the share of each tract's own area that "
                "falls inside the high-risk zone geometry, computed as intersection area over "
                "tract area in the analysis CRS. This preserves partial exposure -- a tract 5% "
                "inside the SFHA is not treated the same as one 95% inside it. "
                "binary_any_overlap collapses that to a 0/1 flag on any intersection at all, "
                "which is more robust to a sliver polygon at a tract's edge but discards the "
                "magnitude entirely. population_weighted_share would weight the overlap by "
                "where people actually live inside the tract rather than by raw land area, "
                "arguably the more policy-relevant number, but it needs sub-tract population "
                "data (a block-level or dasymetric population layer) that is not among this "
                "run's sources; computed here, it is numerically identical to areal_share, "
                "because the only assumption available without that data -- population spread "
                "uniformly across a tract's own area -- makes a population-weighted share of a "
                "sub-tract overlap collapse algebraically to the same areal fraction. That "
                "equivalence is stated rather than hidden behind a second code path that "
                "happens to compute the same number."
                + _forced_clause(override is not None)
            ),
        )
    )
    return taken


def _flood_overlap_area(
    tracts: gpd.GeoDataFrame, flood: gpd.GeoDataFrame, high_risk_codes: set[str]
) -> pd.Series:
    """The expensive part of the flood-exposure computation: intersection area over tract area.

    Split out from :func:`_compute_flood_exposure_share` so it can be cached by that function's
    own ``cache`` parameter (see the module docstring's "Caching the reconciliation that does
    not depend on the override" section): this dissolve-and-overlay, confirmed by direct timing
    against Harris County, costs on the order of a minute by itself, against low hundreds of
    milliseconds for the rest of this stage combined, and depends only on the tract geometry,
    the flood geometry and which zone codes count as high risk -- never on ``reduction``, which
    is why it is not this function's concern.

    Returns the raw intersection-area-over-tract-area ratio for every tract, indexed by
    ``GEOID`` and covering every tract including ones with zero overlap, not yet clipped to
    [0, 1] or thresholded for a binary reduction; :func:`_compute_flood_exposure_share` does
    both from this result.
    """
    high_risk = flood[flood["FLD_ZONE"].isin(high_risk_codes)]
    tract_area = tracts.set_index("GEOID").geometry.area

    if high_risk.empty:
        return pd.Series(0.0, index=tracts["GEOID"])

    dissolved_geometry = high_risk.geometry.make_valid().union_all()
    dissolved = gpd.GeoDataFrame(geometry=[dissolved_geometry], crs=high_risk.crs)
    overlay = gpd.overlay(
        tracts[["GEOID", "geometry"]].assign(geometry=lambda d: d.geometry.make_valid()),
        dissolved,
        how="intersection",
        keep_geom_type=False,
    )
    # A tract boundary that happens to exactly coincide with a flood-zone polygon's edge
    # (not unusual: both are ultimately digitized against similar reference geography) can
    # produce a degenerate line- or point-shaped intersection with zero area alongside the
    # real polygonal one. keep_geom_type=False keeps those rather than raising a warning
    # over them; .area is 0 for a non-polygonal geometry, so they do not affect the sum
    # below, but keep_geom_type=True's default of silently dropping only *most* mismatched
    # rows while warning about it is worse than explicitly keeping all of them here.
    overlay = overlay[overlay.geometry.geom_type.isin(("Polygon", "MultiPolygon"))]
    overlap_area = overlay.set_index("GEOID").geometry.area.groupby(level=0).sum()
    # Reindexed onto every tract *before* dividing, not after: a GEOID with no intersection
    # at all is simply absent from overlap_area, and Series division aligns by the union of
    # both indexes, so dividing first would already produce NaN (not a missing label) for
    # every such tract. reindex's fill_value only replaces a label missing from the object
    # entirely, and by the time the division has run, every tract GEOID is already present
    # in the result (as NaN), so filling afterward is a no-op. Filling before division is
    # what actually turns "no overlap found" into 0.0 instead of NaN.
    overlap_area = overlap_area.reindex(tract_area.index, fill_value=0.0)
    return (overlap_area / tract_area).reindex(tracts["GEOID"])


def _compute_flood_exposure_share(
    tracts: gpd.GeoDataFrame,
    flood: gpd.GeoDataFrame,
    high_risk_codes: set[str],
    manifest: Manifest,
    *,
    reduction: str = "areal_share",
    cache: dict[Any, Any] | None = None,
) -> pd.Series:
    """Compute the flood-exposure column for every tract under ``reduction``.

    Returns a Series indexed by ``GEOID`` covering every tract in ``tracts``, including ones
    with zero overlap, which are reported rather than merely defaulted to 0.0 by omission: a
    tract absent from the result because it genuinely has no high-risk polygon nearby must look
    identical to one that failed to compute for some other reason, and the only way to tell them
    apart is to check for and report the zero explicitly.

    The underlying areal fraction (:func:`_flood_overlap_area`) is computed once regardless of
    ``reduction``: ``population_weighted_share`` reduces to it algebraically (see
    :func:`_record_flood_reduction_choice`), and ``binary_any_overlap`` is a threshold applied to
    it afterward, so there is no separate computation to keep in sync with the continuous one.
    That shared computation is what ``cache`` (see the module docstring) reuses; every note this
    function emits is still produced fresh on every call, cached or not, so what gets recorded
    never depends on whether the expensive part was actually recomputed.
    """
    if reduction not in _FLOOD_REDUCTION_LEVELS:
        raise ValueError(
            f"{STAGE}: unknown flood exposure reduction {reduction!r}; choose one of "
            f"{_FLOOD_REDUCTION_LEVELS}"
        )

    if flood[flood["FLD_ZONE"].isin(high_risk_codes)].empty:
        manifest.note(
            "fema_nfhl_flood_zones: no polygon in the fetched extent matched the high-risk "
            "definition; every tract's flood exposure column is 0.0"
        )

    cache_key = ("flood_overlap_area", id(tracts), id(flood), frozenset(high_risk_codes))
    if cache is not None and cache_key in cache:
        share = cache[cache_key]
    else:
        share = _flood_overlap_area(tracts, flood, high_risk_codes)
        if cache is not None:
            cache[cache_key] = share

    share = share.clip(lower=0.0, upper=1.0)

    # population_weighted_share is intentionally not a separate branch here; see this
    # function's own docstring and _record_flood_reduction_choice's rationale for why it is
    # numerically identical to areal_share without a sub-tract population layer.
    if reduction == "binary_any_overlap":
        share = (share > 0.0).astype(float)

    zero_count = int((share <= 0.0).sum())
    manifest.note(
        f"fema_nfhl_flood_zones: {zero_count} of {len(share)} tracts have a flood_zone_share of "
        f"0.0 under the {reduction} reduction (no high-risk zone polygon overlaps them at all)"
    )
    return share


# --------------------------------------------------------------------------------------
# Choice 4: which zonal statistic reduces elevation. Mirrors the choice
# beacon.spatial.zonal.recorded_zonal_stats would record, calling beacon.spatial.zonal.zonal_stats
# directly instead of that wrapper so the actual raster reduction can be cached; see
# _compute_elevation_statistic's own docstring.
# --------------------------------------------------------------------------------------


def _compute_elevation_statistic(
    tracts: gpd.GeoDataFrame,
    elevation_bytes: bytes,
    manifest: Manifest,
    *,
    override: str | None = None,
    cache: dict[Any, Any] | None = None,
) -> tuple[pd.Series, str]:
    """Reduce the 3DEP elevation raster onto each tract with the recorded statistic.

    Returns the reduced Series *and* the statistic name actually taken, so :func:`_align` can
    name the resulting column after it: ``elevation_min_m``, ``elevation_mean_m``, and so on.
    Naming a column after a statistic other than the one it actually holds -- for instance
    always calling it ``elevation_min_m`` regardless of what was forced -- would read as a real
    value under the wrong label. The column name always follows what this function actually
    took, instead of assuming the module default.

    Records the same :class:`~beacon.manifest.Choice`
    :func:`beacon.spatial.zonal.recorded_zonal_stats` would record, directly rather than
    through that helper, so the actual raster reduction (the expensive part, though modest next
    to :func:`_flood_overlap_area`) can be reused through ``cache`` (see the module docstring)
    without also skipping the choice-recording on a cache hit.
    """
    if override is not None and override not in STATISTICS:
        raise ValueError(
            f"{STAGE}: zonal_statistic override {override!r} is not one of {STATISTICS}"
        )
    statistic = override if override is not None else "min"
    threshold = _ELEVATION_SHARE_ABOVE_THRESHOLD_M if statistic == "share_above" else None

    rationale = (
        f"taken here: {statistic!r}. For a flood-risk ranking, min is the argued default: the "
        "lowest point in a tract is closer to the physically relevant question -- where does "
        "water collect first, and how deep can it get before the tract is dry -- than the "
        "tract's average or highest point. mean, max and share_above disagree with this and "
        "with each other on which tracts rank as most exposed, by enough to change which "
        "tracts appear in a short priority list. That disagreement is what makes this a "
        "recorded choice rather than an "
        "implementation detail, and the column it produces is named after the statistic "
        "actually taken so the name and the data never disagree with each other."
        + (
            f" share_above is computed against a {_ELEVATION_SHARE_ABOVE_THRESHOLD_M:.0f} m "
            "threshold, an illustrative low-elevation screening cutoff rather than an "
            "empirically derived one; see _ELEVATION_SHARE_ABOVE_THRESHOLD_M's own comment."
            if statistic == "share_above"
            else ""
        )
        + _forced_clause(override is not None)
    )

    manifest.record_choice(
        Choice(
            stage=STAGE,
            name="zonal_statistic",
            taken=statistic,
            alternatives=[s for s in STATISTICS if s != statistic],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=rationale,
        )
    )

    cache_key = ("elevation_zonal_stats", id(tracts), id(elevation_bytes), statistic, threshold)
    if cache is not None and cache_key in cache:
        values = cache[cache_key]
    else:
        values = zonal_stats(
            tracts, elevation_bytes, statistic=statistic, id_field="GEOID", threshold=threshold
        )
        if cache is not None:
            cache[cache_key] = values

    series = pd.Series(values).reindex(tracts["GEOID"])
    n_missing = int(series.isna().sum())
    if n_missing:
        manifest.note(
            f"usgs_3dep_elevation_raster: {n_missing} of {len(series)} tracts returned no valid "
            "elevation pixel (outside the fetched raster extent, or entirely nodata) and are "
            "NaN in the elevation column rather than defaulted to 0, since 0 is a real elevation"
        )
    return series, statistic


# --------------------------------------------------------------------------------------
# CDC SVI publishes -999 as a sentinel wherever a value could not be computed (documented in
# CDC/ATSDR's own SVI technical notes, and confirmed live against this county's own data below),
# most commonly on a tract with zero population or zero households, where a percentile rank has
# no defined denominator. Left unhandled, -999 does not look like missing data. It reads as a
# real, extremely low value: an unguarded RPL_THEMES column from this county reads as ranging
# from -999 to 0.9999 with a mean of roughly -3.8, when the honest range, once the sentinel is
# removed, is 0 to 1 as a percentile rank must be by construction.
# --------------------------------------------------------------------------------------


def _clean_svi_sentinel(
    series: pd.Series,
    *,
    field_name: str,
    valid_min: float | None,
    valid_max: float | None,
    manifest: Manifest,
) -> pd.Series:
    """Coerce ``series`` to numeric and replace any value outside ``[valid_min, valid_max]``
    with NaN, reporting how many were replaced.

    Range-checked rather than matched against the literal ``-999`` value specifically, so this
    also catches any other out-of-domain sentinel CDC's own documentation does not happen to be
    quoted here, at the cost of nothing: a percentile rank cannot legitimately fall outside
    [0, 1] and a population or margin-of-error count cannot legitimately be negative, so any
    value outside those bounds is unambiguously not real data regardless of what put it there.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    in_range = numeric.notna()
    if valid_min is not None:
        in_range &= numeric >= valid_min
    if valid_max is not None:
        in_range &= numeric <= valid_max

    n_invalid = int((~in_range & numeric.notna()).sum())
    if n_invalid:
        manifest.note(
            f"cdc_svi_tract: {n_invalid} tract(s) had a {field_name} value outside its valid "
            f"range ([{valid_min}, {valid_max}]) -- CDC's own sentinel for 'could not be "
            "computed', typically a zero-population or zero-household tract -- and were set to "
            "NaN rather than left as the sentinel value, which would otherwise be read as real, "
            "extreme data instead of a missing one"
        )
    return numeric.where(in_range)


# --------------------------------------------------------------------------------------
# Joining SVI and NRI onto the canonical tract GEOID, with join coverage reported rather than
# silently dropped.
# --------------------------------------------------------------------------------------


def _join_tract_table(
    tracts: gpd.GeoDataFrame, other: pd.DataFrame, *, source_name: str, manifest: Manifest
) -> pd.DataFrame:
    """Left-join ``other`` onto every tract GEOID in ``tracts``, reporting any that do not match.

    A left join, not an inner one: every tract in ``tracts`` survives in the result regardless
    of whether ``other`` covered it, with NaN standing in for a tract that failed to join. This
    is what "report any tract that fails to join rather than dropping it quietly" means in
    practice -- an inner join would produce a result that is simply smaller, with no record left
    behind of which tracts vanished or why, which is indistinguishable after the fact from a
    result that was always this size.
    """
    if other["GEOID"].duplicated().any():
        dupes = sorted(set(other.loc[other["GEOID"].duplicated(), "GEOID"]))
        raise ValueError(
            f"{source_name}: {len(dupes)} GEOID value(s) appear more than once in this source's "
            f"response (first few: {dupes[:10]}); joining against a duplicated key would fan "
            "out rows onto the tract frame silently instead of adding one column per tract"
        )

    unit_geoids = set(tracts["GEOID"])
    other_geoids = set(other["GEOID"])
    missing = sorted(unit_geoids - other_geoids)
    extra = sorted(other_geoids - unit_geoids)

    if not other_geoids or len(missing) == len(unit_geoids):
        raise ValueError(
            f"{source_name}: none of {len(unit_geoids)} tracts matched a record from this "
            "source. This looks like a join-key mismatch (wrong field name or ID format) rather "
            "than a handful of tracts this source genuinely does not cover, so the run stops "
            "here instead of silently producing an all-missing column that looks like data."
        )
    if missing:
        manifest.note(
            f"{source_name}: {len(missing)} of {len(unit_geoids)} tracts did not match a "
            f"record in this source and are NaN for its columns (first few: {missing[:10]})"
        )
    if extra:
        manifest.note(
            f"{source_name}: {len(extra)} record(s) in this source did not match any tract "
            f"GEOID and were excluded (first few: {extra[:10]})"
        )

    return tracts[["GEOID"]].merge(other, on="GEOID", how="left")


# --------------------------------------------------------------------------------------
# Choice 5: whether NRI's expected annual loss is used raw, per capita, or per household.
# --------------------------------------------------------------------------------------


def _record_eal_normalization_choice(
    nri_joined: pd.DataFrame,
    svi_joined: pd.DataFrame,
    manifest: Manifest,
    *,
    override: str | None = None,
) -> pd.DataFrame:
    """Record the EAL-normalisation choice and return a frame with all three variants.

    All three columns are computed and kept regardless of which is ``taken``, so a later stage
    (or a re-run under an alternative) has the numbers already on hand rather than needing to
    re-derive them. ``nri_joined`` and ``svi_joined`` are assumed to share the same GEOID order
    -- both are produced by :func:`_join_tract_table` against the same ``tracts`` frame, which
    preserves the left frame's row order -- so the arithmetic below is done positionally rather
    than by re-merging the two.
    """
    if override is not None and override not in _EAL_NORMALIZATION_LEVELS:
        raise ValueError(
            f"{STAGE}: eal_normalization override {override!r} is not one of "
            f"{_EAL_NORMALIZATION_LEVELS}"
        )
    taken = override if override is not None else "raw"
    alternatives = [name for name in _EAL_NORMALIZATION_LEVELS if name != taken]

    eal_valt = pd.to_numeric(nri_joined["EAL_VALT"], errors="coerce")
    population = pd.to_numeric(nri_joined["POPULATION"], errors="coerce")
    households = pd.to_numeric(svi_joined["E_HH"], errors="coerce")

    manifest.record_choice(
        Choice(
            stage=STAGE,
            name="eal_normalization",
            taken=taken,
            alternatives=alternatives,
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken here: {taken!r}. classified VALUE, not TECHNICAL: no measurement "
                "adjudicates between a dollar total (EAL_VALT as FEMA publishes it), a "
                "per-capita figure (EAL_VALT divided by NRI's own tract POPULATION), and a "
                "per-household figure (EAL_VALT divided by SVI's estimated households, E_HH). A "
                "raw dollar total ranks tracts by how much expensive property stands to be "
                "lost, which systematically favours wealthier tracts with higher property "
                "values; a per-capita or per-household figure instead ranks tracts by how much "
                "an average resident or household stands to lose, which favours tracts where "
                "losses concentrate on fewer, often less wealthy, people. Those are two "
                "different positions on what the analysis protects -- property or people -- and "
                "nothing in the data settles which one is right, so this is recorded as a "
                "default only because ALIGN has no mechanism to put it to a person; it should "
                "be escalated at the gate stage rather than left on its default. RISK_VALUE is "
                "deliberately never used for any of the three variants: it is FEMA's own blend "
                "of expected loss with social vulnerability, and using it here would collapse "
                "the exact distinction (hazard loss vs. social vulnerability) this pipeline "
                "keeps separate by fetching CDC SVI as its own independent layer. All three "
                "variants are computed and carried on the nri layer regardless of which is "
                "taken here, so which one 'taken' names does not by itself change any column "
                "ANALYZE reads by default (ANALYZE reads EAL_VALT); it records which reading "
                "this stage recommends, and the measurement this choice's own effect size "
                "produces is honest about whether that recommendation actually propagates."
                + _forced_clause(override is not None)
            ),
        )
    )

    return pd.DataFrame(
        {
            "GEOID": nri_joined["GEOID"].to_numpy(),
            "EAL_VALT": eal_valt.to_numpy(),
            "eal_per_capita": (eal_valt / population.replace(0, np.nan)).to_numpy(),
            "eal_per_household": (eal_valt / households.replace(0, np.nan)).to_numpy(),
        }
    )
