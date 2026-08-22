"""Turn a region name a person typed into the identifiers a fetch can use.

Every request names a place in words -- "Miami-Dade County, FL", "harris county texas" -- and
nothing downstream can use words. Boundary and attribute tables are addressed by state and
county FIPS code, and any measurement in metres or square kilometres needs a projected CRS
chosen for that particular county. This module is the one place that conversion happens.

**Resolution is live and exact, never fuzzy.** A county is confirmed against the Census Bureau's
own boundary tables through pygris, so any US county resolves without a lookup table maintained
here. A name that matches nothing, or matches more than one place, raises and says what was
tried and what was found -- it never picks the first candidate and continues. A wrong county
resolved silently produces an answer that is wrong everywhere and looks right, which is the
failure this refusal exists to prevent.

**A handful of counties carry a hand-picked projected CRS** in :data:`REGIONS`. That is a
shortcut for places already worked in, not a limit on where the analysis runs: a county resolved
live carries no state plane zone, and one is estimated from its own tract geometry instead.

Resolution is cached in-process by the exact text given, because a single run resolves the same
region several times -- to decide what to fetch, to measure, and again on every replay of the
analysis under a different assumption -- and each miss is a network round trip.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import pygris


@dataclass(frozen=True)
class Region:
    """One county, resolved: its FIPS identifiers and, when there is one on hand, the projected
    CRS its analysis should run in.

    A plain region name is not enough to fetch or measure anything -- boundary and attribute
    tables are addressed by FIPS code, and
    reducing geometry to an area or a distance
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
    #: The region's own state plane zone, when there is one on hand -- currently only for
    #: the two counties seeded in :data:`REGIONS`. ``None`` for a county resolved live via
    #: pygris, which carries no such lookup; its analysis CRS is instead estimated from the
    #: tract layer's own extent, which is why the reasoning for taking one candidate CRS over
    #: another belongs with the code that estimates it rather than here.
    analysis_epsg: int | None

    @property
    def geoid_prefix(self) -> str:
        """The 5-digit STATE+COUNTY FIPS prefix every tract GEOID in this county begins with."""
        return self.state_fips + self.county_fips


#: Counties with a hand-picked state plane zone on record. This table is a shortcut, not a
#: limit: any US county resolves live through :func:`_resolve_region_live`, and an entry here
#: only means the projected CRS was chosen by hand rather than estimated. See
#: :func:`_resolve_region`.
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


def _resolve_region(region: str) -> Region:
    """Resolve a region name to the FIPS identifiers a fetch needs, and an analysis CRS
    when one is already known, or raise.

    :data:`REGIONS` is checked first and matched verbatim, so a county with a hand-picked,
    locally conventional state plane zone on record keeps it. This function derives no such zone
    for any other county; one is estimated later from the tract layer's own extent. Any other
    non-empty region
    resolves live via pygris (see :func:`_resolve_region_live`); an empty or blank region raises
    immediately, before any network access is attempted, since there is nothing to look up.
    """
    resolved = REGIONS.get(region)
    if resolved is not None:
        return resolved
    if not region or not region.strip():
        raise ValueError(
            f"{region!r} is not a region that could be resolved. A region must be "
            "non-empty 'County Name, State' text (for example 'Harris County, TX')."
        )
    return _resolve_region_live(region)


def resolve_region(text: str) -> Region:
    """The public entry point for resolving free-text region strings, wrapped by
    :func:`beacon.agent.tools.make_resolve_region_tool` as the ``resolve_region`` tool the agent
    must call before it may name a region.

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


#: In-process cache from an exact ``region`` string to its live-resolved :class:`Region`. One
#: run resolves the same region repeatedly -- once to decide what to fetch, again to measure,
#: and again on every replay of the analysis under a different assumption -- and each resolution
#: is a network round trip. Only populated by a successful live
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
                f"fetching the Census Bureau's {kind} boundary table via pygris "
                f"failed: {exc}. There is no fallback for a county that cannot be confirmed "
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
            f"{region!r} is not in 'County Name, State' form (for example 'Harris "
            "County, TX'), so it cannot be resolved against the Census Bureau's own county "
            "boundary table."
        )
    county_part, _, state_part = region.rpartition(",")
    county_part, state_part = county_part.strip(), state_part.strip()
    if not county_part or not state_part:
        raise ValueError(
            f"{region!r} is missing a county name or a state after the comma; expected "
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
            f"{state_text!r} does not match any US state or territory in the Census "
            "Bureau's own state boundary table. Check spelling, or use the two-letter postal "
            "abbreviation."
        )
    names = ", ".join(sorted(matches["NAME"]))
    raise ValueError(
        f"{state_text!r} matches more than one state in the Census Bureau's state "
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
            f"{county_text!r} does not match any county, parish, or borough in "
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
        f"{county_text!r} in {state_name} is ambiguous: it matches more than one "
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
    repeated call passes: the same region text, resolved once to decide what to fetch, again to
    measure, and again on every replay of the analysis -- so normalising case or whitespace for
    the cache key is not needed to make the caching effective.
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
