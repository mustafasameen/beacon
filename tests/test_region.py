"""Tests for region resolution in ``beacon.stages.s04_align``: resolving ``frame.region`` to FIPS
identifiers and, when one is known, an analysis CRS.

:data:`s04_align.REGIONS` is checked first and matched verbatim; those tests are offline, exactly
as before this stage resolved any county beyond the two seeded there. Any other county resolves
live via pygris against the Census Bureau's own state and county boundary tables, so those tests
need the network and are marked ``@pytest.mark.network``, skipped by default; set
``BEACON_RUN_NETWORK_TESTS=1`` to run them, matching the convention at the top of
``tests/test_align.py`` and ``tests/test_paging.py``. The parsing helper (``_split_region_text``),
the in-process cache, and ``_resolve_state_fips``/``_resolve_county_fips`` themselves (by patching
``_pygris_table`` to return a small synthetic table shaped like pygris's own, rather than a live
one) are pure, state-only, or independent of the network and are tested offline even though
:func:`s04_align._resolve_region_live`'s own top-level call to them is not.

Kept separate from ``tests/test_align.py`` on purpose, per this task's own instructions, so the
existing suite -- which exercises ``_align`` / ``_record_analysis_crs_choice`` against their
Harris-County defaults -- is not touched by this file at all.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from beacon.manifest import ChoiceKind, Manifest
from beacon.stages import s04_align

RUN_NETWORK_TESTS = os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1"


def _skip_unless_network_enabled() -> None:
    if not RUN_NETWORK_TESTS:
        pytest.skip("network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run")


# -- resolving a seeded region returns its own FIPS and CRS, offline, exactly as before ----------


def test_harris_county_resolves_to_its_own_fips_and_crs() -> None:
    region = s04_align._resolve_region("Harris County, TX")
    assert region.state_fips == "48"
    assert region.county_fips == "201"
    assert region.geoid_prefix == "48201"
    assert region.analysis_epsg == 2278


def test_miami_dade_county_resolves_to_its_own_fips_and_crs() -> None:
    region = s04_align._resolve_region("Miami-Dade County, FL")
    assert region.state_fips == "12"
    assert region.county_fips == "086"
    assert region.geoid_prefix == "12086"
    assert region.analysis_epsg == 2236


def test_every_seeded_region_is_reachable_by_its_own_name() -> None:
    """Every entry in the registry resolves to itself by name, so the registry cannot silently
    carry a region filed under a key that does not match its own ``name`` field -- a mismatch
    that would make ``REGIONS[key].name`` disagree with ``key`` and confuse any rationale text
    or error message built from one but not the other."""
    assert set(s04_align.REGIONS) == {"Harris County, TX", "Miami-Dade County, FL"}
    for name, region in s04_align.REGIONS.items():
        assert region.name == name
        assert s04_align._resolve_region(name) is region


# -- malformed or blank input raises before any network access -----------------------------------


def test_empty_or_blank_region_string_also_raises() -> None:
    with pytest.raises(ValueError):
        s04_align._resolve_region("")


def test_split_region_text_splits_on_the_last_comma() -> None:
    assert s04_align._split_region_text("Harris County, TX") == ("Harris County", "TX")


def test_split_region_text_requires_a_comma() -> None:
    with pytest.raises(ValueError, match="County Name, State"):
        s04_align._split_region_text("Nassau County")


def test_split_region_text_rejects_a_blank_county_or_state_part() -> None:
    with pytest.raises(ValueError):
        s04_align._split_region_text("Harris County,")
    with pytest.raises(ValueError):
        s04_align._split_region_text(", TX")


# -- _resolve_county_fips against a synthetic table, offline: no network, but the real matching --
# -- logic (prefix match on NAMELSAD, exact-match preference, ambiguity) runs unmocked -----------


def _synthetic_counties(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """A table shaped like :func:`s04_align._pygris_table`'s ``"counties"`` result:
    STATEFP/COUNTYFP/NAMELSAD are the only columns :func:`s04_align._resolve_county_fips` reads."""
    statefps, countyfps, namelsads = zip(*rows)
    return pd.DataFrame({"STATEFP": statefps, "COUNTYFP": countyfps, "NAMELSAD": namelsads})


def test_county_name_with_an_apostrophe_matches_via_pandas_offline() -> None:
    """Prince George's County, MD is a real US county whose name contains a single quote. A
    plain pandas string comparison (see ``s04_align._resolve_county_fips``) handles it natively
    -- there is no ArcGIS REST ``where`` clause to escape into any more -- checked here directly
    against a synthetic table shaped like pygris's own, offline. Replaces this file's old
    ``test_sql_escape_doubles_single_quotes``, which tested an escaping helper this task deleted
    because nothing builds a ``where`` clause for it to protect any more."""
    counties = _synthetic_counties(
        [("24", "033", "Prince George's County"), ("24", "031", "Prince William County")]
    )
    with patch("beacon.stages.s04_align._pygris_table", return_value=counties):
        county_fips, name = s04_align._resolve_county_fips(
            "Prince George's County", "24", "Maryland"
        )
    assert county_fips == "033"
    assert name == "Prince George's County"


def test_harris_bare_is_ambiguous_with_harrison_offline() -> None:
    """"Harris" without its "County" suffix prefix-matches both Harris County and Harrison
    County and is an exact match to neither, so this must raise naming both rather than
    silently picking one. Offline counterpart to the live
    ``test_ambiguous_county_name_raises_naming_every_candidate_found`` below, which exercises
    the identical matching logic in ``_resolve_county_fips`` against a synthetic table instead
    of a live one."""
    counties = _synthetic_counties([("48", "201", "Harris County"), ("48", "203", "Harrison County")])
    with patch("beacon.stages.s04_align._pygris_table", return_value=counties):
        with pytest.raises(ValueError) as excinfo:
            s04_align._resolve_county_fips("Harris", "48", "Texas")
    message = str(excinfo.value)
    assert "ambiguous" in message
    assert "Harris County" in message
    assert "Harrison County" in message


def test_harris_county_fully_named_does_not_match_harrison_offline() -> None:
    """The correctly suffixed form ("Harris County") is an exact match to exactly one row, even
    though it is also a string-prefix of a genuinely different county's NAMELSAD ("Harrison
    County" starts with "Harris" but not with "Harris County")."""
    counties = _synthetic_counties([("48", "201", "Harris County"), ("48", "203", "Harrison County")])
    with patch("beacon.stages.s04_align._pygris_table", return_value=counties):
        county_fips, name = s04_align._resolve_county_fips("Harris County", "48", "Texas")
    assert county_fips == "201"
    assert name == "Harris County"


# -- the in-process cache: a hit never re-resolves live, offline and deterministic ---------------


def test_live_region_cache_hit_never_calls_pygris() -> None:
    """Pre-populates the cache directly, so this checks the cache-hit branch of
    ``_resolve_region_live`` in isolation: it must return the cached ``Region`` without calling
    the pygris-backed lookup at all, which is the entire point of caching this lookup (see the
    module docstring's "Which county" section) rather than merely happening to be fast."""
    cached = s04_align.Region(
        name="Test County, TS", state_fips="99", county_fips="999", analysis_epsg=None
    )
    key = "Test County, TS (cache test)"
    s04_align._LIVE_REGION_CACHE[key] = cached
    try:
        with patch("beacon.stages.s04_align._pygris_table") as spy:
            result = s04_align._resolve_region_live(key)
        assert result is cached
        spy.assert_not_called()
    finally:
        del s04_align._LIVE_REGION_CACHE[key]


def test_resolve_region_never_populates_the_live_cache_for_a_seeded_region() -> None:
    """The two seeded counties are a plain dict lookup with nothing to cache; resolving one must
    not leave an entry in the live-lookup cache, which exists only for counties pygris itself
    has to be asked about."""
    s04_align._resolve_region("Harris County, TX")
    assert "Harris County, TX" not in s04_align._LIVE_REGION_CACHE


# -- live resolution of counties not seeded in REGIONS --------------------------------------------


@pytest.mark.network
def test_travis_county_tx_resolves_live() -> None:
    _skip_unless_network_enabled()
    region = s04_align._resolve_region("Travis County, TX")
    assert region.state_fips == "48"
    assert region.county_fips == "453"
    assert region.geoid_prefix == "48453"
    assert region.analysis_epsg is None


@pytest.mark.network
def test_orleans_parish_louisiana_resolves_live() -> None:
    """Louisiana calls its county-equivalents "parishes"; the Census Bureau's own NAMELSAD field
    says so, and this must resolve on that spelling rather than assuming every county-equivalent
    is literally named "County"."""
    _skip_unless_network_enabled()
    region = s04_align._resolve_region("Orleans Parish, Louisiana")
    assert region.state_fips == "22"
    assert region.county_fips == "071"
    assert region.analysis_epsg is None
    assert "Orleans Parish" in region.name


@pytest.mark.network
def test_a_previously_unseeded_but_real_county_resolves_live_instead_of_raising() -> None:
    """Before this stage supported any county but the two seeded ones, this exact region string
    was used to test that an unrecognised region raises (see git history / the task this test
    file was rewritten for). Lee County, FL is a real county the Census Bureau knows; the whole
    point of this task's generalisation is that it now resolves instead of raising."""
    _skip_unless_network_enabled()
    region = s04_align._resolve_region("Lee County, FL")
    assert region.state_fips == "12"
    assert region.county_fips == "071"


@pytest.mark.network
def test_a_live_resolved_county_does_not_get_a_seeded_states_crs() -> None:
    """A county this stage has not been hand-seeded with a state plane zone for must never
    silently reuse Harris or Miami-Dade's -- an analysis run in the wrong projected frame
    produces plausible-looking numbers, which is the exact failure this stage exists to catch
    (see the module docstring). The only correct behaviour is ``analysis_epsg=None``, resolved
    later by :func:`s04_align._record_analysis_crs_choice` from the tract layer's own extent."""
    _skip_unless_network_enabled()
    region = s04_align._resolve_region("Nassau County, NY")
    assert region.analysis_epsg is None
    assert region.analysis_epsg not in (2278, 2236)


@pytest.mark.network
def test_county_name_with_an_apostrophe_resolves_live() -> None:
    """Prince George's County, MD is a real US county whose name contains a single quote, which
    a plain pandas string comparison (see ``s04_align._resolve_county_fips``) handles natively,
    unlike the ArcGIS REST ``where`` clause this lookup used to be embedded in."""
    _skip_unless_network_enabled()
    region = s04_align._resolve_region("Prince George's County, Maryland")
    assert region.state_fips == "24"
    assert region.county_fips == "033"


@pytest.mark.network
def test_ambiguous_county_name_raises_naming_every_candidate_found() -> None:
    """"Harris" without its "County" suffix prefix-matches both Harris County and Harrison
    County in Texas, and is an exact match to neither, so this must raise naming both rather
    than silently picking one."""
    _skip_unless_network_enabled()
    with pytest.raises(ValueError) as excinfo:
        s04_align._resolve_region("Harris, TX")
    message = str(excinfo.value)
    assert "ambiguous" in message
    assert "Harris County" in message
    assert "Harrison County" in message


@pytest.mark.network
def test_unresolvable_county_name_raises() -> None:
    _skip_unless_network_enabled()
    with pytest.raises(ValueError, match="Zzznonexistent"):
        s04_align._resolve_region("Zzznonexistent County, TX")


@pytest.mark.network
def test_unresolvable_state_raises() -> None:
    _skip_unless_network_enabled()
    with pytest.raises(ValueError, match="ZZ"):
        s04_align._resolve_region("Lee County, ZZ")


# -- the analysis-CRS choice is recomputed for whichever region is resolved ----------------------


def _tracts_near(lon0: float, lat0: float) -> gpd.GeoDataFrame:
    """A minimal single-cell tract frame near ``(lon0, lat0)``, enough to exercise
    ``estimate_utm_crs`` realistically without needing a live fetch."""
    return gpd.GeoDataFrame(
        [{"GEOID": "00000000000", "geometry": box(lon0, lat0, lon0 + 0.01, lat0 + 0.01)}],
        crs="EPSG:4326",
    )


def test_crs_choice_for_harris_county_takes_its_own_state_plane_and_names_it() -> None:
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-95.40, 29.70)  # Houston, TX
    region = s04_align._resolve_region("Harris County, TX")

    taken = s04_align._record_analysis_crs_choice(tracts, manifest, region)
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")

    assert taken == 2278
    assert choice.taken == 2278
    assert choice.kind is ChoiceKind.TECHNICAL
    assert 2278 not in choice.alternatives
    assert len(choice.alternatives) == 2
    assert "Harris County, TX" in choice.rationale


def test_crs_choice_for_miami_dade_takes_its_own_state_plane_and_names_it() -> None:
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-80.30, 25.70)  # Miami, FL
    region = s04_align._resolve_region("Miami-Dade County, FL")

    taken = s04_align._record_analysis_crs_choice(tracts, manifest, region)
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")

    assert taken == 2236
    assert choice.taken == 2236
    assert 2236 not in choice.alternatives
    assert len(choice.alternatives) == 2
    assert "Miami-Dade County, FL" in choice.rationale
    # The rationale must name the region actually resolved, not a copy-pasted mention of the
    # other seeded county left over from reusing Harris County's rationale text.
    assert "Harris County, TX" not in choice.rationale


def test_crs_choice_alternatives_differ_between_the_two_regions() -> None:
    """The UTM alternative is estimated from the tract layer's own extent (see
    ``_record_analysis_crs_choice``), so two regions in different parts of the country must not
    end up with the same UTM zone -- or the same state-plane EPSG -- recorded against them."""
    manifest = Manifest(prompt="test_region synthetic run")

    harris_region = s04_align._resolve_region("Harris County, TX")
    s04_align._record_analysis_crs_choice(_tracts_near(-95.40, 29.70), manifest, harris_region)
    harris_choice = next(c for c in manifest.choices if c.name == "analysis_crs")

    miami_region = s04_align._resolve_region("Miami-Dade County, FL")
    s04_align._record_analysis_crs_choice(_tracts_near(-80.30, 25.70), manifest, miami_region)
    miami_choice = next(
        c for c in manifest.choices if c.name == "analysis_crs" and c is not harris_choice
    )

    assert harris_choice.taken != miami_choice.taken
    assert set(harris_choice.alternatives) != set(miami_choice.alternatives)
    # The nationwide equal-area alternative is the one thing that should NOT vary by region.
    assert s04_align._EQUAL_AREA_ALTERNATIVE_EPSG in harris_choice.alternatives
    assert s04_align._EQUAL_AREA_ALTERNATIVE_EPSG in miami_choice.alternatives


def test_default_region_used_by_align_and_crs_choice_is_harris_county() -> None:
    """``_align`` and ``_record_analysis_crs_choice`` are called without a ``region`` argument
    throughout ``tests/test_align.py``, which predates this registry; both must keep defaulting
    to Harris County so that suite keeps passing unchanged."""
    assert s04_align._DEFAULT_REGION.name == "Harris County, TX"
    assert s04_align.ANALYSIS_EPSG == s04_align._DEFAULT_REGION.analysis_epsg == 2278


# -- the analysis-CRS choice for a county with no known state plane zone: estimated, not looked up


def _unseeded_region(name: str, state_fips: str, county_fips: str) -> s04_align.Region:
    """A ``Region`` shaped exactly as :func:`s04_align._resolve_region_live` would build one,
    without needing a live pygris call: ``analysis_epsg=None`` is the only fact that matters
    to :func:`s04_align._record_analysis_crs_choice`, and it is cheap to construct directly."""
    return s04_align.Region(
        name=name, state_fips=state_fips, county_fips=county_fips, analysis_epsg=None
    )


def test_crs_choice_for_an_unseeded_county_takes_the_estimated_utm_zone() -> None:
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-97.75, 30.25)  # Austin, TX (Travis County)
    region = _unseeded_region("Travis County, TX", "48", "453")

    taken = s04_align._record_analysis_crs_choice(tracts, manifest, region)
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")

    assert taken == tracts.estimate_utm_crs().to_epsg()
    assert choice.taken == taken
    assert choice.kind is ChoiceKind.TECHNICAL


def test_crs_choice_for_an_unseeded_county_has_only_the_equal_area_alternative() -> None:
    """No state plane zone is known for a county resolved live, so unlike Harris or Miami-Dade
    (each with two alternatives -- the estimated UTM zone and the equal-area CRS), only the
    equal-area CRS remains as an alternative once the estimated UTM zone is taken."""
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-97.75, 30.25)
    region = _unseeded_region("Travis County, TX", "48", "453")

    s04_align._record_analysis_crs_choice(tracts, manifest, region)
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")

    assert choice.alternatives == [s04_align._EQUAL_AREA_ALTERNATIVE_EPSG]


def test_crs_choice_rationale_says_estimated_rather_than_looked_up() -> None:
    """The task this rewrite implements is explicit about this: the rationale must say the zone
    was estimated, not looked up, so a reader cannot mistake it for a state plane zone the way
    Harris and Miami-Dade's actually are."""
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-97.75, 30.25)
    region = _unseeded_region("Travis County, TX", "48", "453")

    s04_align._record_analysis_crs_choice(tracts, manifest, region)
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")

    assert "ESTIMATED" in choice.rationale
    assert "state plane" in choice.rationale
    assert "Travis County, TX" in choice.rationale


def test_crs_choice_override_for_an_unseeded_county_rejects_a_state_plane_epsg() -> None:
    """Harris County's own state plane zone (2278) is not a candidate for a county with no known
    state plane zone, so forcing it through ``override`` must raise rather than silently letting
    a sensitivity run apply the wrong county's projection."""
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-97.75, 30.25)
    region = _unseeded_region("Travis County, TX", "48", "453")

    with pytest.raises(ValueError, match="2278"):
        s04_align._record_analysis_crs_choice(tracts, manifest, region, override=2278)


def test_crs_choice_override_for_an_unseeded_county_accepts_the_equal_area_epsg() -> None:
    manifest = Manifest(prompt="test_region synthetic run")
    tracts = _tracts_near(-97.75, 30.25)
    region = _unseeded_region("Travis County, TX", "48", "453")

    taken = s04_align._record_analysis_crs_choice(
        tracts, manifest, region, override=s04_align._EQUAL_AREA_ALTERNATIVE_EPSG
    )
    assert taken == s04_align._EQUAL_AREA_ALTERNATIVE_EPSG
    choice = next(c for c in manifest.choices if c.name == "analysis_crs")
    assert "forced" in choice.rationale.lower()
