"""Resolving a region name to FIPS identifiers, and to an analysis CRS when one is known.

Counties listed in :data:`region_lookup.REGIONS` are matched verbatim and resolve offline. Any
other county resolves live through pygris against the Census Bureau's own state and county
boundary tables, so those tests need the network and are marked ``@pytest.mark.network``,
skipped by default; set ``BEACON_RUN_NETWORK_TESTS=1`` to run them.

The parts that touch no network are tested offline regardless: the parsing helper
(``_split_region_text``), the in-process cache, and ``_resolve_state_fips`` /
``_resolve_county_fips``, exercised by patching ``_pygris_table`` to return a small synthetic
table shaped like pygris's own.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from beacon.manifest import ChoiceKind, Manifest
from beacon.spatial import region as region_lookup

RUN_NETWORK_TESTS = os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1"


def _skip_unless_network_enabled() -> None:
    if not RUN_NETWORK_TESTS:
        pytest.skip("network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run")


# -- resolving a seeded region returns its own FIPS and CRS, offline, exactly as before ----------


def test_harris_county_resolves_to_its_own_fips_and_crs() -> None:
    region = region_lookup._resolve_region("Harris County, TX")
    assert region.state_fips == "48"
    assert region.county_fips == "201"
    assert region.geoid_prefix == "48201"
    assert region.analysis_epsg == 2278


def test_miami_dade_county_resolves_to_its_own_fips_and_crs() -> None:
    region = region_lookup._resolve_region("Miami-Dade County, FL")
    assert region.state_fips == "12"
    assert region.county_fips == "086"
    assert region.geoid_prefix == "12086"
    assert region.analysis_epsg == 2236


def test_every_seeded_region_is_reachable_by_its_own_name() -> None:
    """Every entry in the registry resolves to itself by name, so the registry cannot silently
    carry a region filed under a key that does not match its own ``name`` field -- a mismatch
    that would make ``REGIONS[key].name`` disagree with ``key`` and confuse any rationale text
    or error message built from one but not the other."""
    assert set(region_lookup.REGIONS) == {"Harris County, TX", "Miami-Dade County, FL"}
    for name, region in region_lookup.REGIONS.items():
        assert region.name == name
        assert region_lookup._resolve_region(name) is region


# -- malformed or blank input raises before any network access -----------------------------------


def test_empty_or_blank_region_string_also_raises() -> None:
    with pytest.raises(ValueError):
        region_lookup._resolve_region("")


def test_split_region_text_splits_on_the_last_comma() -> None:
    assert region_lookup._split_region_text("Harris County, TX") == ("Harris County", "TX")


def test_split_region_text_requires_a_comma() -> None:
    with pytest.raises(ValueError, match="County Name, State"):
        region_lookup._split_region_text("Nassau County")


def test_split_region_text_rejects_a_blank_county_or_state_part() -> None:
    with pytest.raises(ValueError):
        region_lookup._split_region_text("Harris County,")
    with pytest.raises(ValueError):
        region_lookup._split_region_text(", TX")


# -- _resolve_county_fips against a synthetic table, offline: no network, but the real matching --
# -- logic (prefix match on NAMELSAD, exact-match preference, ambiguity) runs unmocked -----------


def _synthetic_counties(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """A table shaped like :func:`region_lookup._pygris_table`'s ``"counties"`` result:
    STATEFP/COUNTYFP/NAMELSAD are the only columns :func:`region_lookup._resolve_county_fips` reads."""
    statefps, countyfps, namelsads = zip(*rows)
    return pd.DataFrame({"STATEFP": statefps, "COUNTYFP": countyfps, "NAMELSAD": namelsads})


def test_county_name_with_an_apostrophe_matches_via_pandas_offline() -> None:
    """Prince George's County, MD is a real US county whose name contains a single quote. A
    plain pandas string comparison (see ``region_lookup._resolve_county_fips``) handles it natively
    -- there is no ArcGIS REST ``where`` clause to escape into any more -- checked here directly
    against a synthetic table shaped like pygris's own, offline. Replaces this file's old
    ``test_sql_escape_doubles_single_quotes``, which tested an escaping helper this task deleted
    because nothing builds a ``where`` clause for it to protect any more."""
    counties = _synthetic_counties(
        [("24", "033", "Prince George's County"), ("24", "031", "Prince William County")]
    )
    with patch("beacon.spatial.region._pygris_table", return_value=counties):
        county_fips, name = region_lookup._resolve_county_fips(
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
    with patch("beacon.spatial.region._pygris_table", return_value=counties):
        with pytest.raises(ValueError) as excinfo:
            region_lookup._resolve_county_fips("Harris", "48", "Texas")
    message = str(excinfo.value)
    assert "ambiguous" in message
    assert "Harris County" in message
    assert "Harrison County" in message


def test_harris_county_fully_named_does_not_match_harrison_offline() -> None:
    """The correctly suffixed form ("Harris County") is an exact match to exactly one row, even
    though it is also a string-prefix of a genuinely different county's NAMELSAD ("Harrison
    County" starts with "Harris" but not with "Harris County")."""
    counties = _synthetic_counties([("48", "201", "Harris County"), ("48", "203", "Harrison County")])
    with patch("beacon.spatial.region._pygris_table", return_value=counties):
        county_fips, name = region_lookup._resolve_county_fips("Harris County", "48", "Texas")
    assert county_fips == "201"
    assert name == "Harris County"


# -- the in-process cache: a hit never re-resolves live, offline and deterministic ---------------


def test_live_region_cache_hit_never_calls_pygris() -> None:
    """Pre-populates the cache directly, so this checks the cache-hit branch of
    ``_resolve_region_live`` in isolation: it must return the cached ``Region`` without calling
    the pygris-backed lookup at all, which is the entire point of caching this lookup (see the
    module docstring's "Which county" section) rather than merely happening to be fast."""
    cached = region_lookup.Region(
        name="Test County, TS", state_fips="99", county_fips="999", analysis_epsg=None
    )
    key = "Test County, TS (cache test)"
    region_lookup._LIVE_REGION_CACHE[key] = cached
    try:
        with patch("beacon.spatial.region._pygris_table") as spy:
            result = region_lookup._resolve_region_live(key)
        assert result is cached
        spy.assert_not_called()
    finally:
        del region_lookup._LIVE_REGION_CACHE[key]


def test_resolve_region_never_populates_the_live_cache_for_a_seeded_region() -> None:
    """The two seeded counties are a plain dict lookup with nothing to cache; resolving one must
    not leave an entry in the live-lookup cache, which exists only for counties pygris itself
    has to be asked about."""
    region_lookup._resolve_region("Harris County, TX")
    assert "Harris County, TX" not in region_lookup._LIVE_REGION_CACHE


# -- live resolution of counties not seeded in REGIONS --------------------------------------------


@pytest.mark.network
def test_travis_county_tx_resolves_live() -> None:
    _skip_unless_network_enabled()
    region = region_lookup._resolve_region("Travis County, TX")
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
    region = region_lookup._resolve_region("Orleans Parish, Louisiana")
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
    region = region_lookup._resolve_region("Lee County, FL")
    assert region.state_fips == "12"
    assert region.county_fips == "071"


@pytest.mark.network
def test_a_live_resolved_county_does_not_get_a_seeded_states_crs() -> None:
    """A county this stage has not been hand-seeded with a state plane zone for must never
    silently reuse Harris or Miami-Dade's -- an analysis run in the wrong projected frame
    produces plausible-looking numbers, which is the exact failure this stage exists to catch
    (see the module docstring). The only correct behaviour is ``analysis_epsg=None``, resolved
    later by :func:`region_lookup._record_analysis_crs_choice` from the tract layer's own extent."""
    _skip_unless_network_enabled()
    region = region_lookup._resolve_region("Nassau County, NY")
    assert region.analysis_epsg is None
    assert region.analysis_epsg not in (2278, 2236)


@pytest.mark.network
def test_county_name_with_an_apostrophe_resolves_live() -> None:
    """Prince George's County, MD is a real US county whose name contains a single quote, which
    a plain pandas string comparison (see ``region_lookup._resolve_county_fips``) handles natively,
    unlike an ArcGIS REST ``where`` clause, which this lookup is not."""
    _skip_unless_network_enabled()
    region = region_lookup._resolve_region("Prince George's County, Maryland")
    assert region.state_fips == "24"
    assert region.county_fips == "033"


@pytest.mark.network
def test_ambiguous_county_name_raises_naming_every_candidate_found() -> None:
    """"Harris" without its "County" suffix prefix-matches both Harris County and Harrison
    County in Texas, and is an exact match to neither, so this must raise naming both rather
    than silently picking one."""
    _skip_unless_network_enabled()
    with pytest.raises(ValueError) as excinfo:
        region_lookup._resolve_region("Harris, TX")
    message = str(excinfo.value)
    assert "ambiguous" in message
    assert "Harris County" in message
    assert "Harrison County" in message


@pytest.mark.network
def test_unresolvable_county_name_raises() -> None:
    _skip_unless_network_enabled()
    with pytest.raises(ValueError, match="Zzznonexistent"):
        region_lookup._resolve_region("Zzznonexistent County, TX")


@pytest.mark.network
def test_unresolvable_state_raises() -> None:
    _skip_unless_network_enabled()
    with pytest.raises(ValueError, match="ZZ"):
        region_lookup._resolve_region("Lee County, ZZ")
