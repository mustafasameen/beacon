"""Tests for the concrete data-source modules under ``beacon.sources``.

Two kinds of test live in this file. The registry-contract tests run with no network access and
check the static contract every registered source must satisfy regardless of whether any
third-party endpoint is reachable right now: a usable name and description, a ``build_request``
that returns a well-formed ``(url, params)`` pair for its own representative ``probe_params``,
and no name collisions across the registry. The live tests, marked ``@pytest.mark.network``,
actually call the third-party endpoints and are skipped by default, because a normal test run
should not fail just because a government website is slow or briefly down. Set
``BEACON_RUN_NETWORK_TESTS=1`` to run them.

Every registered source declares its own ``probe_params``: a small class attribute holding the
cheapest keyword arguments that still produce a real, representative call, with a comment
explaining why that particular call is safe and cheap. Both kinds of test below use it, so there
is exactly one place, next to each source's own code, that says what "a reasonable call to this
source" looks like.
"""

from __future__ import annotations

import inspect
import os
import re

import pytest

import beacon.sources  # noqa: F401  (side effect: importing this registers every source below)
from beacon.agent.tools import make_describe_source_tool
from beacon.manifest import Manifest
from beacon.sources.base import ArcGISFeatureSource
from beacon.sources.registry import get, registered

RUN_NETWORK_TESTS = os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1"

#: Snapshotted at import time, before the autouse dummy-key fixture below ever runs, so the live
#: ACS tests can tell a real credential apart from the fixture's placeholder. Reading
#: ``os.environ`` directly inside a test would not work: by the time it runs, the fixture has
#: already set a syntactically-present-but-fake value for every test in this module.
_REAL_CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY")


@pytest.fixture(autouse=True)
def _dummy_census_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``AmericanCommunitySurvey`` construct in tests that never touch the network.

    Its ``__init__`` deliberately raises if ``CENSUS_API_KEY`` is unset, by design (see its
    docstring), so any registry-contract test that instantiates every registered source needs a
    key-shaped string present, not a real key: ``build_request`` only checks that the key exists,
    it never authenticates one.
    """
    monkeypatch.setenv("CENSUS_API_KEY", "test-key-not-a-real-credential")


# -- registry contract, no network -------------------------------------------------------------


def test_at_least_one_source_is_registered() -> None:
    assert len(registered()) >= 9


def test_every_source_has_a_name_and_description() -> None:
    for name, cls in registered().items():
        assert isinstance(cls.name, str) and cls.name, f"{cls!r} has an empty name"
        assert isinstance(cls.description, str) and cls.description, (
            f"{name!r} has an empty description"
        )


def test_registry_keys_match_the_class_name_attribute() -> None:
    """The dict key a source is filed under should be exactly its own ``name`` attribute.

    A source registered under one string but reporting a different one in ``name`` would let a
    manifest record an attempt under a name nobody could look up again with ``get()``.
    """
    for key, cls in registered().items():
        assert key == cls.name, f"registered under {key!r} but cls.name is {cls.name!r}"


def test_no_duplicate_names() -> None:
    names = [cls.name for cls in registered().values()]
    assert len(names) == len(set(names)), f"duplicate source names: {names}"


def test_get_returns_the_same_class_as_registered() -> None:
    for name, cls in registered().items():
        assert get(name) is cls


def test_every_source_declares_probe_params() -> None:
    """Every source must say what a cheap, representative call to it looks like.

    ``probe_params`` is not part of the abstract ``Source`` contract, but every concrete source
    in this package defines it, and the live tests below depend on that being true for every
    registered class, not just the ones a test author remembered to wire up by hand.
    """
    for name, cls in registered().items():
        assert isinstance(getattr(cls, "probe_params", None), dict), (
            f"{name}: probe_params is missing or not a dict"
        )


def test_build_request_returns_a_well_formed_pair() -> None:
    for name, cls in registered().items():
        source = cls()
        url, query = source.build_request(**cls.probe_params)

        assert isinstance(url, str) and url.startswith("https://"), (
            f"{name}: build_request returned a non-https url {url!r}"
        )
        assert isinstance(query, dict), f"{name}: build_request params is a {type(query)}, not dict"


def test_arcgis_sources_default_to_geojson_in_epsg_4326() -> None:
    """The four ArcGIS-backed sources inherit their body type and CRS; check they kept it.

    A subclass that accidentally overrides ``expects`` or ``out_epsg`` would silently stop
    getting the base class's validation and reprojection, which is easy to do by copying a
    sibling module and not noticing an inherited class attribute got shadowed.
    """
    arcgis_names = {
        "tigerweb_census_tracts",
        "cdc_svi_tract",
        "fema_nfhl_flood_zones",
        "nifc_wfigs_fire_perimeters",
    }
    for name in arcgis_names:
        cls = registered()[name]
        assert cls.expects == "geojson", f"{name}: expects={cls.expects!r}"
        assert cls.out_epsg == 4326, f"{name}: out_epsg={cls.out_epsg!r}"
        assert cls.service_url, f"{name}: service_url is empty"


def test_arcgis_sources_declare_exactly_what_build_request_reads() -> None:
    """PARAMETERS must name exactly the keys ``build_request`` consults, no more, no fewer.

    This is the fix for the failure a live agent run actually hit: with no ``PARAMETERS``
    declared, ``describe_source`` fell back to introspecting ``fetch``'s signature, and
    ``Source.fetch(self, manifest, **params)`` has exactly one named parameter -- ``manifest``
    -- because ``**params`` is excluded from a signature by construction. Every ArcGIS source
    reported ``manifest`` as its only accepted parameter to an agent trying to learn how to
    filter a county-scale query. Checking the declared set against ``build_request``'s own
    reads (see ``beacon/sources/base.py`` around line 337), rather than trusting the
    declaration blindly, is what would catch it drifting from the method it describes.
    """
    expected = {
        "where",
        "out_fields",
        "return_geometry",
        "bbox",
        "bbox_epsg",
        "offset",
        "page_size",
        "count_only",
        "precision",
        "simplify",
    }
    for name, cls in registered().items():
        if not issubclass(cls, ArcGISFeatureSource):
            continue
        declared = getattr(cls, "PARAMETERS", None)
        assert isinstance(declared, dict) and declared, f"{name}: PARAMETERS missing or empty"
        # A subclass may override build_request and read keys of its own on top of the base
        # set -- fema_critical_facilities reads 'facility' to choose a layer. Those are read
        # from its own override, so derive them rather than widening `expected` by hand.
        own = _params_keys_read(cls.build_request) if "build_request" in cls.__dict__ else set()
        assert set(declared) == expected | own, f"{name}: PARAMETERS declares {sorted(declared)}"
        assert "manifest" not in declared, f"{name}: still reports the manifest positional"


def test_where_parameter_documents_the_national_default_and_county_requirement() -> None:
    """The one parameter description the spec that produced this fix cares about verbatim."""
    where_doc = ArcGISFeatureSource.PARAMETERS["where"]
    assert "ArcGIS" in where_doc and "WHERE" in where_doc
    assert "1=1" in where_doc
    assert "national" in where_doc.lower()
    assert "county" in where_doc.lower()


def test_county_filter_examples_use_each_services_own_field_names() -> None:
    """Each concrete ArcGIS source's example uses that service's own vocabulary, not a shared one.

    These four values are exactly the guesses the real live run tried and failed with, in a
    single county-plus-state form: ``state_fips``/``county_fips`` as separate keys, a nested
    ``manifest`` object, ``county_fips`` alone, and ``state``/``county`` spelled out. None of
    those four match any field any of these services actually expose -- the field names below
    are confirmed against each module's own ``probe_params`` and docstring, not guessed.
    """
    expected = {
        "fema_nri_tract": "STCOFIPS='48201'",
        "cdc_svi_tract": "STCNTY='48201'",
        "tigerweb_census_tracts": "STATE='48' AND COUNTY='201'",
        "nifc_wfigs_fire_perimeters": "attr_POOFips='48201'",
    }
    for name, clause in expected.items():
        cls = registered()[name]
        assert cls.COUNTY_FILTER_EXAMPLE == clause, f"{name}: {cls.COUNTY_FILTER_EXAMPLE!r}"


def test_fema_nfhl_has_no_county_filter_example_and_says_why() -> None:
    """Confirmed live: this layer's fields carry no state or county FIPS code at all.

    Unlike the other four ArcGIS sources, there is no county-shaped field to build a working
    ``where`` clause from, so this one is scoped with ``bbox`` instead; ``COUNTY_FILTER_EXAMPLE``
    must say ``None`` rather than a guessed field name that would fail at the live service.
    """
    cls = registered()["fema_nfhl_flood_zones"]
    assert cls.COUNTY_FILTER_EXAMPLE is None


def test_describe_source_reports_real_parameters_for_fema_nri_tract() -> None:
    """The exact regression from the real run: describe_source used to answer ``['manifest']``.

    A tool call, not a class-attribute check: this goes through ``make_describe_source_tool``
    the way the agent actually calls it, to confirm the fix reaches that far rather than just
    fixing the class the agent never directly asks about.
    """
    tool = make_describe_source_tool()
    result = tool.handler({"name": "fema_nri_tract"})

    assert "where" in result["parameters"]
    assert result["parameters"] != ["manifest"]
    assert "manifest" not in result["parameters"]


def test_describe_source_returns_the_county_filter_example_when_declared() -> None:
    tool = make_describe_source_tool()
    result = tool.handler({"name": "fema_nri_tract"})

    assert result["county_filter_example"] == "STCOFIPS='48201'"


def test_describe_source_omits_the_county_filter_example_when_there_is_none() -> None:
    tool = make_describe_source_tool()
    result = tool.handler({"name": "fema_nfhl_flood_zones"})

    assert "county_filter_example" not in result


# -- PARAMETERS for the five non-ArcGIS sources ------------------------------------------------
#
# The ArcGIS-backed sources share one PARAMETERS dict through ArcGISFeatureSource, checked above.
# These five (census_acs, nhc_active_storms, usgs_3dep_elevation, usgs_3dep_elevation_raster,
# usgs_earthquake_catalog) each declare their own, because each reads a different set of keys out
# of **params. The regex below is how the second half of that claim -- that the declaration
# matches the code, not just a plausible-looking guess -- gets checked without hand-transcribing
# each build_request by eye and hoping nothing was missed: it recovers every key actually read by
# scanning a method's own source text for the three shapes these methods use to read **params:
# ``params.get("key" ...)``, ``params["key"]``, and ``"key" in params`` / ``"key" not in params``.

_PARAMS_GET = re.compile(r"""params\.get\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']""")
_PARAMS_SUBSCRIPT = re.compile(r"""params\[\s*["']([A-Za-z_][A-Za-z0-9_]*)["']\s*\]""")
_PARAMS_IN = re.compile(r"""["']([A-Za-z_][A-Za-z0-9_]*)["']\s+(?:not\s+in|in)\s+params\b""")
_PARAMS_POP = re.compile(r"""params\.pop\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']""")


def _params_keys_read(*methods: object) -> set[str]:
    """Every key the given methods read from **params, recovered from their own source text.

    A text scan rather than an AST walk, deliberately: it only needs to catch the handful of
    shapes these modules actually use, and staying this simple keeps it obvious at a glance that
    nothing clever is hiding a false match. Its only job is to give the tests below a second,
    independent source of truth for "what does this method read" that a PARAMETERS declaration
    cannot silently drift away from -- drifting silently is exactly how five sources ended up
    reporting ``manifest`` as their only parameter in the first place.
    """
    keys: set[str] = set()
    for method in methods:
        source = inspect.getsource(method)  # type: ignore[arg-type]
        keys |= set(_PARAMS_GET.findall(source))
        keys |= set(_PARAMS_SUBSCRIPT.findall(source))
        keys |= set(_PARAMS_IN.findall(source))
        keys |= set(_PARAMS_POP.findall(source))
    return keys


def test_every_registered_source_declares_its_real_parameters() -> None:
    """Regression guard, across every registered source, for the defect this fix closes.

    Before this fix, five sources -- census_acs, nhc_active_storms, usgs_3dep_elevation,
    usgs_3dep_elevation_raster, and usgs_earthquake_catalog -- declared no PARAMETERS at all, the
    same gap the ArcGIS sources had before ``ArcGISFeatureSource.PARAMETERS`` was added. With
    nothing declared, describe_source fell back to introspecting ``Source.fetch(self, manifest,
    **params)``, whose only named parameter is ``manifest`` (``**params`` is excluded from a
    signature by construction), and reported that single positional as the source's entire
    accepted parameter set. This loops over every registered source, not just the five fixed
    here, so a new source added later without its own PARAMETERS regresses the same way and is
    caught here rather than rediscovered on a live run, the way this one was.

    A source that genuinely takes no parameters (nhc_active_storms) declares PARAMETERS = {}
    explicitly instead of omitting the attribute, and that declaration is checked directly
    against the class's own __dict__ in this test, not through describe_source's output: the
    tool's fallback (``_source_parameters`` in beacon/agent/tools.py, not touched by this fix)
    tests the attribute with a plain truthiness check, so an explicit empty dict and a missing
    attribute are indistinguishable to it and both fall back to the same ``['manifest']`` guess.
    That is a narrower, separate limitation in the fallback itself; what this test can and does
    hold every source to is declaring the truth in its own class body, which is the part each
    source module actually owns. See
    ``test_describe_source_reports_real_parameters_for_the_five_fixed_sources`` below for the
    tool-level check on the four sources where that distinction does not matter.
    """
    tool = make_describe_source_tool()
    for name, cls in registered().items():
        declared = getattr(cls, "PARAMETERS", None)
        assert isinstance(declared, dict), f"{name}: no PARAMETERS dict declared (found {declared!r})"

        if declared:
            reported = tool.handler({"name": name})["parameters"]
            assert reported == declared, f"{name}: describe_source drifted from PARAMETERS: {reported!r}"
            assert reported != ["manifest"], f"{name}: describe_source fell back to fetch's signature"
        else:
            # Deliberately zero parameters: must be this class's own declaration, not inherited
            # or accidentally absent, so it reads as a checked statement rather than an omission.
            assert "PARAMETERS" in cls.__dict__, (
                f"{name}: PARAMETERS == {{}} must be declared directly on this class, not "
                "inherited, so it is legible as a deliberate statement rather than an accident"
            )


def test_describe_source_reports_real_parameters_for_the_five_fixed_sources() -> None:
    """The exact regression from the real run, named for each of the five sources it happened to.

    Mirrors ``test_describe_source_reports_real_parameters_for_fema_nri_tract`` above, through
    the same ``make_describe_source_tool`` entry point the agent actually calls, for the five
    sources this task fixed. nhc_active_storms is the deliberate exception: it really does take
    no parameters, so PARAMETERS = {} is the correct declaration, but describe_source cannot yet
    tell "explicitly empty" apart from "never declared" (see the previous test's docstring) and
    still answers ``['manifest']`` for it. That is pinned here explicitly, rather than left
    unchecked, so it stays visible instead of being silently assumed fixed.
    """
    tool = make_describe_source_tool()

    expected_keys = {
        "census_acs": {"state", "county", "year", "dataset", "variables", "margins"},
        "usgs_3dep_elevation": {"lon", "lat", "units"},
        "usgs_3dep_elevation_raster": {
            "bbox",
            "bbox_epsg",
            "width",
            "height",
            "metadata_only",
            "nodata",
            "interpolation",
        },
        "usgs_earthquake_catalog": {"start_time", "end_time", "min_magnitude", "bbox"},
    }
    for name, keys in expected_keys.items():
        result = tool.handler({"name": name})
        assert set(result["parameters"]) == keys, f"{name}: {result['parameters']!r}"
        assert result["parameters"] != ["manifest"], f"{name}: still falls back to the signature"

    cls = registered()["nhc_active_storms"]
    assert cls.PARAMETERS == {}
    storms_result = tool.handler({"name": "nhc_active_storms"})
    assert storms_result["parameters"] == ["manifest"], (
        "if this starts failing, _source_parameters in beacon/agent/tools.py now distinguishes "
        "an explicit empty PARAMETERS from a missing one -- update this assertion to expect "
        "[] (or {}) instead of ['manifest'], it is not a new regression"
    )


def test_census_acs_parameters_match_what_build_request_and_parse_read() -> None:
    cls = registered()["census_acs"]
    found = _params_keys_read(cls.build_request, cls.parse)
    assert set(cls.PARAMETERS) == found, f"declared {sorted(cls.PARAMETERS)}, found {sorted(found)}"


def test_nhc_active_storms_reads_no_parameters_at_all() -> None:
    """The other half of the PARAMETERS = {} declaration: build_request and parse read nothing."""
    cls = registered()["nhc_active_storms"]
    found = _params_keys_read(cls.build_request, cls.parse)
    assert found == set(), f"found unexpected keys read from **params: {sorted(found)}"
    assert cls.PARAMETERS == {}


def test_usgs_3dep_elevation_parameters_match_what_build_request_reads() -> None:
    cls = registered()["usgs_3dep_elevation"]
    found = _params_keys_read(cls.build_request, cls.parse)
    assert set(cls.PARAMETERS) == found, f"declared {sorted(cls.PARAMETERS)}, found {sorted(found)}"


def test_usgs_3dep_elevation_raster_parameters_match_what_build_request_reads() -> None:
    cls = registered()["usgs_3dep_elevation_raster"]
    found = _params_keys_read(cls.build_request, cls.parse, cls.expected_body_type)
    assert set(cls.PARAMETERS) == found, f"declared {sorted(cls.PARAMETERS)}, found {sorted(found)}"


def test_usgs_earthquake_catalog_parameters_match_what_build_request_reads() -> None:
    cls = registered()["usgs_earthquake_catalog"]
    found = _params_keys_read(cls.build_request, cls.parse)
    assert set(cls.PARAMETERS) == found, f"declared {sorted(cls.PARAMETERS)}, found {sorted(found)}"


def test_census_acs_county_filter_example_matches_probe_params() -> None:
    """Confirmed against this module's own probe_params, not guessed, per the ArcGIS precedent."""
    cls = registered()["census_acs"]
    assert cls.COUNTY_FILTER_EXAMPLE == "state='48', county='201'"
    assert cls.probe_params == {"state": "48", "county": "201"}


def test_describe_source_returns_census_acs_county_filter_example() -> None:
    tool = make_describe_source_tool()
    result = tool.handler({"name": "census_acs"})
    assert result["county_filter_example"] == "state='48', county='201'"


def test_sources_with_no_county_shaped_field_say_none_and_why() -> None:
    """These four have no where clause or FIPS field to filter by -- a point, a raster export,
    and two bbox-scoped endpoints -- and each says so with COUNTY_FILTER_EXAMPLE = None rather
    than a guessed field name that would fail at the live service.
    """
    for name in (
        "nhc_active_storms",
        "usgs_3dep_elevation",
        "usgs_3dep_elevation_raster",
        "usgs_earthquake_catalog",
    ):
        cls = registered()[name]
        assert cls.COUNTY_FILTER_EXAMPLE is None, f"{name}: {cls.COUNTY_FILTER_EXAMPLE!r}"


def test_census_acs_requires_key_flag_is_set() -> None:
    cls = registered()["census_acs"]
    assert cls.requires_key is True


def test_census_acs_raises_a_clear_error_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The construction-time guard is the point of this source; check it actually fires.

    ``AmericanCommunitySurvey`` is documented to fail at construction, not at fetch time, when
    ``CENSUS_API_KEY`` is absent, specifically because a keyless call to api.census.gov fails
    silently (HTTP 200 with an HTML body) rather than with a clear HTTP error. This test removes
    the autouse dummy key to check that guard, without making a network call.
    """
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)
    cls = registered()["census_acs"]
    with pytest.raises(RuntimeError, match="CENSUS_API_KEY"):
        cls()


def test_elevation_raster_is_a_documented_not_implemented() -> None:
    cls = registered()["usgs_3dep_elevation"]
    source = cls()
    with pytest.raises(NotImplementedError):
        source.identify_raster(-105.27, 40.02)


def test_build_request_requires_lon_lat_for_elevation() -> None:
    cls = registered()["usgs_3dep_elevation"]
    source = cls()
    with pytest.raises(ValueError):
        source.build_request()


def test_build_request_requires_state_for_acs() -> None:
    cls = registered()["census_acs"]
    source = cls()
    with pytest.raises(ValueError):
        source.build_request()


# -- live, network-touching tests ----------------------------------------------------------------


def _skip_unless_network_enabled() -> None:
    if not RUN_NETWORK_TESTS:
        pytest.skip("network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run")


#: Confirmed live: every ArcGISFeatureSource subclass whose probe_params sets count_only=True


@pytest.mark.network
@pytest.mark.parametrize("name", sorted(registered()))
def test_live_probe(name: str) -> None:
    """Every registered source's own ``probe_params`` produces a real, successful fetch.

    This is the live counterpart to ``test_every_source_declares_probe_params`` above: it does
    not check any source-specific shape, only that the class's own documented probe succeeds
    end-to-end through ``fetch()``, including retry, body validation and manifest recording. The
    more detailed tests below additionally check source-specific claims (field names, CRS, value
    ranges) for a few sources, using a fuller call than the cheap probe.
    """
    _skip_unless_network_enabled()
    if name == "census_acs" and not _REAL_CENSUS_API_KEY:
        pytest.skip("CENSUS_API_KEY is not set; cannot exercise the ACS probe live")

    cls = registered()[name]
    manifest = Manifest(prompt=f"test_live_probe[{name}]")
    source = cls()
    payload = source.fetch(manifest, **cls.probe_params)
    assert payload is not None, manifest.fetches[-1].error
    assert payload.n_records is not None and payload.n_records >= 0


@pytest.mark.network
def test_live_count_only_works_for_arcgis_sources() -> None:
    """A count-only query must succeed rather than being rejected by GeoJSON validation.

    This once failed. ``build_request`` answers ``count_only=True`` with ``f=json``, because a
    bare count has no geometry to express, but validation read the class-level ``expects``,
    fixed at ``"geojson"`` for every ArcGIS source, and rejected the body for having no GeoJSON
    ``type`` member before ``parse`` ever saw it. Every count-only call on every ArcGIS source
    failed unconditionally. ``expected_body_type`` now resolves the type per request. If this
    breaks again, cheap layer sizing is gone and nothing will say so.
    """
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_count_only_works_for_arcgis_sources")
    source = get("fema_nfhl_flood_zones")()
    payload = source.fetch(manifest, bbox=(-95.97, 29.50, -94.91, 30.17), count_only=True)
    assert payload is not None, manifest.fetches[-1].error
    assert payload.body_type == "json"
    assert payload.n_records is not None and payload.n_records > 0


@pytest.mark.network
def test_live_tigerweb_census_tracts_returns_geoid() -> None:
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_tigerweb_census_tracts_returns_geoid")
    source = get("tigerweb_census_tracts")()
    payload = source.fetch(manifest, where="STATE='48' AND COUNTY='201'")
    assert payload is not None, manifest.fetches[-1].error
    assert payload.body_type == "geojson"
    assert payload.epsg == 4326
    assert payload.n_records and payload.n_records > 0
    assert "GEOID" in payload.data["features"][0]["properties"]


@pytest.mark.network
def test_live_cdc_svi_tract_keeps_all_moe_fields() -> None:
    """Confirms the documented claim that a default fetch keeps every MOE field, not just E_.

    The layer's schema lists 162 fields, but one of them, ``SHAPE``, is the layer's own geometry
    column: GeoJSON conversion represents geometry through the feature's ``geometry`` member, not
    as a property, so a returned feature's ``properties`` dict has 161 entries, not 162. That is
    ordinary GeoJSON conversion, not a dropped field; confirmed live by diffing the property names
    actually returned against the layer's full field list, which showed exactly one difference:
    ``SHAPE``.
    """
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_cdc_svi_tract_keeps_all_moe_fields")
    source = get("cdc_svi_tract")()
    payload = source.fetch(manifest, where="STCNTY='48201'")
    assert payload is not None, manifest.fetches[-1].error
    properties = payload.data["features"][0]["properties"]
    assert len(properties) == 161, "expected 162 schema fields minus the SHAPE geometry column"
    moe_fields = [f for f in properties if f.startswith("M_")]
    assert len(moe_fields) == 27, f"expected 27 margin-of-error fields, found {len(moe_fields)}"


@pytest.mark.network
def test_live_fema_nfhl_flood_zones_returns_fld_zone() -> None:
    """Regression test for a confirmed live quirk: this exact bbox must not 500 on f=geojson."""
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_fema_nfhl_flood_zones_returns_fld_zone")
    source = get("fema_nfhl_flood_zones")()
    payload = source.fetch(manifest, bbox=(-80.20, 25.80, -80.15, 25.85))
    assert payload is not None, manifest.fetches[-1].error
    assert payload.body_type == "geojson"
    assert payload.n_records and payload.n_records > 0
    assert "FLD_ZONE" in payload.data["features"][0]["properties"]


@pytest.mark.network
def test_live_usgs_elevation() -> None:
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_usgs_elevation")
    source = get("usgs_3dep_elevation")()
    payload = source.fetch(manifest, lon=-105.2705, lat=40.0150)
    assert payload is not None, manifest.fetches[-1].error
    assert float(payload.data["value"]) > 0


@pytest.mark.network
def test_live_usgs_earthquake_catalog() -> None:
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_usgs_earthquake_catalog")
    source = get("usgs_earthquake_catalog")()
    payload = source.fetch(manifest, min_magnitude=2.5)
    assert payload is not None, manifest.fetches[-1].error
    assert payload.body_type == "geojson"
    assert payload.epsg == 4326


@pytest.mark.network
def test_live_nhc_active_storms() -> None:
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_nhc_active_storms")
    source = get("nhc_active_storms")()
    payload = source.fetch(manifest)
    assert payload is not None, manifest.fetches[-1].error
    assert payload.body_type == "json"
    assert payload.n_records is not None and payload.n_records >= 0


@pytest.mark.network
def test_live_cms_hospitals() -> None:
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_cms_hospitals")
    source = get("cms_hospitals")()
    payload = source.fetch(manifest, state="FL", limit=5)
    assert payload is not None, manifest.fetches[-1].error
    assert payload.n_records and payload.n_records > 0


@pytest.mark.network
def test_live_census_acs() -> None:
    _skip_unless_network_enabled()
    if not _REAL_CENSUS_API_KEY:
        pytest.skip("CENSUS_API_KEY is not set; cannot exercise the ACS success path live")
    manifest = Manifest(prompt="test_live_census_acs")
    source = get("census_acs")()
    payload = source.fetch(manifest, state="12", county="086")
    assert payload is not None, manifest.fetches[-1].error
    assert payload.n_records and payload.n_records > 0


def test_describe_source_surfaces_a_documented_limitation_not_just_the_headline():
    """The detailed view must carry the whole handbook, not a one-line summary that shadows it.

    Observed live: ``cms_hospitals`` records in its docstring that it carries no latitude or
    longitude and that a caller needing point geometry must geocode the addresses. It also sets
    a one-line ``description`` attribute, which ``_source_description`` prefers -- so an agent
    asking to describe the source was told only "CMS-certified hospital facility records" and
    spent ten tool calls rediscovering the missing coordinates from the data itself. The
    knowledge was written down; the tool surface truncated it.
    """
    from beacon.agent.tools import _source_handbook
    from beacon.sources.cms_hospitals import Hospitals

    handbook = _source_handbook(Hospitals)

    assert "latitude" in handbook.lower()
    assert "geocode" in handbook.lower()


def test_list_sources_stays_one_line_per_source():
    """The roster must not become the handbook: eleven full docstrings is not a readable list."""
    from beacon.agent.tools import _source_description

    for name in registered():
        assert len(_source_description(get(name)).splitlines()) == 1, name


# -- critical facilities: the facility unit of analysis -------------------------------------


def test_every_facility_class_declares_how_it_can_be_scoped():
    """``LAYERS`` and ``SCOPED_BY`` must stay in step, or a class has no documented filter.

    The scoping field is not uniform across this service: four of the fifteen layers carry
    ``COUNTYFIPS``, most carry ``COUNTY``/``STATE`` name strings, one carries ``STATE`` alone,
    and two carry no administrative field at all. Querying a field a layer does not have
    returns HTTP 400 with an empty ``message``, so an undeclared class is a failed fetch.
    """
    from beacon.sources.fema_critical_facilities import CriticalFacilities

    assert set(CriticalFacilities.LAYERS) == set(CriticalFacilities.SCOPED_BY)
    for facility, style in CriticalFacilities.SCOPED_BY.items():
        assert style in CriticalFacilities.SCOPE_EXAMPLES, facility


def test_facility_source_selects_the_layer_for_the_requested_class():
    """One parameterised source, not fifteen classes: the layer follows the request."""
    from beacon.sources.fema_critical_facilities import CriticalFacilities

    source = CriticalFacilities()
    hospitals, _ = source.build_request(facility="hospitals", where="1=1")
    schools, _ = source.build_request(facility="public_schools", where="1=1")

    assert hospitals.endswith("/10/query")
    assert schools.endswith("/1/query")


def test_facility_source_refuses_to_guess_which_facility_a_request_is_about():
    """No default facility class: answering about schools with hospitals is worse than refusing."""
    from beacon.sources.fema_critical_facilities import CriticalFacilities

    source = CriticalFacilities()

    with pytest.raises(ValueError, match="required and has no default"):
        source.build_request(where="1=1")

    with pytest.raises(ValueError, match="unknown facility"):
        source.build_request(facility="airports", where="1=1")


def test_the_roster_can_answer_a_facility_question_at_all():
    """The gap this source closes: a facility unit needs coordinates from somewhere.

    Before it, the only facility source in the roster was ``cms_hospitals``, which publishes
    address text and no geometry, so a request to rank facilities by spatial hazard exposure
    had no source that could place them. A live agent run spent its last steps looking for one
    and there was none to find.
    """
    from beacon.sources.fema_critical_facilities import CriticalFacilities

    facility_sources = [
        name
        for name, cls in registered().items()
        if any(k in (name + (cls.__doc__ or "")).lower() for k in ("hospital", "facility"))
    ]

    assert CriticalFacilities.name in facility_sources
    assert CriticalFacilities.LAYERS["hospitals"] == 10


@pytest.mark.network
def test_facility_source_counts_harris_county_hospitals_live():
    """Live check that the layer index and the scoping field are both right."""
    from beacon.manifest import Manifest
    from beacon.sources.fema_critical_facilities import CriticalFacilities

    payload = CriticalFacilities().fetch(
        manifest=Manifest(run_id="t", prompt="facility exposure"),
        facility="hospitals",
        where="COUNTYFIPS = '48201'",
        count_only=True,
    )

    assert payload is not None
    assert payload.data["count"] > 0


# -- roads: the network unit of analysis ----------------------------------------------------


def test_road_source_selects_the_layer_for_the_requested_class():
    """One parameterised source over the Transportation service, not four classes."""
    from beacon.sources.tigerweb_roads import Roads

    source = Roads()
    primary, _ = source.build_request(road_class="primary", where="1=1")
    local, _ = source.build_request(road_class="local", where="1=1")

    assert primary.endswith("/2/query")
    assert local.endswith("/8/query")


def test_road_source_refuses_to_guess_which_roads_a_request_is_about():
    """An evacuation-route question and a local-access question are about different roads."""
    from beacon.sources.tigerweb_roads import Roads

    source = Roads()

    with pytest.raises(ValueError, match="required and has no default"):
        source.build_request(where="1=1")

    with pytest.raises(ValueError, match="unknown road_class"):
        source.build_request(road_class="highways", where="1=1")


def test_the_roster_covers_area_facility_and_network_units():
    """The three unit types the challenge asks about each have a source that can carry them.

    Before ``fema_critical_facilities`` and ``tigerweb_roads``, the roster held polygons and one
    coordinate-less facility table: an analysis of hospitals had no geometry to place them with,
    and an analysis of road segments had no line source at all. The generality claim was about
    the plumbing, not the data.
    """
    from beacon.sources.fema_critical_facilities import CriticalFacilities
    from beacon.sources.tigerweb import CensusTracts
    from beacon.sources.tigerweb_roads import Roads

    names = set(registered())

    assert CensusTracts.name in names          # area
    assert CriticalFacilities.name in names    # facility
    assert Roads.name in names                 # network


def test_the_road_layer_declares_that_it_cannot_be_scoped_by_county():
    """This layer carries no administrative field, so a county ``where`` clause cannot work.

    Saying so in the handbook is the difference between an agent passing a bbox and an agent
    spending tool calls discovering that COUNTYFIPS returns HTTP 400 with an empty message.
    """
    from beacon.sources.tigerweb_roads import Roads

    assert Roads.COUNTY_FILTER_EXAMPLE is None
    assert "only way to scope" in Roads.PARAMETERS["bbox"].lower()


@pytest.mark.network
def test_road_source_counts_harris_county_primary_roads_live():
    """Live check that the layer index and the bbox scoping are both right."""
    from beacon.manifest import Manifest
    from beacon.sources.tigerweb_roads import Roads

    payload = Roads().fetch(
        manifest=Manifest(run_id="t", prompt="road exposure"),
        road_class="primary",
        bbox=(-95.97, 29.50, -94.91, 30.17),
        count_only=True,
    )

    assert payload is not None
    assert payload.data["count"] > 0


def test_the_facility_handbook_warns_about_negative_count_sentinels():
    """A count field that means "unknown" with -1 must not be multiplied by a hazard score.

    Confirmed live: ENROLLMENT carries -1 and -2 for 6 of 97 Butte County public schools. A run
    computed `WFIR_AFREQ * ENROLLMENT` and produced negative risk, ranking PARADISE ADULT -- in
    the tract with the eleventh-highest wildfire frequency in the county -- at 115 of 115.
    """
    from beacon.agent.tools import _source_handbook
    from beacon.sources.fema_critical_facilities import CriticalFacilities

    handbook = _source_handbook(CriticalFacilities).lower()

    assert "sentinel" in handbook or "-1" in handbook
    assert "negative" in handbook
    assert "-1" in CriticalFacilities.PARAMETERS["facility"]



def test_fema_nfhl_asks_for_generalised_geometry_and_pages_itself() -> None:
    """The service fails on bulk full-precision polygons and serves generalised ones in
    seconds; the source must ask for what the service can deliver, and complete a truncated
    response itself rather than handing the agent a page."""
    from beacon.sources.fema_nfhl import FloodHazardZones

    source = FloodHazardZones()
    _url, query = source.build_request(bbox=(-80.9, 25.1, -80.1, 26.0))
    assert query["geometryPrecision"] == 5
    assert query["maxAllowableOffset"] == 0.0002
    assert source.auto_page is True and source.default_page_size <= 2000

    _url, counted = source.build_request(bbox=(-80.9, 25.1, -80.1, 26.0), count_only=True)
    assert "geometryPrecision" not in counted and "maxAllowableOffset" not in counted

    _url, flat = source.build_request(bbox=(-80.9, 25.1, -80.1, 26.0), return_geometry=False)
    assert "geometryPrecision" not in flat and "maxAllowableOffset" not in flat

    _url, custom = source.build_request(bbox=(-80.9, 25.1, -80.1, 26.0), precision=4, simplify=0.001)
    assert custom["geometryPrecision"] == 4 and custom["maxAllowableOffset"] == 0.001


def test_a_truncated_response_is_completed_by_paging_when_the_source_allows(monkeypatch) -> None:
    """The count says seven match and a page holds three: the caller gets all seven in one
    payload, and the manifest says the layer was paged."""
    from types import SimpleNamespace

    from beacon.manifest import Manifest
    from beacon.sources import base
    from beacon.sources.fema_nfhl import FloodHazardZones

    def feature(i: int) -> dict:
        return {"type": "Feature", "properties": {"FLD_ZONE": "AE", "id": i},
                "geometry": {"type": "Point", "coordinates": [0, 0]}}

    calls: list[dict] = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append(dict(params))
        if params.get("returnCountOnly"):
            body = {"count": 7}
            return SimpleNamespace(status_code=200, headers={"Content-Type": "application/json"},
                                   json=lambda: body, text="", raise_for_status=lambda: None)
        offset = int(params.get("resultOffset", 0))
        size = params.get("resultRecordCount")
        if size is None:
            body = {"type": "FeatureCollection", "features": [feature(i) for i in range(3)],
                    "exceededTransferLimit": True}
        else:
            size = int(size)
            rows = [feature(i) for i in range(offset, min(offset + size, 7))]
            body = {"type": "FeatureCollection", "features": rows,
                    "exceededTransferLimit": offset + size < 7}
        return SimpleNamespace(status_code=200, headers={"Content-Type": "application/geo+json"},
                               json=lambda: body, text="", raise_for_status=lambda: None)

    monkeypatch.setattr(base.requests, "get", fake_get)
    source = FloodHazardZones()
    source.default_page_size = 3
    monkeypatch.setattr(source, "_fresh_cache", lambda url, query: None)
    monkeypatch.setattr(source, "_store_cache", lambda *a, **k: None, raising=False)
    manifest = Manifest(prompt="p")

    payload = source.fetch(manifest, bbox=(-80.9, 25.1, -80.1, 26.0))

    assert payload is not None and payload.n_records == 7
    assert [f["properties"]["id"] for f in payload.data["features"]] == list(range(7))
    assert any("fetched in pages" in note for note in manifest.notes)
    assert calls[0].get("returnCountOnly") == "true" and calls[1]["resultRecordCount"] == 3
    assert all(c.get("resultRecordCount") == 3 for c in calls[1:])


def test_a_callers_own_paging_keys_drive_the_loop_instead_of_colliding(monkeypatch) -> None:
    """An agent that passes page_size and offset is asking for paging; the loop must take
    them as the page size and the start, not raise a duplicate-keyword error."""
    from types import SimpleNamespace

    from beacon.manifest import Manifest
    from beacon.sources import base
    from beacon.sources.fema_nfhl import FloodHazardZones

    def feature(i: int) -> dict:
        return {"type": "Feature", "properties": {"FLD_ZONE": "AE", "id": i},
                "geometry": {"type": "Point", "coordinates": [0, 0]}}

    sizes: list[int] = []

    def fake_get(url, params=None, timeout=None, headers=None):
        if params.get("returnCountOnly"):
            body = {"count": 5}
        else:
            offset, size = int(params.get("resultOffset", 0)), int(params["resultRecordCount"])
            sizes.append(size)
            rows = [feature(i) for i in range(offset, min(offset + size, 5))]
            body = {"type": "FeatureCollection", "features": rows, "exceededTransferLimit": offset + size < 5}
        return SimpleNamespace(status_code=200, headers={"Content-Type": "application/geo+json"},
                               json=lambda: body, text="", raise_for_status=lambda: None)

    monkeypatch.setattr(base.requests, "get", fake_get)
    source = FloodHazardZones()
    monkeypatch.setattr(source, "_fresh_cache", lambda url, query: None)
    monkeypatch.setattr(source, "_store_cache", lambda *a, **k: None, raising=False)

    payload = source.fetch_all(Manifest(prompt="p"), page_size=2, offset=0, bbox=(-80.9, 25.1, -80.1, 26.0))

    assert payload is not None and payload.n_records == 5
    assert set(sizes) == {2}
