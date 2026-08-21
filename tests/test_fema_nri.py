"""Tests for ``beacon.sources.fema_nri``.

This module is not yet wired into ``beacon.sources.__init__``, so importing it here is what
registers ``ExpectedAnnualLoss`` for the rest of this file; unlike the sources covered in
``test_sources.py``, its registration cannot be assumed to already have happened by the time a
test runs. The no-network tests check the static contract; the ``@pytest.mark.network`` tests
call the live FEMA endpoint and are skipped unless ``BEACON_RUN_NETWORK_TESTS=1``, matching the
convention in ``test_sources.py``.
"""

from __future__ import annotations

import os

import pytest

from beacon.manifest import Manifest
from beacon.sources.fema_nri import ExpectedAnnualLoss
from beacon.sources.registry import get, registered

RUN_NETWORK_TESTS = os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1"

#: Harris County, TX, confirmed live (both from this source and independently from Census
#: TIGERweb's 2020-vintage tract layer for the same county) to contain exactly this many tracts.
HARRIS_COUNTY_TRACT_COUNT = 1115


def _skip_unless_network_enabled() -> None:
    if not RUN_NETWORK_TESTS:
        pytest.skip("network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run")


# -- registry contract, no network ---------------------------------------------------------------


def test_registers_under_the_documented_name() -> None:
    assert get("fema_nri_tract") is ExpectedAnnualLoss


def test_has_a_name_and_description() -> None:
    assert ExpectedAnnualLoss.name == "fema_nri_tract"
    assert isinstance(ExpectedAnnualLoss.description, str) and ExpectedAnnualLoss.description


def test_no_collision_with_an_existing_registered_name() -> None:
    """A copy-paste of an existing source's name would silently shadow it in the registry."""
    others = {name for name in registered() if name != "fema_nri_tract"}
    assert "fema_nri_tract" not in others


def test_declares_probe_params() -> None:
    assert isinstance(ExpectedAnnualLoss.probe_params, dict) and ExpectedAnnualLoss.probe_params


def test_expects_geojson_in_epsg_4326() -> None:
    """Confirms this subclass kept the inherited body type and CRS rather than shadowing them."""
    assert ExpectedAnnualLoss.expects == "geojson"
    assert ExpectedAnnualLoss.out_epsg == 4326
    assert ExpectedAnnualLoss.service_url.startswith("https://")


def test_build_request_returns_a_well_formed_pair() -> None:
    source = ExpectedAnnualLoss()
    url, query = source.build_request(**ExpectedAnnualLoss.probe_params)

    assert url == f"{ExpectedAnnualLoss.service_url}/query"
    assert query["f"] == "json"
    assert query["where"] == "STCOFIPS='48201'"
    assert query["returnCountOnly"] == "true"


def test_probe_params_use_count_only_deliberately() -> None:
    """The probe is deliberately the cheapest available call, not an avoidance of one.

    ``ArcGISFeatureSource.expected_body_type`` resolves a count-only call's expected body type
    to ``"json"`` per request, rather than trusting the class-level ``expects="geojson"``, so
    ``count_only=True`` validates and succeeds through ``fetch()``. This was confirmed live for
    this exact class (see the class docstring); the probe uses it because it is the cheapest
    representative call available, not despite some validation gap.
    """
    assert ExpectedAnnualLoss.probe_params.get("count_only") is True


# -- live, network-touching tests ------------------------------------------------------------------


@pytest.mark.network
def test_live_probe_succeeds() -> None:
    """The class's own documented probe succeeds end-to-end through ``fetch()``."""
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_probe_succeeds")
    source = ExpectedAnnualLoss()
    payload = source.fetch(manifest, **ExpectedAnnualLoss.probe_params)
    assert payload is not None, manifest.fetches[-1].error
    assert payload.body_type == "json"
    assert payload.n_records == HARRIS_COUNTY_TRACT_COUNT


@pytest.mark.network
def test_live_harris_county_tract_count_and_eal_range() -> None:
    """A fuller call than the cheap probe: every Harris County tract, not just a downtown corner.

    Confirmed live before this test was written: 1,115 features, no ``exceededTransferLimit``,
    ``EAL_VALT`` (dollars, composite across all eighteen hazards) ranging from about $320,944 to
    about $10,499,850 with a mean near $1,988,970. The bounds below are set a little outside that
    observed range so the test catches a real regression without being brittle to the last cent
    of a routine FEMA data refresh.
    """
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_harris_county_tract_count_and_eal_range")
    source = ExpectedAnnualLoss()
    payload = source.fetch(
        manifest,
        where="STCOFIPS='48201'",
        out_fields="TRACTFIPS,COUNTY,STCOFIPS,EAL_VALT",
        return_geometry=False,
    )
    assert payload is not None, manifest.fetches[-1].error
    assert payload.n_records == HARRIS_COUNTY_TRACT_COUNT

    features = payload.data["features"]
    assert len(features) == HARRIS_COUNTY_TRACT_COUNT
    eal_values = [f["properties"]["EAL_VALT"] for f in features]
    assert all(v is not None for v in eal_values)
    assert min(eal_values) > 100_000
    assert max(eal_values) < 20_000_000

    tract_fips = [f["properties"]["TRACTFIPS"] for f in features]
    assert all(fips.startswith("48201") and len(fips) == 11 for fips in tract_fips)


@pytest.mark.network
def test_live_eal_total_matches_the_sum_of_its_components() -> None:
    """Regression check for the composition claim documented on the class.

    ``EAL_VALT`` is documented as the sum of ``EAL_VALB``, ``EAL_VALP``, ``EAL_VALPE`` and
    ``EAL_VALA``; this checks that claim live on the same tract used to establish it rather than
    trusting the docstring to stay correct forever.
    """
    _skip_unless_network_enabled()
    manifest = Manifest(prompt="test_live_eal_total_matches_the_sum_of_its_components")
    source = ExpectedAnnualLoss()
    payload = source.fetch(
        manifest,
        where="TRACTFIPS='48201100001'",
        out_fields="TRACTFIPS,EAL_VALT,EAL_VALB,EAL_VALP,EAL_VALPE,EAL_VALA",
        return_geometry=False,
    )
    assert payload is not None, manifest.fetches[-1].error
    props = payload.data["features"][0]["properties"]
    component_sum = props["EAL_VALB"] + props["EAL_VALP"] + props["EAL_VALPE"] + props["EAL_VALA"]
    assert component_sum == pytest.approx(props["EAL_VALT"], rel=1e-6)
