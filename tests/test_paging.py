"""Paging and truncation behaviour on ArcGIS-backed sources.

A truncated layer looks exactly like a complete small one, so an overflowing response that is
quietly accepted makes every downstream number wrong with nothing to indicate it. These tests
pin the two halves of the guard: an unpaged overflow raises, and a deliberate page does not.
"""

from __future__ import annotations

import os

import pytest

from beacon.errors import AcquisitionError
from beacon.manifest import Manifest
from beacon.sources.base import ArcGISFeatureSource


class _Fake(ArcGISFeatureSource):
    name = "fake_paging_source"
    description = "Test double."
    service_url = "https://example.invalid/FeatureServer/0"


def _body(n: int, *, overflowed: bool) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [{"properties": {"i": i}} for i in range(n)],
        "exceededTransferLimit": overflowed,
    }


def test_unpaged_overflow_raises() -> None:
    """Without this, a truncated layer is accepted as a complete one and every number
    computed downstream is silently wrong."""
    with pytest.raises(AcquisitionError, match="silently truncated"):
        _Fake().parse(_body(1000, overflowed=True))


def test_deliberate_page_does_not_raise() -> None:
    """A caller who asked for a page already knows more records exist. Raising here would make
    paging impossible, which is how the guard first broke."""
    payload = _Fake().parse(_body(50, overflowed=True), page_size=50, offset=0)
    assert payload.has_more is True
    assert payload.n_records == 50


def test_complete_response_reports_no_more() -> None:
    """A response the service says is complete must not be reported as partial."""
    payload = _Fake().parse(_body(7, overflowed=False))
    assert payload.has_more is False
    assert payload.n_records == 7


def test_offset_and_page_size_reach_the_query() -> None:
    """Parameter names are the contract. If these stop being forwarded, fetch_all silently
    re-requests page one forever and returns duplicates."""
    _, query = _Fake().build_request(offset=200, page_size=50)
    assert query["resultOffset"] == 200
    assert query["resultRecordCount"] == 50


def test_parse_does_not_touch_the_query() -> None:
    """parse() once carried a copy of the paging block referring to a variable that only
    exists in build_request, so any paged request raised NameError."""
    payload = _Fake().parse(_body(3, overflowed=False), offset=10, page_size=10)
    assert payload.n_records == 3


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("BEACON_RUN_NETWORK_TESTS"),
    reason="set BEACON_RUN_NETWORK_TESTS=1 to run live tests",
)
def test_live_fetch_all_returns_the_whole_county() -> None:
    """Harris County has 1115 tracts, confirmed independently against the FEMA NRI tract layer.
    A short count here means paging dropped records."""
    from beacon.sources import get

    manifest = Manifest(prompt="test_live_fetch_all_returns_the_whole_county")
    source = get("tigerweb_census_tracts")()
    payload = source.fetch_all(manifest, where="STATE='48' AND COUNTY='201'", page_size=400)
    assert payload is not None, manifest.fetches[-1].error
    geoids = {f["properties"]["GEOID"] for f in payload.data["features"]}
    assert len(geoids) == 1115
