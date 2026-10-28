"""Data releases and the as-of date: the National Risk Index, the SVI and the ACS.

A run with an as-of date is served the release that was public before it (``docs/vintages.md``).
Everything here is offline except the tests marked ``network``: the archive is a small fixture zip
built in the test (planted tracts, invented values), and the services are replaced by fakes that
record the requests they get. The live checks need ``BEACON_RUN_NETWORK_TESTS=1``, and the NRI one
also ``BEACON_NRI_ARCHIVE_V119`` set to FEMA's real ``NRI_Table_CensusTracts.zip``.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from datetime import date
from pathlib import Path

import pytest

import beacon.sources  # noqa: F401  (registers every source)
from beacon.agent.toolbelt import make_fetch_tool
from beacon.agent.workspace import Workspace
from beacon.errors import AcquisitionError
from beacon.manifest import Manifest
from beacon.sources import base, nri_archive, svi_vintage, vintages
from beacon.sources.registry import get

ENV = vintages.NRI_ARCHIVE_ENV
NRI = "fema_nri_tract"
SVI = "cdc_svi_tract"
ACS = "census_acs"

LIVE_NRI = (
    "https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/"
    "National_Risk_Index_Census_Tracts/FeatureServer/0/query"
)
SVI_2022 = (
    "https://onemap.cdc.gov/onemapservices/rest/services/SVI/"
    "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/MapServer/2/query"
)
SVI_CONSOLIDATED = svi_vintage.CONSOLIDATED_URL + "/query"

RUN_NETWORK_TESTS = os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1"
#: Read before the autouse fixture clears the variable for every test.
REAL_ARCHIVE = os.environ.get(ENV, "")
REAL_CENSUS_KEY = os.environ.get("CENSUS_API_KEY", "")


def _manifest(as_of: str | None = None) -> Manifest:
    return Manifest(run_id="t", prompt="what happened", as_of=as_of)


def _skip_unless_network_enabled() -> None:
    if not RUN_NETWORK_TESTS:
        pytest.skip("network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """No archive path leaks in from the developer's shell, and no archive stays open."""
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("CENSUS_API_KEY", "test-key")
    nri_archive.clear_cache()
    yield
    nri_archive.clear_cache()


class _Response:
    status_code = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, body) -> None:
        self.text = json.dumps(body)

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        return None


class Recorder:
    """Stands in for ``requests.get``: records each request, answers with ``answer(...)``."""

    def __init__(self, answer=None) -> None:
        self.answer = answer
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, params=None, **_kwargs):
        self.calls.append((url, dict(params or {})))
        if self.answer is None:
            raise AssertionError(f"a network call was made: {url} {params}")
        return _Response(self.answer(url, dict(params or {})))

    @property
    def urls(self) -> list[str]:
        return [url for url, _ in self.calls]


def _install(monkeypatch, answer=None) -> Recorder:
    recorder = Recorder(answer)
    monkeypatch.setattr(base.requests, "get", recorder)
    return recorder


# -- the table of releases and its rules ------------------------------------------------------


def _day(text: str) -> date:
    return date.fromisoformat(text)


@pytest.mark.parametrize(("as_of", "release", "archive"), [
    ("2023-03-24", "v1.19.0", True),     # the day after v1.19.0 was public: the oldest served
    ("2025-06-26", "v1.19.0", True),     # after the date the version document gives (not used)
    ("2025-12-19", "v1.19.0", True),     # the day before v1.20.0 was verifiably public
    ("2025-12-20", "v1.19.0", True),     # the day of: published that day, not before it
    ("2025-12-21", "v1.20.0", False),    # the day after
])
def test_nri_picks_the_version_public_before_the_date(as_of, release, archive):
    chosen = vintages.release_for(NRI, _day(as_of))

    assert chosen["release"] == release
    assert (chosen["served_from"] == "archive") is archive
    assert vintages.uses_archive(NRI, _day(as_of)) is archive


@pytest.mark.parametrize("as_of", ["2023-03-23", "2022-09-26"])
def test_nri_refuses_a_date_on_or_before_the_oldest_version_it_holds(as_of):
    with pytest.raises(vintages.VintageError, match="oldest National Risk Index"):
        vintages.release_for(NRI, _day(as_of))


@pytest.mark.parametrize(("as_of", "year"), [
    ("2023-12-08", 2022),    # the day after 2018-2022 was released
    ("2024-12-12", 2022),    # the day 2019-2023 was released: not before it
    ("2024-12-13", 2023),
    ("2026-01-29", 2023),    # the day 2020-2024 was released
    ("2026-01-30", 2024),
])
def test_acs_picks_the_latest_year_released_strictly_before_the_date(as_of, year):
    assert vintages.release_for(ACS, _day(as_of))["year"] == year
    assert vintages.acs_latest_year(_day(as_of)).detail["year"] == year


@pytest.mark.parametrize(("as_of", "release_year"), [
    ("2024-05-31", 2020),    # the last day of the month SVI 2022 came out: not yet counted
    ("2024-06-01", 2022),    # the first day after it
    ("2024-05-15", 2020),
])
def test_svi_picks_2020_until_the_month_2022_was_released(as_of, release_year):
    assert vintages.release_for(SVI, _day(as_of))["release_year"] == release_year


def test_release_for_names_the_citation_and_the_date():
    nri = vintages.release_for(NRI, _day("2024-09-26"))
    assert nri["public"] == "2023-03-23" and nri["version_date"] == "March 2023"
    assert "National Risk Index Data Version and Update Documentation" in nri["citation"]
    assert nri["env_var"] == ENV
    acs = vintages.release_for(ACS, _day("2024-05-15"))
    assert (acs["year"], acs["public"]) == (2022, "2023-12-07")
    assert "release pages" in acs["citation"]
    svi = vintages.release_for(SVI, _day("2024-05-15"))
    assert svi["served_from"] == "consolidated" and svi["public"] == "2022-12-22"


def test_without_a_date_each_versioned_source_reports_its_newest_release():
    assert vintages.release_for(NRI, None)["release"] == "v1.20.0"
    assert vintages.release_for(ACS, None)["year"] == 2024
    assert vintages.release_for(SVI, None)["release_year"] == 2022
    assert vintages.uses_archive(NRI, None) is False


@pytest.mark.parametrize("name", [
    "fema_nfhl_flood_zones", "tigerweb_census_tracts", "tigerweb_roads", "fema_critical_facilities",
    "cms_hospitals", "usgs_3dep_elevation", "usgs_3dep_elevation_raster",
])
def test_the_current_layers_are_not_versioned(name):
    chosen = vintages.release_for(name, _day("2024-09-26"))

    assert chosen["versioned"] is False and chosen["served_from"] == "live"
    assert vintages.describe_for(name, _day("2024-09-26")) is None


def test_the_live_nri_layer_newer_than_the_date_is_said_so():
    assert vintages.describe_nri_live_caveat(_day("2025-07-01")) is not None
    assert vintages.describe_nri_live_caveat(_day("2026-01-01")) is None


# -- a fixture archive ------------------------------------------------------------------------

HEADER = ["OID_", "NRI_ID", "STATE", "STATEABBRV", "STATEFIPS", "COUNTY", "COUNTYTYPE",
          "COUNTYFIPS", "STCOFIPS", "TRACT", "TRACTFIPS", "POPULATION", "EAL_VALT", "EAL_RATNG",
          "RFLD_EALT", "NRI_VER"]
TYPES = {"OBJECTID": "Integer", "NRI_ID": "String", "STATE": "String", "STATEABBRV": "String",
         "STATEFIPS": "String", "COUNTY": "String", "COUNTYTYPE": "String",
         "COUNTYFIPS": "String", "STCOFIPS": "String", "TRACT": "String", "TRACTFIPS": "String",
         "POPULATION": "Integer", "EAL_VALT": "Double", "EAL_RATNG": "String",
         "RFLD_EALT": "Double", "NRI_VER": "String"}


def _row(oid, state, abbr, st, county, co, tract, population, eal, rating, rfld,
         version="March 2023"):
    return [str(oid), f"T{st}{co}{tract}", state, abbr, st, county, "County", co, f"{st}{co}",
            tract, f"{st}{co}{tract}", str(population), eal, rating, rfld, version]


#: Ten invented tracts in five counties. The last has a quoted county name with a comma and an
#: embedded newline; one value is empty (a cell FEMA left blank); one hazard value is tiny.
ROWS = [
    _row(1, "Alabama", "AL", "01", "Autauga", "001", "020100", 1775, "203580.395491330244113",
         "Relatively Low", "54181.572031820120174"),
    _row(2, "Alabama", "AL", "01", "Autauga", "001", "020200", 2100, "150000.5", "Very Low", ""),
    _row(3, "Alabama", "AL", "01", "Autauga", "001", "020300", 900, "98000", "Very Low", "1.5"),
    _row(4, "Alabama", "AL", "01", "Baldwin", "003", "010100", 3000, "420000.25", "Relatively High",
         "7.25"),
    _row(5, "Alabama", "AL", "01", "Baldwin", "003", "010200", 2500, "310000", "Relatively Low",
         "0"),
    _row(6, "Florida", "FL", "12", "Hillsborough", "057", "000101", 4479, "1962415.38",
         "Very High", "227.12"),
    _row(7, "Florida", "FL", "12", "Hillsborough", "057", "000102", 7310, "2500000", "Very High",
         "330.5"),
    _row(8, "Hawaii", "HI", "15", "Honolulu", "003", "000100", 5000, "75000", "Relatively Low",
         "2"),
    _row(9, "Hawaii", "HI", "15", "Honolulu", "003", "000200", 5100, "80000", "Relatively Low",
         "3"),
    _row(10, "Wyoming", "WY", "56", "Lewis, and\nClark", "001", "000100", 400, "1200",
          "Very Low", "0.1"),
]


def _dictionary(version: str = "1.19.0") -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(["Sort", "Field Name", "Field Alias", "Type", "Length", "Relevant Layer",
                     "Metric Type", "Version", "Version Date"])
    for number, (name, kind) in enumerate(TYPES.items(), start=1):
        writer.writerow([number, name, name, kind, "8", "All", "n/a", version, "March 2023"])
    return out.getvalue().encode("utf-8-sig")


def _table(rows, header=HEADER) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def make_archive(path: Path, *, rows=ROWS, version="1.19.0", compression=zipfile.ZIP_STORED,
                 header=HEADER, with_table=True, with_dictionary=True) -> Path:
    with zipfile.ZipFile(path, "w", compression=compression) as zf:
        if with_table:
            zf.writestr("NRI_Table_CensusTracts.csv", _table(rows, header))
        if with_dictionary:
            zf.writestr("NRIDataDictionary.csv", _dictionary(version))
        zf.writestr("NRI_metadata_March2023.xml", "<metadata/>")
    return path


@pytest.fixture(params=[zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED], ids=["stored", "deflated"])
def archive(request, tmp_path, monkeypatch) -> Path:
    path = make_archive(tmp_path / "NRI_Table_CensusTracts.zip", compression=request.param)
    monkeypatch.setenv(ENV, str(path))
    return path


@pytest.fixture
def no_network(monkeypatch) -> Recorder:
    """Any HTTP request fails the test: the archive path must answer on its own."""
    return _install(monkeypatch)


def _tracts(payload) -> list[str]:
    return [f["properties"]["TRACTFIPS"] for f in payload.data["features"]]


AS_OF = "2024-09-26"


def _nri(manifest, **params):
    return get(NRI)().fetch(manifest, **{"return_geometry": False, **params})


# -- the archive: every where form -----------------------------------------------------------


def test_a_county_by_stcofips_returns_its_tracts_in_the_live_payloads_shape(archive, no_network):
    manifest = _manifest(AS_OF)

    payload = _nri(manifest, where="STCOFIPS='01001'")

    assert _tracts(payload) == ["01001020100", "01001020200", "01001020300"]
    assert payload.body_type == "geojson" and payload.epsg == 4326
    assert payload.n_records == 3 and payload.has_more is False
    assert payload.data["type"] == "FeatureCollection"
    feature = payload.data["features"][0]
    assert feature["type"] == "Feature" and feature["geometry"] is None
    assert feature["id"] == 1
    assert feature["properties"]["OBJECTID"] == 1, "the table's OID_ is the layer's OBJECTID"
    assert "OID_" not in feature["properties"]
    assert no_network.calls == []


def test_values_are_typed_from_the_data_dictionary_and_an_empty_cell_is_none(archive, no_network):
    payload = _nri(_manifest(AS_OF), where="STCOFIPS='01001'")

    first, second, third = (f["properties"] for f in payload.data["features"])
    assert first["POPULATION"] == 1775 and isinstance(first["POPULATION"], int)
    assert first["EAL_VALT"] == pytest.approx(203580.395491330244113)
    assert isinstance(first["EAL_VALT"], float)
    assert first["COUNTYFIPS"] == "001" and first["STATEFIPS"] == "01", "codes stay text"
    assert first["TRACT"] == "020100" and first["EAL_RATNG"] == "Relatively Low"
    assert second["RFLD_EALT"] is None, "an empty cell is None, as the live layer sends null"
    assert third["RFLD_EALT"] == 1.5 and first["NRI_VER"] == "March 2023"


@pytest.mark.parametrize(("where", "expected"), [
    ("STATEFIPS='01'", ["01001020100", "01001020200", "01001020300", "01003010100", "01003010200"]),
    ("COUNTYFIPS='003'", ["01003010100", "01003010200", "15003000100", "15003000200"]),
    ("STATEFIPS='01' AND COUNTYFIPS='003'", ["01003010100", "01003010200"]),
    ("statefips = '15' and countyfips = '003'", ["15003000100", "15003000200"]),
    ("TRACTFIPS='12057000101'", ["12057000101"]),
    ("TRACTFIPS IN ('12057000102', '01001020300')", ["01001020300", "12057000102"]),
    ("TRACTFIPS LIKE '12057%'", ["12057000101", "12057000102"]),
    ("TRACTFIPS LIKE '01%'", ["01001020100", "01001020200", "01001020300", "01003010100",
                              "01003010200"]),
    ("(STCOFIPS='15003')", ["15003000100", "15003000200"]),
    ("STCOFIPS='15003' AND 1=1", ["15003000100", "15003000200"]),
    ("STCOFIPS='99999'", []),
])
def test_each_supported_where_form(archive, no_network, where, expected):
    assert _tracts(_nri(_manifest(AS_OF), where=where)) == expected


def test_1_equals_1_and_no_where_return_every_tract_in_tract_order(archive, no_network):
    everything = _tracts(_nri(_manifest(AS_OF), where="1=1"))

    assert len(everything) == len(ROWS) == len(set(everything))
    assert everything == sorted(everything)
    assert _tracts(_nri(_manifest(AS_OF))) == everything


@pytest.mark.parametrize("where", [
    "STCOFIPS='01001' OR STCOFIPS='01003'",
    "EAL_VALT > 100000",
    "STCOFIPS LIKE '%001'",
    "TRACTFIPS IN ()",
    "COUNTY='Autauga'",
    "STCOFIPS<>'01001'",
])
def test_an_unsupported_where_is_a_clear_error_that_lists_the_supported_forms(
    archive, no_network, where,
):
    manifest = _manifest(AS_OF)

    with pytest.raises(AcquisitionError) as raised:
        _nri(manifest, where=where)

    message = str(raised.value)
    assert "supports only these where clauses" in message
    assert "STCOFIPS='12057'" in message and "TRACTFIPS IN" in message and "LIKE" in message
    assert "1=1" in message
    (failed,) = manifest.fetches
    assert failed.ok is False and "supports only" in failed.error, "the refusal is on the record"


def test_out_fields_limits_the_properties_and_an_unknown_name_is_refused(archive, no_network):
    payload = _nri(_manifest(AS_OF), where="STCOFIPS='01001'", out_fields="TRACTFIPS, eal_valt")

    assert list(payload.data["features"][0]["properties"]) == ["TRACTFIPS", "EAL_VALT"]
    with pytest.raises(AcquisitionError, match="IFLD_EALT"):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'", out_fields="TRACTFIPS,IFLD_EALT")
    star = _nri(_manifest(AS_OF), where="STCOFIPS='01001'", out_fields="*")
    assert len(star.data["features"][0]["properties"]) == len(HEADER)


def test_count_only_returns_a_count_the_way_the_live_source_does(archive, no_network):
    manifest = _manifest(AS_OF)

    payload = _nri(manifest, where="STCOFIPS='01001'", count_only=True)

    assert payload.data == {"count": 3} and payload.body_type == "json"
    assert payload.n_records == 3
    assert get(NRI)().fetch(_manifest(AS_OF), where="1=1", count_only=True).data == {
        "count": len(ROWS)
    }


def test_paging_by_offset_and_page_size_sets_has_more_like_the_live_layer(archive, no_network):
    source = get(NRI)()
    manifest = _manifest(AS_OF)

    first = source.fetch(manifest, where="1=1", return_geometry=False, offset=0, page_size=4)
    last = source.fetch(manifest, where="1=1", return_geometry=False, offset=8, page_size=4)

    assert first.n_records == 4 and first.has_more is True
    assert last.n_records == 2 and last.has_more is False
    whole = source.fetch_all(manifest, where="1=1", return_geometry=False, page_size=3)
    assert len(whole.data["features"]) == len(ROWS) and whole.has_more is False
    assert _tracts(whole) == sorted(_tracts(whole))


def test_an_unpaged_response_over_the_record_limit_is_refused_as_the_live_one_is(
    archive, no_network, monkeypatch,
):
    monkeypatch.setattr(nri_archive, "MAX_RECORD_COUNT", 4)

    with pytest.raises(AcquisitionError, match="silently truncated"):
        _nri(_manifest(AS_OF), where="1=1")
    assert _nri(_manifest(AS_OF), where="1=1", page_size=10).n_records == 4, (
        "a page is capped at the record limit"
    )


def test_a_bounding_box_is_refused_because_the_table_has_no_geometry(archive, no_network):
    with pytest.raises(AcquisitionError, match="bbox is not supported"):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'", bbox=(-90, 30, -80, 40))


def test_a_quoted_cell_with_a_comma_and_a_newline_is_one_row(archive, no_network):
    (feature,) = _nri(_manifest(AS_OF), where="STATEFIPS='56'").data["features"]

    assert feature["properties"]["COUNTY"] == "Lewis, and\nClark"
    assert feature["properties"]["TRACTFIPS"] == "56001000100"
    assert feature["properties"]["NRI_VER"] == "March 2023"


# -- the archive: no live service, and what it records --------------------------------------


def test_the_archive_path_never_calls_the_live_service_or_any_network(archive, no_network):
    manifest = _manifest(AS_OF)
    source = get(NRI)()

    source.fetch(manifest, where="STCOFIPS='01001'", count_only=True)
    source.fetch(manifest, where="STCOFIPS='01001'", return_geometry=False)
    source.fetch_all(manifest, where="STATEFIPS='01'", return_geometry=False, page_size=2)

    assert no_network.calls == []
    assert all(f.ok and f.attempts == 0 for f in manifest.fetches)


def test_the_manifest_says_which_version_which_file_and_where_it_came_from(archive, no_network):
    manifest = _manifest(AS_OF)

    _nri(manifest, where="STCOFIPS='01001'")

    (note,) = manifest.notes
    loaded = nri_archive.load(archive)
    assert "v1.19.0" in note and "March 2023" in note and "public 2023-03-23" in note
    assert f"SHA-1 {loaded.sha1}" in note and loaded.sha1_base32 in note
    assert "local archive NRI_Table_CensusTracts.zip" in note
    assert "live service" in note and "not called" in note
    assert "no geometry was returned" in note
    (fetch,) = manifest.fetches
    assert fetch.source == NRI and fetch.ok and fetch.n_records == 3
    assert fetch.url.startswith("file://")


def test_the_note_is_written_once_however_many_pages_are_fetched(archive, no_network):
    manifest = _manifest(AS_OF)

    get(NRI)().fetch_all(manifest, where="1=1", return_geometry=False, page_size=2)

    assert len(manifest.fetches) == 5
    assert len([n for n in manifest.notes if "as-of release served" in n]) == 1


def test_the_archive_is_indexed_once_per_path_and_digest(archive, no_network):
    first = nri_archive.load(archive)
    again = nri_archive.load(str(archive))

    assert first is again
    assert first.sha1 == __import__("hashlib").sha1(archive.read_bytes()).hexdigest()
    assert first.n_rows == len(ROWS)


def test_a_changed_file_is_loaded_again(tmp_path, monkeypatch, no_network):
    path = make_archive(tmp_path / "a.zip")
    monkeypatch.setenv(ENV, str(path))
    assert _nri(_manifest(AS_OF), where="STCOFIPS='01001'").n_records == 3
    make_archive(path, rows=ROWS[:1])

    assert _nri(_manifest(AS_OF), where="STCOFIPS='01001'").n_records == 1


# -- the archive: refusals --------------------------------------------------------------------


def test_with_the_variable_unset_the_fetch_fails_and_never_falls_back_to_the_live_layer(
    no_network,
):
    manifest = _manifest(AS_OF)

    with pytest.raises(AcquisitionError) as raised:
        _nri(manifest, where="STCOFIPS='01001'")

    message = str(raised.value)
    assert ENV in message and "is not set" in message
    assert "v1.19.0" in message or "1.19.0" in message
    assert "deliberately not used" in message
    assert no_network.calls == []
    (failed,) = manifest.fetches
    assert failed.ok is False and ENV in failed.error
    assert manifest.failures == [failed], "a required source that did not arrive blocks the run"


def test_a_variable_that_names_a_missing_file_fails_the_same_way(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv(ENV, str(tmp_path / "missing.zip"))

    with pytest.raises(AcquisitionError, match="is not a file"):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'")
    assert no_network.calls == []


def test_a_count_only_query_is_refused_too_when_there_is_no_archive(no_network):
    with pytest.raises(AcquisitionError, match=ENV):
        get(NRI)().fetch(_manifest(AS_OF), where="STCOFIPS='01001'", count_only=True)


def test_a_zip_whose_version_column_is_another_release_is_refused(
    tmp_path, monkeypatch, no_network,
):
    rows = [list(r) for r in ROWS]
    for row in rows:
        row[-1] = "December 2025"
    monkeypatch.setenv(ENV, str(make_archive(tmp_path / "later.zip", rows=rows)))

    with pytest.raises(AcquisitionError) as raised:
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'")

    assert "'December 2025' on 10 rows" in str(raised.value)
    assert "not 'March 2023' on every row" in str(raised.value)


def test_one_row_with_another_version_is_enough_to_refuse_the_file(
    tmp_path, monkeypatch, no_network,
):
    rows = [list(r) for r in ROWS]
    rows[4][-1] = "March 2024"
    monkeypatch.setenv(ENV, str(make_archive(tmp_path / "mixed.zip", rows=rows)))

    with pytest.raises(AcquisitionError, match="'March 2024' on 1 rows"):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'")


def test_a_data_dictionary_for_another_version_is_refused(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv(ENV, str(make_archive(tmp_path / "dict.zip", version="1.20.0")))

    with pytest.raises(AcquisitionError, match="data dictionary says version"):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'")


@pytest.mark.parametrize(("kwargs", "why"), [
    ({"with_table": False}, "has no NRI_Table_CensusTracts.csv"),
    ({"with_dictionary": False}, "has no NRIDataDictionary.csv"),
    ({"header": [h for h in HEADER if h != "TRACTFIPS"]}, "has no TRACTFIPS column"),
    ({"rows": []}, "NRI_VER column says no rows"),
])
def test_a_zip_that_is_not_the_tract_table_is_refused(
    tmp_path, monkeypatch, no_network, kwargs, why,
):
    if "header" in kwargs:
        kwargs["rows"] = [[v for h, v in zip(HEADER, r) if h != "TRACTFIPS"] for r in ROWS]
    monkeypatch.setenv(ENV, str(make_archive(tmp_path / "bad.zip", **kwargs)))

    with pytest.raises(AcquisitionError, match=re.escape(why)):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'")


def test_a_file_that_is_not_a_zip_is_refused(tmp_path, monkeypatch, no_network):
    path = tmp_path / "NRI_Table_CensusTracts.zip"
    path.write_text("not a zip")
    monkeypatch.setenv(ENV, str(path))

    with pytest.raises(AcquisitionError, match="not a readable zip"):
        _nri(_manifest(AS_OF), where="STCOFIPS='01001'")


def test_a_date_before_the_archives_version_was_public_is_refused_on_the_manifest(
    archive, no_network,
):
    manifest = _manifest("2022-09-26")

    with pytest.raises(vintages.VintageError, match="oldest National Risk Index"):
        _nri(manifest, where="STCOFIPS='01001'")

    assert manifest.fetches[0].ok is False


# -- the archive: geometry from TIGERweb ------------------------------------------------------


def _tigerweb(requested: list[str]):
    def answer(url, params):
        assert "tigerweb.geo.census.gov" in url and "Census2020" in url, url
        assert url.endswith("/MapServer/6/query")
        ids = re.findall(r"'(\d{11})'", params["where"])
        requested.extend(ids)
        known = [g for g in ids if g != "01001020300"]  # one tract has no polygon
        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"GEOID": g},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]}}
            for g in known
        ]}
    return answer


def test_geometry_is_the_2020_tract_polygons_joined_on_the_geoid(archive, monkeypatch):
    requested: list[str] = []
    fake = _install(monkeypatch, _tigerweb(requested))
    manifest = _manifest(AS_OF)

    payload = get(NRI)().fetch(manifest, where="STCOFIPS='01001'")

    shapes = {f["properties"]["TRACTFIPS"]: f["geometry"] for f in payload.data["features"]}
    assert shapes["01001020100"]["type"] == "Polygon"
    assert shapes["01001020300"] is None, "a tract the polygon layer lacks has null geometry"
    assert sorted(requested) == ["01001020100", "01001020200", "01001020300"]
    assert fake.urls and all("tigerweb" in u for u in fake.urls)
    assert not any("services.arcgis.com" in u for u in fake.urls), "FEMA's service is not called"
    assert any("1 of 3 tracts" in n for n in manifest.notes)
    note = next(n for n in manifest.notes if "as-of release served" in n)
    assert "2020 Census tract polygons from TIGERweb Census2020" in note
    assert {f.source for f in manifest.fetches} == {NRI, "tigerweb_census_tracts_2020"}


def test_geometry_requests_are_chunked_and_follow_the_pages(archive, monkeypatch):
    requested: list[str] = []
    _install(monkeypatch, _tigerweb(requested))
    monkeypatch.setattr(nri_archive, "GEOMETRY_CHUNK", 2)

    get(NRI)().fetch_all(_manifest(AS_OF), where="STATEFIPS='01'", page_size=3)

    assert sorted(requested) == [
        "01001020100", "01001020200", "01001020300", "01003010100", "01003010200"
    ]


def test_the_polygon_helper_is_not_a_registered_source(archive, monkeypatch):
    from beacon.sources.registry import registered

    assert "tigerweb_census_tracts_2020" not in registered()


def test_a_failed_polygon_fetch_fails_the_nri_fetch_and_says_how_to_go_on(
    archive, monkeypatch,
):
    def down(url, params):
        raise ConnectionError("down")

    _install(monkeypatch, down)
    monkeypatch.setattr(base.Source, "max_attempts", 1)
    manifest = _manifest(AS_OF)

    with pytest.raises(AcquisitionError, match="return_geometry=false"):
        get(NRI)().fetch(manifest, where="STCOFIPS='01001'")

    assert [f.ok for f in manifest.fetches if f.source == NRI] == [False]


def test_the_fetch_tool_stages_the_archived_layer_like_the_live_one(archive, no_network, tmp_path):
    workspace = Workspace(tmp_path / "ws")
    manifest = _manifest(AS_OF)
    tool = make_fetch_tool(workspace, manifest)

    result = tool.handler({"source": NRI, "params": {
        "where": "STCOFIPS='12057'", "return_geometry": False}})

    assert result["rows"] == 2 and result["staged_as"] == NRI
    assert result["field_count"] >= len(HEADER)
    assert no_network.calls == []


# -- the default path is unchanged ------------------------------------------------------------


def test_the_nri_request_without_a_date_is_the_live_layers_and_ignores_the_archive(
    archive, monkeypatch,
):
    live = _install(monkeypatch, lambda url, params: {
        "type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": None, "properties": {"TRACTFIPS": "x"}}]})
    manifest = _manifest()

    payload = get(NRI)().fetch(manifest, where="STCOFIPS='48201'")

    assert payload.n_records == 1
    ((url, query),) = live.calls
    assert url == LIVE_NRI
    assert query == {"f": "geojson", "outFields": "*", "outSR": 4326,
                     "where": "STCOFIPS='48201'", "returnGeometry": True}
    assert manifest.notes == [] and manifest.as_of_filters == []


def test_the_default_requests_of_all_three_sources_are_exactly_what_they_were():
    nri = get(NRI)().build_request(
        where="STCOFIPS='15003'", out_fields="TRACTFIPS", count_only=True)
    assert nri == (LIVE_NRI, {"f": "json", "where": "STCOFIPS='15003'", "returnCountOnly": "true"})

    svi = get(SVI)().build_request(where="STCNTY='15003'")
    assert svi == (SVI_2022, {"f": "geojson", "outFields": "*", "outSR": 4326,
                              "where": "STCNTY='15003'", "returnGeometry": True})

    acs = get(ACS)().build_request(state="15", county="003")
    assert acs[0] == "https://api.census.gov/data/2022/acs/acs5"
    assert acs[1] == {"get": "NAME,B01003_001E,B01003_001M", "for": "tract:*",
                      "in": "state:15+county:003", "key": "test-key"}


def test_a_run_dated_after_v1_20_0_is_served_the_live_layer_with_no_caveat(monkeypatch):
    # v1.20.0 is dated 2025-12-20, after the live layer's last edit (2025-12-16), so a run served
    # the live layer is never given data newer than its date and no caveat is written.
    live = _install(monkeypatch, lambda url, params: {"type": "FeatureCollection", "features": []})
    manifest = _manifest("2025-12-21")

    get(NRI)().fetch(manifest, where="STCOFIPS='48201'")

    assert live.urls == [LIVE_NRI]
    assert manifest.notes == []
    assert vintages.describe_nri_live_caveat(_day("2025-12-21")) is None
    quiet = _manifest("2026-03-01")
    get(NRI)().fetch(quiet, where="STCOFIPS='48201'")
    assert quiet.notes == []


def test_one_source_object_does_not_carry_one_runs_release_into_another(archive, monkeypatch):
    live = _install(monkeypatch, lambda url, params: {
        "type": "FeatureCollection", "features": []})
    source = get(NRI)()

    archived = source.fetch(_manifest(AS_OF), where="STCOFIPS='01001'", return_geometry=False)
    current = source.fetch(_manifest(), where="STCOFIPS='01001'")

    assert archived.n_records == 3 and current.n_records == 0
    assert live.urls == [LIVE_NRI]


# -- SVI 2020 ---------------------------------------------------------------------------------


def _consolidated_row(fips: str, **extra):
    row = {
        "GRASPID": 1, "ReleaseYear": 2020, "GeoLevel": "tract", "Comparison": "national",
        "ST": fips[:2], "FIPS": fips, "E_TOTPOP": 4479, "M_TOTPOP": 680,
        "Overall_SVI_Percentile": 0.7086, "SPL_Themes": 9.0353, "Theme1_Percentile": 0.7991,
        "Theme1_SPL": 3.5323, "Theme1_E_POV150": 1849, "Theme1_EP_POV150": 42.4,
        "Theme1_EPL_POV150": 0.886, "Theme1_MP_POV150": 7.6, "Theme4_MP_CROWD": 1.5,
        "Theme4_EPL_CROWD": 0.4345, "F_POV150": 0, "F_Theme1": 0, "F_Total": 1,
        "E_DAYPOP": 5106, "E_NOINT": 797, "Theme1_EPL_POV": None, "Theme1_E_PCI": None,
        "Shape.STArea()": 4358336.27, "Shape.STLength()": 9111.13,
    }
    return {**row, **extra}


def _svi_service(rows):
    def answer(url, params):
        assert url == SVI_CONSOLIDATED, f"a request to {url}"
        if params.get("returnCountOnly") == "true":
            return {"count": len(rows)}
        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0, 0]},
             "properties": row} for row in rows]}
    return answer


def test_a_run_before_may_2024_queries_the_svi_2020_layer_not_the_2022_one(monkeypatch):
    fake = _install(monkeypatch, _svi_service([_consolidated_row("12057000101")]))
    manifest = _manifest("2024-05-15")

    payload = get(SVI)().fetch(manifest, where="STCNTY='12057'")

    ((url, query),) = fake.calls
    assert url == SVI_CONSOLIDATED and "CDC_ATSDR_Social_Vulnerability_Index_2022" not in url
    assert query["where"] == (
        "(FIPS LIKE '12057%') AND ReleaseYear=2020 AND GeoLevel='tract' AND "
        "Comparison='national'"
    )
    assert query["outFields"] == "*" and query["f"] == "geojson" and query["outSR"] == 4326
    assert payload.url == svi_vintage.CONSOLIDATED_URL and payload.epsg == 4326


def test_the_2020_layer_answers_under_the_standard_field_names(monkeypatch):
    _install(monkeypatch, _svi_service([_consolidated_row("12057000101")]))

    payload = get(SVI)().fetch(_manifest("2024-05-15"), where="STCNTY='12057'")

    (feature,) = payload.data["features"]
    props = feature["properties"]
    assert props["STCNTY"] == "12057" and props["ST"] == "12" and props["FIPS"] == "12057000101"
    assert props["STATE"] == "Florida" and props["ST_ABBR"] == "FL"
    assert props["RPL_THEMES"] == 0.7086 and props["SPL_THEMES"] == 9.0353
    assert props["EPL_POV150"] == 0.886 and props["EP_POV150"] == 42.4
    assert props["MP_CROWD"] == 1.5 and props["EPL_CROWD"] == 0.4345
    assert props["RPL_THEME1"] == 0.7991 and props["SPL_THEME1"] == 3.5323
    assert props["F_TOTAL"] == 1 and props["F_THEME1"] == 0 and props["E_DAYPOP"] == 5106
    for native in ("ReleaseYear", "GeoLevel", "Comparison", "GRASPID", "Overall_SVI_Percentile",
                   "Theme1_EPL_POV", "Theme1_E_PCI", "Shape.STArea()", "COUNTY", "LOCATION"):
        assert native not in props, native
    assert list(props)[:5] == ["ST", "STATE", "ST_ABBR", "STCNTY", "FIPS"]
    assert feature["geometry"]["type"] == "Point"


def test_a_missing_value_stays_minus_999_as_cdc_publishes_it(monkeypatch):
    _install(monkeypatch, _svi_service([
        _consolidated_row("12057000101", Overall_SVI_Percentile=-999, Theme1_EP_POV150=-999)]))

    props = get(SVI)().fetch(_manifest("2024-05-15"), where="STCNTY='12057'").data[
        "features"][0]["properties"]

    assert props["RPL_THEMES"] == -999 and props["EP_POV150"] == -999


def test_svi_count_only_and_named_fields_use_the_layers_own_names(monkeypatch):
    fake = _install(monkeypatch, _svi_service([_consolidated_row("12057000101")]))
    manifest = _manifest("2024-05-15")

    counted = get(SVI)().fetch(manifest, where="STCNTY='12057'", count_only=True)
    named = get(SVI)().fetch(manifest, where="STCNTY='12057'",
                             out_fields="STCNTY,RPL_THEMES,EPL_POV150,COUNTY",
                             return_geometry=False)

    assert counted.data == {"count": 1}
    count_query = fake.calls[0][1]
    assert count_query["returnCountOnly"] == "true" and "ReleaseYear=2020" in count_query["where"]
    assert fake.calls[1][1]["outFields"] == "FIPS,ST,Overall_SVI_Percentile,Theme1_EPL_POV150"
    assert list(named.data["features"][0]["properties"]) == ["STCNTY", "EPL_POV150", "RPL_THEMES"]
    assert any("COUNTY requested in out_fields but not provided" in n for n in manifest.notes)


def test_the_svi_manifest_note_names_the_release_and_where_it_came_from(monkeypatch):
    _install(monkeypatch, _svi_service([_consolidated_row("12057000101")]))
    manifest = _manifest("2024-05-15")

    get(SVI)().fetch_all(manifest, where="STCNTY='12057'", page_size=1)

    (note,) = [n for n in manifest.notes if "as-of release served" in n]
    assert "SVI 2020, not SVI 2022" in note and "SVI_consolidated_data" in note
    assert "ReleaseYear=2020" in note and "STCNTY, STATE and ST_ABBR are computed" in note


def test_svi_2022_is_served_from_its_release_date_and_without_a_date(monkeypatch):
    fake = _install(monkeypatch, lambda url, params: {"type": "FeatureCollection", "features": []})

    get(SVI)().fetch(_manifest("2024-06-01"), where="STCNTY='12057'")
    get(SVI)().fetch(_manifest(), where="STCNTY='12057'")
    get(SVI)().fetch(_manifest("2024-05-31"), where="STCNTY='12057'")

    assert fake.urls == [SVI_2022, SVI_2022, SVI_CONSOLIDATED]
    assert fake.calls[0][1]["where"] == "STCNTY='12057'", "the 2022 query is sent as it always was"


def test_one_svi_object_goes_back_to_2022_when_the_next_run_has_no_date(monkeypatch):
    fake = _install(monkeypatch, _svi_service([]))
    source = get(SVI)()
    source.fetch(_manifest("2024-05-15"), where="STCNTY='12057'")

    assert source.service_url == svi_vintage.CONSOLIDATED_URL
    source._bind_as_of(_manifest())
    assert source.service_url == type(source).service_url
    assert source.build_request(where="STCNTY='12057'")[0] == SVI_2022
    assert fake.urls == [SVI_CONSOLIDATED]


@pytest.mark.parametrize(("where", "expected"), [
    ("STCNTY='12057'", "FIPS LIKE '12057%'"),
    ("STCNTY IN ('12057','12086')", "(FIPS LIKE '12057%' OR FIPS LIKE '12086%')"),
    ("STCNTY LIKE '12%'", "FIPS LIKE '12%'"),
    ("stcnty = '12057'", "FIPS LIKE '12057%'"),
    ("ST='12'", "ST='12'"),
    ("ST_ABBR='FL'", "ST='12'"),
    ("STATE='florida'", "ST='12'"),
    ("FIPS='12057000101'", "FIPS='12057000101'"),
    ("STCNTY='12057' AND RPL_THEMES >= 0.9",
     "FIPS LIKE '12057%' AND Overall_SVI_Percentile >= 0.9"),
    ("EP_POV150 > 20 OR EPL_CROWD < 0.1", "Theme1_EP_POV150 > 20 OR Theme4_EPL_CROWD < 0.1"),
    ("FIPS='RPL_THEMES'", "FIPS='RPL_THEMES'"),
    ("1=1", "1=1"),
    (None, "1=1"),
])
def test_the_where_clauses_agents_write_are_rewritten_onto_the_layers_fields(where, expected):
    translated = svi_vintage.translate_where(where)

    assert translated == f"({expected}) AND {svi_vintage.RELEASE_FILTER}"


@pytest.mark.parametrize("where", [
    "COUNTY='Hillsborough County'", "LOCATION LIKE '%Florida'", "AREA_SQMI > 1",
    "STCNTY > '12'", "STCNTY IN (12057)", "STATE='Atlantis'", "ST_ABBR='ZZ'",
])
def test_a_condition_the_2020_rows_cannot_answer_is_refused_with_the_supported_forms(where):
    with pytest.raises(AcquisitionError, match="Supported:"):
        svi_vintage.translate_where(where)


def test_an_unknown_out_field_is_refused_for_svi_2020():
    with pytest.raises(AcquisitionError, match="NOT_A_FIELD"):
        svi_vintage.translate_out_fields("STCNTY,NOT_A_FIELD")


def test_the_name_mapping_is_one_to_one_and_covers_the_standard_layers_fields():
    names = svi_vintage.STD_ORDER
    assert len(names) == len(set(names)) == 155
    assert len(set(svi_vintage.STD_TO_NATIVE.values())) == len(svi_vintage.STD_TO_NATIVE)
    spot = {
        "RPL_THEMES": "Overall_SVI_Percentile", "SPL_THEMES": "SPL_Themes", "F_TOTAL": "F_Total",
        "EPL_POV150": "Theme1_EPL_POV150", "EPL_LIMENG": "Theme2_EPL_LIMENG",
        "EP_MINRTY": "Theme3_EP_MINRTY", "MP_CROWD": "Theme4_MP_CROWD",
        "RPL_THEME3": "Theme3_Percentile", "SPL_THEME4": "Theme4_SPL", "F_THEME2": "F_Theme2",
        "F_UNINSUR": "F_UNINSUR", "E_TOTPOP": "E_TOTPOP", "E_DAYPOP": "E_DAYPOP",
        "EP_AFAM": "EP_AFAM",
    }
    for std, native in spot.items():
        assert svi_vintage.STD_TO_NATIVE[std] == native
    # what the noise floor's SVI recipe reads must be there
    for needed in ("SPL_THEMES", "RPL_THEMES", "F_TOTAL", "EPL_POV150", "EPL_GROUPQ"):
        assert needed in names


# -- ACS --------------------------------------------------------------------------------------

ACS_BODY = [["NAME", "B01003_001E", "B01003_001M", "state", "county", "tract"],
            ["Census Tract 1, Honolulu County, Hawaii", "4000", "300", "15", "003", "000100"]]


def _acs(monkeypatch):
    return _install(monkeypatch, lambda url, params: ACS_BODY)


def test_the_acs_year_defaults_to_the_latest_release_public_before_the_date(monkeypatch):
    fake = _acs(monkeypatch)
    manifest = _manifest("2025-03-01")

    payload = get(ACS)().fetch(manifest, state="15", county="003")

    assert fake.urls == ["https://api.census.gov/data/2023/acs/acs5"]
    assert payload.url == "https://api.census.gov/data/2023/acs/acs5"
    (note,) = manifest.notes
    assert "ACS 5-year year 2023" in note and "the default for this date" in note
    assert "ACS 2019-2023 5-year, released 2024-12-12" in note


def test_the_acs_year_is_2022_for_a_date_in_2024_and_the_default_without_a_date(monkeypatch):
    fake = _acs(monkeypatch)

    get(ACS)().fetch(_manifest("2024-05-15"), state="15", county="003")
    get(ACS)().fetch(_manifest(), state="15", county="003")

    assert fake.urls == ["https://api.census.gov/data/2022/acs/acs5"] * 2


@pytest.mark.parametrize(("as_of", "year", "latest", "released"), [
    ("2024-05-15", 2023, 2022, "2023-12-07"),
    ("2024-05-15", "2024", 2022, "2023-12-07"),
    ("2024-12-12", 2023, 2022, "2023-12-07"),    # the day 2023 came out is not before it
    ("2026-01-29", 2024, 2023, "2024-12-12"),
])
def test_a_later_year_is_refused_naming_the_latest_allowed_year_and_its_release_date(
    monkeypatch, as_of, year, latest, released,
):
    fake = _acs(monkeypatch)
    manifest = _manifest(as_of)

    with pytest.raises(vintages.VintageError) as raised:
        get(ACS)().fetch(manifest, state="15", county="003", year=year)

    message = str(raised.value)
    assert f"year {year} was not public at as_of {as_of}" in message
    assert f"year {latest}" in message and f"released {released}" in message
    assert fake.calls == [], "nothing was asked of the Census Bureau"
    (failed,) = manifest.fetches
    assert failed.ok is False and "VintageError" in failed.error


@pytest.mark.parametrize(("year", "expected"), [(2022, 2022), ("2021", "2021"), (2019, 2019)])
def test_a_year_that_was_public_is_served(monkeypatch, year, expected):
    fake = _acs(monkeypatch)
    manifest = _manifest("2025-03-01")

    get(ACS)().fetch(manifest, state="15", county="003", year=year)

    assert fake.urls == [f"https://api.census.gov/data/{expected}/acs/acs5"]
    assert "the year asked for" in manifest.notes[0]


def test_without_a_date_any_year_is_requested_as_before(monkeypatch):
    fake = _acs(monkeypatch)

    get(ACS)().fetch(_manifest(), state="15", county="003", year=2030)

    assert fake.urls == ["https://api.census.gov/data/2030/acs/acs5"]


@pytest.mark.parametrize("as_of", ["2022-12-01", "2022-12-08"])
def test_a_date_before_the_earliest_release_is_unsupported(monkeypatch, as_of):
    fake = _acs(monkeypatch)
    manifest = _manifest(as_of)

    with pytest.raises(vintages.VintageError, match="not supported"):
        get(ACS)().fetch(manifest, state="15", county="003")

    assert fake.calls == [] and manifest.fetches[0].ok is False


def test_only_the_5_year_dataset_is_served_in_as_of_mode(monkeypatch):
    _acs(monkeypatch)

    with pytest.raises(AcquisitionError, match="must be exactly one of"):
        get(ACS)().fetch(_manifest("2024-05-15"), state="15", dataset="acs/acs1")
    get(ACS)().fetch(_manifest("2024-05-15"), state="15", dataset="acs/acs5/subject")


# -- what the agent is told -------------------------------------------------------------------


def test_the_nri_text_in_as_of_mode_names_v1_19_0_and_nothing_only_v1_20_0_has():
    described = vintages.describe_for(NRI, _day(AS_OF))

    text = described["handbook"]
    assert "1.19.0" in described["description"] and "March 2023" in described["description"]
    assert "version 1.19.0" in text and "March 2023" in text and "RFLD" in text
    for later in ("IFLD", "1.20", "December 2025", "Inland", "inland"):
        assert later not in text and later not in described["description"], later
    assert "county_filter_example" not in described
    assert nri_archive.SUPPORTED_WHERE in text


def test_the_nri_field_documentation_covers_every_documented_column_once():
    text = vintages.describe_for(NRI, _day(AS_OF))["handbook"]

    for name, alias, kind in nri_archive.OTHER_FIELDS:
        assert f"  {name} - {alias} [{kind}]" in text
    for suffix, metric, kind in nri_archive.HAZARD_SUFFIXES:
        assert f"  <PREFIX>_{suffix} - <hazard> - {metric} [{kind}]" in text
    columns = nri_archive.documented_columns()
    assert len(columns) == len(set(columns))
    assert len(nri_archive.HAZARDS) == 18 and "RFLD_EALT" in columns and "IFLD_EALT" not in columns
    assert "EAL_VALT" in columns and "DRGT_EXPB" not in columns and "DRGT_EXPA" in columns


def test_the_text_for_the_live_release_is_the_class_text_unchanged():
    assert vintages.describe_for(NRI, _day("2025-12-21")) is None
    assert vintages.describe_for(NRI, _day("2025-07-01")) is not None   # v1.19.0 until 2025-12-20
    assert vintages.describe_for(SVI, _day("2024-06-01")) is None
    assert vintages.describe_for(NRI, None) is None
    assert "December 2025" in get(NRI).__doc__ and "IFLD" in get(NRI).__doc__


def test_the_svi_text_in_as_of_mode_says_2020_and_lists_the_standard_names():
    described = vintages.describe_for(SVI, _day("2024-05-15"))

    text = described["handbook"]
    assert "2020" in described["description"] and "STCNTY='12057'" in text
    for name in ("RPL_THEMES", "EPL_", "SPL_THEMES", "MP_CROWD", "-999", "FIPS"):
        assert name in text
    assert "separate SVI 2020 tract layer" in text and "2018-2022" not in text


def test_the_acs_text_in_as_of_mode_moves_the_year_default():
    described = vintages.describe_for(ACS, _day("2025-03-01"))

    assert "Defaults to 2023" in described["parameters"]["year"]
    assert "ACS 2019-2023 5-year" in described["handbook"]
    assert set(described["parameters"]) == set(get(ACS).PARAMETERS)
    assert "Defaults to DEFAULT_YEAR (2022)" in get(ACS).PARAMETERS["year"], "class unchanged"


# -- review follow-up: the ACS dataset path ----------------------------------------------------

ACS_ALLOWED_DATASETS = ("acs/acs5", "acs/acs5/subject", "acs/acs5/profile", "acs/acs5/cprofile")


def test_the_reviewers_dataset_bypass_cannot_reach_a_release_after_the_date(monkeypatch):
    """``startswith("acs/acs5")`` let a path climb out of the dataset into another year."""
    fake = _acs(monkeypatch)
    manifest = _manifest("2024-09-01")

    with pytest.raises(AcquisitionError):
        get(ACS)().fetch(manifest, state="15", county="003", year=2022,
                         dataset="acs/acs5/../../../2024/acs/acs5")

    assert fake.calls == [], "nothing was asked of the Census Bureau"
    assert manifest.fetches[0].ok is False


@pytest.mark.parametrize("dataset", [
    "acs/acs5/../../../2024/acs/acs5", "acs/acs5/subject/../../../../2024/acs/acs5",
    "/acs/acs5", "acs//acs5", "acs/acs5/", "acs/acs5//", "2024/acs/acs5", "acs/acs5/2024",
    "acs/acs5/..", "acs/acs5/%2e%2e/%2e%2e/2024/acs/acs5", "acs/acs5?x=1", "acs/acs5#frag",
    "acs/acs5 ", " acs/acs5", "ACS/ACS5", "acs/acs1", "acs/acs3", "acs/acs5/subjects",
    "acs/acs5/cprofile/x", "", None, 5,
])
@pytest.mark.parametrize("as_of", ["2024-09-01", None])
def test_only_the_exact_dataset_paths_are_requested(monkeypatch, dataset, as_of):
    fake = _acs(monkeypatch)

    with pytest.raises(AcquisitionError):
        get(ACS)().fetch(_manifest(as_of), state="15", county="003", year=2022, dataset=dataset)
    with pytest.raises(AcquisitionError):
        get(ACS)().build_request(state="15", year=2022, dataset=dataset)

    assert fake.calls == []


@pytest.mark.parametrize("dataset", ACS_ALLOWED_DATASETS)
@pytest.mark.parametrize("as_of", ["2024-09-01", None])
def test_each_allowed_dataset_is_requested_at_exactly_its_own_url(monkeypatch, dataset, as_of):
    fake = _acs(monkeypatch)

    payload = get(ACS)().fetch(_manifest(as_of), state="15", county="003", year=2022,
                               dataset=dataset)

    assert fake.urls == [f"https://api.census.gov/data/2022/{dataset}"]
    assert payload.url == f"https://api.census.gov/data/2022/{dataset}"


@pytest.mark.parametrize("year", ["2022/../2024", "20220", "22", " 2022", "2022 ", "2022x",
                                  "../2024", "", 2022.5, -2022, True, "2022?x=1"])
@pytest.mark.parametrize("as_of", ["2024-09-01", None])
def test_only_a_four_digit_year_is_requested(monkeypatch, year, as_of):
    fake = _acs(monkeypatch)

    with pytest.raises(AcquisitionError):
        get(ACS)().fetch(_manifest(as_of), state="15", county="003", year=year)
    with pytest.raises(AcquisitionError):
        get(ACS)().build_request(state="15", year=year)

    assert fake.calls == []


def test_the_url_that_is_sent_is_the_allowed_year_and_dataset_and_nothing_else(monkeypatch):
    fake = _acs(monkeypatch)

    get(ACS)().fetch(_manifest("2025-03-01"), state="15", county="003")
    get(ACS)().fetch(_manifest("2025-03-01"), state="15", county="003", year="2021",
                     dataset="acs/acs5/profile")

    assert fake.urls == ["https://api.census.gov/data/2023/acs/acs5",
                         "https://api.census.gov/data/2021/acs/acs5/profile"]
    for _url, query in fake.calls:
        assert set(query) == {"get", "for", "in", "key"}


# -- review follow-up: the table reaches back to the benchmark's earliest date ----------------

BENCHMARK_FLOOR = "2023-03-24"


@pytest.mark.parametrize("name", [NRI, SVI, ACS])
def test_every_versioned_source_can_serve_the_benchmarks_earliest_date(name):
    assert vintages.release_for(name, _day(BENCHMARK_FLOOR))["versioned"] is True


@pytest.mark.parametrize(("as_of", "year"), [
    ("2022-12-09", 2021),    # the day after 2017-2021 was released (2022-12-08)
    (BENCHMARK_FLOOR, 2021),
    ("2023-12-07", 2021),    # 2018-2022 is released on this day: not before it
    ("2023-12-08", 2022),
])
def test_acs_2021_is_served_from_the_day_after_its_release(as_of, year):
    assert vintages.release_for(ACS, _day(as_of))["year"] == year


@pytest.mark.parametrize("as_of", ["2022-12-08", "2022-12-01", "2019-01-01"])
def test_acs_refuses_a_date_on_or_before_the_2021_release(as_of):
    with pytest.raises(vintages.VintageError, match="not supported"):
        vintages.release_for(ACS, _day(as_of))


def test_at_the_benchmark_floor_acs_serves_2021_and_refuses_2022(monkeypatch):
    fake = _acs(monkeypatch)

    get(ACS)().fetch(_manifest(BENCHMARK_FLOOR), state="15", county="003")
    with pytest.raises(vintages.VintageError, match="year 2022 was not public"):
        get(ACS)().fetch(_manifest(BENCHMARK_FLOOR), state="15", county="003", year=2022)

    assert fake.urls == ["https://api.census.gov/data/2021/acs/acs5"]


@pytest.mark.parametrize(("as_of", "served"), [
    ("2022-12-23", True),    # the day after SVI 2020 was verified available (2022-12-22)
    (BENCHMARK_FLOOR, True),
    ("2022-12-22", False),
    ("2022-12-01", False),
    ("2021-01-01", False),
])
def test_svi_2020_is_served_only_after_it_was_verifiably_available(as_of, served):
    if served:
        assert vintages.release_for(SVI, _day(as_of))["release_year"] == 2020
    else:
        with pytest.raises(vintages.VintageError, match="not supported"):
            vintages.release_for(SVI, _day(as_of))


def test_an_svi_fetch_before_2020_was_available_is_refused_and_recorded(monkeypatch):
    fake = _install(monkeypatch, _svi_service([]))
    manifest = _manifest("2022-12-22")

    with pytest.raises(vintages.VintageError, match="SVI 2020"):
        get(SVI)().fetch(manifest, where="STCNTY='12057'")

    assert fake.calls == [] and manifest.fetches[0].ok is False


def test_nri_keeps_its_lower_bound():
    with pytest.raises(vintages.VintageError):
        vintages.release_for(NRI, _day("2023-03-23"))
    assert vintages.release_for(NRI, _day("2023-03-24"))["release"] == "v1.19.0"


# -- review follow-up: what each release records about its date -------------------------------


def test_every_release_records_when_it_was_verified_available_and_when_known_published():
    for releases in vintages.VERSIONED.values():
        for release in releases:
            assert isinstance(release.verified_available_by, date), release.label
            assert release.published is None or isinstance(release.published, date)
            known = [d for d in (release.verified_available_by, release.published) if d]
            assert release.public == max(known), "the rule uses the stricter (later) date"


def test_the_rule_date_is_the_later_of_the_two_dates_a_release_carries():
    both = vintages.Release(source="x", label="a", verified_available_by=date(2024, 1, 1),
                            published=date(2024, 6, 1), day_known=True, citation="c")
    only = vintages.Release(source="x", label="b", verified_available_by=date(2024, 1, 1),
                            published=None, day_known=True, citation="c")
    earlier = vintages.Release(source="x", label="c", verified_available_by=date(2024, 6, 1),
                               published=date(2024, 1, 1), day_known=True, citation="c")

    assert both.public == date(2024, 6, 1)
    assert only.public == date(2024, 1, 1)
    assert earlier.public == date(2024, 6, 1)


def test_nri_v1_20_0_is_verified_available_by_2025_12_20_and_its_first_publication_is_unknown():
    release = vintages.NRI_V1_20

    assert release.verified_available_by == date(2025, 12, 20) and release.published is None
    assert "absent 2025-11-20" in release.citation and "2025-12-20" in release.citation
    reported = vintages.release_for(NRI, _day("2026-03-01"))
    assert reported["verified_available_by"] == "2025-12-20" and reported["published"] is None
    assert reported["public"] == "2025-12-20"
    assert "first publication date not established" in reported["date_note"]


def test_release_for_reports_both_dates_for_a_release_with_a_known_publication_date():
    acs = vintages.release_for(ACS, _day("2024-05-15"))

    assert acs["published"] == "2023-12-07" and acs["verified_available_by"] == "2023-12-07"
    svi = vintages.release_for(SVI, _day("2024-05-15"))
    assert svi["verified_available_by"] == "2022-12-22" and svi["published"] is None
    assert "2022-08-05" in svi["citation"] and "2022-12-22" in svi["citation"]
    svi_2022 = vintages.release_for(SVI, _day("2024-06-01"))
    assert svi_2022["verified_available_by"] == "2024-05-31" and svi_2022["published"] is None


# -- review follow-up: fire perimeters are refused in as-of mode -------------------------------

NIFC = "nifc_wfigs_fire_perimeters"
FIRE_URL = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
            "WFIGS_Interagency_Perimeters_Current/FeatureServer/0/query")


def _fires(url, params):
    assert url == FIRE_URL
    if params.get("returnCountOnly") == "true":
        return {"count": 1}
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": None, "properties": {"attr_IncidentName": "Early"}}]}


@pytest.mark.parametrize("params", [
    {}, {"where": "attr_POOFips='12001'"}, {"count_only": True},
    {"out_fields": "attr_IncidentName"},
])
def test_the_fire_source_refuses_a_run_with_an_as_of_date_and_asks_nothing(monkeypatch, params):
    fake = _install(monkeypatch, _fires)
    manifest = _manifest("2024-09-20")

    with pytest.raises(AcquisitionError) as raised:
        get(NIFC)().fetch(manifest, **params)

    message = str(raised.value)
    assert "current perimeter" in message and "2024-09-20" in message
    assert "after" in message and "as-of" in message
    assert fake.calls == []
    (failed,) = manifest.fetches
    assert failed.source == NIFC and failed.ok is False


def test_the_fire_source_refuses_paged_fetches_and_the_fetch_tool_too(monkeypatch, tmp_path):
    fake = _install(monkeypatch, _fires)

    with pytest.raises(AcquisitionError, match="current perimeter"):
        get(NIFC)().fetch_all(_manifest("2024-09-20"), where="1=1", page_size=2)
    tool = make_fetch_tool(Workspace(tmp_path), _manifest("2024-09-20"))
    from beacon.agent.tools import ToolError

    with pytest.raises(ToolError, match="current perimeter"):
        tool.handler({"source": NIFC, "params": {"where": "attr_POOFips='12001'"}})
    assert fake.calls == []


def test_the_fire_source_is_unchanged_without_an_as_of_date(monkeypatch):
    fake = _install(monkeypatch, _fires)
    manifest = _manifest()

    payload = get(NIFC)().fetch(manifest, where="attr_POOFips='12001'")

    assert payload.n_records == 1 and payload.as_of is None
    assert fake.urls == [FIRE_URL] and manifest.notes == [] and manifest.as_of_filters == []


def test_no_source_filters_fire_records_by_date_any_more():
    from beacon.sources.registry import registered

    assert registered()[NIFC].as_of_filtered is False
    assert {n for n, c in registered().items() if c.as_of_filtered} == {"nhc_active_storms"}


# -- review follow-up: the NFHL effective-date diagnostic --------------------------------------

NFHL = "fema_nfhl_flood_zones"
NFHL_ZONES = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28/query"
NFHL_PANELS = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/3/query"
BBOX = (-95.97, 29.50, -94.91, 30.17)


def _epoch_ms(text: str) -> int:
    from datetime import datetime, timezone

    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


#: Four panels in the request's box: two effective on or after 2024-09-20, one before, one undated.
PANELS = [("48201C0100L", "2024-09-20"), ("48201C0200L", "2025-02-14"),
          ("48201C0300K", "2019-06-18"), ("48201C0400K", None)]
ZONES = [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
              [[-95.5, 29.8], [-95.4, 29.8], [-95.4, 29.9], [-95.5, 29.8]]]},
          "properties": {"FLD_ZONE": zone, "DFIRM_ID": "48201C"}} for zone in ("AE", "X", "VE")]


def _nfhl(panels=PANELS, zones=ZONES, panel_error: Exception | None = None):
    def answer(url, params):
        if url == NFHL_ZONES:
            if params.get("returnCountOnly") == "true":
                return {"count": len(zones)}
            return {"type": "FeatureCollection", "features": zones}
        assert url == NFHL_PANELS, url
        if panel_error is not None:
            raise panel_error
        features = [{"type": "Feature", "geometry": None, "properties": {
            "FIRM_PAN": number, "EFF_DATE": None if day is None else _epoch_ms(day)}}
            for number, day in panels]
        return {"type": "FeatureCollection", "features": features}
    return answer


def test_in_as_of_mode_the_nfhl_fetch_counts_the_panels_effective_on_or_after_the_date(
    monkeypatch,
):
    fake = _install(monkeypatch, _nfhl())
    manifest = _manifest("2024-09-20")

    payload = get(NFHL)().fetch(manifest, bbox=BBOX)

    (note,) = [n for n in manifest.notes if "as-of diagnostic" in n]
    assert "2 of 4 FIRM panels" in note and "on or after 2024-09-20" in note
    assert "1 with no effective date" in note and "3 zone polygons" in note
    assert "EFF_DATE" in note and "layer 3" in note and "no effective date" in note
    panel_calls = [(u, q) for u, q in fake.calls if u == NFHL_PANELS]
    assert panel_calls, "the FIRM panel layer was asked"
    query = panel_calls[0][1]
    assert query["returnGeometry"] is False or query["returnGeometry"] == "false"
    assert "EFF_DATE" in query["outFields"]
    assert query["geometry"] == ",".join(str(v) for v in BBOX)
    assert query["spatialRel"] == "esriSpatialRelIntersects"
    assert [f["properties"]["FLD_ZONE"] for f in payload.data["features"]] == ["AE", "X", "VE"]


def test_the_diagnostic_is_on_the_manifest_only_and_the_payload_is_what_the_service_sent(
    monkeypatch,
):
    _install(monkeypatch, _nfhl())
    with_date = get(NFHL)().fetch(_manifest("2024-09-20"), bbox=BBOX)
    without = get(NFHL)().fetch(_manifest(), bbox=BBOX)

    assert with_date.data == without.data and with_date.n_records == without.n_records == 3
    assert with_date.as_of is None and with_date.has_more is without.has_more
    assert "diagnostic" not in json.dumps(with_date.data)


def test_without_an_as_of_date_the_nfhl_fetch_asks_nothing_more(monkeypatch):
    fake = _install(monkeypatch, _nfhl())
    manifest = _manifest()

    get(NFHL)().fetch(manifest, bbox=BBOX)

    assert NFHL_PANELS not in fake.urls and manifest.notes == []


def test_the_diagnostic_is_taken_once_for_a_request_however_many_pages_it_needs(monkeypatch):
    fake = _install(monkeypatch, _nfhl())
    manifest = _manifest("2024-09-20")
    source = get(NFHL)()

    source.fetch(manifest, bbox=BBOX, count_only=True)
    source.fetch_all(manifest, bbox=BBOX, page_size=2)

    assert len([n for n in manifest.notes if "as-of diagnostic" in n]) == 1
    assert fake.urls.count(NFHL_PANELS) == 1


def test_a_request_with_no_box_is_scoped_by_the_geometry_it_returned(monkeypatch):
    fake = _install(monkeypatch, _nfhl())
    manifest = _manifest("2024-09-20")

    get(NFHL)().fetch(manifest, where="FLD_ZONE='AE'")

    panel_query = next(q for u, q in fake.calls if u == NFHL_PANELS)
    assert panel_query["geometry"] == "-95.5,29.8,-95.4,29.9"
    assert any("2 of 4 FIRM panels" in n for n in manifest.notes)


def test_a_failed_diagnostic_never_fails_the_fetch_and_says_so(monkeypatch):
    _install(monkeypatch, _nfhl(panel_error=ConnectionError("down")))
    monkeypatch.setattr(base.Source, "max_attempts", 1)
    manifest = _manifest("2024-09-20")

    payload = get(NFHL)().fetch(manifest, bbox=BBOX)

    assert payload.n_records == 3
    (note,) = [n for n in manifest.notes if "as-of diagnostic" in n]
    assert "could not be taken" in note
    assert manifest.failures == [], "the diagnostic is not a required source"


def test_the_diagnostic_helper_is_not_a_registered_source():
    from beacon.sources.registry import registered

    assert "fema_nfhl_firm_panels" not in registered()


# -- the files and docs -----------------------------------------------------------------------


def test_the_docs_hold_the_table_with_its_dates_and_citations():
    text = (Path(__file__).resolve().parents[1] / "docs" / "vintages.md").read_text()

    for fact in ("2023-03-23", "2025-12-20", "2023-12-07", "2024-12-12", "2026-01-29",
                 "May 2024", ENV, "NFHL", "strictly before", "2022-12-08", "2022-12-22",
                 "verified available by 2025-12-20", "first publication date not established",
                 "absent 2025-11-20", "acs/acs5/cprofile", "EFF_DATE", "current perimeter"):
        assert fact in text, fact


# -- live checks (not in the default suite) ---------------------------------------------------

EXPECTED_SHA1_BASE32 = "GQ4KXV3MP4OZSEWW4AP3YI6N5ZLCUA4A"


def _real_archive() -> Path:
    value = REAL_ARCHIVE
    if not value or not Path(value).is_file():
        pytest.skip(f"set {ENV} to FEMA's real NRI_Table_CensusTracts.zip to run this")
    return Path(value)


@pytest.mark.network
def test_live_nri_v1_19_0_for_hillsborough_from_the_real_archive(monkeypatch):
    _skip_unless_network_enabled()
    path = _real_archive()
    monkeypatch.setenv(ENV, str(path))
    manifest = _manifest("2024-09-26")
    source = get(NRI)()

    counted = source.fetch(manifest, where="STCOFIPS='12057'", count_only=True)
    attributes = source.fetch(manifest, where="STCOFIPS='12057'", return_geometry=False)

    archive = nri_archive.load(path)
    assert archive.sha1_base32 == EXPECTED_SHA1_BASE32
    assert counted.data == {"count": 333} and attributes.n_records == 333
    assert archive.n_rows == 85_154 and len(archive.columns) == 467
    assert set(archive.columns) == set(nri_archive.documented_columns()), (
        "the field documentation in nri_archive is the real table's columns, exactly"
    )
    assert archive.versions == {"March 2023": 85_154}
    for feature in attributes.data["features"]:
        properties = feature["properties"]
        assert properties["NRI_VER"] == "March 2023"
        assert properties["STCOFIPS"] == "12057" and properties["TRACTFIPS"].startswith("12057")
        parts = [properties[f"EAL_VAL{s}"] for s in ("B", "P", "PE", "A")]
        assert properties["EAL_VALT"] == pytest.approx(sum(parts), abs=2.0)
    assert "RFLD_EALT" in attributes.data["features"][0]["properties"]
    assert "IFLD_EALT" not in attributes.data["features"][0]["properties"]
    harris = source.fetch(manifest, where="STCOFIPS='48201'", count_only=True)
    assert harris.data == {"count": 1115}


@pytest.mark.network
def test_live_nri_v1_19_0_geometry_comes_from_tigerweb_2020_and_never_from_fema(monkeypatch):
    _skip_unless_network_enabled()
    monkeypatch.setenv(ENV, str(_real_archive()))
    seen: list[str] = []
    real_get = base.requests.get

    def spy(url, *args, **kwargs):
        seen.append(url)
        return real_get(url, *args, **kwargs)

    monkeypatch.setattr(base.requests, "get", spy)

    payload = get(NRI)().fetch_all(_manifest("2024-09-26"), where="STCOFIPS='12057'",
                                   out_fields="TRACTFIPS,EAL_VALT")

    assert payload.n_records == 333
    with_polygon = [f for f in payload.data["features"] if f["geometry"]]
    assert len(with_polygon) >= 330
    assert with_polygon[0]["geometry"]["type"] in ("Polygon", "MultiPolygon")
    assert seen and all("tigerweb.geo.census.gov" in u for u in seen)
    assert not any("services.arcgis.com" in u or "fema.gov" in u for u in seen)


@pytest.mark.network
def test_live_svi_2020_for_hillsborough_with_the_cutoff_may_2024():
    _skip_unless_network_enabled()
    import pandas as pd

    from beacon.measure import noise_floor

    manifest = _manifest("2024-05-15")
    source = get(SVI)()

    counted = source.fetch(manifest, where="STCNTY='12057'", count_only=True)
    payload = source.fetch_all(manifest, where="STCNTY='12057'")

    assert counted.data == {"count": 333} and payload.n_records == 333
    assert payload.url == svi_vintage.CONSOLIDATED_URL
    frame = pd.DataFrame([f["properties"] for f in payload.data["features"]])
    assert set(frame.columns) == set(svi_vintage.SERVED)
    assert (frame["STCNTY"] == "12057").all() and (frame["ST_ABBR"] == "FL").all()
    assert {"RPL_THEMES", "STCNTY"} <= set(frame.columns)
    checks = noise_floor.check_published_index(frame)
    assert checks["recipe_max_abs_diff"] < 1e-6 and checks["ordering_spearman"] > 0.99
    kinds = {f["geometry"]["type"] for f in payload.data["features"]}
    assert kinds <= {"Polygon", "MultiPolygon"}


@pytest.mark.network
def test_live_the_svi_name_mapping_reproduces_the_standard_2022_layer():
    """The mapping, applied to the consolidated layer's 2022 rows, matches CDC's 2022 service."""
    _skip_unless_network_enabled()
    import requests

    consolidated = requests.get(
        svi_vintage.CONSOLIDATED_URL + "/query",
        params={"f": "json", "where": "ReleaseYear=2022 AND GeoLevel='tract' AND "
                "Comparison='national' AND FIPS LIKE '12057%'", "outFields": "*",
                "returnGeometry": "false", "resultRecordCount": 2000}, timeout=120).json()
    standard = requests.get(
        SVI_2022, params={"f": "json", "where": "STCNTY='12057'", "outFields": "*",
                          "returnGeometry": "false", "resultRecordCount": 2000}, timeout=120).json()
    mapped = {f["attributes"]["FIPS"]: svi_vintage.reshape_properties(f["attributes"])
              for f in consolidated["features"]}
    compared = different = 0
    columns_that_differ = set()
    for feature in standard["features"]:
        attributes = feature["attributes"]
        ours = mapped[attributes["FIPS"]]
        for name in svi_vintage.SERVED:
            if name in svi_vintage.DERIVED and name != "STCNTY":
                continue
            compared += 1
            if name in ("STATE", "ST_ABBR"):
                same = ours[name] == attributes[name]
            else:
                same = ours[name] == pytest.approx(attributes[name], abs=1e-6)
            if not same:
                different += 1
                columns_that_differ.add(name)
    assert len(mapped) == len(standard["features"]) == 333
    assert columns_that_differ == {"MP_CROWD"}
    assert compared - different >= 49_000


@pytest.mark.network
def test_live_nfhl_effective_date_diagnostic_for_a_harris_county_box():
    """The FIRM panel layer's EFF_DATE is read and compared with the date, on the manifest only."""
    _skip_unless_network_enabled()
    box = (-95.97, 29.50, -94.91, 30.17)
    counts = {}
    for as_of in ("2016-01-01", "2024-09-26"):
        manifest = _manifest(as_of)
        payload = get(NFHL)().fetch(manifest, bbox=box, count_only=True)
        (note,) = [n for n in manifest.notes if "as-of diagnostic" in n]
        found = re.search(r"(\d+) of (\d+) FIRM panels", note)
        assert found, note
        counts[as_of] = (int(found[1]), int(found[2]))
        assert payload.n_records and payload.n_records > 1000
        assert "agent was not told" in note and "EFF_DATE" in note
    (later_2016, panels), (later_2024, same_panels) = counts["2016-01-01"], counts["2024-09-26"]
    assert panels == same_panels > 100, "the same panels intersect the same box"
    assert 0 < later_2016 < panels, "some Harris County panels are effective after 2016-01-01"
    assert later_2024 <= later_2016


@pytest.mark.network
def test_live_the_fire_service_is_refused_with_a_date_and_unchanged_without_one():
    _skip_unless_network_enabled()
    manifest = _manifest("2024-09-20")
    with pytest.raises(AcquisitionError, match="current perimeter"):
        get(NIFC)().fetch(manifest, **get(NIFC).probe_params)
    assert [f.ok for f in manifest.fetches] == [False]

    payload = get(NIFC)().fetch(_manifest(), **get(NIFC).probe_params)

    assert isinstance(payload.data["count"], int) and payload.as_of is None


@pytest.mark.network
def test_live_svi_2020_is_served_at_the_benchmarks_earliest_date():
    _skip_unless_network_enabled()

    payload = get(SVI)().fetch(_manifest(BENCHMARK_FLOOR), where="STCNTY='12057'",
                               count_only=True)

    assert payload.data == {"count": 333}


@pytest.mark.network
def test_live_acs_serves_the_year_the_date_allows_and_refuses_the_bypass(monkeypatch):
    _skip_unless_network_enabled()
    if not REAL_CENSUS_KEY:
        pytest.skip("set CENSUS_API_KEY to run the live ACS check")
    monkeypatch.setenv("CENSUS_API_KEY", REAL_CENSUS_KEY)
    manifest = _manifest("2024-09-01")

    payload = get(ACS)().fetch(manifest, state="15", county="003")

    assert payload.url == "https://api.census.gov/data/2022/acs/acs5"
    assert payload.n_records and payload.n_records > 100
    with pytest.raises(AcquisitionError):
        get(ACS)().fetch(_manifest("2024-09-01"), state="15", county="003", year=2022,
                         dataset="acs/acs5/../../../2024/acs/acs5")
