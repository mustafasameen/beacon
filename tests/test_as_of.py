"""The as-of date: a run answering about a past date must not see the event that followed.

A request can carry an ``as_of`` date. In that run the two sources that reveal events directly,
NHC's storms and NIFC's fire perimeters, keep only records dated strictly before it, and say on
the run's record that they did and how many they removed. Everything here is offline: the two
services are replaced by a fake that serves planted records (a storm and a fire dated after the
cutoff, others before it, and some with no date), the model is a scripted fake, and every storm,
fire, date and request is invented.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

import beacon.sources  # noqa: F401  (registers every source)
from beacon.agent.toolbelt import make_fetch_tool
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sources import base
from beacon.sources.as_of import first_instant, parse_as_of, to_instant
from beacon.sources.registry import get, registered
from tests.test_agent import FakeClient, message, text_block, tool_use_block
from tests.test_run_batch import CODE, REQUEST, _used, batch

AS_OF = "2024-09-20"
NHC = "nhc_active_storms"
NIFC = "nifc_wfigs_fire_perimeters"
#: The only two sources that change with an as-of date.
FILTERED = {NHC, NIFC}


def ms(text: str) -> int:
    """An ISO instant as the epoch milliseconds ArcGIS writes its date fields in."""
    return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp() * 1000)


# -- the planted records ---------------------------------------------------------------------


def _storm(name: str, issued: str | None, *, advisory: str | None = None) -> dict:
    storm = {"id": f"x-{name}", "name": name, "classification": "HU",
             "latitudeNumeric": 25.0, "longitudeNumeric": -80.0}
    if issued:
        storm["lastUpdate"] = issued
    if advisory:
        storm["publicAdvisory"] = {"advNum": "010", "issuance": advisory}
    return storm


#: Kept at 2024-09-20: Early, Late-Night-Before and Advisory-Only. Removed as late: After and
#: On-The-Day. Removed as undated: Undated.
STORMS = [
    _storm("Early", "2024-09-18T15:00:00.000Z"),
    _storm("After", "2024-09-26T09:00:00.000Z"),
    _storm("On-The-Day", "2024-09-20T00:00:00.000Z"),
    _storm("Late-Night-Before", "2024-09-19T23:59:59.000Z"),
    _storm("Advisory-Only", None, advisory="2024-09-10T03:00:00.000Z"),
    _storm("Undated", None),
]
STORMS_KEPT = ["Early", "Late-Night-Before", "Advisory-Only"]


def _fire(name: str, discovered: str | None, created: str | None = None) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [-82.0, 29.0]},
        "properties": {
            "attr_IncidentName": name,
            "attr_POOFips": "12001",
            "attr_FireDiscoveryDateTime": ms(discovered) if discovered else None,
            "poly_CreateDate": ms(created) if created else None,
        },
    }


#: Kept at 2024-09-20: Early, Late-Night-Before and Created-Only. Removed as late: After,
#: On-The-Day and Created-Late. Removed as undated: Undated.
FIRES = [
    _fire("Early", "2024-09-10T12:00:00Z", "2024-09-10T18:00:00Z"),
    _fire("After", "2024-09-25T12:00:00Z", "2024-09-25T13:00:00Z"),
    _fire("On-The-Day", "2024-09-20T00:00:00Z", "2024-09-20T01:00:00Z"),
    _fire("Late-Night-Before", "2024-09-19T23:59:59Z", "2024-09-20T02:00:00Z"),
    _fire("Created-Only", None, "2024-09-01T08:00:00Z"),
    _fire("Created-Late", None, "2024-10-01T08:00:00Z"),
    _fire("Undated", None, None),
]
FIRES_KEPT = ["Early", "Late-Night-Before", "Created-Only"]


class _Response:
    status_code = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, body: dict) -> None:
        self._body = body
        self.text = json.dumps(body)

    def json(self) -> dict:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        return None


class FakeServices:
    """NHC's CurrentStorms.json and NIFC's feature service, serving the planted records.

    The fire service answers like an ArcGIS layer: a count-only request gets the count of every
    feature it holds (dated after the cutoff or not), a paged request gets its page and the
    ``exceededTransferLimit`` flag, and a request that names its columns gets only those.
    """

    def __init__(self, storms=STORMS, fires=FIRES) -> None:
        self.storms, self.fires = storms, fires
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, params: dict | None = None, **_kwargs) -> _Response:
        params = dict(params or {})
        self.calls.append((url, params))
        if "CurrentStorms" in url:
            return _Response({"activeStorms": self.storms})
        assert "WFIGS" in url, f"a request nobody planted a service for: {url}"
        if params.get("returnCountOnly") == "true":
            return _Response({"count": len(self.fires)})
        offset = int(params.get("resultOffset", 0))
        size = params.get("resultRecordCount")
        page = self.fires[offset:offset + int(size)] if size else self.fires
        named = params.get("outFields", "*")
        if named != "*":
            wanted = set(named.split(","))
            page = [{**f, "properties": {k: v for k, v in f["properties"].items() if k in wanted}}
                    for f in page]
        body: dict = {"type": "FeatureCollection", "features": page}
        if size and offset + int(size) < len(self.fires):
            body["properties"] = {"exceededTransferLimit": True}
        return _Response(body)


@pytest.fixture
def services(monkeypatch) -> FakeServices:
    fake = FakeServices()
    monkeypatch.setattr(base.requests, "get", fake.get)
    return fake


def _manifest(as_of: str | None = None) -> Manifest:
    return Manifest(run_id="t", prompt="what happened", as_of=as_of)


def _names(payload, key: str, label: str) -> list[str]:
    records = payload.data[key]
    return [r[label] if key == "activeStorms" else r["properties"][label] for r in records]


# -- the date ---------------------------------------------------------------------------------


def test_the_as_of_date_is_an_iso_calendar_date_and_nothing_looser():
    assert parse_as_of(None) is None
    assert parse_as_of("2024-09-20").isoformat() == "2024-09-20"
    for bad in ("2024-9-20", "20240920", "2024-09-20T10:00:00Z", "yesterday", "2024-02-30", "",
                20240920, datetime(2024, 9, 20)):
        with pytest.raises(ValueError, match="as_of"):
            parse_as_of(bad)


@pytest.mark.parametrize(("value", "expected"), [
    (ms("2024-09-19T12:00:00Z"), "2024-09-19T12:00:00+00:00"),            # epoch milliseconds
    (ms("2024-09-19T12:00:00Z") // 1000, "2024-09-19T12:00:00+00:00"),    # epoch seconds
    (str(ms("2024-09-19T12:00:00Z")), "2024-09-19T12:00:00+00:00"),       # numeric text
    ("2024-09-19T12:00:00.000Z", "2024-09-19T12:00:00+00:00"),
    ("2024-09-19T08:00:00-04:00", "2024-09-19T12:00:00+00:00"),           # a zone is honoured
    ("2024-09-19 12:00:00", "2024-09-19T12:00:00+00:00"),                 # no zone is UTC
    ("2024-09-19", "2024-09-19T00:00:00+00:00"),                          # no time is midnight
])
def test_a_records_date_is_read_whatever_form_the_service_wrote_it_in(value, expected):
    assert to_instant(value).isoformat() == expected


@pytest.mark.parametrize("value", [None, "", "  ", "soon", 0, -5, 20240920, True, float("nan"),
                                   {"a": 1}, [1]])
def test_a_value_that_is_not_a_date_is_not_read_as_one(value):
    assert to_instant(value) is None


def test_the_first_readable_date_wins_and_an_unreadable_one_is_passed_over():
    assert first_instant([None, "soon", "2024-09-01"]).day == 1
    assert first_instant(["2024-09-02", "2024-09-01"]).day == 2
    assert first_instant([None, ""]) is None


# -- storms ----------------------------------------------------------------------------------


def test_a_storm_issued_after_the_cutoff_is_invisible_and_counted(services):
    manifest = _manifest(AS_OF)

    payload = get(NHC)().fetch(manifest)

    names = _names(payload, "activeStorms", "name")
    assert "After" not in names and "On-The-Day" not in names
    assert names == STORMS_KEPT
    assert payload.n_records == 3
    assert payload.as_of == {
        "as_of": AS_OF, "fields": ["lastUpdate", "publicAdvisory.issuance"], "seen": 6,
        "kept": 3, "removed": 3, "removed_after": 2, "removed_undated": 1,
    }


def test_the_cutoff_is_midnight_utc_at_the_start_of_the_as_of_day(services):
    names = _names(get(NHC)().fetch(_manifest(AS_OF)), "activeStorms", "name")

    assert "Late-Night-Before" in names, "one second before midnight is before the date"
    assert "On-The-Day" not in names, "midnight itself is not strictly before it"


def test_the_storm_filter_says_so_on_the_manifest(services):
    manifest = _manifest(AS_OF)

    get(NHC)().fetch(manifest)

    (note,) = [n for n in manifest.notes if "as-of filter applied" in n]
    assert NHC in note and AS_OF in note
    assert "kept 3 of 6" in note and "removed 3" in note
    assert "2 dated on or after" in note and "1 with no usable date" in note
    (entry,) = manifest.as_of_filters
    assert entry["source"] == NHC and entry["removed"] == 3
    (fetch,) = manifest.fetches
    assert fetch.n_records == 3, "the fetch record counts what the run was given"


def test_without_an_as_of_date_every_storm_is_returned_untouched_and_nothing_is_recorded(services):
    manifest = _manifest()

    payload = get(NHC)().fetch(manifest)

    assert payload.data == {"activeStorms": STORMS}
    assert payload.n_records == 6 and payload.as_of is None
    assert manifest.as_of_filters == [] and not any("as-of" in n for n in manifest.notes)
    assert "as_of" not in manifest.to_dict() and "as_of_filters" not in manifest.to_dict()


def test_a_storm_with_no_date_is_dropped_only_in_as_of_mode(services):
    assert "Undated" in _names(get(NHC)().fetch(_manifest()), "activeStorms", "name")
    assert "Undated" not in _names(get(NHC)().fetch(_manifest(AS_OF)), "activeStorms", "name")


def test_a_cutoff_after_every_storm_keeps_them_all_and_still_says_it_ran(services):
    manifest = _manifest("2030-01-01")

    payload = get(NHC)().fetch(manifest)

    assert payload.as_of["kept"] == 5 and payload.as_of["removed_undated"] == 1
    assert manifest.as_of_filters, "a filter that removed little is still recorded"


def test_a_cutoff_before_every_storm_returns_the_empty_list_the_service_returns_when_quiet(
    services,
):
    payload = get(NHC)().fetch(_manifest("2000-01-01"))

    assert payload.data == {"activeStorms": []} and payload.n_records == 0
    assert payload.as_of["removed"] == 6


# -- fires -----------------------------------------------------------------------------------


def test_a_fire_discovered_after_the_cutoff_is_invisible_and_counted(services):
    manifest = _manifest(AS_OF)

    payload = get(NIFC)().fetch(manifest, where="attr_POOFips='12001'")

    names = _names(payload, "features", "attr_IncidentName")
    assert "After" not in names and "On-The-Day" not in names
    assert names == FIRES_KEPT
    assert payload.n_records == 3
    assert payload.as_of == {
        "as_of": AS_OF, "fields": ["attr_FireDiscoveryDateTime", "poly_CreateDate"], "seen": 7,
        "kept": 3, "removed": 4, "removed_after": 3, "removed_undated": 1,
    }


def test_a_fire_with_no_discovery_date_is_dated_by_its_perimeters_creation(services):
    names = _names(get(NIFC)().fetch(_manifest(AS_OF)), "features", "attr_IncidentName")

    assert "Created-Only" in names, "created before the cutoff, so the fire existed before it"
    assert "Created-Late" not in names, "created after it, so nothing shows it began earlier"


def test_the_fire_filter_says_so_on_the_manifest(services):
    manifest = _manifest(AS_OF)

    get(NIFC)().fetch(manifest)

    (note,) = [n for n in manifest.notes if "as-of filter applied" in n]
    assert NIFC in note and "kept 3 of 7" in note and "removed 4" in note
    assert "3 dated on or after" in note and "1 with no usable date" in note
    assert manifest.as_of_filters[0]["source"] == NIFC


def test_without_an_as_of_date_every_fire_is_returned_and_the_request_is_as_it_was(services):
    manifest = _manifest()

    payload = get(NIFC)().fetch(manifest, out_fields="attr_IncidentName")

    assert len(payload.data["features"]) == 7 and payload.as_of is None
    (_, query) = services.calls[0]
    assert query["outFields"] == "attr_IncidentName", "no date field was added to the request"
    assert manifest.as_of_filters == []


def test_a_fire_with_no_date_is_dropped_only_in_as_of_mode(services):
    assert "Undated" in _names(get(NIFC)().fetch(_manifest()), "features", "attr_IncidentName")
    names = _names(get(NIFC)().fetch(_manifest(AS_OF)), "features", "attr_IncidentName")
    assert "Undated" not in names


def test_a_request_that_names_its_columns_still_gets_the_date_fields(services):
    payload = get(NIFC)().fetch(_manifest(AS_OF), out_fields="attr_IncidentName")

    assert [f["properties"]["attr_IncidentName"] for f in payload.data["features"]] == FIRES_KEPT
    (_, query) = services.calls[0]
    assert query["outFields"] == (
        "attr_IncidentName,attr_FireDiscoveryDateTime,poly_CreateDate"
    )


def test_paging_filters_every_page_and_adds_up_what_it_removed(services):
    manifest = _manifest(AS_OF)

    payload = get(NIFC)().fetch_all(manifest, page_size=2)

    assert _names(payload, "features", "attr_IncidentName") == FIRES_KEPT
    assert payload.as_of["seen"] == 7 and payload.as_of["kept"] == 3
    assert payload.as_of["removed"] == 4
    assert len(manifest.as_of_filters) == 4, "one entry for each of the four pages"
    assert sum(e["removed"] for e in manifest.as_of_filters) == 4


def test_a_count_only_query_counts_the_fires_that_remain_and_not_the_ones_after(services):
    manifest = _manifest(AS_OF)

    payload = get(NIFC)().fetch(manifest, count_only=True)

    assert payload.data == {"count": 3} and payload.n_records == 3
    assert payload.as_of["removed"] == 4
    assert not any(q.get("returnCountOnly") for _, q in services.calls), (
        "the service's own count includes the fires dated after the cutoff, so it is not asked"
    )
    assert not any(q.get("returnGeometry") == "true" for _, q in services.calls)


def test_a_count_only_query_is_the_services_own_count_when_there_is_no_as_of_date(services):
    payload = get(NIFC)().fetch(_manifest(), count_only=True)

    assert payload.data == {"count": 7}
    assert any(q.get("returnCountOnly") == "true" for _, q in services.calls)


# -- the sources that do not change ----------------------------------------------------------


def test_only_the_storm_and_fire_sources_filter_by_date():
    assert {n for n, cls in registered().items() if cls.as_of_filtered} == FILTERED


def test_a_source_that_is_not_filtered_returns_exactly_what_it_did_with_an_as_of_date(
    monkeypatch,
):
    features = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": None, "properties": {"GEOID": "12001000100"}},
        {"type": "Feature", "geometry": None, "properties": {"GEOID": "12001000200"}},
    ]}
    monkeypatch.setattr(base.requests, "get", lambda *_a, **_k: _Response(features))

    with_date = get("cdc_svi_tract")().fetch(_manifest(AS_OF), where="STCNTY='12001'")
    without = get("cdc_svi_tract")().fetch(_manifest(), where="STCNTY='12001'")

    assert with_date.data == without.data == features
    assert with_date.as_of is None and with_date.n_records == without.n_records == 2


def test_one_source_object_does_not_carry_one_runs_date_into_another(services):
    source = get(NHC)()

    first = source.fetch(_manifest(AS_OF))
    second = source.fetch(_manifest())

    assert first.n_records == 3 and second.n_records == 6


def test_a_filtered_payload_is_never_written_to_the_cache(tmp_path, services, monkeypatch):
    monkeypatch.setattr(get(NHC), "cacheable", True)
    source = get(NHC)(cache_dir=tmp_path)

    source.fetch(_manifest(AS_OF))
    assert not list(tmp_path.rglob("*.json")), "a payload filtered to a date has no cache key"
    source.fetch(_manifest())
    assert list(tmp_path.rglob("*.json")), "the same source caches when there is no date"


def test_a_date_that_does_not_parse_fails_the_fetch_instead_of_skipping_the_filter(services):
    with pytest.raises(ValueError, match="as_of"):
        get(NHC)().fetch(_manifest("next tuesday"))


# -- through the fetch tool ------------------------------------------------------------------


def test_the_fetch_tool_stages_only_the_records_before_the_date(tmp_path, services):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest(AS_OF))

    storms = tool.handler({"source": NHC})
    fires = tool.handler({"source": NIFC, "params": {"where": "attr_POOFips='12001'"}})

    assert storms["rows"] == 3 and fires["rows"] == 3
    staged = pd.read_parquet(workspace.layers[NHC].path)
    assert list(staged["name"]) == STORMS_KEPT
    layer = gpd.read_parquet(workspace.layers[NIFC].path)
    assert list(layer["attr_IncidentName"]) == FIRES_KEPT
    for result in (storms, fires):
        assert "removed" not in json.dumps(result), "the agent is not told what was held back"


def test_the_fetch_tool_with_no_date_stages_everything(tmp_path, services):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    storms = tool.handler({"source": NHC})
    fires = tool.handler({"source": NIFC, "params": {"where": "attr_POOFips='12001'"}})

    assert storms["rows"] == 6 and fires["rows"] == 7


def test_the_fetch_tools_own_size_probe_never_asks_the_service_for_its_count(tmp_path, services):
    tool = make_fetch_tool(Workspace(tmp_path), _manifest(AS_OF))

    tool.handler({"source": NIFC, "params": {"where": "attr_POOFips='12001'"}})

    assert services.calls, "the service was reached"
    assert not any(q.get("returnCountOnly") for _, q in services.calls)


# -- the batch -------------------------------------------------------------------------------


def _requests_file(tmp_path: Path, as_of) -> Path:
    request = {**REQUEST, "id": "storm-made-up"}
    if as_of is not ...:
        request["as_of"] = as_of
    path = tmp_path / "requests.json"
    path.write_text(json.dumps([request]))
    return path


def test_a_request_may_carry_an_as_of_date_and_a_bad_one_is_refused_before_anything_runs(tmp_path):
    (request,) = batch.load_requests(_requests_file(tmp_path, AS_OF))
    assert request["as_of"] == AS_OF and request["prompt"] == REQUEST["prompt"]

    (request,) = batch.load_requests(_requests_file(tmp_path, None))
    assert request["as_of"] is None
    (request,) = batch.load_requests(_requests_file(tmp_path, ...))
    assert "as_of" not in request

    for bad in ("2024-9-20", "2024-09-20T00:00:00Z", "someday", 20240920, ""):
        with pytest.raises(ValueError, match="as_of"):
            batch.load_requests(_requests_file(tmp_path, bad))


def _agent() -> FakeClient:
    """An agent that fetches the storms and the fires, then runs one cell and stops."""
    return FakeClient([
        _used(message(stop_reason="tool_use", content=[
            tool_use_block("f1", "fetch", {"source": NHC}),
            tool_use_block("f2", "fetch", {"source": NIFC,
                                           "params": {"where": "attr_POOFips='12001'"}}),
        ]), 1000, 100),
        _used(message(stop_reason="tool_use", content=[
            tool_use_block("r1", "run_code", {"code": CODE})]), 1500, 300),
        _used(message(stop_reason="end_turn", content=[text_block("done")]), 1600, 40),
    ])


def _run_batch(tmp_path: Path, as_of, monkeypatch, services) -> Path:
    """A batch from a requests file, each run's spec written to disk and read back by its "child".

    The child is this process: ``run_with_limit`` is replaced by a function that reads the
    ``batch_spec.json`` the batch wrote, as ``--one`` does, and runs it with the scripted agent.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-made-up-key-0001")

    def child(command, _timeout, **_kwargs):
        spec = json.loads(Path(command[-1]).read_text())
        spec.pop("parent_pid")
        batch.run_one(spec, client_factory=lambda _route: _agent())
        return True, 0

    monkeypatch.setattr(batch, "run_with_limit", child)
    out = tmp_path / "batch"
    summary = batch.run_batch(
        batch.load_requests(_requests_file(tmp_path, as_of)), ["anthropic:claude-test"], out=out,
        top_k=2, max_steps=8, measure_noise_floor=False, arm="plain",
    )
    assert summary["ran"] == 1 and summary["failed"] == 0, summary
    return out / "storm-made-up" / batch.safe_name("anthropic:claude-test") / "rep1"


def test_the_date_flows_from_the_requests_file_through_the_spec_into_every_record_of_the_run(
    tmp_path, services, monkeypatch,
):
    run_dir = _run_batch(tmp_path, AS_OF, monkeypatch, services)

    spec = json.loads((run_dir / batch.SPEC_NAME).read_text())
    assert spec["as_of"] == AS_OF and spec["request"]["prompt"] == REQUEST["prompt"]
    done = json.loads((run_dir / batch.DONE_NAME).read_text())
    assert done["status"] == "ok" and done["as_of"] == AS_OF
    sources = {e["source"]: e for e in done["as_of_filters"]}
    assert sources[NHC]["removed"] == 3 and sources[NHC]["kept"] == 3
    assert sources[NIFC]["removed"] == 4 and sources[NIFC]["kept"] == 3
    (line,) = [json.loads(x) for x in (run_dir.parents[2] / batch.LOG_NAME).read_text().splitlines()]
    assert line["as_of"] == AS_OF

    (manifest_path,) = run_dir.glob("manifest-*.json")
    recorded = json.loads(manifest_path.read_text())
    assert recorded["as_of"] == AS_OF
    # One entry for the storms and two for the fires: the fetch tool sizes a fire query before it
    # downloads it, and under a date that size is taken over the same filtered records.
    assert [e["source"] for e in recorded["as_of_filters"]] == [NHC, NIFC, NIFC]
    assert sum("as-of filter applied" in n for n in recorded["notes"]) == 3

    events = [json.loads(x) for x in (run_dir / "transcript.jsonl").read_text().splitlines()]
    (run_event,) = [e for e in events if e["event"] == "run"]
    assert run_event["as_of"] == AS_OF
    assert {e["source"] for e in run_event["as_of_filters"]} == {NHC, NIFC}

    staged = pd.read_parquet(run_dir / "workspace" / f"{NHC}.parquet")
    assert list(staged["name"]) == STORMS_KEPT, "the agent was handed no storm after the date"
    assert run_event["prompt"] == REQUEST["prompt"], "the prompt text is the request's, unchanged"


def test_a_batch_without_an_as_of_date_writes_none_of_it_and_filters_nothing(
    tmp_path, services, monkeypatch,
):
    run_dir = _run_batch(tmp_path, ..., monkeypatch, services)

    assert "as_of" not in json.loads((run_dir / batch.SPEC_NAME).read_text())
    done = json.loads((run_dir / batch.DONE_NAME).read_text())
    assert "as_of" not in done and "as_of_filters" not in done
    (line,) = [json.loads(x) for x in (run_dir.parents[2] / batch.LOG_NAME).read_text().splitlines()]
    assert "as_of" not in line
    (manifest_path,) = run_dir.glob("manifest-*.json")
    recorded = json.loads(manifest_path.read_text())
    assert "as_of" not in recorded and "as_of_filters" not in recorded
    assert not any("as-of" in n for n in recorded["notes"])
    events = [json.loads(x) for x in (run_dir / "transcript.jsonl").read_text().splitlines()]
    (run_event,) = [e for e in events if e["event"] == "run"]
    assert "as_of" not in run_event and "as_of_filters" not in run_event
    staged = pd.read_parquet(run_dir / "workspace" / f"{NHC}.parquet")
    assert len(staged) == 6, "every storm the service held reached the agent"


def test_a_null_as_of_in_a_request_is_the_same_as_none_at_all(tmp_path, services, monkeypatch):
    run_dir = _run_batch(tmp_path, None, monkeypatch, services)

    assert "as_of" not in json.loads((run_dir / batch.SPEC_NAME).read_text())
    assert "as_of" not in json.loads((run_dir / batch.DONE_NAME).read_text())
