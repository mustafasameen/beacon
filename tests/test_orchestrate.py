"""One prompt in, a graded answer out, and what happens when a piece of that is unavailable.

The property worth pinning here is that an absent measurement stays absent. A noise floor that
cannot be measured must not quietly become a plausible default, because every routing decision is
a comparison against it and a substituted floor would make that comparison meaningless while
looking exactly like a real one.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from beacon.agent.orchestrate import (
    NoRegionResolved,
    measure_floor_for,
    region_fips_from,
)
from beacon.manifest import Fetch, Manifest


def _manifest_with(url: str) -> Manifest:
    manifest = Manifest(run_id="t", prompt="t")
    manifest.record_fetch(
        Fetch(source="fema_nri_tract", url=url, ok=True, http_status=200, seconds=0.1)
    )
    return manifest


def test_the_county_is_read_from_what_was_actually_fetched():
    manifest = _manifest_with(
        "https://example.invalid/query?where=STCOFIPS%3D%2748201%27&f=geojson"
    )
    assert region_fips_from(manifest) == "48201"


def test_a_run_whose_fetches_name_no_county_cannot_have_a_floor_measured():
    manifest = _manifest_with("https://example.invalid/query?where=1%3D1")
    with pytest.raises(NoRegionResolved, match="compared against zero"):
        region_fips_from(manifest)


def test_an_unmeasurable_floor_is_reported_absent_rather_than_defaulted():
    """The failure mode this guards: a substituted floor looks identical to a measured one."""
    manifest = _manifest_with("https://example.invalid/query?where=STCOFIPS%3D%2748201%27")
    with patch(
        "beacon.agent.orchestrate.measure_floor", side_effect=RuntimeError("service down")
    ):
        floor, detail = measure_floor_for(manifest, k=20, draws=10)

    assert floor is None
    assert detail is None


def test_a_measured_floor_comes_back_with_its_own_diagnostics():
    manifest = _manifest_with("https://example.invalid/query?where=STCOFIPS%3D%2748201%27")
    with patch(
        "beacon.agent.orchestrate.measure_floor",
        return_value={"floor": 0.5977, "k": 20, "draws": 10},
    ):
        floor, detail = measure_floor_for(manifest, k=20, draws=10)

    assert floor == pytest.approx(0.5977)
    assert detail["draws"] == 10


def test_a_run_with_no_fetches_at_all_reports_absence_not_an_exception():
    """measure_floor_for is the caller-facing path and must not raise on a region it cannot find."""
    manifest = Manifest(run_id="t", prompt="t")
    floor, detail = measure_floor_for(manifest, k=20, draws=10)
    assert floor is None and detail is None


def test_the_county_is_read_from_what_resolve_region_recorded():
    """The manifest's fetch records hold endpoints without query strings, so the filter the
    agent applied is not in them. A live run lost its noise floor to exactly that."""
    manifest = Manifest(run_id="t", prompt="t")
    manifest.note("region resolved: Harris County, TX (state_fips=48, county_fips=201, fips=48201)")
    assert region_fips_from(manifest) == "48201"


def test_the_note_is_preferred_over_a_fetch_url():
    manifest = _manifest_with("https://example.invalid/query?where=STCOFIPS%3D%2712086%27")
    manifest.note("region resolved: Harris County, TX (state_fips=48, county_fips=201, fips=48201)")
    assert region_fips_from(manifest) == "48201"


def test_why_a_floor_could_not_be_measured_is_recorded_on_the_manifest():
    """Three different causes produce the same zero floor; a report must be able to say which."""
    manifest = Manifest(run_id="t", prompt="t")
    manifest.note("region resolved: X (state_fips=48, county_fips=201, fips=48201)")
    with patch(
        "beacon.agent.orchestrate.measure_floor", side_effect=RuntimeError("service down")
    ):
        floor, _ = measure_floor_for(manifest, k=20, draws=5)

    assert floor is None
    assert any("service down" in n for n in manifest.notes)


def test_a_missing_region_also_records_why():
    manifest = Manifest(run_id="t", prompt="t")
    floor, _ = measure_floor_for(manifest, k=20, draws=5)
    assert floor is None
    assert any("noise floor not measured" in n for n in manifest.notes)


# -- picking the analysis to replay ---------------------------------------------------------


def _call(code, *, is_error=False, ok=True):
    """One run_code tool-call record, as the runtime records it."""
    from types import SimpleNamespace

    return SimpleNamespace(
        name="run_code",
        input={"code": code},
        output={"ok": ok, "stdout": "", "stderr": "", "returncode": 0 if ok else 1},
        is_error=is_error,
    )


def _analyst_with(calls):
    from types import SimpleNamespace

    return SimpleNamespace(result=SimpleNamespace(tool_calls=calls))


def test_a_cell_that_ended_in_a_traceback_is_not_replayed():
    """``run_code`` returns a sandbox failure as a value, so is_error is False for a crash.

    A Harris County road-network run replayed a cell calling ``beacon_ws.load_result`` -- which
    does not exist -- and every one of its 729 configurations failed with the same AttributeError.
    The cell counted as successful because the tool call itself had not raised.
    """
    from beacon.agent.orchestrate import _last_successful_code

    analyst = _analyst_with([
        _call("beacon_ws.save_result(f, 'GEOID', 's', 'w', 'tracts', geometry_from=None, headline='top units cluster in the highest-loss tracts')"),
        _call("beacon_ws.load_result()\nbeacon_ws.save_result(f, 'a', 'b', 'c', 'd', geometry_from=None, headline='top units cluster in the highest-loss tracts')", ok=False),
    ])

    assert "load_result" not in _last_successful_code(analyst)


def test_an_exploratory_cell_is_not_replayed_even_if_it_ran_last():
    """The analysis is the cell that produced the answer, not the last one to succeed."""
    from beacon.agent.orchestrate import _last_successful_code

    analyst = _analyst_with([
        _call("beacon_ws.save_result(frame, 'GEOID', 'score', 'what', 'tracts', geometry_from=None, headline='top units cluster in the highest-loss tracts')"),
        _call("print(frame.columns)"),
    ])

    assert "save_result" in _last_successful_code(analyst)


def test_no_replayable_analysis_is_an_error_not_a_silent_empty_sweep():
    from beacon.agent.orchestrate import _last_successful_code
    from beacon.errors import BeaconError

    analyst = _analyst_with([_call("print('just looking')")])

    with pytest.raises(BeaconError, match="no run_code call both executed"):
        _last_successful_code(analyst)


def test_geometry_is_found_when_the_analysis_renamed_the_column(tmp_path, monkeypatch):
    """The values are the join; the column name is only a label for them.

    Live on 21 Aug: the analysis scored tracts under `tract_id`, every staged layer called it
    `GEOID`, and the name-keyed search found nothing -- costing that run its geojson, its
    priority map and its selection-frequency map in one go, while reporting only that no layer
    "carries a 'tract_id' column".
    """
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from beacon.agent import orchestrate

    ids = [f"1200{i:03d}" for i in range(10)]
    layer_frame = gpd.GeoDataFrame(
        {"GEOID": ids, "other": list(range(10))},
        geometry=[Point(i, i) for i in range(10)], crs="EPSG:4326",
    )
    path = tmp_path / "tracts.parquet"
    layer_frame.to_parquet(path)

    class _Layer:
        name, format, fields = "tracts", "geoparquet", ("GEOID", "other")
    _Layer.path = path

    class _WS:
        layers = {"tracts": _Layer()}

    class _Manifest:
        def __init__(self): self.notes = []
        def note(self, m): self.notes.append(m)

    class _Analyst:
        ranking = pd.DataFrame({"unit": ids, "score": range(10)})

    class _Run:
        workspace, manifest, analyst = _WS(), _Manifest(), _Analyst()

    run = _Run()
    monkeypatch.setattr(orchestrate, "result_meta_of", lambda _r: {"unit_column": "tract_id"})

    geometry = orchestrate._geometry_for(run)

    assert geometry is not None, "renaming the column must not lose the geometry"
    assert set(geometry["unit"]) >= set(ids)
    assert any("by value" in n for n in run.manifest.notes), "the fallback must say it was used"
