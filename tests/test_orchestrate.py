"""One prompt in, a graded answer out, and what happens when a piece of that is unavailable.

The property worth pinning here is that an absent measurement stays absent. A noise floor that
cannot be measured must not quietly become a plausible default, because every routing decision is
a comparison against it and a substituted floor would make that comparison meaningless while
looking exactly like a real one.
"""

from __future__ import annotations

from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from beacon.agent import orchestrate
from beacon.agent.orchestrate import measure_run_floor
from beacon.manifest import Manifest

# -- the run's own noise floor ----------------------------------------------------------------


def _staged_layer(n: int = 30) -> gpd.GeoDataFrame:
    """A staged SVI layer on two index variables, published as CDC does, with margins."""
    rng = np.random.default_rng(3)
    data: dict[str, object] = {"FIPS": [f"48201{i:06d}" for i in range(n)]}
    for v in ("POV150", "MINRTY"):
        ep = np.round(rng.uniform(1.0, 60.0, size=n), 1)
        data[f"EP_{v}"] = ep
        data[f"MP_{v}"] = np.full(n, 6.0)
        data[f"EPL_{v}"] = np.round((ep / 60.0) ** 2, 4)
    frame = pd.DataFrame(data)
    frame["SPL_THEMES"] = frame["EPL_POV150"] + frame["EPL_MINRTY"]
    frame["RPL_THEMES"] = np.round(frame["SPL_THEMES"].rank(pct=True), 4)
    return gpd.GeoDataFrame(frame, geometry=[Point(i, 0) for i in range(n)], crs="EPSG:4326")


def _replay_by_index(sandbox, workspace, code, assignment):
    """Stands in for replaying the delivered analysis: rank the staged SVI layer by RPL_THEMES."""
    import json

    index = json.loads((workspace.directory / "layers.json").read_text())
    path = next(e["path"] for e in index.values() if e.get("source") == "cdc_svi_tract")
    path = path if path.startswith("/") else str(workspace.directory / path)
    layer = pd.read_parquet(path)
    order = layer.sort_values(["RPL_THEMES", "FIPS"], ascending=[False, True])["FIPS"]
    return SimpleNamespace(ok=True, top_k=lambda k: [str(u) for u in order.head(k)])


def _staged_workspace(tmp_path, name: str = "svi"):
    import json

    layer = _staged_layer()
    layer.to_parquet(tmp_path / f"{name}.parquet", index=False)
    (tmp_path / "result.csv").write_text("unit,score\nx,1\n")
    (tmp_path / "layers.json").write_text(json.dumps(
        {name: {"path": f"{name}.parquet", "format": "geoparquet", "source": "cdc_svi_tract"}}))
    return SimpleNamespace(directory=tmp_path), layer


def _sandbox(tmp_path):
    from beacon.sandbox import ExecutionSandbox

    return ExecutionSandbox(timeout=30, workdir=tmp_path)


def test_a_run_that_staged_no_margins_has_no_floor_and_says_why(tmp_path):
    # Nothing to resample: a floor of zero would let every movement clear it, so none is reported.
    manifest = Manifest(run_id="t", prompt="t")
    floor, detail, frame, resample = measure_run_floor(
        manifest, workspace=SimpleNamespace(directory=tmp_path), sandbox=None, code="",
        delivered=["a"], k=5, draws=10,
    )
    assert floor is None and frame is None and resample is None
    assert detail == {
        "floor": None,
        "reason": "no input this run staged publishes a margin of error",
        "k": 5,
        "answer_kind": "ranking",
    }
    assert any(n.startswith("noise floor not measured: no input") for n in manifest.notes)


def test_the_run_floor_replays_the_delivered_analysis_and_puts_everything_back(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_by_index)
    workspace, layer = _staged_workspace(tmp_path)
    before = {name: (tmp_path / name).read_bytes() for name in ("svi.parquet", "result.csv")}
    delivered = _replay_by_index(None, workspace, "", {}).top_k(5)
    manifest = Manifest(run_id="t", prompt="t")

    floor, detail, frame, resample = measure_run_floor(
        manifest, workspace=workspace, sandbox=_sandbox(tmp_path), code="", delivered=delivered, k=5,
        draws=30,
    )

    assert floor is not None and floor > 0.0
    assert detail["standard_error"] > 0.0 and detail["draws"] == 30
    assert detail["k"] == 5 and detail["answer_kind"] == "ranking"
    assert len(resample(0)) == 5 and list(frame["FIPS"]) == list(layer["FIPS"])
    assert {name: (tmp_path / name).read_bytes() for name in before} == before


def test_a_floor_that_cannot_reproduce_the_answer_is_absent_and_nothing_is_left_changed(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_by_index)
    workspace, _layer = _staged_workspace(tmp_path)
    before = (tmp_path / "svi.parquet").read_bytes()
    manifest = Manifest(run_id="t", prompt="t")

    floor, detail, frame, resample = measure_run_floor(
        manifest, workspace=workspace, sandbox=_sandbox(tmp_path), code="",
        delivered=["not", "delivered"], k=5, draws=10,
    )

    assert (floor, frame, resample) == (None, None, None)
    assert detail["floor"] is None and detail["reason"].startswith("the replays failed: ")
    assert detail["k"] == 5 and detail["answer_kind"] == "ranking"
    assert any("noise floor not measured" in n for n in manifest.notes)
    assert (tmp_path / "svi.parquet").read_bytes() == before


def test_the_svi_layer_is_found_by_its_source_whatever_the_analysis_named_it(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_by_index)
    workspace, _layer = _staged_workspace(tmp_path, name="svi_harris")
    delivered = _replay_by_index(None, workspace, "", {}).top_k(5)

    floor, detail, _frame, _resample = measure_run_floor(
        Manifest(run_id="t", prompt="t"), workspace=workspace, sandbox=_sandbox(tmp_path), code="",
        delivered=delivered, k=5, draws=20,
    )

    assert floor is not None and floor > 0.0 and "reason" not in detail


def test_a_single_number_answer_has_no_set_distance_floor(tmp_path):
    workspace, _layer = _staged_workspace(tmp_path)
    manifest = Manifest(run_id="t", prompt="t")

    result = measure_run_floor(manifest, workspace=workspace, sandbox=None, code="", delivered=["a"],
                               k=5, draws=20, answer_is_number=True)

    reason = "the answer is a single number, not a set of units"
    expected = {"floor": None, "reason": reason, "k": 5, "answer_kind": "number"}
    assert result == (None, expected, None, None)
    assert any("single number" in n for n in manifest.notes)


def test_a_replay_that_rewrites_a_file_cannot_change_the_delivered_workspace(tmp_path):
    import json

    from beacon.agent.replay import _worker_slots
    from beacon.agent.workspace import Workspace

    (tmp_path / "svi.parquet").write_bytes(b"layer")
    (tmp_path / "figure.png").write_bytes(b"delivered figure")
    (tmp_path / "layers.json").write_text(json.dumps({"svi": {"path": "svi.parquet", "format": "geoparquet"}}))
    with _worker_slots(Workspace(tmp_path), _sandbox(tmp_path), 2) as slots:
        for worker_workspace, _sb in slots:
            (worker_workspace.directory / "figure.png").write_bytes(b"replayed figure")
            assert (worker_workspace.directory / "svi.parquet").is_symlink()
    assert (tmp_path / "figure.png").read_bytes() == b"delivered figure"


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


# --------------------------------------------------------------------------------------
# Every way of handing an answer back has to be recognised by everything that looks for one
# --------------------------------------------------------------------------------------


def test_every_answer_call_is_recognised_by_the_gate_and_the_replay():
    """Two places decide which cell produced the answer, and they must agree with the
    workspace about what the answer calls are.

    They answer different questions -- which cell to gate for unbound choices, and which cell to
    re-execute under each configuration -- so they are separate functions, and a shape either one
    does not know about produces a complete analysis the run cannot then use. The failure is not
    an exception at the call site: the analysis finishes, the answer is on disk, and the run dies
    afterwards looking for a cell it does not recognise.
    """
    import inspect
    import re

    from beacon.agent.analyst import ANSWER_CALLS, _saves_the_answer
    from beacon.agent.orchestrate import _last_successful_code
    from beacon.agent.workspace import _HELPER

    # The workspace is the authority: whatever it defines as a save_* entry point is an answer.
    defined = {
        name for name in re.findall(r"^def (save_\w+)", _HELPER, re.M)
    }
    assert defined, "no save_* entry points found in the workspace helper"
    assert defined == set(ANSWER_CALLS), (
        f"the workspace defines {sorted(defined)} but ANSWER_CALLS is {sorted(ANSWER_CALLS)}; "
        "a shape missing here completes its analysis and then cannot be used"
    )

    for call in ANSWER_CALLS:
        assert _saves_the_answer(f"import beacon_ws\nbeacon_ws.{call}(x)\n"), (
            f"the binding gate does not recognise {call}"
        )

    # The replay selects by substring over the submitted source; it must cover the same set.
    source = inspect.getsource(_last_successful_code)
    assert "ANSWER_CALLS" in source, (
        "the replay hard-codes which call produces the answer instead of reading the shared set"
    )


def test_a_quantity_answer_reaches_the_replay(tmp_path):
    """The end this break lived at: the analysis runs, the number is saved, and the run then
    has to be able to find the cell that produced it."""
    from types import SimpleNamespace

    from beacon.agent.orchestrate import _last_successful_code

    quantity_cell = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "beacon_ws.save_number(int((t['svi'] > 0.5).sum()), 'tracts above the cut')\n"
    )
    analyst = SimpleNamespace(result=SimpleNamespace(tool_calls=[
        _call("import beacon_ws\nt = beacon_ws.load('tracts')\nprint(t.columns)"),
        _call(quantity_cell),
    ]))

    assert _last_successful_code(analyst) == quantity_cell
