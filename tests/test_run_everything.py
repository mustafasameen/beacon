"""The whole run, driven end to end: analyse, replay, grade, write.

Every other test in this suite exercises one stage. This one calls the function the CLI and both
interfaces call, with a real sandbox and real staged data, and checks that a complete answer
survives all the way to files on disk.

The seams between stages are what it covers. Each stage can be correct on its own while the
handover between two of them is not: the analysis saves an answer in one form and the replay
looks for another, and both halves pass their own tests. That mismatch is invisible to a test
that stops at a stage boundary, and both answer shapes are run here for exactly that reason.
"""

from __future__ import annotations

import json

import geopandas as gpd
import pytest
from shapely.geometry import Point

from beacon.agent.orchestrate import run_everything, write_outputs
from beacon.agent.runtime import AgentRuntime
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, text_block, tool_use_block


def _tracts(n: int = 12) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "GEOID": [f"48201{i:04d}" for i in range(n)],
            "svi": [round(((i * 17) % 100) / 100, 2) for i in range(n)],
            "eal": [float((i * 37) % 500) * 100 + 500 for i in range(n)],
        },
        geometry=[Point(i % 4, i // 4) for i in range(n)],
        crs="EPSG:4326",
    )


def _scripted(code: str) -> AgentRuntime:
    """A runtime that declares nothing open, runs one cell, and stops."""
    responses = [
        message(stop_reason="tool_use", content=[
            tool_use_block("d1", "declare_open_questions", {"has_open_questions": False})]),
        message(stop_reason="tool_use", content=[
            tool_use_block("c1", "record_choice", {
                "name": "weighting", "taken": 0.5, "alternatives": [0.2],
                "kind": "technical", "rationale": "how the two inputs are balanced"})]),
        message(stop_reason="tool_use", content=[tool_use_block("r1", "run_code", {"code": code})]),
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]
    return AgentRuntime(client=FakeClient(responses), max_steps=8)


RANKING = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "w = beacon_ws.choice('weighting', 0.5)\n"
    "t['score'] = t['svi'] * w + (t['eal'] / t['eal'].max()) * (1 - w)\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'census tracts',\n"
    "    geometry_from='tracts', headline='the eastern tracts carry the most.')\n"
)

QUANTITY = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "cut = beacon_ws.choice('weighting', 0.5)\n"
    "beacon_ws.save_number(int((t['svi'] > cut).sum()), 'tracts above the vulnerability cut')\n"
)


def _run(tmp_path, code):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        return run_everything(
            prompt="which tracts carry the most risk?",
            runtime=_scripted(code),
            workspace=workspace,
            sandbox=sandbox,
            manifest=Manifest(run_id="t", prompt="which tracts carry the most risk?"),
            k=4,
            measure_noise_floor=False,
        )


def test_a_ranked_answer_survives_the_whole_run(tmp_path):
    run = _run(tmp_path, RANKING)

    assert len(run.analyst.ranking) == 12
    assert run.sweep.results and all(r.ok for r in run.sweep.results)
    assert {e.choice for e in run.verified.sensitivity.effects} == {"weighting"}


def test_a_quantity_answer_survives_the_whole_run(tmp_path):
    """A quantity is saved by a different call than a ranking, and the replay has to find the
    cell that produced it either way."""
    run = _run(tmp_path, QUANTITY)

    assert run.analyst.result_meta["kind"] == "number"
    assert run.sweep.results and all(r.ok for r in run.sweep.results)
    # Varying the cut changes the count, so the choice must not read as inert.
    assert {r.value for r in run.sweep.results} != {run.analyst.result_meta["value"]}


@pytest.mark.parametrize("code", [RANKING, QUANTITY], ids=["ranking", "quantity"])
def test_the_run_writes_files_a_person_can_open(tmp_path, code):
    """Not source inspection: the writers are called and their output is read back."""
    run = _run(tmp_path, code)
    out = tmp_path / "out"
    written = write_outputs(run, out, model="a-model")

    report = (out / "report.md").read_text()
    assert report.startswith("# BEACON run report")
    assert "which tracts carry the most risk?" in report

    transcript = [json.loads(line) for line in (out / "transcript.jsonl").read_text().splitlines()]
    assert transcript[0]["event"] == "run"
    assert transcript[0]["prompt"] == "which tracts carry the most risk?"

    assert (out / "ranking.csv").exists()
    assert (out / "sweep.csv").exists()
    assert any(p.name.startswith("manifest-") for p in out.iterdir())
    assert written["report"].exists()


def test_the_delivered_answer_survives_the_sweep_that_overwrites_the_workspace(tmp_path):
    """Every replay configuration rewrites the workspace's result files, so after a run those
    describe the last configuration rather than the answer delivered. The run directory keeps
    its own copy, and anything reading afterwards must read that one."""
    import json

    run = _run(tmp_path, RANKING)
    out = tmp_path / "out"
    write_outputs(run, out, model="a-model")

    delivered = json.loads((out / "answer.json").read_text())
    assert delivered["unit_column"] == "GEOID"
    assert delivered["headline"].startswith("the eastern tracts")

    workspace_copy = json.loads((tmp_path / "result_meta.json").read_text())
    assert set(delivered) >= {"kind", "unit_column", "score_column"}
    assert workspace_copy["kind"] == delivered["kind"]


def test_the_floor_reaches_disk_as_a_distribution_not_a_sentence(tmp_path):
    """The report quotes one number out of a thousand draws. A band cannot be drawn from a
    sentence, and a reader cannot check which percentile was quoted, so the whole record is
    written beside the answer."""
    import json

    run = _run(tmp_path, RANKING)
    run.floor_detail = {"floor": 0.31, "p50": 0.31, "p90": 0.44, "p95": 0.5, "max": 0.7,
                        "identical_share": 0.12, "is_lower_bound": True}
    out = tmp_path / "out"
    written = write_outputs(run, out, model="a-model")

    recorded = json.loads(written["noise_floor"].read_text())

    assert recorded["p50"] == 0.31 and recorded["p95"] == 0.5    # both ends of the band
    assert recorded["is_lower_bound"] is True


def test_a_run_with_no_measured_floor_writes_no_floor_file(tmp_path):
    """The null case: a floor that could not be measured must leave nothing behind, rather than
    an empty file a reader would take for a measurement of zero."""
    run = _run(tmp_path, RANKING)          # _run measures no floor
    written = write_outputs(run, tmp_path / "out", model="a-model")

    assert run.floor_detail is None
    assert "noise_floor" not in written
    assert not (tmp_path / "out" / "noise_floor.json").exists()
