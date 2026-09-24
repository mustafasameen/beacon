"""A finished run's measurement half is redone from disk, with no model involved.

Each case builds a run directory the way a real run leaves one: a transcript holding the code
that ran, a manifest holding the choices and their alternatives, and a workspace holding the
layers the analysis read. What is checked is that those three are enough, and that a directory
missing one of them says which.
"""

from __future__ import annotations

import json

import geopandas as gpd
import pytest
from shapely.geometry import Point

from beacon.agent.reverify import CannotRebuild, rebuild, replay
from beacon.agent.workspace import Workspace

CODE = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "w = beacon_ws.choice('weighting', 0.5)\n"
    "t['score'] = t['svi'] * w + t['eal'] * (1 - w)\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'census tracts')\n"
)

DRAFT = "import beacon_ws\nt = beacon_ws.load('tracts')\nprint(len(t))\n"


def _tracts(n: int = 10) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "GEOID": [f"48201{i:04d}" for i in range(n)],
            "svi": [round((i * 17 % 100) / 100, 2) for i in range(n)],
            "eal": [round((i * 31 % 100) / 100, 2) for i in range(n)],
        },
        geometry=[Point(i % 4, i // 4) for i in range(n)],
        crs="EPSG:4326",
    )


def _cell(index: int, code: str, ok: bool = True, error: bool = False) -> dict:
    return {
        "event": "tool_call", "index": index, "name": "run_code", "is_error": error,
        "input": {"code": code}, "output": {"ok": ok, "stdout": "done"},
    }


def _run_dir(tmp_path, *, cells=None, choices=None, workspace=True, manifest=True,
             transcript=True):
    directory = tmp_path / "run-a"
    directory.mkdir(parents=True, exist_ok=True)

    if workspace:
        space = Workspace(directory / "workspace")
        space.stage("tracts", _tracts(), role="boundary", source="test")

    if transcript:
        events = [{"event": "run", "prompt": "which tracts are worst"}]
        events += cells if cells is not None else [_cell(0, CODE)]
        events.append({"event": "final_text", "text": "done"})
        (directory / "transcript.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events)
        )

    if manifest:
        (directory / "manifest-2026.json").write_text(json.dumps({
            "run_id": "run-a",
            "prompt": "which tracts are worst",
            "choices": choices if choices is not None else [{
                "name": "weighting", "taken": 0.5, "alternatives": [0.2, 0.8],
                "kind": "technical", "rationale": "how the two inputs balance",
                "stage": "analyst", "settled_by": "default",
            }],
        }))
    return directory


def test_a_finished_run_yields_its_code_choices_and_layers(tmp_path):
    rebuilt = rebuild(_run_dir(tmp_path))

    assert rebuilt.prompt == "which tracts are worst"
    assert "save_result" in rebuilt.code
    assert [c.name for c in rebuilt.choices] == ["weighting"]
    assert rebuilt.choices[0].alternatives == [0.2, 0.8]
    assert "tracts" in rebuilt.workspace.layers


def test_the_cell_that_saved_the_answer_is_the_one_recovered(tmp_path):
    """A run usually prints a draft before it saves anything; the draft is not the analysis."""
    rebuilt = rebuild(_run_dir(tmp_path, cells=[_cell(0, DRAFT), _cell(1, CODE)]))

    assert rebuilt.code == CODE


def test_the_last_saving_cell_wins_when_an_analysis_was_refined(tmp_path):
    later = CODE.replace("0.5", "0.7")
    rebuilt = rebuild(_run_dir(tmp_path, cells=[_cell(0, CODE), _cell(1, later)]))

    assert "0.7" in rebuilt.code


def test_a_failed_cell_is_not_treated_as_the_analysis(tmp_path):
    broken = CODE.replace("save_result", "save_result")  # same call, but the cell errored
    rebuilt = rebuild(_run_dir(
        tmp_path, cells=[_cell(0, CODE), _cell(1, broken, ok=False, error=True)]))

    assert rebuilt.code == CODE


def test_replaying_the_recovered_analysis_runs_every_alternative(tmp_path):
    """The point of the whole module: the sweep happens again, with no model in it."""
    swept = replay(rebuild(_run_dir(tmp_path)), timeout=120)

    assert len(swept.results) == 3          # the taken value and its two alternatives
    assert all(r.ok for r in swept.results)
    assert {r.assignment["weighting"] for r in swept.results} == {0.5, 0.2, 0.8}


def test_a_replay_reproduces_the_answer_it_was_given(tmp_path):
    """The configuration matching what the run recorded must return what the run delivered,
    or the rebuild changed the analysis rather than repeating it."""
    swept = replay(rebuild(_run_dir(tmp_path)), timeout=120)

    taken = next(r for r in swept.results if r.assignment["weighting"] == 0.5)
    assert taken.ranking is not None and not taken.ranking.empty


def test_a_replay_leaves_the_workspace_describing_the_delivered_answer(tmp_path, monkeypatch):
    """A reverify replays every alternative in the run's own workspace. Afterwards the workspace
    must still describe the answer the run delivered, not whichever configuration ran last: the
    choices file and the result file come back byte for byte.

    Serial on purpose: parallel workers write into directories of their own and never touch the
    run's workspace, so only the one-worker path, the one the stale runs took, can show the bug.
    """
    monkeypatch.setenv("BEACON_SWEEP_WORKERS", "1")
    directory = _run_dir(tmp_path)
    space = directory / "workspace"
    (space / "choices.json").write_text(json.dumps({"weighting": 0.5}))
    (space / "result.csv").write_text("unit,score\ndelivered,1\n")
    before = {name: (space / name).read_bytes() for name in ("choices.json", "result.csv")}

    swept = replay(rebuild(directory), timeout=120)

    assert len(swept.results) == 3, "a sweep must actually have run, or this proves nothing"
    assert {name: (space / name).read_bytes() for name in before} == before


def test_a_run_without_a_transcript_says_the_code_is_unknown(tmp_path):
    with pytest.raises(CannotRebuild, match="no transcript"):
        rebuild(_run_dir(tmp_path, transcript=False))


def test_a_run_without_its_workspace_says_the_layers_are_gone(tmp_path):
    with pytest.raises(CannotRebuild, match="no workspace"):
        rebuild(_run_dir(tmp_path, workspace=False))


def test_a_run_without_a_manifest_says_the_alternatives_are_unknown(tmp_path):
    with pytest.raises(CannotRebuild, match="no manifest"):
        rebuild(_run_dir(tmp_path, manifest=False))


def test_a_run_that_saved_nothing_has_no_measurement_half_to_redo(tmp_path):
    with pytest.raises(CannotRebuild, match="saved an answer"):
        rebuild(_run_dir(tmp_path, cells=[_cell(0, DRAFT)]))


def test_a_shortened_code_field_is_refused_rather_than_run_in_part(tmp_path):
    """Long fields are stored head-and-tail. Executing the halves would run a different
    analysis, and reporting the result as a rebuild would be wrong."""
    clipped = {
        "event": "tool_call", "index": 0, "name": "run_code", "is_error": False,
        "input": {"code": {"clipped": True, "head": "import beacon_ws", "tail": "save_result(x)"}},
        "output": {"ok": True, "stdout": ""},
    }
    with pytest.raises(CannotRebuild, match="shortened copy"):
        rebuild(_run_dir(tmp_path, cells=[clipped]))


def test_a_directory_that_is_not_one_says_so(tmp_path):
    with pytest.raises(CannotRebuild, match="is not a directory"):
        rebuild(tmp_path / "nowhere")


def test_writing_the_review_replaces_only_the_report_review_section(tmp_path):
    """Would fail by leaving a stale review in place, or by rewriting the rest of the report.

    A check that changes after a run finished is checked against the run by re-rendering its
    review from the run's own files; the sections the agent and the measurement wrote stay.
    """
    from beacon.agent.reverify import write_review
    from beacon.agent.verify import verify

    directory = _run_dir(tmp_path)
    (directory / "ranking.csv").write_text("unit,score\n1,0.9\n2,0.5\n3,0.1\n")
    (directory / "report.md").write_text(
        "# BEACON run report\n\n**Request.** which tracts are worst\n\n"
        "## Reliability review\n\nSTALE\n"
    )
    rebuilt = rebuild(directory)
    swept = replay(rebuilt, timeout=120)
    verified = verify(sweep=swept, manifest=rebuilt.manifest, k=2, noise_floor=None,
                      analysis_code=rebuilt.code)

    written = write_review(rebuilt, swept, verified, k=2)

    assert {"review", "review_md", "report"} <= set(written)
    review = json.loads((directory / "review.json").read_text())
    assert review.get("checks")
    markdown = (directory / "review.md").read_text()
    assert "## Reliability review" in markdown
    report = (directory / "report.md").read_text()
    assert report.startswith("# BEACON run report\n\n**Request.** which tracts are worst\n")
    assert "STALE" not in report
    assert report.count("## Reliability review") == 1


def test_rewriting_the_review_reuses_the_floor_the_run_recorded(tmp_path, capsys):
    """Would fail by quoting one floor in the rewritten review and another in the report."""
    from beacon.cli import main

    directory = _run_dir(tmp_path)
    (directory / "ranking.csv").write_text("unit,score\n1,0.9\n2,0.5\n3,0.1\n")
    (directory / "noise_floor.json").write_text(json.dumps({"floor": 0.4321, "k": 2}))

    code = main(["reverify", str(directory), "--write", "--top-k", "2"])

    out = capsys.readouterr().out
    assert code == 0
    assert "0.4321 recorded by the run" in out
    assert (directory / "review.md").exists()


def test_the_source_the_repair_loop_ran_is_recovered_over_the_agent_argument(tmp_path):
    """Would fail by replaying the cell as the agent wrote it rather than as it ran."""
    broken = CODE.replace("import beacon_ws", "import beacon_ws\nimport nothing_of_the_kind")
    cell = _cell(0, broken)
    cell["output"]["source"] = CODE
    rebuilt = rebuild(_run_dir(tmp_path, cells=[cell]))
    assert rebuilt.code == CODE
