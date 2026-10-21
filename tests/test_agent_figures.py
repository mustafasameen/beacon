"""The agent's figures: copied out of the workspace, and the delivered analysis's own.

The sandbox's working directory is the workspace, so a figure the agent saves with a bare name is
there and not in the run directory. ``write_outputs`` copies the image files into
``agent_figures/``. The sweep re-executes the agent's code in that same workspace whenever it runs
one configuration at a time, and again while it screens a large design, so a figure drawn from a
choice would be left holding the last configuration's. The sweep puts the delivered figures back,
and the tests here hold it to that with code whose figure depends on a choice.

Every run is scripted and invented, with a real sandbox and nothing from a model or the network.
"""

from __future__ import annotations

import json

import pytest

from beacon.agent.orchestrate import AGENT_FIGURES, run_everything, write_outputs
from beacon.agent.replay import restore_delivered_state, snapshot_delivered_state
from beacon.agent.runtime import AgentRuntime
from beacon.agent.workspace import Workspace, figure_files
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, text_block, tool_use_block
from tests.test_run_everything import _tracts

PNG_HEAD = "b'\\x89PNG\\r\\n\\x1a\\n'"

#: A ranking that reads two choices, then saves a figure whose bytes say which values it ran under.
ANALYSIS = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "w = beacon_ws.choice('weighting', 0.5)\n"
    "b = beacon_ws.choice('buffer', 1)\n"
    "t['score'] = t['svi'] * w + (t['eal'] / t['eal'].max()) * (1 - w) + b * 0.001 * t['svi']\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'census tracts',\n"
    "    geometry_from='tracts', headline='the eastern tracts carry the most.')\n"
)

#: One figure under a fixed name, drawn from both choices.
FIXED_NAME = ANALYSIS + (
    f"open('weights.png', 'wb').write({PNG_HEAD} + ('w=%s b=%s' % (w, b)).encode())\n"
)

#: One figure whose name depends on a choice, so each configuration adds a file of its own.
NAME_FROM_CHOICE = (
    ANALYSIS + f"open('weights_%s.png' % w, 'wb').write({PNG_HEAD} + ('w=%s' % w).encode())\n"
)

DELIVERED = b"\x89PNG\r\n\x1a\nw=0.5 b=1"


def _scripted(code: str) -> AgentRuntime:
    """An agent that declares nothing open, records two choices, runs one cell and stops."""

    def record(block, name, taken, alternative, why):
        return message(stop_reason="tool_use", content=[tool_use_block(block, "record_choice", {
            "name": name, "taken": taken, "alternatives": [alternative],
            "kind": "technical", "rationale": why})])

    responses = [
        message(stop_reason="tool_use", content=[
            tool_use_block("d1", "declare_open_questions", {"has_open_questions": False})]),
        record("c1", "weighting", 0.5, 0.2, "how the two inputs are balanced"),
        record("c2", "buffer", 1, 2, "how wide the buffer is"),
        message(stop_reason="tool_use", content=[tool_use_block("r1", "run_code", {"code": code})]),
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]
    return AgentRuntime(client=FakeClient(responses), max_steps=10)


def _run(tmp_path, code, **kwargs):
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
            **kwargs,
        )


def _names(folder):
    return sorted(p.name for p in folder.iterdir())


def _stage_by_hand(directory, name):
    """Index a file of the workspace as a staged layer, as a layer with an image suffix would be."""
    (directory / name).write_bytes(b"a staged layer")
    index = json.loads((directory / "layers.json").read_text())
    index["overlay"] = {"path": name, "format": "png", "rows": 0, "fields": [], "epsg": None,
                        "role": "boundary", "source": "made up"}
    (directory / "layers.json").write_text(json.dumps(index))


# -- what is copied ---------------------------------------------------------------------------


def test_the_image_files_the_agent_saved_are_copied_with_their_names_and_nothing_else(tmp_path):
    code = ANALYSIS + (
        "import os\n"
        "for name in ('a.png', 'b.jpg', 'c.jpeg', 'd.svg', 'e.pdf', 'Upper.PNG', 'notes.txt',\n"
        "             'table.csv', 'data.bin', 'chart.png.bak'):\n"
        "    open(name, 'wb').write(b'bytes of ' + name.encode())\n"
        "os.makedirs('inner', exist_ok=True)\n"
        "open('inner/hidden.png', 'wb').write(b'a figure below the top level')\n"
    )
    run = _run(tmp_path, code)
    written = write_outputs(run, tmp_path / "out", model="a-model")

    folder = tmp_path / "out" / AGENT_FIGURES
    assert _names(folder) == ["Upper.PNG", "a.png", "b.jpg", "c.jpeg", "d.svg", "e.pdf"]
    for path in folder.iterdir():
        assert path.read_bytes() == b"bytes of " + path.name.encode()
    # Nothing the agent drew lands loose in the run directory, and the layers stay where they are.
    assert not list((tmp_path / "out").glob("a.png"))
    assert "tracts.parquet" not in _names(folder)
    assert (tmp_path / "tracts.parquet").exists()
    assert written["figure 1"].parent == folder


def test_a_staged_layer_with_an_image_suffix_and_a_link_are_not_figures(tmp_path):
    """Layers are told apart by the workspace's own index, whether it records a path as relative
    or absolute."""
    Workspace(tmp_path)
    _stage_by_hand(tmp_path, "overlay.png")
    (tmp_path / "drawn.png").write_bytes(b"drawn")
    (tmp_path / "absolute.png").write_bytes(b"also a staged layer")
    index = json.loads((tmp_path / "layers.json").read_text())
    index["absolute"] = dict(index["overlay"], path=str(tmp_path / "absolute.png"))
    (tmp_path / "layers.json").write_text(json.dumps(index))
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    outside.write_bytes(b"outside the workspace")
    (tmp_path / "linked.png").symlink_to(outside)

    figures = figure_files(tmp_path)

    assert [p.name for p in figures] == ["drawn.png"]


def test_a_directory_that_is_not_there_has_no_figures(tmp_path):
    assert figure_files(tmp_path / "nowhere") == []


def test_the_first_figure_registered_is_one_that_can_be_shown_and_a_pdf_comes_after(tmp_path):
    code = ANALYSIS + (
        "open('a_vector.pdf', 'wb').write(b'pdf')\n"
        f"open('z_plot.png', 'wb').write({PNG_HEAD} + b'plot')\n"
    )
    run = _run(tmp_path, code)
    written = write_outputs(run, tmp_path / "out", model="a-model")

    assert written["figure 1"].name == "z_plot.png"
    assert written["figure 2"].name == "a_vector.pdf"


def test_the_report_says_where_the_figures_went(tmp_path):
    run = _run(tmp_path, FIXED_NAME)
    written = write_outputs(run, tmp_path / "out", model="a-model")

    report = written["report"].read_text()
    assert "## Figures" in report
    assert "copied to agent_figures/ -- weights.png" in report


def test_the_default_map_is_drawn_in_every_ranking_run_and_the_agents_figures_go_beside_it(
    tmp_path,
):
    drew = _run(tmp_path / "drew", FIXED_NAME)
    drew_written = write_outputs(drew, tmp_path / "drew-out", model="a-model")
    drew_nothing = _run(tmp_path / "none", ANALYSIS)
    written = write_outputs(drew_nothing, tmp_path / "none-out", model="a-model")

    assert drew_written["map"] == tmp_path / "drew-out" / "priority_map.png"
    assert drew_written["map"].is_file()
    assert drew_written["figure 1"] == tmp_path / "drew-out" / AGENT_FIGURES / "weights.png"
    assert drew_written["figure 1"].is_file()
    assert not (tmp_path / "none-out" / AGENT_FIGURES).exists()
    assert written["map"] == tmp_path / "none-out" / "priority_map.png"
    assert not [key for key in written if key.startswith("figure")]


def test_a_second_write_replaces_the_folders_figures_instead_of_adding_to_them(tmp_path):
    run = _run(tmp_path, FIXED_NAME)
    out = tmp_path / "out"
    write_outputs(run, out, model="a-model")
    (tmp_path / "later.png").write_bytes(b"later")
    (tmp_path / "weights.png").unlink()

    write_outputs(run, out, model="a-model")

    assert _names(out / AGENT_FIGURES) == ["later.png"]


def test_figures_are_found_when_the_run_directory_is_the_workspace_and_ours_are_not_taken(tmp_path):
    """The chat interface writes its outputs into the directory the agent worked in."""
    run = _run(tmp_path, FIXED_NAME)
    write_outputs(run, tmp_path, model="a-model")
    (tmp_path / "alternatives_weighting.png").write_bytes(b"ours")
    (tmp_path / "tradeoff_curve.png").write_bytes(b"ours")

    write_outputs(run, tmp_path, model="a-model")

    assert (tmp_path / "selection_frequency_map.png").exists(), "the first write drew its own"
    assert _names(tmp_path / AGENT_FIGURES) == ["weights.png"]


# -- the delivered analysis's figures ---------------------------------------------------------


@pytest.mark.parametrize("workers", ["1", "2"], ids=["serial", "parallel"])
def test_the_figures_are_the_delivered_analysis_s_whichever_way_the_sweep_ran(
    tmp_path, monkeypatch, workers
):
    monkeypatch.setenv("BEACON_SWEEP_WORKERS", workers)
    run = _run(tmp_path, FIXED_NAME)

    assignments = [dict(r.assignment) for r in run.sweep.results]
    assert {a["weighting"] for a in assignments} == {0.5, 0.2}
    assert assignments[-1] != {"weighting": 0.5, "buffer": 1}, "the last configuration differs"
    assert run.sweep.workers_used == int(workers)
    assert (tmp_path / "weights.png").read_bytes() == DELIVERED, "the workspace holds the delivered"

    write_outputs(run, tmp_path / "out", model="a-model")
    assert (tmp_path / "out" / AGENT_FIGURES / "weights.png").read_bytes() == DELIVERED


def test_a_figure_named_from_a_choice_leaves_only_the_delivered_one(tmp_path, monkeypatch):
    monkeypatch.setenv("BEACON_SWEEP_WORKERS", "1")
    run = _run(tmp_path, NAME_FROM_CHOICE)

    assert {r.assignment["weighting"] for r in run.sweep.results} == {0.5, 0.2}
    assert _names_here(tmp_path) == ["weights_0.5.png"], "the sweep's own figures are gone"

    write_outputs(run, tmp_path / "out", model="a-model")
    assert _names(tmp_path / "out" / AGENT_FIGURES) == ["weights_0.5.png"]


def test_screening_a_large_design_does_not_leave_its_last_probe_in_the_workspace(
    tmp_path, monkeypatch
):
    """Screening runs one configuration at a time in the workspace even when the product is run
    in worker directories, so the last probe would otherwise be the figure that was kept."""
    from beacon.agent import replay as replay_module

    screens: list[int] = []
    real_screen = replay_module._screen

    def spy(**kwargs):
        screens.append(1)
        return real_screen(**kwargs)

    monkeypatch.setattr(replay_module, "_screen", spy)
    monkeypatch.setenv("BEACON_SWEEP_WORKERS", "2")
    run = _run(tmp_path, FIXED_NAME, max_configurations=3)

    assert screens == [1], "four configurations against a cap of three must be screened"
    assert (tmp_path / "weights.png").read_bytes() == DELIVERED
    write_outputs(run, tmp_path / "out", model="a-model")
    assert (tmp_path / "out" / AGENT_FIGURES / "weights.png").read_bytes() == DELIVERED


def _names_here(directory):
    return sorted(p.name for p in directory.glob("weights*.png"))


# -- the snapshot itself ----------------------------------------------------------------------


def test_the_snapshot_puts_back_a_changed_a_deleted_and_an_added_figure(tmp_path):
    workspace = Workspace(tmp_path)
    (tmp_path / "kept.png").write_bytes(b"kept as it was")
    (tmp_path / "changed.png").write_bytes(b"delivered")
    (tmp_path / "deleted.svg").write_bytes(b"delivered svg")
    (tmp_path / "notes.txt").write_bytes(b"not a figure")
    snapshot = snapshot_delivered_state(workspace)

    (tmp_path / "changed.png").write_bytes(b"the last configuration's")
    (tmp_path / "deleted.svg").unlink()
    (tmp_path / "added.jpg").write_bytes(b"the sweep's own")
    (tmp_path / "notes.txt").write_bytes(b"changed, and not a figure")
    restore_delivered_state(workspace, snapshot)

    assert (tmp_path / "kept.png").read_bytes() == b"kept as it was"
    assert (tmp_path / "changed.png").read_bytes() == b"delivered"
    assert (tmp_path / "deleted.svg").read_bytes() == b"delivered svg"
    assert not (tmp_path / "added.jpg").exists()
    assert (tmp_path / "notes.txt").read_bytes() == b"changed, and not a figure"


def test_restoring_leaves_an_unchanged_figure_alone(tmp_path):
    workspace = Workspace(tmp_path)
    figure = tmp_path / "kept.png"
    figure.write_bytes(b"as it was")
    snapshot = snapshot_delivered_state(workspace)
    before = figure.stat().st_mtime_ns

    restore_delivered_state(workspace, snapshot)

    assert figure.stat().st_mtime_ns == before


def test_a_staged_layer_is_never_removed_by_a_restore(tmp_path):
    Workspace(tmp_path)
    _stage_by_hand(tmp_path, "overlay.png")
    workspace = Workspace(tmp_path)
    snapshot = snapshot_delivered_state(workspace)

    restore_delivered_state(workspace, snapshot)

    assert (tmp_path / "overlay.png").read_bytes() == b"a staged layer"
