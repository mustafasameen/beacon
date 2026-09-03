"""A scripted run can still put its questions to a person, through files in a directory."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from beacon.cli import build_parser, cmd_run


def test_run_refuses_to_both_ask_a_person_and_answer_for_one(tmp_path, capsys):
    args = build_parser().parse_args(
        ["run", "which tracts flood", "--defaults", "--ask-dir", str(tmp_path)]
    )

    assert cmd_run(args) == 1
    assert "choose one" in capsys.readouterr().out


def _runner():
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_evaluation_set.py"
    spec = importlib.util.spec_from_file_location("run_evaluation_set", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_runner_relays_questions_through_the_run_directory_when_asked(tmp_path):
    runner = _runner()

    asked = runner.command_for("p", tmp_path, 20, None, ask=True)
    defaulted = runner.command_for("p", tmp_path, 20, 40, ask=False)

    assert asked[asked.index("--ask-dir") + 1] == str(tmp_path)
    assert "--defaults" not in asked
    assert "--defaults" in defaulted and "--ask-dir" not in defaulted
    assert defaulted[defaulted.index("--max-steps") + 1] == "40"


def test_the_runner_raises_the_step_ceiling_by_default():
    """A measurement run spends turns asking before it analyses, and is refused code that
    ignores its own choices; the CLI default was sized for neither."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "run_evaluation_set.py").read_text()

    assert '"--max-steps", type=int, default=60' in source


def test_the_run_directory_is_recorded_as_an_absolute_path(tmp_path, monkeypatch):
    """A staged layer's path is read back from inside the sandbox, whose working directory is
    the workspace and not the caller's. Recorded relative to the caller, it points nowhere
    from there; resolving the run directory once up front makes every recorded path hold."""
    import beacon.cli as cli

    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_run_everything(**kwargs):
        captured["workdir"] = kwargs["workspace"].directory
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli.config, "api_key", lambda: "set")
    args = build_parser().parse_args(["run", "which tracts flood", "--out", "relative-dir"])
    import beacon.agent.orchestrate as orchestrate
    monkeypatch.setattr(orchestrate, "run_everything", fake_run_everything)

    cli.cmd_run(args)

    assert captured["workdir"].is_absolute()
    assert captured["workdir"] == (tmp_path / "relative-dir" / "workspace").resolve()


def test_the_runner_only_re_enters_an_existing_run_when_told_to():
    """A finished run must not be overwritten by accident, and a stopped one must not have to
    start over: the same directory is skipped by default and continued under --resume."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "run_evaluation_set.py").read_text()

    assert 'if out_dir.exists() and not args.resume:' in source
    assert '"--resume", action="store_true"' in source


def test_a_unit_layer_wider_than_the_result_is_explained_by_the_region_or_flagged(tmp_path):
    """A hospitals table staged nationally and cut to a county in the analysis is a filter,
    not a lost join; the same width with nothing saying which county is unexplained."""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from beacon.agent.orchestrate import state_from_workspace
    from beacon.agent.workspace import Workspace
    from beacon.check import critic
    from beacon.manifest import Manifest

    workspace = Workspace(tmp_path)
    national = gpd.GeoDataFrame(
        {"ID": [f"h{i}" for i in range(8)], "COUNTYFIPS": ["12086"] * 3 + ["12011"] * 5},
        geometry=[Point(i, i) for i in range(8)], crs="EPSG:4326",
    )
    workspace.stage("hospitals", national, role="infrastructure", source="fema")
    workspace.stage("loss", pd.DataFrame({"TRACTFIPS": ["12086000100", "12086000200"], "EAL": [1.0, 2.0]}),
                    role="hazard", source="nri")
    result = pd.DataFrame({"unit": ["h0", "h1", "h2"], "score": [0.9, 0.5, 0.1]})

    explained = state_from_workspace(workspace, result, region_fips="12086")
    assert explained.layers["hospitals"].alignment == "units-filtered"
    assert explained.layers["loss"].alignment == "lookup"
    assert not [f for f in critic.run(Manifest(prompt="p"), explained) if f.code.startswith("layer_row_count")]

    unexplained = state_from_workspace(workspace, result, region_fips=None)
    assert unexplained.layers["hospitals"].alignment == "units-wider"
    rows = [f for f in critic.run(Manifest(prompt="p"), unexplained) if f.code.startswith("layer_row_count")]
    assert len(rows) == 1 and rows[0].severity == "warning" and "check the filter" in rows[0].message



def test_a_post_run_answer_that_differs_is_delivered_not_only_recorded(tmp_path):
    """The person picks a different threshold after the analysis ran: the ranking delivered
    is the one computed under that threshold, and the report says whose configuration the
    narrative describes."""
    from types import SimpleNamespace

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from beacon.agent.orchestrate import _delivery_notes, redeliver_under
    from beacon.agent.workspace import Workspace
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    workspace = Workspace(tmp_path)
    frame = gpd.GeoDataFrame(
        {"GEOID": [f"t{i}" for i in range(6)], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
        geometry=[Point(i, 0) for i in range(6)], crs="EPSG:4326",
    )
    workspace.stage("tracts", frame, role="boundary", source="tigerweb")
    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "cut = beacon_ws.choice('cut', 3.5)\n"
        "t['score'] = (t['x'] >= cut).astype(float) * t['x']\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'units above the cut', 'tracts', geometry_from=None,\n"
        "    headline='a headline that says something')\n"
    )
    manifest = Manifest(prompt="which tracts")
    choice = Choice(stage="analyst", name="cut", taken=5.5, alternatives=[3.5], kind=ChoiceKind.VALUE,
                    settled_by=Settlement.HUMAN, rationale="a person moved it")
    manifest.choices.append(choice)
    agent_ranking = pd.DataFrame({"unit": ["t5", "t4", "t3"], "score": [6.0, 5.0, 4.0]})
    run = SimpleNamespace(
        manifest=manifest, workspace=workspace, analysis_code=code,
        analyst=SimpleNamespace(ranking=agent_ranking, result_meta={"headline": "h"}),
    )

    outcome = redeliver_under(run, tmp_path, {"cut": 5.5})

    assert outcome["ok"] is True
    delivered = run.analyst.ranking
    assert list(delivered.sort_values("score", ascending=False)["unit"].head(1)) == ["t5"]
    assert float(delivered.set_index("unit").loc["t3", "score"]) == 0.0  # below the person's cut now
    assert _delivery_notes(run) and "cut = 5.5" in _delivery_notes(run)[0]


def test_a_post_run_answer_the_code_never_reads_is_reported_as_changing_nothing(tmp_path):
    """Would fail by recording the person's choice over an answer computed without it.

    Observed live: a person chose a percentile cutoff after the run, the analysis was
    recomputed under it, and the delivered number was the agent's own to the last digit,
    because the code read the choice into a variable it never used.
    """
    from types import SimpleNamespace

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from beacon.agent.orchestrate import _delivery_notes, redeliver_under
    from beacon.agent.workspace import Workspace
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    workspace = Workspace(tmp_path)
    frame = gpd.GeoDataFrame(
        {"GEOID": [f"t{i}" for i in range(6)], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
        geometry=[Point(i, 0) for i in range(6)], crs="EPSG:4326",
    )
    workspace.stage("tracts", frame, role="boundary", source="tigerweb")
    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "cut = beacon_ws.choice('cut', 3.5)\n"
        "t['score'] = (t['x'] >= 3.5).astype(float) * t['x']\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'units above the cut', 'tracts', geometry_from=None,\n"
        "    headline='a headline that says something')\n"
    )
    manifest = Manifest(prompt="which tracts")
    manifest.choices.append(Choice(stage="analyst", name="cut", taken=5.5, alternatives=[3.5],
                                   kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN,
                                   rationale="a person moved it"))
    agent_ranking = pd.DataFrame({"unit": ["t5", "t4", "t3", "t2", "t1", "t0"],
                                  "score": [6.0, 5.0, 4.0, 0.0, 0.0, 0.0]})
    run = SimpleNamespace(
        manifest=manifest, workspace=workspace, analysis_code=code,
        analyst=SimpleNamespace(ranking=agent_ranking, result_meta={"headline": "h"}),
    )

    outcome = redeliver_under(run, tmp_path, {"cut": 5.5})

    assert outcome["ok"] is True
    assert outcome.get("unchanged") is True
    assert "nothing changed" in _delivery_notes(run)[0]
    assert "does not act on these choices" in _delivery_notes(run)[0]


def test_the_same_ranking_under_the_agent_column_names_counts_as_unchanged():
    """Would fail by calling a recomputation a change because the columns were spelt differently."""
    import pandas as pd

    from beacon.agent.orchestrate import _ranking_signature

    agent = pd.DataFrame({"GEOID": ["a", "b"], "loss": [9.0, 1.0], "priority_score": [0.5, 0.25]})
    replay = pd.DataFrame({"unit": ["b", "a"], "score": [0.25, 0.5]})
    meta = {"unit_column": "unit", "score_column": "score",
            "source_unit_column": "GEOID", "source_score_column": "priority_score"}

    assert _ranking_signature(agent, meta) == _ranking_signature(replay, meta)
    assert _ranking_signature(agent, {}) != _ranking_signature(replay, {})
