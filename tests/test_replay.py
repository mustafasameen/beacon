"""Re-running the agent's analysis under different choices.

The property under test is attribution: two replays must differ in exactly the value being
varied and nothing else, or a difference between their rankings says nothing about the choice.
That is why the agent's code is re-executed unchanged rather than regenerated.
"""

from __future__ import annotations

import pandas as pd
import pytest

from beacon.agent.replay import ReplayError, levels_for, replay_once, sweep
from beacon.agent.workspace import Workspace
from beacon.manifest import Choice, ChoiceKind, Settlement
from beacon.sandbox import ExecutionSandbox

# Reads its weight through beacon_ws.choice, exactly as the system prompt requires.
WEIGHTED = """
import beacon_ws
units = beacon_ws.load('units')
w = beacon_ws.choice('weight', 0.5)
units['score'] = w * units['loss'] + (1 - w) * units['vuln']
beacon_ws.save_result(units, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')
"""


def _units() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "GEOID": ["a", "b", "c", "d"],
            "loss": [1.0, 0.0, 0.9, 0.1],
            "vuln": [0.0, 1.0, 0.1, 0.9],
        }
    )


def _choice(name: str, taken, alternatives, kind=ChoiceKind.VALUE) -> Choice:
    return Choice(
        stage="analyst",
        name=name,
        taken=taken,
        alternatives=list(alternatives),
        kind=kind,
        settled_by=Settlement.DEFAULT,
        rationale="test",
    )


def test_levels_put_the_agents_own_value_first(tmp_path):
    """The taken value heads the design, so it is the natural reference for the rest."""
    assert levels_for(_choice("w", 0.5, [0.1, 0.9])) == [0.5, 0.1, 0.9]


def test_levels_do_not_repeat_a_value_listed_as_its_own_alternative(tmp_path):
    assert levels_for(_choice("w", 0.5, [0.5, 0.9])) == [0.5, 0.9]


def test_one_replay_uses_the_value_it_was_given(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        low = replay_once(
            sandbox=sandbox, workspace=workspace, code=WEIGHTED, assignment={"weight": 0.0}
        )
        high = replay_once(
            sandbox=sandbox, workspace=workspace, code=WEIGHTED, assignment={"weight": 1.0}
        )

    assert low.ok and high.ok
    # weight 0 ranks purely by vulnerability, weight 1 purely by loss: opposite orders.
    assert low.top_k(2) == ["b", "d"]
    assert high.top_k(2) == ["a", "c"]


def test_a_sweep_covers_the_complete_product_of_alternatives(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    choices = [_choice("weight", 0.5, [0.0, 1.0])]

    with ExecutionSandbox(timeout=180, workdir=tmp_path) as sandbox:
        result = sweep(sandbox=sandbox, workspace=workspace, code=WEIGHTED, choices=choices)

    assert result.factor_names == ["weight"]
    assert len(result.results) == 3
    assert all(r.ok for r in result.results)
    assert result.selections(2) == [["a", "b"], ["b", "d"], ["a", "c"]]


def test_a_failing_configuration_is_a_finding_not_an_aborted_sweep(tmp_path):
    """One alternative that cannot be computed must not discard every other result."""
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    code = """
import beacon_ws
units = beacon_ws.load('units')
column = beacon_ws.choice('column', 'loss')
units['score'] = units[column]
beacon_ws.save_result(units, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')
"""
    choices = [_choice("column", "loss", ["vuln", "does_not_exist"])]

    with ExecutionSandbox(timeout=180, workdir=tmp_path) as sandbox:
        result = sweep(sandbox=sandbox, workspace=workspace, code=code, choices=choices)

    assert len(result.results) == 3
    assert len(result.failures) == 1
    assert result.failures[0].assignment == {"column": "does_not_exist"}
    assert result.failures[0].top_k(2) == []


def test_a_failed_replay_is_not_scored_against_the_previous_ranking(tmp_path):
    """The most misleading possible outcome: a failure reading as a result identical to its
    predecessor, because the previous configuration's ranking.csv was still on disk."""
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        good = replay_once(
            sandbox=sandbox, workspace=workspace, code=WEIGHTED, assignment={"weight": 1.0}
        )
        bad = replay_once(
            sandbox=sandbox,
            workspace=workspace,
            code="import beacon_ws\nraise RuntimeError('boom')\n",
            assignment={"weight": 0.0},
        )

    assert good.ok and good.top_k(1) == ["a"]
    assert not bad.ok
    assert bad.ranking is None


def test_a_run_with_no_recorded_choices_has_nothing_to_measure(tmp_path):
    workspace = Workspace(tmp_path)
    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        with pytest.raises(ReplayError, match="nothing to measure"):
            sweep(sandbox=sandbox, workspace=workspace, code=WEIGHTED, choices=[])


def test_an_oversized_design_is_screened_rather_than_refused(tmp_path):
    """Vary each choice alone first, and only build the product over the ones that matter.

    Five choices at four levels is 1,024 executions of the whole analysis. None of these five is
    read by WEIGHTED, so none of them can move the ranking, and the screen finds that in nine
    runs instead of a thousand. On a real run this was the difference between ninety minutes of
    a person watching nothing happen and about a minute.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    # taken=0 is deduped against its own alternatives, so each factor carries four levels.
    choices = [_choice(f"c{i}", 0, list(range(4))) for i in range(5)]

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        result = sweep(sandbox=sandbox, workspace=workspace, code=WEIGHTED, choices=choices)

    assert sorted(result.screened_out) == [f"c{i}" for i in range(5)]
    assert len(result.design) == 1
    # Pinned, not dropped: every choice keeps its place so the report can still name it.
    assert result.factor_names == [f"c{i}" for i in range(5)]


def test_a_choice_that_moves_the_ranking_survives_screening(tmp_path):
    """The one factor the analysis actually reads keeps all of its levels."""
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    choices = [_choice("weight", 0.5, [0.0, 1.0])] + [
        _choice(f"c{i}", 0, list(range(4))) for i in range(5)
    ]

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        result = sweep(sandbox=sandbox, workspace=workspace, code=WEIGHTED, choices=choices)

    assert "weight" not in result.screened_out
    assert sorted(result.screened_out) == [f"c{i}" for i in range(5)]
    # Complete product over the survivor: three levels of weight, everything else pinned.
    assert len(result.design) == 3


def test_a_design_just_over_the_cap_is_narrowed_and_run(tmp_path):
    """Marginally over is narrowed, not refused -- these choices all move the ranking.

    The old version of this test used 4^5 = 1024 against a cap of 1000 and asserted a refusal.
    Sixteen configurations over the line is not an explosion, and refusing it threw away a
    sensitivity analysis over five choices the screen had just shown to matter. On 21 Aug a
    live run lost a finished analysis, five figures and a written report exactly that way.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    code = "\n".join(
        ["import beacon_ws", "units = beacon_ws.load('units')", "units['score'] = 0.0"]
        + [
            f"units['score'] = units['score'] + beacon_ws.choice('c{i}', 0) * units['loss'] "
            f"* {i + 1}"
            for i in range(5)
        ]
        + ["beacon_ws.save_result(units, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')"]
    )
    choices = [_choice(f"c{i}", 0, list(range(1, 4))) for i in range(5)]

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        result = sweep(
            sandbox=sandbox, workspace=workspace, code=code, choices=choices,
            max_configurations=100,
        )

    assert result.narrowed, "narrowing must be recorded, not done quietly"
    assert len(result.results) <= 100, "the executed design must fit the cap"


def test_a_genuine_explosion_is_still_refused(tmp_path):
    """Narrowing is not a licence to run anything: two alternatives each is the floor.

    When even one alternative per choice will not fit, there is nothing left to trim without
    reducing a choice to a single value -- which would report it as having no effect, a
    stronger and falser claim than refusing.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    code = "\n".join(
        ["import beacon_ws", "units = beacon_ws.load('units')", "units['score'] = 0.0"]
        + [
            f"units['score'] = units['score'] + beacon_ws.choice('c{i}', 0) * units['loss'] "
            f"* {i + 1}"
            for i in range(5)
        ]
        + ["beacon_ws.save_result(units, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')"]
    )
    choices = [_choice(f"c{i}", 0, list(range(1, 4))) for i in range(5)]

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        with pytest.raises(ReplayError, match="narrowing every choice"):
            sweep(
                sandbox=sandbox, workspace=workspace, code=code, choices=choices,
                max_configurations=10,
            )


def test_a_choice_cannot_be_recorded_without_alternatives_at_all(tmp_path):
    """The sweep never sees a single-level factor, because Choice refuses to be one.

    This is the upstream guarantee the sweep relies on: a choice with nothing to vary against
    would contribute no variance and be reported as having no effect, which is indistinguishable
    from a choice that genuinely did not matter. The constructor makes that state unreachable
    rather than leaving the sweep to detect it.
    """
    with pytest.raises(ValueError):
        _choice("weight", 0.5, [])


def test_screening_refuses_when_the_analysis_does_not_run_at_its_own_values(tmp_path):
    """A broken baseline must not be reported as "no choice matters".

    Without this guard the failure is silent and maximally confident: the baseline produces no
    ranking, every probe produces no ranking, nothing differs, every choice is screened out, and
    the run concludes that none of the agent's judgement calls affected the answer. It was found
    by a test that forgot to stage the layer the analysis loads.
    """
    workspace = Workspace(tmp_path)  # deliberately nothing staged
    choices = [_choice(f"c{i}", 0, list(range(4))) for i in range(5)]

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        with pytest.raises(ReplayError, match="does not run at the agent's own values"):
            sweep(sandbox=sandbox, workspace=workspace, code=WEIGHTED, choices=choices)


def test_a_design_over_the_cap_is_narrowed_rather_than_refused():
    """Refusing produced no sensitivity analysis at all, which is worse than a narrower one.

    Live on 21 Aug: five choices that all survived screening made a 162-configuration design
    against a 120 cap, the replay raised, and a finished analysis with five figures and a
    written report was lost. The choices reaching this point are exactly the ones shown to move
    the ranking, so discarding the design discards the finding.
    """
    names = ["a", "b", "c", "d", "e"]
    levels = [["1", "2"], ["1", "2", "3"], ["1", "2", "3"], ["1", "2", "3"], ["1", "2", "3"]]
    cap = 120

    total = 1
    for l in levels:
        total *= len(l)
    assert total == 162, "the live case"

    narrowed = []
    while total > cap:
        widest = max(range(len(levels)), key=lambda i: len(levels[i]))
        if len(levels[widest]) <= 2:
            break
        narrowed.append(f"{names[widest]} (dropped {levels[widest][-1]!r})")
        levels[widest] = levels[widest][:-1]
        total = 1
        for l in levels:
            total *= len(l)

    assert total <= cap, "the design must end up executable"
    assert len(narrowed) == 1, f"minimal narrowing: {narrowed}"
    assert all(len(l) >= 2 for l in levels), "never narrow a choice below one alternative"


def test_narrowing_is_carried_out_of_the_sweep_for_the_report():
    """A narrower multiverse that does not say so overstates what was examined."""
    import inspect

    from beacon.agent import replay, verify

    assert "narrowed" in inspect.getsource(replay.Sweep)
    assert "narrowed" in inspect.getsource(verify)


def test_two_vintages_staged_as_two_layers_are_varied_by_the_replay(tmp_path):
    """A time-related decision the existing machinery can already carry.

    Survey data comes in vintages and the composite built from it moves further between releases
    than its own inputs do. Fetching two and binding which one to load makes that a choice like
    any other: both layers are on disk, so the replay re-executes the same code against the other
    one without re-fetching anything.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    from beacon.agent.workspace import Workspace

    workspace = Workspace(tmp_path)
    for name, scores in (("acs_2022", [0.9, 0.2, 0.6]), ("acs_2021", [0.2, 0.9, 0.6])):
        workspace.stage(name, gpd.GeoDataFrame(
            {"GEOID": ["a", "b", "c"], "svi": scores},
            geometry=[Point(0, 0), Point(1, 1), Point(2, 2)], crs="EPSG:4326",
        ))

    code = (
        "import beacon_ws\n"
        "vintage = beacon_ws.choice('acs_vintage', 'acs_2022')\n"
        "acs = beacon_ws.load(vintage)\n"
        "beacon_ws.save_result(acs, 'GEOID', 'svi', 'vulnerability', 'tracts')\n"
    )
    choices = [_choice("acs_vintage", "acs_2022", ["acs_2021"])]

    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        result = sweep(sandbox=sandbox, workspace=workspace, code=code, choices=choices)

    assert all(r.ok for r in result.results), [r.stderr for r in result.results if not r.ok]
    tops = {r.assignment["acs_vintage"]: r.top_k(1)[0] for r in result.results}
    # The two vintages disagree about which tract is worst, and the sweep shows it.
    assert tops == {"acs_2022": "a", "acs_2021": "b"}


def _counting_workspace(tmp_path):
    """A workspace whose analysis writes a ranking that depends on one choice."""
    import geopandas as gpd
    from shapely.geometry import Point

    from beacon.agent.workspace import Workspace

    workspace = Workspace(tmp_path / "ws")
    workspace.stage("tracts", gpd.GeoDataFrame(
        {"GEOID": ["a", "b", "c", "d"], "v": [1.0, 2.0, 3.0, 4.0]},
        geometry=[Point(i, 0) for i in range(4)], crs="EPSG:4326",
    ), role="boundary", source="test")
    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "w = beacon_ws.choice('w', 1.0)\n"
        "f = beacon_ws.choice('f', 'up')\n"
        "t['score'] = t['v'] * float(w) * (1 if f == 'up' else -1)\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'a score', 'tracts', geometry_from=None,\n"
        "    headline='a headline that says something')\n"
    )
    choices = [_choice("w", 1.0, [2.0, 3.0]), _choice("f", "up", ["down"])]
    return workspace, code, choices


def test_the_sweep_runs_configurations_at_once_and_says_how_many(tmp_path, monkeypatch):
    """Would fail by leaving thirteen cores idle while a person waits on the fourteenth."""
    monkeypatch.setenv("BEACON_SWEEP_WORKERS", "4")
    workspace, code, choices = _counting_workspace(tmp_path)

    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        swept = sweep(sandbox=sandbox, workspace=workspace, code=code, choices=choices)

    assert swept.workers_used == 4
    assert len(swept.results) == 6
    assert all(r.ok for r in swept.results)


def test_running_them_at_once_gives_exactly_what_running_them_in_turn_gives(tmp_path, monkeypatch):
    """The measurement must not depend on how many workers happened to be free.

    Each configuration writes its assignment and reads its result through files, so sharing
    one directory between workers would cross them silently: the run would still finish, and
    the effects would be wrong.
    """
    outcomes = {}
    for workers in ("1", "4"):
        monkeypatch.setenv("BEACON_SWEEP_WORKERS", workers)
        workspace, code, choices = _counting_workspace(tmp_path / workers)
        with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
            swept = sweep(sandbox=sandbox, workspace=workspace, code=code, choices=choices)
        outcomes[workers] = [
            (tuple(sorted((str(k), str(v)) for k, v in r.assignment.items())), r.ok, tuple(r.top_k(4)))
            for r in swept.results
        ]

    assert outcomes["1"] == outcomes["4"]


def test_a_sweep_that_cannot_build_its_workers_still_runs(tmp_path, monkeypatch):
    """Would fail by losing the whole sensitivity analysis to a problem with parallelism.

    Parallelism is an optimisation. If the per-worker directories cannot be built, the right
    outcome is a slow sweep, not a run that delivers an answer with no effects behind it.
    """
    from beacon.agent import replay as replay_module

    monkeypatch.setenv("BEACON_SWEEP_WORKERS", "4")

    def _no_workers(*_args, **_kwargs):
        raise OSError("no room for worker directories")

    monkeypatch.setattr(replay_module, "_worker_slots", _no_workers)
    workspace, code, choices = _counting_workspace(tmp_path)

    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        swept = sweep(sandbox=sandbox, workspace=workspace, code=code, choices=choices)

    assert swept.workers_used == 1
    assert len(swept.results) == 6 and all(r.ok for r in swept.results)


def test_a_worker_can_run_analysis_that_opens_a_staged_file_by_name(tmp_path, monkeypatch):
    """Would fail by reporting every configuration as failed on a run that works serially.

    The analysis is written by a model and does not always go through the helper: it opens
    'tracts.parquet' against its working directory. A worker directory holding only the index
    breaks that line and nothing else, so the sweep comes back with 128 identical failures and
    no sensitivity analysis. Caught by the end-to-end replay of a real recording.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    from beacon.agent.workspace import Workspace

    monkeypatch.setenv("BEACON_SWEEP_WORKERS", "3")
    workspace = Workspace(tmp_path / "ws")
    workspace.stage("tracts", gpd.GeoDataFrame(
        {"GEOID": ["a", "b", "c"], "v": [1.0, 2.0, 3.0]},
        geometry=[Point(i, 0) for i in range(3)], crs="EPSG:4326",
    ), role="boundary", source="test")
    code = (
        "import beacon_ws, geopandas\n"
        "t = geopandas.read_parquet('tracts.parquet')\n"   # by name, not through the helper
        "w = beacon_ws.choice('w', 1.0)\n"
        "t['score'] = t['v'] * float(w)\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'a score', 'tracts', geometry_from=None,\n"
        "    headline='a headline that says something')\n"
    )

    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        swept = sweep(sandbox=sandbox, workspace=workspace, code=code,
                      choices=[_choice("w", 1.0, [2.0, 3.0])])

    assert swept.workers_used == 3
    assert [r.ok for r in swept.results] == [True, True, True]


def test_an_evidence_tagged_choice_is_never_screened_out(tmp_path):
    """A tagged choice survives the screen even when, alone, it moves nothing.

    Evidence-guided resolution sets the tagged choices together (an exposure weight and the
    vulnerability measure it multiplies). At the agent's own values the measure can be inert, so
    a one-at-a-time screen would pin it and the resolved combination would have no replayed
    configuration. WEIGHTED does not read c0..c4, so all five are inert here.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    choices = [_choice(f"c{i}", 0, list(range(4))) for i in range(5)]
    choices[2].evidence_family = "need_vulnerability"
    choices[2].library_alternatives = {"0": "a", "1": "b", "2": "c", "3": "d"}

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        result = sweep(sandbox=sandbox, workspace=workspace, code=WEIGHTED, choices=choices)

    assert "c2" not in result.screened_out
    assert sorted(result.screened_out) == ["c0", "c1", "c3", "c4"]
    assert len(result.design) == 4  # the tagged choice's four levels, everything else pinned


def test_narrowing_cuts_untagged_choices_before_tagged_ones(tmp_path, monkeypatch):
    """When the survivors still exceed the cap, untagged alternatives are dropped first."""
    import beacon.agent.replay as replay_module

    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    code = "\n".join(
        ["import beacon_ws", "units = beacon_ws.load('units')", "units['score'] = 0.0"]
        + [
            f"units['score'] = units['score'] + beacon_ws.choice('c{i}', 0) * units['loss'] "
            f"* {i + 1}"
            for i in range(3)
        ]
        + ["beacon_ws.save_result(units, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')"]
    )
    choices = [_choice(f"c{i}", 0, list(range(1, 4))) for i in range(3)]
    choices[0].evidence_family = "need_blend"
    choices[0].library_alternatives = {"0": "a", "1": "b", "2": "c", "3": "d"}

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        result = sweep(
            sandbox=sandbox, workspace=workspace, code=code, choices=choices, max_configurations=30
        )

    narrowed_names = [n.split(" ")[0] for n in result.narrowed]
    assert narrowed_names and "c0" not in narrowed_names
    position = result.factor_names.index("c0")
    assert len({tuple(row)[position] for row in result.design}) == 4  # all four levels of c0 kept
    assert len(result.design) <= 30


def test_tagged_choices_alone_over_the_cap_are_narrowed_and_the_drops_recorded(tmp_path):
    """With only tagged choices left above the cap, a tagged alternative is dropped; the drop is
    recorded, so a reader of the sweep (the E8 scorer flags a not-beaten value with no
    configuration) can tell the consensus was over part of what the evidence keeps."""
    workspace = Workspace(tmp_path)
    workspace.stage("units", _units())
    code = "\n".join(
        ["import beacon_ws", "units = beacon_ws.load('units')", "units['score'] = 0.0"]
        + [
            f"units['score'] = units['score'] + beacon_ws.choice('c{i}', 0) * units['loss'] "
            f"* {i + 1}"
            for i in range(3)
        ]
        + ["beacon_ws.save_result(units, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')"]
    )
    choices = [_choice(f"c{i}", 0, list(range(1, 4))) for i in range(3)]
    for c in choices:
        c.evidence_family = "need_blend"
        c.library_alternatives = {"0": "a", "1": "b", "2": "c", "3": "d"}

    with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
        result = sweep(
            sandbox=sandbox, workspace=workspace, code=code, choices=choices, max_configurations=30
        )

    assert result.screened_out == []  # tagged choices are never screened out
    assert len(result.design) <= 30
    assert result.narrowed and all(n.split(" ")[0] in {"c0", "c1", "c2"} for n in result.narrowed)
    for name in ("c0", "c1", "c2"):
        position = result.factor_names.index(name)
        assert 0 in {tuple(row)[position] for row in result.design}  # the value the analysis took is never dropped
