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


def test_screening_still_refuses_when_too_many_choices_genuinely_matter(tmp_path):
    """Screening is not a licence to run anything: a real explosion is still refused."""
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
        with pytest.raises(ReplayError, match="even after screening"):
            sweep(sandbox=sandbox, workspace=workspace, code=code, choices=choices)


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
