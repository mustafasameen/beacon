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
    assert delivered["unit_column"] == "unit", "answer.json describes ranking.csv as written"
    assert delivered["source_unit_column"] == "GEOID"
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


def test_the_workspace_describes_the_delivered_answer_after_the_sweep(tmp_path):
    """What a follow-up computes against.

    Every configuration re-executes the analysis in the same workspace, so without this the
    result files describe whichever ran last. On `mia-flood-02` that set shared none of the
    delivered set's twenty units, and a follow-up asking why the top unit ranked where it did
    would have answered about a unit that was never on the page.
    """
    import csv

    run = _run(tmp_path, RANKING)
    out = tmp_path / "out"
    write_outputs(run, out, model="a-model")

    delivered = [r["unit"] for r in csv.DictReader(open(out / "ranking.csv"))]
    workspace = [r["unit"] for r in csv.DictReader(open(tmp_path / "result.csv"))]

    assert workspace == delivered
    assert run.sweep.results, "a sweep must actually have run, or this proves nothing"


def test_a_file_the_sweep_created_does_not_survive_the_restore(tmp_path):
    """The same lie the other way round: a result file the delivered answer never wrote must not
    be left behind for a follow-up to read."""
    from beacon.agent.orchestrate import restore_results, snapshot_results
    from beacon.agent.workspace import Workspace

    workspace = Workspace(tmp_path)
    (tmp_path / "result.csv").write_text("unit,score\na,1\n")
    snapshot = snapshot_results(workspace)          # objectives.csv absent at this point
    (tmp_path / "objectives.csv").write_text("a,2\n")   # the sweep writes one
    (tmp_path / "result.csv").write_text("unit,score\nb,9\n")

    restore_results(workspace, snapshot)

    assert (tmp_path / "result.csv").read_text() == "unit,score\na,1\n"
    assert not (tmp_path / "objectives.csv").exists()


def test_the_choices_file_is_put_back_with_the_results(tmp_path):
    """The choices file selects the configuration the workspace's code runs under. Left at the
    sweep's last configuration, the next run of the delivered code would compute a different
    analysis, with nothing saying so."""
    from beacon.agent.orchestrate import restore_results, snapshot_results
    from beacon.agent.workspace import Workspace

    workspace = Workspace(tmp_path)
    (tmp_path / "choices.json").write_text('{"weighting": 0.5}')
    snapshot = snapshot_results(workspace)
    (tmp_path / "choices.json").write_text('{"weighting": 0.8}')   # the sweep's last configuration

    restore_results(workspace, snapshot)

    assert (tmp_path / "choices.json").read_text() == '{"weighting": 0.5}'


# ---------------------------------------------------------------------------
# The follow-up path, driven by a scripted model rather than a live one. This is the surface a
# demo actually exercises and the one the run itself never touches: the agent comes back to a
# workspace the sweep has been writing to, and its instructions promise that
# `beacon_ws.load("result")` is "the result you already produced".
# ---------------------------------------------------------------------------

FOLLOWUP_ASKS_WHY = (
    "import beacon_ws\n"
    "r = beacon_ws.load('result')\n"
    "print('priority set', '|'.join(r['unit'].astype(str).head(4)))\n"
)


def _followup(tmp_path, run, code):
    """What ui/chat.py does for a follow-up, without needing a browser session."""
    from beacon.agent.analyst import build_tools
    from beacon.agent.preflight import Preflight

    responses = [
        message(stop_reason="tool_use",
                content=[tool_use_block("f1", "run_code", {"code": code})]),
        message(stop_reason="end_turn", content=[text_block("because of its exposure")]),
    ]
    runtime = AgentRuntime(client=FakeClient(responses), max_steps=6, manifest=run.manifest)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        tools = build_tools(
            workspace=Workspace(tmp_path), manifest=run.manifest, sandbox=sandbox,
            runtime=runtime,
            # The gate exists so a *new* analysis declares what the request leaves open. A
            # follow-up has nothing to declare, and leaving it unsatisfied sent one real run into
            # a refusal loop that burned 38 executions.
            preflight=Preflight(declared=True),
        )
        return runtime.run(system="you are continuing", prompt="why is that one top?", tools=tools)


def test_a_follow_up_is_answered_about_the_answer_that_was_delivered(tmp_path):
    """The demo's most likely question, and the one that used to be answered wrongly.

    Every sweep configuration rewrites the workspace's result files, so without the restore the
    agent loads whichever configuration ran last and answers about a unit that was never on the
    page -- with real computed numbers, confidently.
    """
    run = _run(tmp_path, RANKING)
    delivered = "|".join(str(u) for u in run.analyst.ranking["unit"].head(4))
    last_config = "|".join(str(u) for u in [r for r in run.sweep.results if r.ok][-1].top_k(4))
    assert delivered != last_config, "the fixture must be able to tell the two apart"

    result = _followup(tmp_path, run, FOLLOWUP_ASKS_WHY)
    printed = "\n".join(str(c.output) for c in result.tool_calls if c.name == "run_code")

    assert f"priority set {delivered}" in printed
    assert last_config not in printed


def test_a_choice_that_was_never_varied_is_not_reported_as_one_that_did_not_matter(tmp_path):
    """Three states printed as "0.000 / no": measured and inert, pinned by screening, and varied
    with every alternative crashing. Only the first is evidence about the world; the other two
    are facts about the run, and a reader given all three identically concludes the wrong thing.
    """
    from beacon.agent.orchestrate import _levels_actually_run

    run = _run(tmp_path, RANKING)
    ran = _levels_actually_run(run.sweep)
    assert ran, "the sweep must expose which levels executed, or the table cannot tell them apart"

    # This fixture varies its one choice for real, so it must read as measured, not as unvaried.
    assert len(ran["weighting"]) == 2
    written = write_outputs(run, tmp_path / "out", model="a-model")
    report = written["report"].read_text()
    assert "| weighting |" in report
    assert "not varied" not in report


def test_the_table_says_not_varied_when_only_one_level_ever_ran(tmp_path):
    """The check-the-checker direction: force the state and confirm the wording changes."""
    from beacon.agent.orchestrate import _levels_actually_run

    run = _run(tmp_path, RANKING)
    # Drop every configuration that used the alternative, which is what a crash would do.
    keep = [(c, r) for c, r in zip(run.sweep.design, run.sweep.results)
            if str(c[0]) == str(run.manifest.choices[0].taken)]
    run.sweep.design = [c for c, _ in keep]
    run.sweep.results = [r for _, r in keep]

    assert len(_levels_actually_run(run.sweep)["weighting"]) == 1
    report = write_outputs(run, tmp_path / "out2", model="a-model")["report"].read_text()

    assert "| weighting | 0.5 | not varied | -- |" in report
    assert "Not varied: weighting" in report
    assert "this run did not find out" in report


def test_the_replay_gets_the_source_that_ran_not_the_one_that_failed(tmp_path):
    """The 27 Aug run-2 failure, in one test.

    A cell failed, the repair loop rewrote it, the rewritten version ran and saved the answer,
    and the run reported success. The replay then read the agent's own argument -- the broken
    original -- re-executed it for every configuration, and killed the run with "the analysis
    does not run at the agent's own values", after the answer, the figures and the report had
    all been produced. Every visible signal until that point said the run had worked.
    """
    from beacon.agent.orchestrate import _last_successful_code

    broken = "import beacon_ws\nbeacon_ws.save_result(  # deliberately unfinished\n"
    working = RANKING

    class Record:
        name = "run_code"
        is_error = False
        input = {"code": broken}
        output = {"ok": True, "stdout": "", "source": working}

    class Analyst:
        class result:
            tool_calls = [Record()]

    recovered = _last_successful_code(Analyst())

    assert recovered == working
    compile(recovered, "<replayed>", "exec")   # the point: the replay gets something runnable


def test_a_cell_that_needed_no_repair_replays_the_agents_own_argument(tmp_path):
    """The ordinary path must not change: with no repair there is no `source`, and the argument
    the agent sent is the source that ran."""
    from beacon.agent.orchestrate import _last_successful_code

    class Record:
        name = "run_code"
        is_error = False
        input = {"code": RANKING}
        output = {"ok": True, "stdout": ""}

    class Analyst:
        class result:
            tool_calls = [Record()]

    assert _last_successful_code(Analyst()) == RANKING


def test_a_run_whose_code_needed_repairing_still_replays(tmp_path):
    """End to end, which is where this defect lived.

    Run 2 on 27 Aug died here: a cell failed, the repair loop rewrote it, the rewrite ran and
    saved the answer, and the sweep then replayed the *original* broken source and killed the run
    after the report had been written. The unit tests cover the seam; this covers the whole path,
    because every stage passed on its own while the handover between two of them did not.
    """
    broken = RANKING.replace("t['svi'] * w", "t['svi'] * 'not a number'")
    repaired_holder = {"code": RANKING}

    responses = [
        message(stop_reason="tool_use", content=[
            tool_use_block("d1", "declare_open_questions", {"has_open_questions": False})]),
        message(stop_reason="tool_use", content=[
            tool_use_block("c1", "record_choice", {
                "name": "weighting", "taken": 0.5, "alternatives": [0.2],
                "kind": "technical", "rationale": "how the two inputs are balanced"})]),
        message(stop_reason="tool_use", content=[tool_use_block("r1", "run_code", {"code": broken})]),
        message(stop_reason="end_turn", content=[text_block(repaired_holder["code"])]),  # the repair
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]
    runtime = AgentRuntime(client=FakeClient(responses), max_steps=8)

    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run = run_everything(
            prompt="which tracts carry the most risk?", runtime=runtime, workspace=workspace,
            sandbox=sandbox, manifest=Manifest(run_id="t", prompt="which tracts carry the most risk?"),
            k=4, measure_noise_floor=False,
        )

    # The sweep must have executed against the repaired source rather than the broken one.
    assert any(r.ok for r in run.sweep.results), "every configuration failed: the replay got the broken source"
    assert len(run.analyst.ranking) > 0
