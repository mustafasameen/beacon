"""The analyst loop: goal in, ranking out, and what happens when there is no ranking.

Every failure mode here shares one property worth stating: the loop can finish cleanly, report
success at every step, and still have produced nothing. A caller handed an empty DataFrame would
have to remember to check; a caller handed an exception does not. So the tests below are mostly
about the ways a run can end badly, and they assert that each one says which way it was.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from beacon.agent.analyst import AnalysisFailed, build_tools, run_analyst
from beacon.agent.preflight import Preflight
from beacon.agent.runtime import AgentRuntime
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, text_block, tool_use_block

def _declared() -> Preflight:
    """A run whose agent has already said the request settles its own value questions."""
    return Preflight(declared=True)


EXPECTED_TOOLS = {
    "list_sources",
    "describe_source",
    "readings",
    "take_reading",
    "resolve_region",
    "fetch",
    "inspect",
    "run_code",
    "record_choice",
    "ask_person",
    "declare_open_questions",
}


def _runtime(responses: list, **kwargs) -> AgentRuntime:
    return AgentRuntime(client=FakeClient(responses), max_steps=kwargs.pop("max_steps", 12))


def test_the_belt_carries_every_tool_the_system_prompt_names(tmp_path):
    """A tool named in the prompt and absent from the belt is an instruction to hallucinate."""
    workspace = Workspace(tmp_path)
    manifest = Manifest(run_id="t", prompt="t")
    runtime = _runtime([])
    with ExecutionSandbox(timeout=5, workdir=tmp_path) as sandbox:
        tools = build_tools(
            workspace=workspace,
            manifest=manifest,
            sandbox=sandbox,
            runtime=runtime,
            repair=False,
            preflight=_declared(),
        )
    assert {t.name for t in tools} == EXPECTED_TOOLS


def test_a_refusal_is_reported_as_a_refusal_with_its_category(tmp_path):
    responses = [
        message(
            stop_reason="refusal",
            content=[],
            stop_details=SimpleNamespace(type="refusal", refusal_category="policy"),
        )
    ]
    with ExecutionSandbox(timeout=5, workdir=tmp_path) as sandbox:
        with pytest.raises(AnalysisFailed, match="refused"):
            run_analyst(
                prompt="rank tracts",
                runtime=_runtime(responses),
                manifest=Manifest(run_id="t", prompt="t"),
                workspace=Workspace(tmp_path),
                sandbox=sandbox,
                repair=False,
                preflight=_declared(),
            )


def test_a_clean_finish_with_no_ranking_saved_is_a_failure(tmp_path):
    """The agent said it was done. It saved nothing. That is a failed run, not an empty one."""
    responses = [message(stop_reason="end_turn", content=[text_block("all done")])]
    with ExecutionSandbox(timeout=5, workdir=tmp_path) as sandbox:
        with pytest.raises(AnalysisFailed, match="without saving a ranking"):
            run_analyst(
                prompt="rank tracts",
                runtime=_runtime(responses),
                manifest=Manifest(run_id="t", prompt="t"),
                workspace=Workspace(tmp_path),
                sandbox=sandbox,
                repair=False,
                preflight=_declared(),
            )


def test_hitting_the_step_cap_says_so_rather_than_only_reporting_no_ranking(tmp_path):
    """Out of room and gave up look identical from the outside unless the message separates them."""
    responses = [
        message(
            stop_reason="tool_use",
            content=[tool_use_block("b1", "list_sources", {})],
        )
    ]
    with ExecutionSandbox(timeout=5, workdir=tmp_path) as sandbox:
        with pytest.raises(AnalysisFailed, match="step cap"):
            run_analyst(
                prompt="rank tracts",
                runtime=_runtime(responses, max_steps=1),
                manifest=Manifest(run_id="t", prompt="t"),
                workspace=Workspace(tmp_path),
                sandbox=sandbox,
                repair=False,
                preflight=_declared(),
            )


def test_a_run_that_saves_a_ranking_returns_it_with_the_whole_trace(tmp_path):
    """The success path: code runs in the sandbox, saves a ranking, and the loop hands it back."""
    workspace = Workspace(tmp_path)
    import pandas as pd

    workspace.stage("units", pd.DataFrame({"GEOID": ["a", "b"], "v": [2.0, 1.0]}))

    code = (
        "import beacon_ws\n"
        "units = beacon_ws.load('units')\n"
        "beacon_ws.save_result(units, 'GEOID', 'v', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    responses = [
        message(
            stop_reason="tool_use",
            content=[tool_use_block("b1", "run_code", {"code": code})],
        ),
        message(stop_reason="end_turn", content=[text_block("ranked by v")]),
    ]
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run = run_analyst(
            prompt="rank tracts",
            runtime=_runtime(responses),
            manifest=Manifest(run_id="t", prompt="t"),
            workspace=workspace,
            sandbox=sandbox,
            repair=False,
            preflight=_declared(),
        )

    assert list(run.ranking["unit"]) == ["a", "b"]
    assert run.ranking["score"].tolist() == [2.0, 1.0]
    assert [c.name for c in run.tool_calls] == ["run_code"]
    assert run.steps >= 1


def test_a_progress_observer_sees_each_tool_call_as_it_happens(tmp_path):
    """Without this, a run's trace is only readable after it is over.

    A run takes minutes and a wrong one should be stoppable before it finishes, so the loop
    reports each call as it completes rather than only in the returned result.
    """
    seen = []
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block("b1", "list_sources", {})]),
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]
    runtime = AgentRuntime(
        client=FakeClient(responses), max_steps=5, on_tool_call=lambda r: seen.append(r.name)
    )
    with ExecutionSandbox(timeout=5, workdir=tmp_path) as sandbox:
        with pytest.raises(AnalysisFailed):
            run_analyst(
                prompt="rank tracts",
                runtime=runtime,
                manifest=Manifest(run_id="t", prompt="t"),
                workspace=Workspace(tmp_path),
                sandbox=sandbox,
                repair=False,
                preflight=_declared(),
            )

    assert seen == ["list_sources"]


def test_a_broken_observer_does_not_abort_a_working_run(tmp_path):
    """Watching a run must not be more dangerous than not watching it."""
    import pandas as pd

    workspace = Workspace(tmp_path)
    workspace.stage("units", pd.DataFrame({"GEOID": ["a"], "v": [1.0]}))
    code = (
        "import beacon_ws\n"
        "beacon_ws.save_result(beacon_ws.load('units'), 'GEOID', 'v', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block("b1", "run_code", {"code": code})]),
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]

    def explode(_record):
        raise RuntimeError("the display is broken")

    runtime = AgentRuntime(client=FakeClient(responses), max_steps=5, on_tool_call=explode)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run = run_analyst(
            prompt="rank tracts",
            runtime=runtime,
            manifest=Manifest(run_id="t", prompt="t"),
            workspace=workspace,
            sandbox=sandbox,
            repair=False,
            preflight=_declared(),
        )

    assert len(run.ranking) == 1


def test_what_the_agent_says_between_tool_calls_is_reported(tmp_path):
    """A run narrated from a table of tool names reads as a log. The agent's own words do not.

    This is the only part of a run written in the agent's voice, and discarding it turns
    watching an analyst work into reading a machine's output.
    """
    said: list[str] = []
    code = (
        "import beacon_ws\n"
        "beacon_ws.save_result(beacon_ws.load('units'), 'GEOID', 'v', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    import pandas as pd

    workspace = Workspace(tmp_path)
    workspace.stage("units", pd.DataFrame({"GEOID": ["a"], "v": [1.0]}))

    responses = [
        message(
            stop_reason="tool_use",
            content=[
                text_block("I need the loss layer first, so I will see what is registered."),
                tool_use_block("b1", "run_code", {"code": code}),
            ],
        ),
        message(stop_reason="end_turn", content=[text_block("Ranked them.")]),
    ]
    runtime = AgentRuntime(
        client=FakeClient(responses), max_steps=5, on_say=lambda text: said.append(text)
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run_analyst(
            prompt="rank",
            runtime=runtime,
            manifest=Manifest(run_id="t", prompt="t"),
            workspace=workspace,
            sandbox=sandbox,
            repair=False,
            preflight=_declared(),
        )

    assert "I need the loss layer first" in said[0]


def test_a_broken_narrator_does_not_stop_the_run(tmp_path):
    import pandas as pd

    workspace = Workspace(tmp_path)
    workspace.stage("units", pd.DataFrame({"GEOID": ["a"], "v": [1.0]}))
    code = "import beacon_ws\nbeacon_ws.save_result(beacon_ws.load('units'), 'GEOID', 'v', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    responses = [
        message(
            stop_reason="tool_use",
            content=[text_block("here goes"), tool_use_block("b1", "run_code", {"code": code})],
        ),
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]

    def explode(_text):
        raise RuntimeError("display is broken")

    runtime = AgentRuntime(client=FakeClient(responses), max_steps=5, on_say=explode)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run = run_analyst(
            prompt="rank",
            runtime=runtime,
            manifest=Manifest(run_id="t", prompt="t"),
            workspace=workspace,
            sandbox=sandbox,
            repair=False,
            preflight=_declared(),
        )
    assert len(run.ranking) == 1


# -- binding gate: a person's answer must be replayable ------------------------------------


def _human_choice(name="w", taken="both", alternatives=("coastal", "riverine")):
    from beacon.manifest import Choice, ChoiceKind, Settlement

    return Choice(
        stage="analyst",
        name=name,
        taken=taken,
        alternatives=list(alternatives),
        kind=ChoiceKind.VALUE,
        settled_by=Settlement.HUMAN,
        rationale="value-laden",
    )


def test_a_hard_coded_human_answer_is_caught():
    """A person answered, and the code baked the answer in rather than binding it.

    This is what the first live facility run did: two questions asked, both answered, both
    hard-coded. The sweep then varied five choices across 243 configurations, every one produced
    an identical answer, and the decomposition reported 0.0000 for all of them -- which reads as
    an unusually robust result rather than a disconnected one.
    """
    from beacon.agent.analyst import _unbound_choices

    manifest = Manifest(run_id="t", prompt="p")
    manifest.record_choice(_human_choice())

    unbound = _unbound_choices(manifest, "score = frame['a'] + frame['b']  # both")

    assert [c.name for c in unbound] == ["w"]


def test_a_bound_human_answer_passes():
    """Read through beacon_ws.choice, the alternative stays replayable."""
    from beacon.agent.analyst import _unbound_choices

    manifest = Manifest(run_id="t", prompt="p")
    manifest.record_choice(_human_choice())

    code = "w = beacon_ws.choice('w', 'both')\nscore = pick(w)"

    assert _unbound_choices(manifest, code) == []


def test_an_agent_settled_choice_must_bind_too():
    """Recording an alternative is a claim it could have gone differently. The code must allow it.

    This was once scoped to human-settled choices only. A Butte County wildfire run recorded
    ``wildfire_risk_metric`` with two real alternatives, hard-coded 'WFIR_EALT', and shipped a
    sensitivity analysis where every effect was zero because all six configurations ran identical
    code -- one of those choices would have moved the top twenty by a tract.
    """
    from beacon.agent.analyst import _unbound_choices
    from beacon.manifest import Choice, ChoiceKind, Settlement

    manifest = Manifest(run_id="t", prompt="p")
    manifest.record_choice(
        Choice(
            stage="analyst",
            name="which_source",
            taken="nri",
            alternatives=["nfhl"],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.RULE,
            rationale="nfhl was unavailable",
        )
    )

    assert [c.name for c in _unbound_choices(manifest, "x = 1")] == ["which_source"]
    assert _unbound_choices(manifest, "which_source = beacon_ws.choice('which_source', 'nri')") == []


def test_the_gate_fires_on_the_code_from_the_run_that_motivated_it():
    """The real analysis: two human answers recorded, neither read by the code."""
    from beacon.agent.analyst import _unbound_choices

    manifest = Manifest(run_id="t", prompt="which hospitals are most exposed")
    manifest.record_choice(_human_choice(name="asked_should_hospital_flood_exposure_be"))
    manifest.record_choice(_human_choice(name="asked_should_hospitals_in_lower_risk"))

    code = (
        "zone_severity_map = beacon_ws.choice('flood_zone_severity_ranking', {'VE': 5})\n"
        "multiple_zone_method = beacon_ws.choice('multiple_zone_aggregation', 'most_severe')\n"
        "result = result.sort_values(['zone_severity', 'BEDS'], ascending=[False, False])\n"
    )

    assert len(_unbound_choices(manifest, code)) == 2


def test_only_the_cell_that_saves_the_answer_is_gated():
    """Intermediate cells must not be gated.

    ``Workspace.result_meta`` returns a default mapping rather than ``None`` when no result
    exists, so the first version of this gate -- which tested it for ``None`` -- fired on every
    cell in the run. A live run spent two steps on it and concluded it had to "include the
    choice bindings in every code cell", which is exactly the noise the gate should not create.
    """
    from beacon.agent.analyst import _saves_the_answer

    assert _saves_the_answer("beacon_ws.save_result(frame, 'NAME', 's', 'w', 'hospitals', geometry_from=None, headline='top units cluster in the highest-loss tracts')")
    assert not _saves_the_answer("frame = beacon_ws.load('nri')\nprint(frame.columns)")
    assert not _saves_the_answer("joined = gpd.sjoin(a, b, predicate='intersects')")


def test_a_late_choice_is_recorded_with_a_note_rather_than_refused():
    """One rule, one gate. `run_code` refuses; recording afterwards records and explains.

    Both used to refuse. That is two interruptions for one problem, and this was the one the
    agent could not act on -- by the time it fires the analysis has already run, so the only way
    out is to re-run and re-record. `verify.inert_choices` already reports an unbound choice as
    blocking, so the defect is caught either way.
    """
    from beacon.agent.analyst import _guard_late_choices
    from beacon.agent.tools import make_record_choice_tool

    manifest = Manifest(run_id="t", prompt="p")
    state = {"saved_code": "score = frame['WFIR_EALT']\nbeacon_ws.save_result(frame, 'NAME', 'score', 'w', 'schools')"}
    tool = _guard_late_choices(make_record_choice_tool(manifest=manifest, stage="analyst"), state)

    result = tool.handler({
        "name": "wildfire_risk_metric",
        "taken": "WFIR_EALT",
        "alternatives": ["WFIR_AFREQ", "WFIR_RISKS"],
        "kind": "value",
        "rationale": "recorded as an afterthought",
        "question": "Which wildfire metric should rank the schools?",
    })

    assert [c.name for c in manifest.choices] == ["wildfire_risk_metric"], "it must be recorded"
    assert "does not read" in result["note"], "and the note must say the analysis ignores it"


def test_choices_recorded_before_any_result_are_untouched():
    """The guard must not interfere with the normal order of work."""
    from beacon.agent.analyst import _guard_late_choices
    from beacon.agent.tools import make_record_choice_tool

    manifest = Manifest(run_id="t", prompt="p")
    tool = _guard_late_choices(make_record_choice_tool(manifest=manifest, stage="analyst"), {})

    tool.handler({
        "name": "early", "taken": 0.5, "alternatives": [0.3],
        "kind": "value", "rationale": "recorded before the analysis ran",
        "question": "How much should economic loss count against social vulnerability?",
    })

    assert [c.name for c in manifest.choices] == ["early"]


# --------------------------------------------------------------------------------------
# Definitions: the contested words the agent has to operationalize
# --------------------------------------------------------------------------------------


def test_the_prompt_makes_the_agent_state_its_definition_before_fetching():
    """A contested word is given a stated reading, recorded as a value choice, before any fetch.

    The ordering is the substance. A definition chosen after the data is in hand is a
    justification for what was already done, and the reading determines which sources are worth
    pulling in the first place.
    """
    from beacon.agent.analyst import SYSTEM

    assert "before you \\\nfetch" in SYSTEM or "before you fetch" in SYSTEM.replace("\\\n", "")
    flat = SYSTEM.replace("\\\n", "")
    assert "record it with take_reading before you fetch" in flat
    assert "Only use record_choice for a contested term whose readings list is empty" in flat
    assert "fetch and stage every column required by the written alternatives" in flat
    # The three axes a reader could disagree along, each named.
    for axis in ("Which construct", "Which instrument", "Whose reference population"):
        assert axis in flat, f"the prompt must name the {axis!r} axis"


def test_the_prompt_carries_no_borrowed_numbers_or_named_indices():
    """The instructions state the rule; they carry no figures and name no index.

    A number in the prompt is a number the agent did not compute. Repeated into a report about a
    county where it was never measured, it is indistinguishable from a finding, which is the
    failure the instructions elsewhere forbid. Naming particular indices would also settle, in
    the harness, a question the agent is supposed to answer from the sources it reads.
    """
    from beacon.agent.analyst import SYSTEM

    flat = SYSTEM.replace("\\\n", "")
    for borrowed in ("0.46", "0.64", "SoVI", "BRIC", "compelling evidence", "median age"):
        assert borrowed not in flat, f"{borrowed!r} is evidence for the rule, not the rule"


def test_the_agent_is_pointed_at_the_sources_rather_than_at_its_own_recall():
    """The rule has to survive a request about something other than social vulnerability.

    Whatever instruments exist for a construct is a fact about the roster, discoverable with
    describe_source and inspect. Naming them in the prompt would both date it and cap it.
    """
    from beacon.agent.analyst import SYSTEM

    flat = SYSTEM.replace("\\\n", "")
    assert "describe_source and inspect will tell" in flat
    assert "better basis than any general knowledge" in flat


def test_raw_components_are_preferred_over_a_blended_composite():
    """The same instruction the objectives argument depends on: a composite that already blends
    two things cannot show what it traded away between them."""
    from beacon.agent.analyst import SYSTEM

    flat = SYSTEM.replace("\\\n", "")
    assert "double-count" in flat
    assert "raw components" in flat.lower()


def test_the_prompt_names_what_is_not_installed_as_well_as_what_is():
    """Sandbox enforcement and a prompt rule are complements, not alternatives.

    The import guard refuses `arcpy` at the moment of import, which costs the agent a step and
    tells it only that something was refused. Naming the absent libraries and their replacements
    up front is what stops the attempt being made -- models trained on GIS corpora reach for
    arcpy by default, and the guard alone was reported insufficient for smaller models.
    """
    from beacon.agent.analyst import SYSTEM

    flat = SYSTEM.replace("\\\n", "")
    for absent in ("arcpy", "pykrige", "scikit-learn", "osmnx"):
        assert absent in flat, f"the prompt must name {absent} as unavailable"
    for present in ("scipy", "networkx", "rasterstats"):
        assert present in flat, f"the prompt must name {present} as available"
    assert "scipy.interpolate" in flat, "an unavailable library needs its replacement named"


def test_the_prompt_and_the_sandbox_allowlist_agree():
    """A prompt promising a library the guard refuses costs a step and reads as a broken tool.

    The reverse -- an allowed library nobody mentions -- is a capability the agent never uses.
    """
    from beacon.agent.analyst import SYSTEM
    from beacon.sandbox.policy import ALLOWED_IMPORTS

    flat = SYSTEM.replace("\\\n", "")
    for promised in ("geopandas", "shapely", "pyproj", "rasterio", "rasterstats",
                     "numpy", "pandas", "matplotlib", "scipy", "networkx"):
        assert promised in flat
        assert promised in ALLOWED_IMPORTS, f"the prompt promises {promised}; the guard blocks it"
    for named_absent in ("arcpy", "pykrige", "osmnx"):
        assert named_absent not in ALLOWED_IMPORTS, (
            f"the prompt says {named_absent} is unavailable but the guard allows it"
        )


def test_a_failed_analysis_carries_its_own_record(tmp_path):
    """A run that fails is the one worth reading. Raising a bare message loses the trace at
    exactly the moment it becomes evidence, so the failure carries the loop's result and the
    manifest and a caller can persist them the way a finished run does."""
    from beacon.agent.analyst import AnalysisFailed

    responses = [message(stop_reason="end_turn", content=[text_block("I am done")])]
    manifest = Manifest(run_id="t", prompt="rank tracts")
    sandbox = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(ok=True, stdout="", stderr=""))

    with pytest.raises(AnalysisFailed) as caught:
        run_analyst(
            prompt="rank tracts",
            runtime=_runtime(responses),
            manifest=manifest,
            workspace=Workspace(tmp_path),
            sandbox=sandbox,
            repair=False,
            preflight=_declared(),
        )

    assert caught.value.result is not None
    assert caught.value.result.steps >= 1
    assert caught.value.manifest is manifest
