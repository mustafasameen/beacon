"""The cell that delivered the answer is the one replayed, and the review reads its literals.

A gate that objects after a cell ran keeps the cell's answer, so the replay and the rebuild must
select that cell, not an earlier draft. The review then lists the missing-data literals left in
the delivered code, and the units scored from a publisher's missing-value code. Every table,
column and value here is invented for the test.
"""

from __future__ import annotations

import pandas as pd
import pytest

from beacon.agent.analyst import run_analyst
from beacon.agent.orchestrate import _last_successful_code
from beacon.agent.preflight import Preflight
from beacon.agent.reverify import _answer_code
from beacon.agent.runtime import AgentRuntime, ToolCallRecord, _execute_tool
from beacon.agent.tools import ToolError, ToolSpec
from beacon.agent.workspace import Workspace
from beacon.check import review
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, text_block, tool_use_block

SAVE = (
    "beacon_ws.save_result(units, 'GEOID', 'score', 'a made-up score', 'units', "
    "geometry_from=None, headline='the first units score highest')\n"
)
DRAFT = (
    "import beacon_ws\nunits = beacon_ws.load('units')\n"
    "w = beacon_ws.choice('weighting', 0.5)\nunits['score'] = units['v'] * w\n" + SAVE
)
FINAL = (
    "import beacon_ws\nunits = beacon_ws.load('units')\n"
    "units['score'] = units['v'] * 0.5 + units['u']\n" + SAVE
)


# -- the replay and the rebuild select the delivered cell ------------------------------------


def _record(code: str, *, refused: bool = False) -> ToolCallRecord:
    if refused:
        return ToolCallRecord("t", "run_code", {"code": code}, "the analysis saved a result "
                              "without reading 'weighting'", True, ran={"ok": True})
    return ToolCallRecord("t", "run_code", {"code": code}, {"ok": True}, False)


def test_a_cell_refused_after_it_ran_is_the_one_replayed():
    analyst = type("Run", (), {})()
    calls = [_record(DRAFT), _record(FINAL, refused=True)]
    analyst.result = type("Result", (), {"tool_calls": calls})

    assert _last_successful_code(analyst) == FINAL


def test_a_refused_cell_whose_code_failed_is_not_replayed():
    failed = ToolCallRecord("t", "run_code", {"code": FINAL}, "refused", True, ran={"ok": False})
    analyst = type("Run", (), {})()
    analyst.result = type("Result", (), {"tool_calls": [_record(DRAFT), failed]})

    assert _last_successful_code(analyst) == DRAFT


def test_the_rebuild_selects_the_refused_final_cell_from_the_transcript():
    events = [
        {"event": "tool_call", "name": "run_code", "is_error": False,
         "input": {"code": DRAFT}, "output": {"ok": True}},
        {"event": "tool_call", "name": "run_code", "is_error": True,
         "input": {"code": FINAL}, "output": "refused", "ran": {"ok": True}},
        {"event": "tool_call", "name": "run_code", "is_error": True,
         "input": {"code": "beacon_ws.save_result(x)"}, "output": "a plain error"},
    ]

    assert _answer_code(events) == FINAL


def test_a_refusal_keeps_what_ran_on_the_record():
    def refusing(_input):
        raise ToolError("no", ran={"ok": True, "stdout": "done"})

    spec = ToolSpec(name="run_code", description="d", input_schema={"type": "object"},
                    handler=refusing)
    block = tool_use_block("b1", "run_code", {"code": "x = 1"})

    record = _execute_tool(block, {"run_code": spec})

    assert record.is_error and record.output == "no"
    assert record.ran == {"ok": True, "stdout": "done"}


def test_the_sweep_replays_a_final_cell_the_binding_gate_refused(tmp_path):
    """End to end: a clean draft, then a final cell that drops a recorded choice."""
    workspace = Workspace(tmp_path)
    workspace.stage(
        "units", pd.DataFrame({"GEOID": ["a", "b"], "v": [1.0, 2.0], "u": [3.0, 0.0]})
    )
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block("c1", "record_choice", {
            "name": "weighting", "taken": 0.5, "alternatives": [0.2], "kind": "technical",
            "rationale": "how much the made-up value counts"})]),
        message(stop_reason="tool_use",
                content=[tool_use_block("r1", "run_code", {"code": DRAFT})]),
        message(stop_reason="tool_use",
                content=[tool_use_block("r2", "run_code", {"code": FINAL})]),
        message(stop_reason="end_turn", content=[text_block("done")]),
    ]
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run = run_analyst(
            prompt="rank two made-up units",
            runtime=AgentRuntime(client=FakeClient(responses), max_steps=8),
            manifest=Manifest(run_id="t", prompt="t"),
            workspace=workspace,
            sandbox=sandbox,
            repair=False,
            preflight=Preflight(declared=True),
        )

    assert run.tool_calls[-1].is_error, "the binding gate refused the final cell"
    assert list(run.ranking["unit"]) == ["a", "b"], "the delivered answer is the final cell's"
    assert _last_successful_code(run) == FINAL


# -- the review lists literals left in the delivered code ------------------------------------


def _check(result: review.Review, check_id: str) -> review.Check:
    (found,) = [c for c in result.checks if c.id == check_id]
    return found


@pytest.mark.parametrize(
    ("code", "verdict"),
    [
        ("frame = frame[frame['population'] > 0]\n", "warning"),
        ("frame = frame[frame['population'] > 0]  # structural: a rate needs residents\n", "pass"),
        ("frame = frame[frame['population'] > beacon_ws.choice('min_population', 0)]\n", "pass"),
        (None, "not_checked"),
    ],
)
def test_the_review_lists_unrecorded_data_handling_left_in_the_delivered_code(code, verdict):
    result = review.run(Manifest(prompt="rank made-up units"), analysis_code=code)

    check = _check(result, "uncertainty.unrecorded_data_handling")
    assert check.verdict == verdict
    if verdict == "warning":
        assert "line 1" in check.evidence and "population" in check.evidence


# -- the review finds units scored from a publisher's code ------------------------------------


def _layer(tmp_path) -> dict:
    path = tmp_path / "made_up.parquet"
    pd.DataFrame({
        "GEOID": ["U1", "U2", "U3"], "EP_MADE": [12.5, -999.0, 30.0], "EP_OTHER": [1.0, 2.0, 3.0],
    }).to_parquet(path, index=False)
    return {"made_up": {"path": str(path), "format": "parquet", "source": "made_up",
                        "fields": ["GEOID", "EP_MADE", "EP_OTHER"]}}


RANKING = pd.DataFrame({"unit": ["U3", "U1", "U2"], "score": [60.0, 25.0, -1998.0]})
READS = "t = beacon_ws.load('made_up')\nt['score'] = t['EP_MADE'] * 2\n"


@pytest.mark.parametrize(
    ("code", "verdict"),
    [
        (READS, "fail"),
        (READS + "ids = t['GEOID']\n", "fail"),
        (READS.replace("t['score']", "t = t[t['EP_MADE'] >= 0]\nt['score']"), "pass"),
        (READS.replace(".load('made_up')", ".load('made_up').replace(-999, float('nan'))"),
         "pass"),
        ("t = beacon_ws.load('made_up')\nt['score'] = t['EP_OTHER']\n", "pass"),
    ],
)
def test_units_scored_from_a_publisher_code_fail_the_data_check(tmp_path, code, verdict):
    result = review.run(
        Manifest(prompt="rank made-up units"),
        ranking=RANKING,
        result_meta={"source_unit_column": "GEOID"},
        layers=_layer(tmp_path),
        analysis_code=code,
    )

    check = _check(result, "data.sentinel_propagation")
    assert check.verdict == verdict
    if verdict == "fail":
        assert check.evidence == "U2: made_up.EP_MADE"


def test_a_layer_that_cannot_be_matched_to_the_units_is_not_checked(tmp_path):
    layers = _layer(tmp_path)
    layers["made_up"]["fields"] = ["EP_MADE"]

    result = review.run(Manifest(prompt="p"), ranking=RANKING, result_meta={}, layers=layers,
                        analysis_code=READS)

    assert _check(result, "data.sentinel_propagation").verdict == "not_checked"
