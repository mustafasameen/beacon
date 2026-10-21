"""The binding refusal is for a cell that saved a result, and a run is told once when none was.

A cell can call save_result and save nothing: it fails before the call, or inside it. Refusing
such a cell with "the result you just saved is kept" told a live agent its answer existed when it
did not; it wrote its summary, stopped, and the run ended with no answer. Every run, choice and
number here is invented, and the code runs in the real sandbox against a scripted model.
"""

from __future__ import annotations

import pytest

from beacon.agent.analyst import AnalysisFailed, build_tools, run_analyst
from beacon.agent.preflight import Preflight
from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import ToolError
from beacon.agent.workspace import Workspace
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, text_block, tool_use_block

FRAME = (
    "import beacon_ws\n"
    "import pandas as pd\n"
    "frame = pd.DataFrame({'unit': ['a', 'b', 'c'], 'score': [3.0, 2.0, 1.0]})\n"
)
SAVE = "beacon_ws.save_result(frame, 'unit', 'score', 'a made-up score', 'made-up units')\n"

#: Saves, and reads nothing through beacon_ws.choice.
SAVES = FRAME + SAVE
#: Calls save_result, and raises before it is reached.
RAISES_BEFORE = FRAME + "raise ValueError('a made-up failure before the save')\n" + SAVE
#: Calls save_result with a score column the frame does not have, so the call itself raises.
RAISES_INSIDE = FRAME + SAVE.replace("'score', 'a made", "'no_such_column', 'a made")
#: Saves, reading the recorded choice.
BINDS = FRAME + "weighting = beacon_ws.choice('weighting', 0.5)\n" + SAVE

KEPT = "The result you just saved is kept"


def _manifest() -> Manifest:
    manifest = Manifest(run_id="t", prompt="rank three made-up units")
    manifest.record_choice(Choice(
        stage="analyst", name="weighting", taken=0.5, alternatives=[0.2, 0.8],
        kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT, rationale="made up",
    ))
    return manifest


def _run_code(tmp_path, sandbox, manifest, state=None):
    tools = build_tools(
        workspace=Workspace(tmp_path), manifest=manifest, sandbox=sandbox,
        runtime=AgentRuntime(client=FakeClient([]), max_steps=4), repair=False,
        preflight=Preflight(declared=True), state=state,
    )
    return next(t for t in tools if t.name == "run_code")


@pytest.mark.parametrize("code", [RAISES_BEFORE, RAISES_INSIDE], ids=["before", "inside"])
def test_a_save_that_failed_returns_the_failure_and_a_note_not_the_refusal(tmp_path, code):
    state: dict[str, str] = {}
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run_code = _run_code(tmp_path, sandbox, _manifest(), state)
        result = run_code.handler({"code": code})

    assert result["ok"] is False
    assert "Traceback" in result["stderr"]
    assert "did not save a result" in result["note"]
    assert "weighting = beacon_ws.choice('weighting', 0.5)" in result["note"]
    assert KEPT not in result["note"]
    assert not (tmp_path / "result.csv").exists()
    assert "Traceback" in state["unsaved"] and "saved_code" not in state


def test_a_cell_that_saves_and_leaves_a_choice_unbound_is_refused_as_before(tmp_path):
    state: dict[str, str] = {}
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run_code = _run_code(tmp_path, sandbox, _manifest(), state)
        with pytest.raises(ToolError, match=KEPT) as raised:
            run_code.handler({"code": SAVES})

    assert raised.value.ran["ok"] is True
    assert (tmp_path / "result.csv").exists()
    assert state["saved_code"] == SAVES and "unsaved" not in state


def test_a_failed_save_after_an_earlier_one_is_not_taken_for_a_new_save(tmp_path):
    """The result on disk is the earlier cell's; this one wrote nothing, so it is not refused."""
    state: dict[str, str] = {}
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run_code = _run_code(tmp_path, sandbox, _manifest(), state)
        run_code.handler({"code": BINDS})
        result = run_code.handler({"code": RAISES_BEFORE})

    assert result["ok"] is False and "did not save a result" in result["note"]
    assert state["saved_code"] == BINDS


def test_a_saving_cell_that_binds_its_choices_passes_with_no_note(tmp_path):
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run_code = _run_code(tmp_path, sandbox, _manifest())
        result = run_code.handler({"code": BINDS})

    assert result["ok"] is True and "note" not in result


# -- the end of the loop ---------------------------------------------------------------------


def _code(block_id: str, code: str):
    return message(stop_reason="tool_use", content=[tool_use_block(block_id, "run_code",
                                                                   {"code": code})])


def _done(text: str = "done"):
    return message(stop_reason="end_turn", content=[text_block(text)])


def _analyse(tmp_path, responses, *, max_steps=12):
    client = FakeClient(responses)
    manifest = _manifest()
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        try:
            run = run_analyst(
                prompt="rank three made-up units",
                runtime=AgentRuntime(client=client, max_steps=max_steps),
                manifest=manifest, workspace=Workspace(tmp_path), sandbox=sandbox,
                repair=False, preflight=Preflight(declared=True),
            )
        except AnalysisFailed as failed:
            run = failed
    return run, client, manifest


def _reminders(client) -> list[str]:
    """Each reminder the model was sent, once however many requests carried it.

    The newest user turn goes out as text blocks rather than a string, so both are read.
    """
    sent = []
    for call in client.messages.calls:
        for turn in call["messages"]:
            if turn["role"] != "user":
                continue
            content = turn["content"]
            if isinstance(content, str):
                sent.append(content)
            elif isinstance(content, list):
                sent += [b.get("text", "") for b in content if isinstance(b, dict)]
    return sorted({text for text in sent if text.startswith("No result was saved")})


def test_a_run_ending_with_no_result_after_a_failed_save_gets_one_more_turn(tmp_path):
    run, client, manifest = _analyse(tmp_path, [
        _code("c1", RAISES_BEFORE), _done("summary written"), _code("c2", BINDS), _done(),
    ])

    assert not isinstance(run, AnalysisFailed)
    assert list(run.ranking["unit"]) == ["a", "b", "c"]
    [reminder] = _reminders(client)
    assert "a made-up failure before the save" in reminder
    assert "save_result or save_number did not save one" in reminder
    assert sum("the agent was told once" in note for note in manifest.notes) == 1


def test_the_reminder_is_given_once_per_run(tmp_path):
    run, client, _ = _analyse(tmp_path, [
        _code("c1", RAISES_BEFORE), _done(), _code("c2", RAISES_INSIDE), _done(),
    ])

    assert isinstance(run, AnalysisFailed)
    assert len(_reminders(client)) == 1
    assert len(client.messages.calls) == 4


def test_no_reminder_when_a_result_exists(tmp_path):
    run, client, _ = _analyse(tmp_path, [
        _code("c1", BINDS), _code("c2", RAISES_BEFORE), _done(),
    ])

    assert not isinstance(run, AnalysisFailed)
    assert _reminders(client) == []
    assert len(client.messages.calls) == 3


def test_no_reminder_when_no_save_was_tried(tmp_path):
    run, client, _ = _analyse(tmp_path, [_code("c1", FRAME + "print(len(frame))\n"),
                                                  _done()])

    assert isinstance(run, AnalysisFailed) and _reminders(client) == []


def test_the_reminder_is_given_even_when_the_step_budget_is_spent(tmp_path):
    run, client, _ = _analyse(
        tmp_path, [_code("c1", RAISES_BEFORE), _done(), _code("c2", BINDS)], max_steps=2,
    )

    assert len(_reminders(client)) == 1
    assert not isinstance(run, AnalysisFailed), "the extra turn was enough to save"
