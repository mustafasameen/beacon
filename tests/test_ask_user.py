"""The plain arm can ask: one free-text question tool, and nothing else of BEACON's.

The clarification arm is the plain agent that is allowed to ask. What it is given is the smallest
thing that lets it: a question in plain words and the reply as typed. It gets no options, no
recommendation, no recorded choice and no binding, so whatever it does with a reply is its own
work, which is what the comparison with BEACON is about. These hold that, and that the plain
belt and the plain prompt are what they were when the tool is not asked for. The model is a
scripted fake; the code runs in the real sandbox.
"""

from __future__ import annotations

import json

import pytest

from beacon.agent.analyst import (
    ASK_USER_BULLET,
    AnalysisFailed,
    PLAIN_ASK_SYSTEM,
    PLAIN_SYSTEM,
    build_tools,
    run_analyst,
)
from beacon.agent.asking import NO_PREFERENCE, ScriptedPerson
from beacon.agent.runtime import AgentRuntime
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, tool_use_block
from tests.test_fork import MODEL, PRIORITY_B, PROMPT, _used, _workspace, code, done

PLAIN_BELT = ["list_sources", "describe_source", "resolve_region", "fetch", "inspect", "run_code"]


def asks(question: str = "Which matters more to you here, exposure or vulnerability?"):
    return _used(message(stop_reason="tool_use", content=[
        tool_use_block("q1", "ask_user", {"question": question})]), 900, 80)


def _belt(tmp_path, **kwargs):
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        return build_tools(
            workspace=Workspace(tmp_path), manifest=Manifest(prompt="p"), sandbox=sandbox,
            runtime=AgentRuntime(client=FakeClient([]), max_steps=4), repair=False, **kwargs)


def test_the_plain_belt_gains_ask_user_only_when_asked_to_and_nothing_else(tmp_path):
    assert [t.name for t in _belt(tmp_path, arm="plain")] == PLAIN_BELT
    with_ask = _belt(tmp_path, arm="plain", ask_user=True)
    assert [t.name for t in with_ask] == [*PLAIN_BELT, "ask_user"]
    assert [t.name for t in _belt(tmp_path, arm="plain_evidence", ask_user=True,
                                  evidence={"families": {}})][-1] == "ask_user"

    schema = with_ask[-1].input_schema
    assert schema["required"] == ["question"]
    assert set(schema["properties"]) == {"question", "why"}, "no options, no recommendation"


def test_the_beacon_belt_has_ask_person_and_is_refused_ask_user(tmp_path):
    with pytest.raises(ValueError, match="plain arm's way to ask"):
        _belt(tmp_path, arm="beacon", ask_user=True)
    assert "ask_user" not in [t.name for t in _belt(tmp_path, arm="beacon")]


def test_the_prompt_mentions_ask_user_by_one_bullet_and_the_plain_prompt_is_unchanged():
    assert PLAIN_ASK_SYSTEM.replace(ASK_USER_BULLET, "") == PLAIN_SYSTEM
    assert PLAIN_ASK_SYSTEM.count(ASK_USER_BULLET) == 1
    assert "ask_user" in PLAIN_ASK_SYSTEM and "ask_user" not in PLAIN_SYSTEM
    lowered = PLAIN_ASK_SYSTEM.lower()
    for procedure in ("ask_person", "record_choice", "beacon_ws.choice", "declare", "options"):
        assert procedure not in lowered, procedure


def test_a_plain_run_can_ask_and_receives_the_scripted_text(tmp_path):
    workspace = _workspace(tmp_path / "ws")
    manifest = Manifest(prompt=PROMPT)
    client = FakeClient([asks(), code(), done()])
    person = ScriptedPerson(PRIORITY_B)
    runtime = AgentRuntime(client=client, model=MODEL, max_steps=8)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        run = run_analyst(
            prompt=PROMPT, runtime=runtime, manifest=manifest, workspace=workspace,
            sandbox=sandbox, repair=False, arm="plain", ask_user=True, answerer=person)

    first = client.messages.calls[0]
    assert "ask_user" in [t["name"] for t in first["tools"]]
    assert "ask_user" in first["system"][0]["text"]
    reply = json.loads(client.messages.calls[1]["messages"][-1]["content"][0]["content"])
    assert reply == {"answer": PRIORITY_B, "answered_by": "person"}
    assert person.log[0]["rule"] == "priority" and person.log[0]["channel"] == "ask_user"
    assert [c.name for c in run.tool_calls] == ["ask_user", "run_code"]
    assert set(run.ranking["unit"]) == {"a", "b", "c"}
    # No record and no binding: the question and the reply are in the notes and nowhere else.
    assert manifest.choices == []
    assert any("ask_user" in n and PRIORITY_B in n for n in manifest.notes)


def test_the_plain_arm_without_the_tool_cannot_ask(tmp_path):
    workspace = _workspace(tmp_path / "ws")
    client = FakeClient([asks(), done()])
    runtime = AgentRuntime(client=client, model=MODEL, max_steps=4)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        with pytest.raises(AnalysisFailed):
            run_analyst(
                prompt=PROMPT, runtime=runtime, manifest=Manifest(prompt=PROMPT),
                workspace=workspace, sandbox=sandbox, repair=False, arm="plain")

    assert "ask_user" not in [t["name"] for t in client.messages.calls[0]["tools"]]
    refused = client.messages.calls[1]["messages"][-1]["content"][0]
    assert refused["is_error"] is True and "no such tool" in refused["content"]


@pytest.mark.parametrize(
    "answerer",
    [None, lambda payload: None, lambda payload: "   ", lambda payload: 1 / 0],
    ids=["no one", "no reply", "blank", "unreachable"],
)
def test_when_nobody_answers_the_agent_is_told_and_goes_on(tmp_path, answerer):
    workspace = _workspace(tmp_path / "ws")
    manifest = Manifest(prompt=PROMPT)
    client = FakeClient([asks(), code(), done()])
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        run = run_analyst(
            prompt=PROMPT, runtime=AgentRuntime(client=client, model=MODEL, max_steps=8),
            manifest=manifest, workspace=workspace, sandbox=sandbox, repair=False,
            arm="plain", ask_user=True, answerer=answerer)

    reply = json.loads(client.messages.calls[1]["messages"][-1]["content"][0]["content"])
    assert reply["answer"] is None and reply["answered_by"] == "nobody"
    assert "Carry on" in reply["note"]
    assert set(run.ranking["unit"]) == {"a", "b", "c"}


def test_a_second_question_gets_the_registered_no_preference_reply(tmp_path):
    workspace = _workspace(tmp_path / "ws")
    client = FakeClient([asks(), asks("Which year of the survey?"), code(), done()])
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        run_analyst(
            prompt=PROMPT, runtime=AgentRuntime(client=client, model=MODEL, max_steps=8),
            manifest=Manifest(prompt=PROMPT), workspace=workspace, sandbox=sandbox,
            repair=False, arm="plain", ask_user=True, answerer=ScriptedPerson(PRIORITY_B))

    second = json.loads(client.messages.calls[2]["messages"][-1]["content"][0]["content"])
    assert second["answer"] == NO_PREFERENCE
