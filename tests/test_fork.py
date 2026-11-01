"""Two runs from one moment: the snapshot, the children, and a statement before the first cell.

The experiment these serve compares two runs that differ in what a person said and in nothing
else, so what is held here is that: the conversation up to the answer is the same bytes in both,
the analyst's state comes back whole so the child is not refused what the parent had earned, the
pending question reaches the child's own answerer, and the shared part is paid for once. Every
run, request, model and number is invented, the code runs in the real sandbox, and the model is a
scripted fake: nothing reaches a model or the network.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from beacon.agent import fork
from beacon.agent.analyst import AnalysisFailed, AnalystState, run_analyst
from beacon.agent.asking import ScriptedPerson
from beacon.agent.runtime import HELD_CELL, AgentRuntime, AgentRuntimeError
from beacon.agent.tools import ToolError
from beacon.agent.workspace import Workspace
from beacon.manifest import Fetch, Manifest, Settlement
from beacon.pricing import run_cost
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient, message, text_block, tool_use_block

MODEL = "a-model"
PROMPT = "rank three made-up units"
QUESTION = "How should exposure be weighed against vulnerability?"
OPTIONS = ["weigh exposure most", "weigh vulnerability most"]
PRIORITY_A = "weigh vulnerability most"
PRIORITY_B = "Protect the tracts with the most households first."

CODE = (
    "import beacon_ws\n"
    "t = beacon_ws.load('units')\n"
    "w = beacon_ws.choice('weighting', 'weigh exposure most')\n"
    "t['score'] = t['eal'] if w == 'weigh exposure most' else t['svi']\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a score', 'units', geometry_from=None,\n"
    "    headline='the first unit carries the most')\n"
)


def _used(response: SimpleNamespace, tokens_in: int, tokens_out: int) -> SimpleNamespace:
    response.usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out)
    return response


def declare(open_: bool = True) -> SimpleNamespace:
    payload = {"has_open_questions": open_, **({"questions": [QUESTION]} if open_ else {})}
    return _used(message(stop_reason="tool_use", content=[
        text_block("Before I compute anything, one thing is open."),
        tool_use_block("d1", "declare_open_questions", payload)]), 1000, 100)


def ask() -> SimpleNamespace:
    return _used(message(stop_reason="tool_use", content=[tool_use_block(
        "a1", "ask_person",
        {"name": "weighting", "question": QUESTION, "options": OPTIONS,
         "recommended": OPTIONS[0], "gap_kind": "value_laden", "why": "the units reorder"})]),
        1200, 120)


def bind(value: object) -> SimpleNamespace:
    return _used(message(stop_reason="tool_use", content=[tool_use_block(
        "b1", "ask_person", {"name": "weighting", "bind_answer_to": value})]), 1300, 60)


def code(block_id: str = "r1") -> SimpleNamespace:
    return _used(message(stop_reason="tool_use", content=[
        tool_use_block(block_id, "run_code", {"code": CODE})]), 1500, 300)


def done() -> SimpleNamespace:
    return _used(message(stop_reason="end_turn", content=[text_block("done")]), 1600, 40)


def _workspace(directory) -> Workspace:
    workspace = Workspace(directory)
    workspace.stage("units", pd.DataFrame(
        {"GEOID": ["a", "b", "c"], "svi": [0.9, 0.2, 0.5], "eal": [0.1, 0.8, 0.4]}))
    return workspace


def prefix(tmp_path, responses, **kwargs):
    """Run a made-up agent to its first question and snapshot it. Returns the snapshot."""
    workspace = _workspace(tmp_path / "parent" / "workspace")
    manifest = Manifest(prompt=PROMPT, as_of="2024-09-20")
    manifest.record_fetch(Fetch(
        source="cdc_svi_tract", url="https://example.invalid/svi", ok=True, seconds=1.5,
        n_records=3, from_cache=True))
    manifest.note("fetched the units before the question")
    runtime = AgentRuntime(
        client=FakeClient(responses), model=MODEL, max_steps=8,
        state_dir=workspace.directory, manifest=manifest)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        snapshot = fork.run_to_point(
            prompt=PROMPT, runtime=runtime, manifest=manifest, workspace=workspace,
            sandbox=sandbox, directory=tmp_path / "snap", repair=False, **kwargs)
    return snapshot, runtime


def resume(child, responses, **extra):
    """Continue one child with a scripted model. Returns its run, its client and its manifest."""
    manifest = child.new_manifest()
    client = FakeClient(responses)
    runtime = AgentRuntime(
        client=client, model=MODEL, max_steps=8, state_dir=child.workdir, manifest=manifest)
    with ExecutionSandbox(timeout=60, workdir=child.workdir) as sandbox:
        run = child.run_analyst(runtime, sandbox, manifest=manifest, repair=False, **extra)
    return run, client, manifest


def last_results(client) -> list[dict]:
    """The tool results (and any text) in the last message of a child's first request."""
    return client.messages.calls[0]["messages"][-1]["content"]


def result_of(client, tool_use_id: str) -> dict:
    block = next(b for b in last_results(client) if b.get("tool_use_id") == tool_use_id)
    return json.loads(block["content"])


@pytest.fixture
def pair(tmp_path):
    """A snapshot at the question, and two children of it: one answered with an option, one in
    the person's own words. Neither has run."""
    snapshot, _ = prefix(tmp_path, [declare(), ask()])
    a = ScriptedPerson(PRIORITY_A)
    b = ScriptedPerson(PRIORITY_B)
    children = fork.fork(
        snapshot, tmp_path / "pair",
        [fork.ChildSpec("a", answerer=a), fork.ChildSpec("b", answerer=b)])
    return snapshot, children, (a, b)


# -- B1: the snapshot ------------------------------------------------------------------------


def test_the_run_stops_at_the_question_with_its_tools_unrun(tmp_path):
    snapshot, runtime = prefix(tmp_path, [declare(), ask()])
    state = snapshot.state

    assert snapshot.kind == "question"
    assert state["steps"] == 2 and runtime.client.messages.calls.__len__() == 2
    tail = state["messages"][-1]
    assert tail["role"] == "assistant"
    assert [b["name"] for b in tail["content"] if b["type"] == "tool_use"] == ["ask_person"]
    # Nothing answered it, and nothing ran: the turn is the last thing in the conversation.
    assert not (snapshot.workspace / "result.csv").exists()
    assert [r["name"] for r in state["records"]] == ["declare_open_questions"]
    assert len(state["usage"]) == 2 and state["usage"][0]["input_tokens"] == 1000
    assert state["manifest"]["fetches"][0]["from_cache"] is True
    assert state["as_of"] == "2024-09-20"
    assert (snapshot.workspace / "units.parquet").exists()
    assert not (snapshot.workspace / "run-state.json").exists(), (
        "the parent's checkpoint must not travel: a child would resume from it instead"
    )


def test_two_children_send_the_same_bytes_up_to_the_answer(pair):
    snapshot, (a, b), _ = pair
    _run_a, client_a, _ = resume(a, [code(), done()])
    _run_b, client_b, _ = resume(b, [bind("protect households first"), code(), done()])

    first_a, first_b = client_a.messages.calls[0], client_b.messages.calls[0]
    shared_a = json.dumps(first_a["messages"][:-1], sort_keys=True)
    shared_b = json.dumps(first_b["messages"][:-1], sort_keys=True)
    assert shared_a == shared_b == json.dumps(snapshot.state["messages"], sort_keys=True)
    assert json.dumps(first_a["system"], sort_keys=True) == json.dumps(first_b["system"], sort_keys=True)
    assert json.dumps(first_a["tools"], sort_keys=True) == json.dumps(first_b["tools"], sort_keys=True)
    # And they differ in the answer, which is the last message and only that.
    assert first_a["messages"][-1] != first_b["messages"][-1]
    assert first_a["messages"][-1]["role"] == first_b["messages"][-1]["role"] == "user"


def test_the_snapshot_cannot_be_changed_and_a_change_to_its_files_is_caught(pair, tmp_path):
    snapshot, (a, b), _ = pair
    payload, tree = snapshot.payload, fork.tree_md5(snapshot.workspace)
    resume(a, [code(), done()])
    resume(b, [bind("x"), code(), done()])

    assert snapshot.payload == payload and fork.tree_md5(snapshot.workspace) == tree
    snapshot.verify()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.payload = "{}"  # type: ignore[misc]
    state = snapshot.state
    state["messages"].clear()
    assert snapshot.state["messages"], "what state hands back is a copy"

    (snapshot.workspace / "units.parquet").write_bytes(b"not the layer that was snapshotted")
    with pytest.raises(fork.ForkError, match="workspace copy has been changed"):
        fork.fork(snapshot, tmp_path / "again", [fork.ChildSpec("c")])


def test_a_snapshot_is_read_back_from_its_directory(pair):
    snapshot, _, _ = pair
    loaded = fork.Snapshot.load(snapshot.directory)

    assert loaded.id == snapshot.id and loaded.payload == snapshot.payload
    (snapshot.directory / "snapshot.id").write_text("0000000000000000\n")
    with pytest.raises(fork.ForkError, match="does not match its id"):
        fork.Snapshot.load(snapshot.directory)


def test_a_run_that_asks_nothing_and_runs_nothing_has_no_point_to_fork_at(tmp_path):
    with pytest.raises(fork.NoForkPoint, match="no point to fork at"):
        prefix(tmp_path, [done()])


# -- B2: the analyst's state comes back ------------------------------------------------------


def test_the_declaration_and_the_questions_asked_are_in_the_snapshot(pair):
    snapshot, _, _ = pair
    analyst = snapshot.state["analyst"]
    restored = AnalystState()
    restored.restore(analyst)

    assert restored.preflight.declared is True
    assert restored.preflight.open_questions == [QUESTION]
    assert restored.preflight.outstanding == [QUESTION], "taken before the answer, so still owed"
    with pytest.raises(ToolError, match="have not asked"):
        restored.preflight.require_ready()
    # The control: state that was not restored is the one the gate refuses.
    with pytest.raises(ToolError, match="call declare_open_questions"):
        AnalystState().preflight.require_ready()


def test_a_restored_beacon_child_is_not_refused_at_run_code(pair):
    _snapshot, (a, _b), _ = pair
    run, _client, manifest = resume(a, [code(), done()])

    assert set(run.ranking["unit"]) == {"a", "b", "c"}
    names = [c.name for c in run.tool_calls]
    # The prefix's own call came back with the state, then the pending ask, then the cell.
    assert names == ["declare_open_questions", "ask_person", "run_code"]
    cell = run.tool_calls[-1]
    assert cell.is_error is False and cell.output["ok"] is True
    # The declared question was ticked off by the child's answer, which is what lets the cell run.
    assert manifest.choices[0].name == "weighting"
    assert any("fetched the units before the question" in n for n in manifest.notes)
    assert manifest.as_of == "2024-09-20" and manifest.fetches[0].from_cache is True


def test_a_run_resumed_after_a_crash_keeps_what_it_had_declared_and_asked(tmp_path):
    """The same state, through the ordinary checkpoint: a run that died is not refused for a
    declaration it had made."""
    workspace = _workspace(tmp_path / "ws")
    before = Manifest(prompt=PROMPT)
    first = AgentRuntime(
        client=FakeClient([declare(), ask(), RuntimeError("the connection dropped")]),
        model=MODEL, max_steps=8, state_dir=workspace.directory, manifest=before)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        with pytest.raises(RuntimeError, match="connection dropped"):
            run_analyst(
                prompt=PROMPT, runtime=first, manifest=before,
                workspace=workspace, sandbox=sandbox, repair=False,
                answerer=lambda payload: payload["options"][1])

    client = FakeClient([code(), done()])
    manifest = Manifest(prompt=PROMPT)
    second = AgentRuntime(
        client=client, model=MODEL, max_steps=8, state_dir=workspace.directory, manifest=manifest)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        run = run_analyst(
            prompt=PROMPT, runtime=second, manifest=manifest,
            workspace=Workspace(workspace.directory), sandbox=sandbox, repair=False)

    assert len(client.messages.calls[0]["messages"]) == 5, "it went on from the checkpoint"
    assert [c.name for c in run.tool_calls] == ["declare_open_questions", "ask_person", "run_code"]
    assert run.tool_calls[-1].output["ok"] is True
    assert manifest.choices[0].settled_by is Settlement.HUMAN


def test_a_child_under_a_different_prompt_or_tool_list_is_refused(pair):
    _snapshot, (a, _b), _ = pair
    runtime = AgentRuntime(
        client=FakeClient([]), model=MODEL, max_steps=4, state_dir=a.workdir)
    with ExecutionSandbox(timeout=60, workdir=a.workdir) as sandbox:
        # By name: another test reloads the runtime module, after which this file's import of the
        # error class is the one the module had before.
        with pytest.raises(Exception, match="different system prompt or tool list") as raised:
            run_analyst(
                prompt=PROMPT, runtime=runtime, manifest=Manifest(prompt=PROMPT),
                workspace=Workspace(a.workdir), sandbox=sandbox, repair=False, arm="plain")
    assert type(raised.value).__name__ == AgentRuntimeError.__name__


# -- B3: the pending question reaches the child's own answerer -------------------------------


def test_the_pending_question_returns_each_childs_own_text(pair):
    _snapshot, (a, b), (person_a, person_b) = pair
    _run_a, client_a, manifest_a = resume(a, [code(), done()])
    _run_b, client_b, _ = resume(b, [bind("protect households first"), code(), done()])

    # Child a's text is an option, so it is bound; child b's is not, so it comes back as said.
    answered = result_of(client_a, "a1")
    assert answered["answer"] == PRIORITY_A and answered["answered_by"] == "human"
    said = result_of(client_b, "a1")
    assert said["said"] == PRIORITY_B and said["answered_by"] == "unmatched"
    assert said["answer"] is None and said["needs_binding"] is True

    assert [e["rule"] for e in person_a.log] == ["priority"]
    assert [e["rule"] for e in person_b.log] == ["priority"]
    assert person_a.log[0]["question"] == person_b.log[0]["question"] == QUESTION
    assert manifest_a.choices[0].settled_by is Settlement.HUMAN


def test_each_child_ran_on_its_own_copy_of_the_workspace(pair):
    snapshot, (a, b), _ = pair
    resume(a, [code(), done()])

    assert (a.workdir / "result.csv").exists()
    assert not (b.workdir / "result.csv").exists()
    assert not (snapshot.workspace / "result.csv").exists()
    assert a.workdir != b.workdir


# -- the record of the fork ------------------------------------------------------------------


def test_the_children_record_the_same_date_the_same_code_and_the_same_cached_fetches(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("BEACON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("BEACON_CACHE_TTL", "0")
    snapshot, _ = prefix(tmp_path, [declare(), ask()])
    a, b = fork.fork(snapshot, tmp_path / "pair", [fork.ChildSpec("a"), fork.ChildSpec("b")])

    revision = fork.code_revision()
    for child in (a, b):
        record = json.loads((child.run_dir / "fork.json").read_text())
        assert record["snapshot_id"] == snapshot.id
        assert record["code_revision"]["source_md5"] == revision["source_md5"]
        assert record["as_of"] == "2024-09-20" and child.as_of == "2024-09-20"
        assert record["workspace_md5"] == snapshot.state["workspace_md5"]
        assert record["cache"]["pinned"] is True
        # Whatever either child fetches stays fresh for the other: a measurement run's zero
        # lifetime would send the second child back to a network the first has already moved.
        assert record["environment"]["BEACON_CACHE_DIR"] == str(tmp_path / "cache")
        assert float(record["environment"]["BEACON_CACHE_TTL"]) >= fork.PINNED_CACHE_TTL
        assert fork.tree_md5(child.workdir) != "" and child.new_manifest().as_of == "2024-09-20"

    import os
    with a.applied_environment():
        assert os.environ["BEACON_CACHE_TTL"] == str(fork.PINNED_CACHE_TTL)
    assert os.environ["BEACON_CACHE_TTL"] == "0", "put back as it was"

    [loose] = fork.fork(snapshot, tmp_path / "loose", [fork.ChildSpec("c")], pin_cache=False)
    assert loose.environment == {}


def test_children_of_code_that_changed_since_the_snapshot_are_refused(tmp_path, monkeypatch):
    snapshot, _ = prefix(tmp_path, [declare(), ask()])
    changed = {**fork.code_revision(), "source_md5": "0" * 32}
    monkeypatch.setattr(fork, "code_revision", lambda: changed)

    with pytest.raises(fork.ForkError, match="different code"):
        fork.fork(snapshot, tmp_path / "pair", [fork.ChildSpec("a")])
    [child] = fork.fork(snapshot, tmp_path / "pair", [fork.ChildSpec("a")], allow_code_change=True)
    assert child.name == "a"


def test_a_child_directory_is_new_and_its_name_is_plain(tmp_path):
    snapshot, _ = prefix(tmp_path, [declare(), ask()])
    fork.fork(snapshot, tmp_path / "pair", [fork.ChildSpec("a")])

    with pytest.raises(fork.ForkError, match="already holds something"):
        fork.fork(snapshot, tmp_path / "pair", [fork.ChildSpec("a")])
    for bad in ("../escape", "a/b", ".hidden", ""):
        with pytest.raises(fork.ForkError, match="plain directory names"):
            fork.fork(snapshot, tmp_path / "other", [fork.ChildSpec(bad)])
    with pytest.raises(fork.ForkError, match="distinct"):
        fork.fork(snapshot, tmp_path / "other", [fork.ChildSpec("x"), fork.ChildSpec("x")])


def test_a_runtime_that_is_not_the_childs_is_refused(pair):
    _snapshot, (a, _b), _ = pair
    wrong_dir = AgentRuntime(client=FakeClient([]), model=MODEL, state_dir=a.workdir.parent)
    wrong_model = AgentRuntime(client=FakeClient([]), model="another", state_dir=a.workdir)
    with ExecutionSandbox(timeout=60, workdir=a.workdir) as sandbox:
        with pytest.raises(fork.ForkError, match="state_dir"):
            a.run_analyst(wrong_dir, sandbox)
        with pytest.raises(fork.ForkError, match="forked under model"):
            a.run_analyst(wrong_model, sandbox)


# -- the cost of the part they share ---------------------------------------------------------


def test_the_prefix_is_priced_once_and_split_between_the_pair(pair):
    snapshot, (a, b), _ = pair
    run_a, _, _ = resume(a, [code(), done()])
    run_b, _, _ = resume(b, [bind("x"), code(), done()])

    # A child's usage is its own calls: the two before the point are not in it.
    assert len(run_a.result.usage) == 2 and len(run_b.result.usage) == 3
    pair_record = json.loads((a.run_dir.parent / "pair.json").read_text())
    assert pair_record["snapshot_id"] == snapshot.id
    assert len(pair_record["prefix_usage"]) == 2
    assert pair_record["prefix_totals"]["input_tokens"] == 2200
    assert json.loads((a.run_dir / "fork.json").read_text())["prefix"]["counted_in_child"] is False

    price = {"input": 3.0, "output": 15.0}
    cost = fork.attribute_cost(
        snapshot.prefix_usage, {"a": run_a.result.usage, "b": run_b.result.usage}, price)
    prefix_cost = run_cost(snapshot.prefix_usage, price)
    assert cost["prefix_usd"] == prefix_cost > 0
    assert cost["children"]["a"]["prefix_share_usd"] == cost["children"]["b"]["prefix_share_usd"]
    assert cost["children"]["a"]["prefix_share_usd"] == pytest.approx(prefix_cost / 2)
    own = run_cost(run_a.result.usage, price) + run_cost(run_b.result.usage, price)
    assert cost["pair_usd"] == pytest.approx(prefix_cost + own, abs=1e-6)
    assert fork.attribute_cost(snapshot.prefix_usage, {"a": []})["pair_usd"] is None


# -- B6: a statement before the first cell ---------------------------------------------------


def _plain_run(tmp_path, responses, **kwargs):
    workspace = _workspace(tmp_path / "ws")
    client = FakeClient(responses)
    runtime = AgentRuntime(
        client=client, model=MODEL, max_steps=8, transcript_path=tmp_path / "live.jsonl")
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        run = run_analyst(
            prompt=PROMPT, runtime=runtime, manifest=Manifest(prompt=PROMPT),
            workspace=workspace, sandbox=sandbox, repair=False, arm="plain", **kwargs)
    events = [json.loads(line) for line in (tmp_path / "live.jsonl").read_text().splitlines()]
    return run, client, events


def test_the_statement_arrives_before_any_code_runs(tmp_path):
    run, client, events = _plain_run(
        tmp_path, [code("c1"), code("c2"), done()], statement=PRIORITY_B)

    # The first cell was held, not run: only the second is a tool call that happened.
    assert [c.tool_use_id for c in run.tool_calls] == ["c2"]
    sent = client.messages.calls[1]["messages"][-1]
    assert sent["role"] == "user"
    held, statement = sent["content"]
    assert held["tool_use_id"] == "c1" and held["content"] == HELD_CELL
    assert statement["type"] == "text" and statement["text"] == PRIORITY_B
    names = [e["event"] for e in events]
    assert names.index("injected") < names.index("tool_call")
    assert set(run.ranking["unit"]) == {"a", "b", "c"}


def test_the_statement_is_off_unless_asked_for_and_is_said_once(tmp_path):
    run, _client, events = _plain_run(tmp_path, [code("c1"), done()])
    assert [c.tool_use_id for c in run.tool_calls] == ["c1"]
    assert "injected" not in [e["event"] for e in events]

    run, _client, events = _plain_run(
        tmp_path / "again", [code("c1"), code("c2"), code("c3"), done()], statement=lambda: "said")
    assert [e["event"] for e in events].count("injected") == 1
    assert [c.tool_use_id for c in run.tool_calls] == ["c2", "c3"], "the second cell is not held"


def test_nothing_is_injected_once_the_agent_has_asked(tmp_path):
    workspace = _workspace(tmp_path / "ws")
    client = FakeClient([declare(), ask(), code(), done()])
    runtime = AgentRuntime(client=client, model=MODEL, max_steps=8)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        run = run_analyst(
            prompt=PROMPT, runtime=runtime, manifest=Manifest(prompt=PROMPT),
            workspace=workspace, sandbox=sandbox, repair=False,
            answerer=lambda payload: payload["options"][1], statement="must not be said")

    assert "must not be said" not in str(client.messages.calls[-1]["messages"])
    assert run.tool_calls[-1].name == "run_code" and run.tool_calls[-1].output["ok"] is True


def test_a_point_at_the_first_cell_gives_each_child_its_own_statement(tmp_path):
    snapshot, _ = prefix(tmp_path, [code("c1")])
    assert snapshot.kind == "code"
    a, b = ScriptedPerson(PRIORITY_A), ScriptedPerson(PRIORITY_B)
    child_a, child_b = fork.fork(
        snapshot, tmp_path / "pair", [fork.ChildSpec("a", answerer=a), fork.ChildSpec("b", answerer=b)])

    run_a, client_a, _ = resume(child_a, [declare(False), code("c2"), done()])
    run_b, client_b, _ = resume(child_b, [declare(False), code("c2"), done()])

    for client, text in ((client_a, PRIORITY_A), (client_b, PRIORITY_B)):
        held, statement = client.messages.calls[0]["messages"][-1]["content"]
        assert held["content"] == HELD_CELL and statement["text"] == text
    assert json.dumps(client_a.messages.calls[0]["messages"][:-1], sort_keys=True) == json.dumps(
        client_b.messages.calls[0]["messages"][:-1], sort_keys=True)
    # Neither held cell ran in either child, and each went on to a ranking.
    assert [c.tool_use_id for c in run_a.tool_calls if c.name == "run_code"] == ["c2"]
    assert list(run_b.ranking["unit"])
    assert a.log[0]["channel"] == "statement" and a.delivered and b.delivered


def test_a_point_at_the_first_cell_needs_something_to_say(tmp_path):
    snapshot, _ = prefix(tmp_path, [code("c1")])

    with pytest.raises(fork.ForkError, match="needs a statement"):
        fork.fork(snapshot, tmp_path / "pair", [fork.ChildSpec("a", answerer=lambda p: "x")])
    [child] = fork.fork(snapshot, tmp_path / "ok", [fork.ChildSpec("a", statement="a statement")])
    assert json.loads((child.run_dir / "fork.json").read_text())["statement"] == "a statement"


def test_a_failed_child_says_why_and_keeps_its_directory(pair):
    _snapshot, (a, _b), _ = pair
    with pytest.raises(AnalysisFailed, match="without saving a ranking"):
        resume(a, [done()])
    assert (a.run_dir / "transcript_live.jsonl").exists()
