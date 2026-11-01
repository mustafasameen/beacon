"""A run that is killed keeps its transcript, whole.

``transcript.jsonl`` is written when a run ends, and shortens any string over twenty thousand
characters. A run killed at its time limit or its spend limit wrote neither, and the tool result
that explained a failure was cut where it was longest. The live transcript is the same record
kept as it happens: a line per event, flushed as it is written, nothing clipped.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from beacon.agent.runlog import LIVE_NAME, MAX_FIELD_CHARS, LiveTranscript, events_for
from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import ToolSpec
from tests.test_agent import FakeClient, message, text_block, tool_use_block, permissive_schema

SRC = Path(__file__).resolve().parents[1] / "src"
BIG = MAX_FIELD_CHARS + 10_000


def _big_tool() -> ToolSpec:
    return ToolSpec(
        name="big", description="returns a lot", input_schema=permissive_schema(),
        handler=lambda _input: "x" * BIG)


def _turn(n: int) -> SimpleNamespace:
    return message(stop_reason="tool_use", content=[
        text_block(f"turn {n}"), tool_use_block(f"t{n}", "big", {})])


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_run_that_dies_mid_loop_leaves_every_finished_turn(tmp_path):
    path = tmp_path / LIVE_NAME
    client = FakeClient([_turn(1), _turn(2), RuntimeError("the machine went to sleep")])
    runtime = AgentRuntime(client=client, model="m", max_steps=10, transcript_path=path)

    with pytest.raises(RuntimeError, match="went to sleep"):
        runtime.run(system="s", prompt="rank them", tools=[_big_tool()])

    events = _events(path)
    assert [e["event"] for e in events] == [
        "run_start", "assistant", "tool_call", "user",
        "assistant", "tool_call", "user", "run_error",
    ]
    assert events[0]["prompt"] == "rank them"
    assert events[1]["content"][0]["text"] == "turn 1", "an SDK-shaped block, written as data"
    assert events[-1]["error"].startswith("RuntimeError")
    assert not (tmp_path / "transcript.jsonl").exists(), "the end-of-run record was never reached"


def test_nothing_is_clipped_where_the_end_of_run_record_clips(tmp_path):
    path = tmp_path / LIVE_NAME
    client = FakeClient([_turn(1), message(stop_reason="end_turn", content=[text_block("done")])])
    runtime = AgentRuntime(client=client, model="m", max_steps=10, transcript_path=path)
    result = runtime.run(system="s", prompt="p", tools=[_big_tool()])

    live = _events(path)
    call = next(e for e in live if e["event"] == "tool_call")
    assert call["output"] == "x" * BIG
    assert next(e for e in live if e["event"] == "user")["content"][0]["content"] == "x" * BIG
    assert live[-1]["event"] == "run_end" and live[-1]["steps"] == 2

    clipped = events_for(SimpleNamespace(
        analyst=SimpleNamespace(result=result, result_meta={}),
        manifest=SimpleNamespace(run_id="r", prompt="p", choices=[], notes=[])))
    shortened = next(e for e in clipped if e["event"] == "tool_call")["output"]
    assert shortened["truncated"] is True and shortened["original_chars"] == BIG


def test_a_run_killed_outright_keeps_its_transcript(tmp_path):
    """SIGKILL, from inside the process, on its third model call: nothing after it runs."""
    path = tmp_path / LIVE_NAME
    script = f"""
import os, signal, sys
sys.path.insert(0, {str(SRC)!r})
from types import SimpleNamespace
from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import ToolSpec

class Stream:
    def __init__(self, m): self.m = m
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def get_final_message(self): return self.m

class Messages:
    n = 0
    def stream(self, **kw):
        Messages.n += 1
        if Messages.n == 3:
            os.kill(os.getpid(), signal.SIGKILL)
        block = SimpleNamespace(type="tool_use", id="t%d" % Messages.n, name="big", input={{}})
        return Stream(SimpleNamespace(stop_reason="tool_use", content=[block], stop_details=None))

class Client:
    messages = Messages()

tool = ToolSpec(name="big", description="d", input_schema={{"type": "object"}},
                handler=lambda i: "x" * {BIG})
AgentRuntime(client=Client(), model="m", max_steps=10, transcript_path=sys.argv[1]).run(
    system="s", prompt="p", tools=[tool])
"""
    done = subprocess.run([sys.executable, "-c", script, str(path)], timeout=120)

    assert done.returncode == -9, "the run was killed, not finished"
    events = _events(path)
    assert [e["event"] for e in events] == [
        "run_start", "assistant", "tool_call", "user", "assistant", "tool_call", "user"]
    assert events[2]["output"] == "x" * BIG


def test_a_resumed_run_adds_to_the_same_file(tmp_path):
    path, state = tmp_path / LIVE_NAME, tmp_path / "state"
    first = AgentRuntime(
        client=FakeClient([_turn(1), RuntimeError("dropped")]), model="m", max_steps=10,
        state_dir=state, transcript_path=path)
    with pytest.raises(RuntimeError):
        first.run(system="s", prompt="p", tools=[_big_tool()])
    second = AgentRuntime(
        client=FakeClient([message(stop_reason="end_turn", content=[text_block("done")])]),
        model="m", max_steps=10, state_dir=state, transcript_path=path)
    second.run(system="s", prompt="p", tools=[_big_tool()])

    starts = [e for e in _events(path) if e["event"] == "run_start"]
    assert [s["resumed_at_step"] for s in starts] == [None, 1]


def test_a_transcript_that_cannot_be_written_costs_the_record_and_not_the_run(tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    runtime = AgentRuntime(
        client=FakeClient([message(stop_reason="end_turn", content=[text_block("done")])]),
        model="m", transcript_path=blocker / "inside" / LIVE_NAME)

    assert runtime.run(system="s", prompt="p", tools=[]).text == "done"

    sink = LiveTranscript(blocker / "x" / LIVE_NAME)
    sink.write({"event": "a"})
    sink.write({"event": "b"})
    sink.close()
    assert not (blocker / "x").exists()


def test_a_run_without_a_path_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    AgentRuntime(
        client=FakeClient([message(stop_reason="end_turn", content=[text_block("done")])]),
        model="m").run(system="s", prompt="p", tools=[])

    assert list(tmp_path.iterdir()) == []
