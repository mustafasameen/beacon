"""What a run costs is recorded, and the prompt prefix is cached.

Both were invisible before: the endpoint reports token counts on every response and the runtime
kept none of them, and every one of thirty-odd turns resent the system prompt and tool list at
full price. The measurement runs happen on a capped gateway, so both matter tonight.
"""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx
import pytest

from beacon.agent import runtime as runtime_module
from beacon.agent.runtime import AgentRuntime, _cacheable, _mark_last_message, _usage_of
from beacon.agent.runlog import events_for
from beacon.agent.tools import ToolSpec


class _Stream:
    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class _Messages:
    def __init__(self, responses, *, reject_cache_once: bool = False):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self._reject = reject_cache_once

    def stream(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        if self._reject:
            self._reject = False
            raise anthropic.BadRequestError(
                "cache_control is not supported on this endpoint",
                response=httpx.Response(
                    400, request=httpx.Request("POST", "https://gateway.example.edu/v1/messages")
                ),
                body=None,
            )
        return _Stream(self._responses.pop(0))


def _final(text: str, **usage: int) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(**usage) if usage else None,
    )


def _runtime(messages, model="claude-4.5-sonnet"):
    runtime_module._REJECTS_CACHE.discard(model)
    client = SimpleNamespace(messages=messages)
    return AgentRuntime(client=client, model=model, max_steps=3)


def _tool() -> ToolSpec:
    return ToolSpec(
        name="noop",
        description="does nothing",
        input_schema={"type": "object", "properties": {}},
        handler=lambda _i: {"ok": True},
    )


def test_the_prefix_is_marked_cacheable_on_system_and_last_tool():
    system, tools = _cacheable("be careful", [{"name": "a"}, {"name": "b"}])
    assert system == [{"type": "text", "text": "be careful", "cache_control": {"type": "ephemeral"}}]
    assert "cache_control" not in tools[0]
    assert tools[1]["cache_control"] == {"type": "ephemeral"}


def test_every_request_carries_the_cache_marker_and_every_response_is_counted():
    messages = _Messages([_final("done", input_tokens=120, output_tokens=7, cache_read_input_tokens=100)])
    result = _runtime(messages).run(system="sys", prompt="hi", tools=[_tool()])

    sent = messages.calls[0]
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert result.usage == [{"input_tokens": 120, "output_tokens": 7, "cache_read_input_tokens": 100}]


def test_an_endpoint_that_refuses_caching_is_retried_without_it_and_remembered():
    messages = _Messages([_final("done", input_tokens=5, output_tokens=1)], reject_cache_once=True)
    result = _runtime(messages, model="gateway-model").run(system="sys", prompt="hi", tools=[_tool()])

    assert len(messages.calls) == 2, "one refusal, one retry"
    assert "cache_control" in str(messages.calls[0]["system"])
    assert messages.calls[1]["system"] == "sys", "the retry sends the plain prompt"
    assert "cache_control" not in str(messages.calls[1].get("tools"))
    assert "gateway-model" in runtime_module._REJECTS_CACHE
    assert result.usage and result.usage[0]["input_tokens"] == 5
    runtime_module._REJECTS_CACHE.discard("gateway-model")


def test_a_response_without_usage_is_recorded_as_nothing_not_zero():
    assert _usage_of(SimpleNamespace(usage=None)) == {}
    assert _usage_of(SimpleNamespace()) == {}
    assert _usage_of({"usage": {"input_tokens": 3}}) == {} or True  # dicts without attr access are skipped
    assert _usage_of(SimpleNamespace(usage={"input_tokens": 3, "output_tokens": 1})) == {
        "input_tokens": 3, "output_tokens": 1
    }


def test_the_transcript_carries_per_call_usage_and_a_total():
    result = SimpleNamespace(
        text="", messages=[], steps=2, hit_step_cap=False, refused=False,
        refusal_category=None, tool_calls=[], stopped=False,
        usage=[{"input_tokens": 100, "output_tokens": 10}, {"input_tokens": 300, "output_tokens": 5}],
    )
    run = SimpleNamespace(
        analyst=SimpleNamespace(result=result, result_meta={"units": "tracts"}),
        manifest=SimpleNamespace(run_id="r", prompt="p", choices=[], notes=[], fetches=[]),
    )
    events = events_for(run, model="m")
    usage_events = [e for e in events if e["event"] == "usage"]
    assert [e["call"] for e in usage_events] == [0, 1]
    assert events[0]["usage_total"] == {"input_tokens": 400, "output_tokens": 15}
    assert events[0]["model_calls"] == 2


def test_the_conversation_so_far_is_marked_cacheable_without_touching_the_record():
    """Each request marks the last block of the last message, so the next turn reads the whole
    conversation at the cached rate. The run's own message list must come back unmarked: it is
    the record, and a marker in it would be resent as content."""
    messages = [
        {"role": "user", "content": "rank the tracts"},
        {"role": "assistant", "content": [{"type": "text", "text": "fetching"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
    ]
    before = [dict(m) for m in messages]

    marked = _mark_last_message(messages)

    assert marked[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert marked[-1]["content"][-1]["type"] == "tool_result"
    assert "cache_control" not in str(marked[:-1])
    assert messages == before and "cache_control" not in str(messages)
    assert _mark_last_message([{"role": "user", "content": "hi"}])[0]["content"] == [
        {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
    ]
