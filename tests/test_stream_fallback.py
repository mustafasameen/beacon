"""A gateway that opens a stream and never fills it must not be read as a silent model.

The failure this covers produced no exception anywhere in the transport: through the UF
Navigator gateway, one model family answered ``messages.stream`` with ``message_start`` and
``content_block_start`` and then closed, so the SDK accumulated a message with no content, no
usage and no ``stop_reason``. The run reported that the agent had declined to act, which is a
claim about a model made from evidence that was only about a connection.
"""

from __future__ import annotations

from types import SimpleNamespace

from beacon.agent.runtime import (
    _NON_STREAM_TIMEOUT_S,
    _REJECTS_STREAMING,
    AgentRuntime,
    _is_truncated_stream,
)


class _Stream:
    def __init__(self, message: SimpleNamespace) -> None:
        self._message = message

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def get_final_message(self) -> SimpleNamespace:
        return self._message


class _Messages:
    """Streams a truncated message, and answers ``create`` properly, like the gateway did."""

    def __init__(self, streamed: SimpleNamespace, created: SimpleNamespace) -> None:
        self._streamed, self._created = streamed, created
        self.streams: list[dict] = []
        self.creates: list[dict] = []

    def stream(self, **kwargs: object) -> _Stream:
        self.streams.append(dict(kwargs))
        return _Stream(self._streamed)

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.creates.append(dict(kwargs))
        return self._created


class _Client:
    """Records the options the fallback asks for, since raising the timeout is the whole fix."""

    def __init__(self, streamed: SimpleNamespace, created: SimpleNamespace) -> None:
        self.messages = _Messages(streamed, created)
        self.options: list[dict] = []

    def with_options(self, **kwargs: object) -> "_Client":
        self.options.append(dict(kwargs))
        return self


def _truncated() -> SimpleNamespace:
    """What the SDK hands back when the stream stopped before its terminal events."""
    return SimpleNamespace(stop_reason=None, content=[SimpleNamespace(type="text", text="")],
                           stop_details=None, usage=None)


def _answered() -> SimpleNamespace:
    return SimpleNamespace(stop_reason="end_turn",
                           content=[SimpleNamespace(type="text", text="the answer")],
                           stop_details=None,
                           usage=SimpleNamespace(input_tokens=10, output_tokens=3,
                                                 cache_read_input_tokens=0,
                                                 cache_creation_input_tokens=0))


def test_a_truncated_stream_is_recognised_by_its_missing_stop_reason() -> None:
    assert _is_truncated_stream(_truncated())


def test_a_finished_empty_turn_is_not_mistaken_for_a_truncated_stream() -> None:
    """An empty answer that carries a stop_reason is the model's own turn, not a broken pipe,
    and must not trigger a retry: the model said nothing and is entitled to."""
    finished = SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text="")],
                               stop_details=None, usage=None)
    assert not _is_truncated_stream(finished)


def test_a_tool_call_that_arrived_is_never_discarded() -> None:
    partial = SimpleNamespace(
        stop_reason=None,
        content=[SimpleNamespace(type="tool_use", id="t1", name="x", input={})],
        stop_details=None, usage=None)
    assert not _is_truncated_stream(partial)


def test_the_same_request_is_reissued_without_streaming_and_the_model_answers() -> None:
    _REJECTS_STREAMING.discard("gpt-5.1")
    client = _Client(_truncated(), _answered())
    runtime = AgentRuntime(client=client, model="gpt-5.1", max_steps=1)

    result = runtime.run(system="sys", prompt="hello", tools=[])

    assert len(client.messages.streams) == 1, "streamed once before learning it cannot"
    assert len(client.messages.creates) == 1, "and asked again over a transport it answers on"
    assert "the answer" in result.text
    assert "gpt-5.1" in _REJECTS_STREAMING


def test_a_model_on_the_list_is_not_streamed_again_on_later_turns() -> None:
    """The fallback costs one wasted round trip per model, not one per request."""
    _REJECTS_STREAMING.add("gpt-5.1")
    client = _Client(_truncated(), _answered())
    runtime = AgentRuntime(client=client, model="gpt-5.1", max_steps=1)

    runtime.run(system="sys", prompt="hello", tools=[])

    assert client.messages.streams == []
    assert len(client.messages.creates) == 1


def test_the_fallback_keeps_the_full_output_budget_and_buys_it_with_a_longer_timeout() -> None:
    """The SDK refuses a non-streamed request whose response it thinks could outlast the client
    timeout, and refuses before sending. That refusal is about the timeout and not about any
    limit at the endpoint, so the fallback raises the timeout rather than lowering the budget.
    A model reached through the fallback must not be given less room to write than its peers,
    because then a run on it is a different condition and cannot be compared with theirs."""
    _REJECTS_STREAMING.add("gpt-5.1")
    client = _Client(_truncated(), _answered())
    runtime = AgentRuntime(client=client, model="gpt-5.1", max_steps=1, max_tokens=64_000)

    runtime.run(system="sys", prompt="hello", tools=[])

    assert client.messages.creates[0]["max_tokens"] == 64_000, "budget is untouched"
    assert client.options == [{"timeout": _NON_STREAM_TIMEOUT_S}], "and the timeout is raised"


def test_a_working_model_is_never_pushed_onto_the_fallback() -> None:
    _REJECTS_STREAMING.discard("claude-4.5-sonnet")
    client = _Client(_answered(), _answered())
    runtime = AgentRuntime(client=client, model="claude-4.5-sonnet", max_steps=1)

    runtime.run(system="sys", prompt="hello", tools=[])

    assert len(client.messages.streams) == 1
    assert client.messages.creates == []
    assert "claude-4.5-sonnet" not in _REJECTS_STREAMING


def test_a_model_named_in_the_environment_is_never_streamed_even_once(
    monkeypatch: object,
) -> None:
    """Discovery costs one abandoned connection, and a gateway counts an abandoned stream
    against a parallel-request allowance until it times out. An operator who already knows the
    answer can skip the attempt, which is what keeps a series of short runs from exhausting that
    allowance and failing the runs that follow with an unrelated 429."""
    import importlib

    import beacon.agent.runtime as rt

    monkeypatch.setenv("BEACON_NO_STREAM", "gpt-5.1, some-other-model")
    reloaded = importlib.reload(rt)
    try:
        assert reloaded._REJECTS_STREAMING == {"gpt-5.1", "some-other-model"}
    finally:
        monkeypatch.delenv("BEACON_NO_STREAM", raising=False)
        importlib.reload(rt)
