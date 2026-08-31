"""Tests for beacon.agent: the manual tool-use loop, its tool surface, and FRAME.

No test in this file makes a network call or requires ``ANTHROPIC_API_KEY``. Every test that
exercises :class:`~beacon.agent.runtime.AgentRuntime` injects a fake client (`FakeClient`
below) that mimics only the ``messages.stream(...).get_final_message()`` shape the runtime
actually calls, scripted with a fixed list of responses. That is the whole point of the
``client`` constructor parameter: the loop, the tool dispatch, and FRAME's use of both are
fully exercised without ever touching the real SDK's transport.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

import anthropic
from beacon import config
from beacon.agent import runtime as runtime_module
from beacon.agent.runtime import AgentResult, AgentRuntime, AgentRuntimeError
from beacon.agent.tools import (
    ToolError,
    ToolSpec,
    make_describe_source_tool,
    make_list_sources_tool,
    make_record_choice_tool,
    make_resolve_region_tool,
    make_run_code_tool,
)
from beacon.manifest import ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionSandbox
from beacon.sources import registry as source_registry
from beacon.spatial import region as region_lookup
from beacon.contracts import HAZARD_VOCABULARY, Request

# --------------------------------------------------------------------------------------
# Fakes: a minimal stand-in for the SDK surface AgentRuntime actually calls.
# --------------------------------------------------------------------------------------


class FakeStream:
    """Mimics ``anthropic``'s ``messages.stream(...)`` context manager for one response."""

    def __init__(self, message: SimpleNamespace) -> None:
        self._message = message

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def get_final_message(self) -> SimpleNamespace:
        return self._message


class FakeMessages:
    """Mimics ``client.messages``: hands back scripted responses in order, one per call."""

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def stream(self, **kwargs: object) -> FakeStream:
        # Snapshot the messages list rather than keeping the live reference: AgentRuntime
        # passes its own running list by reference and keeps mutating it (appending later
        # turns) after this call returns, so without copying here, an assertion made after
        # run() completes would see the *final* message list for every call, not the one
        # actually sent at this point in the loop.
        snapshot = dict(kwargs)
        if "messages" in snapshot:
            snapshot["messages"] = list(snapshot["messages"])
        self.calls.append(snapshot)
        if not self._responses:
            raise AssertionError(
                f"fake client received request #{len(self.calls)} but only "
                f"{len(self.calls) - 1} response(s) were scripted"
            )
        next_response = self._responses.pop(0)
        if isinstance(next_response, BaseException):
            raise next_response
        return FakeStream(next_response)


class FakeClient:
    """Mimics ``anthropic.Anthropic()`` down to the one attribute AgentRuntime touches."""

    def __init__(self, responses: list) -> None:
        self.messages = FakeMessages(responses)


def message(
    *, stop_reason: str, content, stop_details: SimpleNamespace | None = None
) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=content, stop_details=stop_details)


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(block_id: str, name: str, tool_input) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def permissive_schema() -> dict:
    """A JSON schema loose enough for any test fixture tool -- these tools exist to probe
    the loop's dispatch mechanics, not to exercise schema design, which is covered by the
    real tools' own tests below."""
    return {"type": "object"}


# --------------------------------------------------------------------------------------
# AgentRuntime: the loop itself
# --------------------------------------------------------------------------------------


def test_max_steps_must_be_at_least_one():
    with pytest.raises(ValueError, match="max_steps"):
        AgentRuntime(client=FakeClient([]), max_steps=0)


def test_client_property_is_lazy_and_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructing a runtime -- even without injecting a client -- performs no I/O and
    needs no credentials. Only calling run() without an injected client would."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    runtime = AgentRuntime()
    assert runtime.client is not None


def test_send_uses_model_id_adaptive_thinking_and_effort_output_config() -> None:
    """Directly checks the request shape against the API facts this runtime is built on:
    the exact model id, adaptive thinking with no budget_tokens, and effort inside
    output_config rather than as a top-level parameter."""
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("hi")])])
    runtime = AgentRuntime(client=client, effort="high", max_steps=1)

    runtime.run(system="sys", prompt="hello", tools=[])

    call = client.messages.calls[0]
    assert call["model"] == config.DEFAULT_MODEL  # the wiring, not one literal
    assert call["thinking"] == {"type": "adaptive"}
    assert "budget_tokens" not in call["thinking"]
    assert call["output_config"] == {"effort": "high"}


def bad_request(message: str) -> anthropic.BadRequestError:
    return anthropic.BadRequestError(
        message,
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://gateway.example.edu/v1/messages")
        ),
        body=None,
    )


def test_thinking_is_asked_for_under_a_gateways_own_model_name() -> None:
    """A gateway names models its own way -- UF Navigator publishes 'claude-4.5-sonnet',
    the vendor's words in a different order. An allowlist of vendor prefixes silently
    dropped thinking for every such name, which is why nothing is matched in advance."""
    runtime_module._REJECTS_THINKING.discard("claude-4.5-sonnet")
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("hi")])])
    runtime = AgentRuntime(client=client, model="claude-4.5-sonnet", max_steps=1)

    runtime.run(system="sys", prompt="hello", tools=[])

    assert client.messages.calls[0]["thinking"] == {"type": "adaptive"}


def test_a_refusal_of_thinking_is_learned_and_the_request_retried_without_it() -> None:
    """The endpoint is the authority on what it accepts. Being told no costs one retry,
    and the answer is remembered so the rest of the session stops asking."""
    runtime_module._REJECTS_THINKING.discard("old-model")
    client = FakeClient(
        [
            bad_request("thinking: unsupported parameter for this model"),
            message(stop_reason="end_turn", content=[text_block("hi")]),
        ]
    )
    runtime = AgentRuntime(client=client, model="old-model", max_steps=1)

    result = runtime.run(system="sys", prompt="hello", tools=[])

    assert result.text == "hi"
    assert "thinking" in client.messages.calls[0]
    assert "thinking" not in client.messages.calls[1]
    assert "output_config" not in client.messages.calls[1]
    assert "old-model" in runtime_module._REJECTS_THINKING

    # Learned, so a later runtime on the same model does not spend the round trip again.
    again = FakeClient([message(stop_reason="end_turn", content=[text_block("hi")])])
    AgentRuntime(client=again, model="old-model", max_steps=1).run(
        system="sys", prompt="hello", tools=[]
    )
    assert "thinking" not in again.messages.calls[0]
    runtime_module._REJECTS_THINKING.discard("old-model")


def test_a_400_about_anything_else_is_reported_not_retried() -> None:
    """Retrying every 400 without thinking would swallow the message that says what is
    actually wrong -- the exact failure this system keeps meeting from the other side."""
    runtime_module._REJECTS_THINKING.discard("some-model")
    client = FakeClient([bad_request("tools.0.input_schema: not a valid JSON schema")])
    runtime = AgentRuntime(client=client, model="some-model", max_steps=1)

    with pytest.raises(AgentRuntimeError, match="input_schema"):
        runtime.run(system="sys", prompt="hello", tools=[])

    assert len(client.messages.calls) == 1
    assert "some-model" not in runtime_module._REJECTS_THINKING


def test_single_tool_call_round_trip() -> None:
    received = []

    def handler(tool_input: dict) -> dict:
        received.append(tool_input)
        return {"echo": tool_input["value"]}

    echo_tool = ToolSpec(
        name="echo",
        description="Echo back 'value'.",
        input_schema=permissive_schema(),
        handler=handler,
    )
    client = FakeClient(
        [
            message(
                stop_reason="tool_use", content=[tool_use_block("t1", "echo", {"value": "hello"})]
            ),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="say hello", tools=[echo_tool])

    assert isinstance(result, AgentResult)
    assert result.text == "done"
    assert result.steps == 2
    assert result.hit_step_cap is False
    assert result.refused is False
    assert received == [{"value": "hello"}]
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "echo"
    assert result.tool_calls[0].is_error is False
    assert result.tool_calls[0].output == {"echo": "hello"}

    # The tool result went back as its own user message ahead of the second request.
    second_request_messages = client.messages.calls[1]["messages"]
    tool_result_message = second_request_messages[-1]
    assert tool_result_message["role"] == "user"
    assert len(tool_result_message["content"]) == 1
    assert tool_result_message["content"][0]["tool_use_id"] == "t1"
    assert tool_result_message["content"][0]["is_error"] is False


def test_parallel_tool_calls_return_in_one_user_message() -> None:
    def make_handler(label: str):
        return lambda tool_input: {"label": label}

    tool_a = ToolSpec(
        name="tool_a", description="A", input_schema=permissive_schema(), handler=make_handler("a")
    )
    tool_b = ToolSpec(
        name="tool_b", description="B", input_schema=permissive_schema(), handler=make_handler("b")
    )
    client = FakeClient(
        [
            message(
                stop_reason="tool_use",
                content=[tool_use_block("t1", "tool_a", {}), tool_use_block("t2", "tool_b", {})],
            ),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="do both", tools=[tool_a, tool_b])

    assert len(result.tool_calls) == 2
    assert {c.name for c in result.tool_calls} == {"tool_a", "tool_b"}
    assert all(not c.is_error for c in result.tool_calls)

    # Exactly one user message carries both results -- not one message per call.
    second_request_messages = client.messages.calls[1]["messages"]
    tool_result_message = second_request_messages[-1]
    assert tool_result_message["role"] == "user"
    assert len(tool_result_message["content"]) == 2
    assert {r["tool_use_id"] for r in tool_result_message["content"]} == {"t1", "t2"}


def test_failing_tool_returns_is_error_without_killing_the_loop() -> None:
    def boom(_tool_input: dict) -> dict:
        raise RuntimeError("kaboom")

    boom_tool = ToolSpec(
        name="boom", description="Always fails.", input_schema=permissive_schema(), handler=boom
    )
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "boom", {})]),
            message(stop_reason="end_turn", content=[text_block("recovered")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="try the broken tool", tools=[boom_tool])

    # The loop kept going past the failure and reached a normal end_turn.
    assert result.text == "recovered"
    assert result.hit_step_cap is False
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].is_error is True
    assert "kaboom" in result.tool_calls[0].output

    # The failure was not dropped -- it went back to the model as is_error=True.
    tool_result = client.messages.calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "kaboom" in tool_result["content"]


def test_unknown_tool_name_is_a_recorded_error_not_a_crash() -> None:
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "does_not_exist", {})]),
            message(stop_reason="end_turn", content=[text_block("ok")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="go", tools=[])

    assert result.tool_calls[0].is_error is True
    assert "does_not_exist" in result.tool_calls[0].output


def test_step_cap_is_hit_and_reported() -> None:
    noop = ToolSpec(
        name="noop",
        description="Does nothing.",
        input_schema=permissive_schema(),
        handler=lambda _: {"ok": True},
    )
    # Three scripted responses that always ask for another tool call -- with max_steps=3,
    # the loop must stop after exactly three requests, never reaching a natural end_turn.
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "noop", {})])
        for i in range(3)
    ]
    client = FakeClient(responses)
    manifest = Manifest(prompt="cap test")
    runtime = AgentRuntime(client=client, max_steps=3, manifest=manifest)

    result = runtime.run(system="sys", prompt="loop forever", tools=[noop])

    assert result.hit_step_cap is True
    assert result.steps == 3
    assert result.refused is False
    assert len(client.messages.calls) == 3
    assert any("step cap" in note for note in manifest.notes)


def test_step_cap_not_hit_when_the_model_finishes_on_the_last_allowed_step() -> None:
    client = FakeClient(
        [message(stop_reason="end_turn", content=[text_block("done right on time")])]
    )
    runtime = AgentRuntime(client=client, max_steps=1)

    result = runtime.run(system="sys", prompt="go", tools=[])

    assert result.hit_step_cap is False
    assert result.steps == 1
    assert result.text == "done right on time"


def test_refusal_is_handled_without_reading_content_as_text() -> None:
    """content is deliberately None: if the runtime ever tried to extract text from a
    refused turn's content before checking stop_reason, this would raise instead of
    quietly doing the wrong thing -- stop_details is populated only for a refusal, and
    content is not a normal answer with less in it."""
    stop_details = SimpleNamespace(category="cyber", explanation="policy")
    client = FakeClient([message(stop_reason="refusal", content=None, stop_details=stop_details)])
    manifest = Manifest(prompt="refusal test")
    runtime = AgentRuntime(client=client, manifest=manifest, max_steps=5)

    result = runtime.run(system="sys", prompt="do something refused", tools=[])

    assert result.refused is True
    assert result.refusal_category == "cyber"
    assert result.text == ""
    assert result.steps == 1
    assert result.tool_calls == []
    assert any("refused" in note for note in manifest.notes)


def test_tool_input_parsed_via_json_loads_not_string_matching() -> None:
    """The input arrives as a JSON *string*, with escaping (an escaped forward slash and a
    unicode escape) that a naive string-match or regex approach would mishandle -- this
    model family's JSON escaping is documented to vary, so json.loads must actually run."""
    received = []
    echo_tool = ToolSpec(
        name="echo",
        description="echo",
        input_schema=permissive_schema(),
        handler=lambda inp: received.append(inp) or {"ok": True},
    )
    raw_json = '{"text": "a\\/b\\u2603", "n": 3}'
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "echo", raw_json)]),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    runtime.run(system="sys", prompt="go", tools=[echo_tool])

    assert received == [{"text": "a/b☃", "n": 3}]


def test_dict_tool_input_is_passed_through_unchanged() -> None:
    """The common case: the SDK already hands back a parsed dict, not a string."""
    received = []
    echo_tool = ToolSpec(
        name="echo",
        description="echo",
        input_schema=permissive_schema(),
        handler=lambda inp: received.append(inp) or {"ok": True},
    )
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "echo", {"a": 1})]),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    runtime.run(system="sys", prompt="go", tools=[echo_tool])

    assert received == [{"a": 1}]


def test_make_repair_issues_a_single_non_agentic_request() -> None:
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("print('fixed')")])])
    runtime = AgentRuntime(client=client, max_steps=5)
    repair = runtime.make_repair()

    fixed = repair(
        "raise ValueError()", SimpleNamespace(stdout="", stderr="ValueError", timed_out=False)
    )

    assert fixed == "print('fixed')"
    assert len(client.messages.calls) == 1
    assert client.messages.calls[0].get("tools") is None


@pytest.mark.parametrize(
    ("exc_factory", "match"),
    [
        (
            lambda: anthropic.NotFoundError(
                "not found",
                response=httpx.Response(
                    404, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                ),
                body=None,
            ),
            "not found",
        ),
        (
            lambda: anthropic.RateLimitError(
                "rate limited",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                ),
                body=None,
            ),
            "rate limited",
        ),
        (
            lambda: anthropic.APIStatusError(
                "server error",
                response=httpx.Response(
                    500, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                ),
                body=None,
            ),
            "API request failed",
        ),
        (
            lambda: anthropic.APIConnectionError(
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            "could not reach",
        ),
    ],
)
def test_send_translates_each_sdk_exception_to_agent_runtime_error(exc_factory, match: str) -> None:
    """The most-specific-first except chain: each SDK exception type is caught by its own
    clause (not swallowed by a single broad except) and re-raised as one exception type a
    caller can catch regardless of which failure occurred."""
    client = FakeClient([exc_factory()])
    runtime = AgentRuntime(client=client, max_steps=1)

    with pytest.raises(AgentRuntimeError, match=match):
        runtime.run(system="sys", prompt="go", tools=[])


# --------------------------------------------------------------------------------------
# tools.py: list_sources / describe_source
# --------------------------------------------------------------------------------------


class _DemoSource:
    name = "demo_source"
    description = "A demonstration source for tests."

    @staticmethod
    def fetch(region: str, year: int) -> None:  # pragma: no cover - never actually called
        raise NotImplementedError


@pytest.fixture
def isolated_registry():
    """Snapshot, clear, and restore the real source registry around one test.

    ``describe_source``/``list_sources`` read the live, process-global registry, and other
    test files (or import order) may have already populated it with real sources. Clearing
    it for the duration of one test keeps that test's assertions about exactly what is
    registered independent of what else happens to be registered elsewhere in this run.
    """
    original = dict(source_registry._REGISTRY)
    source_registry._REGISTRY.clear()
    try:
        yield source_registry
    finally:
        source_registry._REGISTRY.clear()
        source_registry._REGISTRY.update(original)


def test_list_sources_reports_registered_sources(isolated_registry) -> None:
    isolated_registry.register(_DemoSource)
    tool = make_list_sources_tool()

    result = tool.handler({})

    assert result == {"demo_source": "A demonstration source for tests."}


def test_describe_source_returns_description_and_parameters(isolated_registry) -> None:
    isolated_registry.register(_DemoSource)
    tool = make_describe_source_tool()

    result = tool.handler({"name": "demo_source"})

    assert result["name"] == "demo_source"
    assert result["description"] == "A demonstration source for tests."
    assert result["parameters"] == ["region", "year"]


def test_describe_source_rejects_unknown_name(isolated_registry) -> None:
    isolated_registry.register(_DemoSource)
    tool = make_describe_source_tool()

    with pytest.raises(ToolError, match="demo_source"):
        tool.handler({"name": "not_a_real_source"})


def test_describe_source_rejects_empty_name(isolated_registry) -> None:
    tool = make_describe_source_tool()

    with pytest.raises(ToolError):
        tool.handler({"name": ""})


# --------------------------------------------------------------------------------------
# tools.py: resolve_region
# --------------------------------------------------------------------------------------


def test_resolve_region_tool_returns_canonical_fields_for_a_seeded_region() -> None:
    """Harris County, TX is one of the two counties seeded in ``region_lookup.REGIONS`` (see
    ``tests/test_region.py``'s offline seeded-region tests), so this resolves as a plain dict
    lookup -- no pygris call, no network."""
    tool = make_resolve_region_tool()

    result = tool.handler({"region_text": "Harris County, TX"})

    assert result["name"] == "Harris County, TX"
    assert result["state_fips"] == "48"
    assert result["county_fips"] == "201"
    assert result["analysis_epsg"] == 2278
    assert result["use_this_name_verbatim"] is True


def test_resolve_region_tool_raises_tool_error_with_the_underlying_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact bug this task exists to fix: a live run's FRAME stage once put a region
    string ending ", all census tracts" straight into the Frame, and ALIGN's parser (which
    splits "County Name, State" text on the last comma -- see
    ``region_lookup._split_region_text``) read "all census tracts" as the state and died with a
    ValueError naming it. This tool must carry that same message back unchanged, as a
    ToolError, rather than swallowing it or substituting a guess of its own.

    The state boundary table is faked via ``region_lookup._pygris_table``, the same offline
    pattern ``tests/test_region.py`` uses to test county resolution without the network: only
    the county text ("Harris County, Texas") is well-formed here, and the state text ("all
    census tracts") is what fails to resolve, matching the live failure exactly.
    """
    states = pd.DataFrame({"STATEFP": ["48"], "STUSPS": ["TX"], "NAME": ["Texas"]})
    monkeypatch.setattr(region_lookup, "_pygris_table", lambda kind: states)
    tool = make_resolve_region_tool()

    with pytest.raises(ToolError) as excinfo:
        tool.handler({"region_text": "Harris County, Texas, all census tracts"})

    message = str(excinfo.value)
    assert "all census tracts" in message
    assert "does not match any US state or territory" in message


# --------------------------------------------------------------------------------------
# tools.py: run_code
# --------------------------------------------------------------------------------------


def test_run_code_executes_and_returns_stdout() -> None:
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox)
        result = tool.handler({"code": "print('hello from the sandbox')"})

    assert result["ok"] is True
    assert "hello from the sandbox" in result["stdout"]
    assert result["timed_out"] is False


def test_run_code_requires_nonempty_code() -> None:
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox)
        with pytest.raises(ToolError):
            tool.handler({"code": "   "})


def test_run_code_without_repair_does_not_retry_a_failure() -> None:
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox)  # no repair configured
        result = tool.handler({"code": "raise ValueError('boom')"})

    assert result["ok"] is False
    assert "ValueError" in result["stderr"]


def test_run_code_retries_through_a_repair_strategy_until_it_succeeds() -> None:
    attempts = []

    def repair(code: str, result) -> str:
        attempts.append(result.ok)
        return "print('fixed')"

    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox, repair=repair, max_attempts=3)
        result = tool.handler({"code": "raise ValueError('boom')"})

    assert result["ok"] is True
    assert "fixed" in result["stdout"]
    assert attempts == [False]  # repair was consulted once, and the revision succeeded


def test_run_code_records_attempts_on_the_manifest() -> None:
    manifest = Manifest(prompt="run_code test")
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox, manifest=manifest)
        tool.handler({"code": "print('ok')"})

    assert any("sandbox attempt" in note for note in manifest.notes)


# --------------------------------------------------------------------------------------
# tools.py: record_choice
# --------------------------------------------------------------------------------------


def test_record_choice_rejects_empty_alternatives() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="alternatives"):
        tool.handler(
            {
                "name": "at_risk_definition",
                "taken": "flood depth over one foot",
                "alternatives": [],
                "kind": "technical",
                "rationale": "matches a common flood-depth convention",
            }
        )
    assert manifest.choices == []


def test_record_choice_rejects_missing_fields() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="rationale"):
        tool.handler({"name": "x", "taken": "a", "alternatives": ["b"], "kind": "technical"})


def test_record_choice_rejects_unknown_kind() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="kind"):
        tool.handler(
            {
                "name": "x",
                "taken": "a",
                "alternatives": ["b"],
                "kind": "vibes",
                "rationale": "because",
            }
        )


@pytest.mark.parametrize("name", ["fair_definition", "capacity_to_recover_definition"])
def test_record_choice_rejects_prose_for_written_reading_aliases(name: str) -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="Call take_reading"):
        tool.handler(
            {
                "name": name,
                "taken": "the fairest plausible interpretation",
                "alternatives": ["another plausible interpretation"],
                "kind": "technical",
                "rationale": "a sentence cannot be replayed as a written reading id",
            }
        )

    assert manifest.choices == []


def test_record_choice_records_a_technical_choice_as_defaulted() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    output = tool.handler(
        {
            "name": "join_predicate",
            "taken": "zonal mean",
            "alternatives": ["centroid join", "areal interpolation"],
            "kind": "technical",
            "rationale": "the hazard layer is continuous, not point data",
        }
    )

    assert output["recorded"] is True
    assert len(manifest.choices) == 1
    choice = manifest.choices[0]
    assert choice.stage == "FRAME"
    assert choice.kind is ChoiceKind.TECHNICAL
    # No measurement has run yet this early in the pipeline, so an agent-resolved
    # technical choice is recorded as a default -- the quiet risk Manifest.defaulted exists
    # to surface, not as a measurement that has not actually happened.
    assert choice.settled_by is Settlement.DEFAULT
    assert choice.alternatives == ["centroid join", "areal interpolation"]


def test_record_choice_value_kind_is_defaulted_until_a_person_answers() -> None:
    """A value-laden choice the agent makes is a default, not a completed escalation.

    Recording it as HUMAN would claim a person settled it at the moment the agent chose,
    before anyone was asked. That is the silent default the escalation design exists to
    prevent, and it hides the choice from Manifest.defaulted and from the critic.
    """
    manifest = Manifest(prompt="value choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    tool.handler(
        {
            "name": "priority_weighting",
            "taken": "life safety first",
            "alternatives": ["long-term recovery first"],
            "kind": "value",
                "question": "Which reading should settle this?",
            "rationale": "the request emphasises immediate response",
        }
    )

    assert manifest.choices[0].settled_by is Settlement.DEFAULT
    assert manifest.defaulted == manifest.choices
    assert manifest.escalated == []


def test_record_choice_rule_kind_is_settled_by_rule() -> None:
    manifest = Manifest(prompt="rule choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    tool.handler(
        {
            "name": "input_crs",
            "taken": "EPSG:4326",
            "alternatives": ["EPSG:3857"],
            "kind": "rule",
            "rationale": "GeoJSON is WGS84 by specification",
        }
    )

    assert manifest.choices[0].settled_by is Settlement.RULE


def test_record_choice_empty_alternatives_surfaces_as_is_error_in_the_loop() -> None:
    """End-to-end version of the empty-alternatives rejection: the loop does not crash, the
    model sees the failure as a normal tool error, and nothing was recorded."""
    manifest = Manifest(prompt="loop test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")
    bad_call = {
        "name": "x",
        "taken": "a",
        "alternatives": [],
        "kind": "technical",
        "rationale": "...",
    }
    client = FakeClient(
        [
            message(
                stop_reason="tool_use", content=[tool_use_block("t1", "record_choice", bad_call)]
            ),
            message(
                stop_reason="end_turn", content=[text_block("understood, retrying differently")]
            ),
        ]
    )
    runtime = AgentRuntime(client=client, manifest=manifest, max_steps=5)

    result = runtime.run(system="sys", prompt="go", tools=[tool])

    assert result.tool_calls[0].is_error is True
    assert manifest.choices == []


# --------------------------------------------------------------------------------------
# Picking a dead run back up
# --------------------------------------------------------------------------------------


def test_a_run_that_dies_leaves_a_checkpoint_and_the_next_one_continues_it(tmp_path):
    """The scenario this exists for: a run stops partway and the conversation is not lost.

    The layers it fetched are files and are still there. What a restart would otherwise cost is
    every tool result the agent reasoned over and every question a person already answered.
    """
    from beacon.agent import checkpoint

    # A first process that gets two steps in and then dies on a transport failure.
    dying = FakeClient([
        message(stop_reason="tool_use", content=[
            text_block("looking"), tool_use_block("t1", "echo", {"value": "one"}),
        ]),
        anthropic.APIConnectionError(
            request=httpx.Request("POST", "https://example.invalid/v1/messages")
        ),
    ])
    echo = ToolSpec(
        name="echo", description="Echo back 'value'.", input_schema=permissive_schema(),
        handler=lambda tool_input: {"echo": tool_input["value"]},
    )
    first = AgentRuntime(client=dying, max_steps=6, state_dir=tmp_path)
    with pytest.raises(AgentRuntimeError):
        first.run(system="sys", prompt="rank them", tools=[echo])

    saved = checkpoint.load(tmp_path, prompt="rank them", model=config.DEFAULT_MODEL)
    assert saved is not None, "a run that raised must leave its state behind"

    # A second process, same question, fresh client. It should not start from nothing.
    second_client = FakeClient([message(stop_reason="end_turn", content=[text_block("done")])])
    second = AgentRuntime(client=second_client, max_steps=6, state_dir=tmp_path)
    result = second.run(system="sys", prompt="rank them", tools=[echo])

    assert result.text == "done"
    sent = second_client.messages.calls[0]["messages"]
    assert len(sent) > 1, "the resumed run sent its inherited history, not a bare prompt"
    assert sent[0]["content"] == "rank them"
    # Steps already spent count against the cap rather than being handed back.
    assert result.steps > 1


def test_a_run_that_finished_leaves_nothing_to_resume_into(tmp_path):
    """A stale checkpoint would let a later run with the same prompt continue a done conversation."""
    from beacon.agent import checkpoint

    client = FakeClient([message(stop_reason="end_turn", content=[text_block("done")])])
    AgentRuntime(client=client, max_steps=3, state_dir=tmp_path).run(
        system="sys", prompt="rank them", tools=[]
    )

    assert checkpoint.load(tmp_path, prompt="rank them", model=config.DEFAULT_MODEL) is None


def test_without_a_state_dir_nothing_is_written(tmp_path):
    """Off by default. Every test and every short run wants no files left behind."""
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("done")])])
    AgentRuntime(client=client, max_steps=3).run(system="sys", prompt="rank them", tools=[])

    assert not list(tmp_path.iterdir())


def test_a_step_where_every_tool_failed_is_handed_back():
    """A flaky service should cost a run time, not its answer.

    One live run lost 8 of 40 steps to a service that was down, recovered correctly by
    subdividing the county, and then reached the analysis with nothing left to spend.
    """
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("service unavailable")),
    )
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
        for i in range(3)
    ] + [message(stop_reason="end_turn", content=[text_block("finally")])]

    client = FakeClient(responses)
    result = AgentRuntime(client=client, max_steps=3, recovery_steps=2).run(
        system="sys", prompt="go", tools=[failing]
    )

    # Without the allowance the third failure exhausts the budget and there is no fourth call.
    assert result.text == "finally"
    assert not result.hit_step_cap


def test_a_step_that_achieved_something_is_not_handed_back():
    """Otherwise a run extends itself indefinitely by pairing one failure with each success."""
    ok = ToolSpec(name="ok", description="Works.", input_schema=permissive_schema(),
                  handler=lambda tool_input: {"fine": True})
    bad = ToolSpec(
        name="bad", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("nope")),
    )
    mixed = [
        message(stop_reason="tool_use", content=[
            tool_use_block(f"a{i}", "ok", {}), tool_use_block(f"b{i}", "bad", {}),
        ])
        for i in range(4)
    ]
    client = FakeClient(mixed)
    result = AgentRuntime(client=client, max_steps=2, recovery_steps=5).run(
        system="sys", prompt="go", tools=[ok, bad]
    )

    assert result.hit_step_cap
    assert result.steps == 2, "a step that did something must not be refunded"


def test_the_allowance_is_bounded_so_a_failing_run_still_ends():
    """The bound is what stops an agent that is failing at everything from running forever."""
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("down")),
    )
    client = FakeClient([
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
        for i in range(50)
    ])
    result = AgentRuntime(client=client, max_steps=4, recovery_steps=3).run(
        system="sys", prompt="go", tools=[failing]
    )

    assert result.hit_step_cap
    assert result.steps <= 7, "max_steps plus the allowance is a hard ceiling"


def test_an_agent_hitting_one_wall_repeatedly_is_told_so_mid_run():
    """End to end through the loop: the note reaches the model, and the record keeps the
    original. A run that spends its budget rediscovering one broken endpoint is the failure
    this prevents."""
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("service unavailable")),
    )
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
        for i in range(4)
    ] + [message(stop_reason="end_turn", content=[text_block("giving up on that source")])]

    client = FakeClient(responses)
    result = AgentRuntime(client=client, max_steps=8, recovery_steps=4).run(
        system="sys", prompt="go", tools=[failing]
    )

    sent = "\n".join(str(call["messages"]) for call in client.messages.calls)
    assert "attempt 3" in sent, "the loop must tell the model it is repeating itself"
    assert "service unavailable" in sent, "the original error must still be there to act on"
    assert result.text == "giving up on that source"


def test_the_recorded_trail_keeps_the_error_the_tool_actually_produced():
    """The note is for the model. An audit reading the record needs what the tool said, not a
    copy with our commentary folded into it."""
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("service unavailable")),
    )
    client = FakeClient(
        [message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
         for i in range(4)]
        + [message(stop_reason="end_turn", content=[text_block("done")])]
    )
    result = AgentRuntime(client=client, max_steps=8, recovery_steps=4).run(
        system="sys", prompt="go", tools=[failing]
    )

    # By the fourth call the model has been told it is repeating itself; the record has not.
    sent = "\n".join(str(call["messages"]) for call in client.messages.calls)
    assert "attempt 3" in sent
    assert all(r.output == "service unavailable" for r in result.tool_calls), (
        "every recorded error must be exactly what the tool produced"
    )


def test_a_repair_that_comes_back_fenced_is_unwrapped_before_it_is_run():
    """`unfence` was applied to the run_code argument and not to the repair reply -- the one
    request that asks for bare source, and so the one most likely to come back wrapped. A fence
    reaching the compiler fails on line 1 and burns the remaining attempts on the wrapper."""
    fenced = "```python\nimport beacon_ws\nprint(1)\n```"
    runtime = AgentRuntime(
        client=FakeClient([message(stop_reason="end_turn", content=[text_block(fenced)])])
    )

    class Failed:
        stdout, stderr, timed_out = "", "NameError", False

    repaired = runtime.make_repair()("print(", Failed())

    assert repaired == "import beacon_ws\nprint(1)"
    compile(repaired, "<repaired>", "exec")     # the point: it is runnable
"""Tests for beacon.agent: the manual tool-use loop, its tool surface, and FRAME.

No test in this file makes a network call or requires ``ANTHROPIC_API_KEY``. Every test that
exercises :class:`~beacon.agent.runtime.AgentRuntime` injects a fake client (`FakeClient`
below) that mimics only the ``messages.stream(...).get_final_message()`` shape the runtime
actually calls, scripted with a fixed list of responses. That is the whole point of the
``client`` constructor parameter: the loop, the tool dispatch, and FRAME's use of both are
fully exercised without ever touching the real SDK's transport.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

import anthropic
from beacon import config
from beacon.agent import runtime as runtime_module
from beacon.agent.runtime import AgentResult, AgentRuntime, AgentRuntimeError
from beacon.agent.tools import (
    ToolError,
    ToolSpec,
    make_describe_source_tool,
    make_list_sources_tool,
    make_record_choice_tool,
    make_resolve_region_tool,
    make_run_code_tool,
)
from beacon.manifest import ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionSandbox
from beacon.sources import registry as source_registry
from beacon.spatial import region as region_lookup
from beacon.contracts import HAZARD_VOCABULARY, Request

# --------------------------------------------------------------------------------------
# Fakes: a minimal stand-in for the SDK surface AgentRuntime actually calls.
# --------------------------------------------------------------------------------------


class FakeStream:
    """Mimics ``anthropic``'s ``messages.stream(...)`` context manager for one response."""

    def __init__(self, message: SimpleNamespace) -> None:
        self._message = message

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def get_final_message(self) -> SimpleNamespace:
        return self._message


class FakeMessages:
    """Mimics ``client.messages``: hands back scripted responses in order, one per call."""

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def stream(self, **kwargs: object) -> FakeStream:
        # Snapshot the messages list rather than keeping the live reference: AgentRuntime
        # passes its own running list by reference and keeps mutating it (appending later
        # turns) after this call returns, so without copying here, an assertion made after
        # run() completes would see the *final* message list for every call, not the one
        # actually sent at this point in the loop.
        snapshot = dict(kwargs)
        if "messages" in snapshot:
            snapshot["messages"] = list(snapshot["messages"])
        self.calls.append(snapshot)
        if not self._responses:
            raise AssertionError(
                f"fake client received request #{len(self.calls)} but only "
                f"{len(self.calls) - 1} response(s) were scripted"
            )
        next_response = self._responses.pop(0)
        if isinstance(next_response, BaseException):
            raise next_response
        return FakeStream(next_response)


class FakeClient:
    """Mimics ``anthropic.Anthropic()`` down to the one attribute AgentRuntime touches."""

    def __init__(self, responses: list) -> None:
        self.messages = FakeMessages(responses)


def message(
    *, stop_reason: str, content, stop_details: SimpleNamespace | None = None
) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=content, stop_details=stop_details)


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(block_id: str, name: str, tool_input) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def permissive_schema() -> dict:
    """A JSON schema loose enough for any test fixture tool -- these tools exist to probe
    the loop's dispatch mechanics, not to exercise schema design, which is covered by the
    real tools' own tests below."""
    return {"type": "object"}


# --------------------------------------------------------------------------------------
# AgentRuntime: the loop itself
# --------------------------------------------------------------------------------------


def test_max_steps_must_be_at_least_one():
    with pytest.raises(ValueError, match="max_steps"):
        AgentRuntime(client=FakeClient([]), max_steps=0)


def test_client_property_is_lazy_and_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructing a runtime -- even without injecting a client -- performs no I/O and
    needs no credentials. Only calling run() without an injected client would."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    runtime = AgentRuntime()
    assert runtime.client is not None


def test_send_uses_model_id_adaptive_thinking_and_effort_output_config() -> None:
    """Directly checks the request shape against the API facts this runtime is built on:
    the exact model id, adaptive thinking with no budget_tokens, and effort inside
    output_config rather than as a top-level parameter."""
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("hi")])])
    runtime = AgentRuntime(client=client, effort="high", max_steps=1)

    runtime.run(system="sys", prompt="hello", tools=[])

    call = client.messages.calls[0]
    assert call["model"] == config.DEFAULT_MODEL  # the wiring, not one literal
    assert call["thinking"] == {"type": "adaptive"}
    assert "budget_tokens" not in call["thinking"]
    assert call["output_config"] == {"effort": "high"}


def bad_request(message: str) -> anthropic.BadRequestError:
    return anthropic.BadRequestError(
        message,
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://gateway.example.edu/v1/messages")
        ),
        body=None,
    )


def test_thinking_is_asked_for_under_a_gateways_own_model_name() -> None:
    """A gateway names models its own way -- UF Navigator publishes 'claude-4.5-sonnet',
    the vendor's words in a different order. An allowlist of vendor prefixes silently
    dropped thinking for every such name, which is why nothing is matched in advance."""
    runtime_module._REJECTS_THINKING.discard("claude-4.5-sonnet")
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("hi")])])
    runtime = AgentRuntime(client=client, model="claude-4.5-sonnet", max_steps=1)

    runtime.run(system="sys", prompt="hello", tools=[])

    assert client.messages.calls[0]["thinking"] == {"type": "adaptive"}


def test_a_refusal_of_thinking_is_learned_and_the_request_retried_without_it() -> None:
    """The endpoint is the authority on what it accepts. Being told no costs one retry,
    and the answer is remembered so the rest of the session stops asking."""
    runtime_module._REJECTS_THINKING.discard("old-model")
    client = FakeClient(
        [
            bad_request("thinking: unsupported parameter for this model"),
            message(stop_reason="end_turn", content=[text_block("hi")]),
        ]
    )
    runtime = AgentRuntime(client=client, model="old-model", max_steps=1)

    result = runtime.run(system="sys", prompt="hello", tools=[])

    assert result.text == "hi"
    assert "thinking" in client.messages.calls[0]
    assert "thinking" not in client.messages.calls[1]
    assert "output_config" not in client.messages.calls[1]
    assert "old-model" in runtime_module._REJECTS_THINKING

    # Learned, so a later runtime on the same model does not spend the round trip again.
    again = FakeClient([message(stop_reason="end_turn", content=[text_block("hi")])])
    AgentRuntime(client=again, model="old-model", max_steps=1).run(
        system="sys", prompt="hello", tools=[]
    )
    assert "thinking" not in again.messages.calls[0]
    runtime_module._REJECTS_THINKING.discard("old-model")


def test_a_400_about_anything_else_is_reported_not_retried() -> None:
    """Retrying every 400 without thinking would swallow the message that says what is
    actually wrong -- the exact failure this system keeps meeting from the other side."""
    runtime_module._REJECTS_THINKING.discard("some-model")
    client = FakeClient([bad_request("tools.0.input_schema: not a valid JSON schema")])
    runtime = AgentRuntime(client=client, model="some-model", max_steps=1)

    with pytest.raises(AgentRuntimeError, match="input_schema"):
        runtime.run(system="sys", prompt="hello", tools=[])

    assert len(client.messages.calls) == 1
    assert "some-model" not in runtime_module._REJECTS_THINKING


def test_single_tool_call_round_trip() -> None:
    received = []

    def handler(tool_input: dict) -> dict:
        received.append(tool_input)
        return {"echo": tool_input["value"]}

    echo_tool = ToolSpec(
        name="echo",
        description="Echo back 'value'.",
        input_schema=permissive_schema(),
        handler=handler,
    )
    client = FakeClient(
        [
            message(
                stop_reason="tool_use", content=[tool_use_block("t1", "echo", {"value": "hello"})]
            ),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="say hello", tools=[echo_tool])

    assert isinstance(result, AgentResult)
    assert result.text == "done"
    assert result.steps == 2
    assert result.hit_step_cap is False
    assert result.refused is False
    assert received == [{"value": "hello"}]
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "echo"
    assert result.tool_calls[0].is_error is False
    assert result.tool_calls[0].output == {"echo": "hello"}

    # The tool result went back as its own user message ahead of the second request.
    second_request_messages = client.messages.calls[1]["messages"]
    tool_result_message = second_request_messages[-1]
    assert tool_result_message["role"] == "user"
    assert len(tool_result_message["content"]) == 1
    assert tool_result_message["content"][0]["tool_use_id"] == "t1"
    assert tool_result_message["content"][0]["is_error"] is False


def test_parallel_tool_calls_return_in_one_user_message() -> None:
    def make_handler(label: str):
        return lambda tool_input: {"label": label}

    tool_a = ToolSpec(
        name="tool_a", description="A", input_schema=permissive_schema(), handler=make_handler("a")
    )
    tool_b = ToolSpec(
        name="tool_b", description="B", input_schema=permissive_schema(), handler=make_handler("b")
    )
    client = FakeClient(
        [
            message(
                stop_reason="tool_use",
                content=[tool_use_block("t1", "tool_a", {}), tool_use_block("t2", "tool_b", {})],
            ),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="do both", tools=[tool_a, tool_b])

    assert len(result.tool_calls) == 2
    assert {c.name for c in result.tool_calls} == {"tool_a", "tool_b"}
    assert all(not c.is_error for c in result.tool_calls)

    # Exactly one user message carries both results -- not one message per call.
    second_request_messages = client.messages.calls[1]["messages"]
    tool_result_message = second_request_messages[-1]
    assert tool_result_message["role"] == "user"
    assert len(tool_result_message["content"]) == 2
    assert {r["tool_use_id"] for r in tool_result_message["content"]} == {"t1", "t2"}


def test_failing_tool_returns_is_error_without_killing_the_loop() -> None:
    def boom(_tool_input: dict) -> dict:
        raise RuntimeError("kaboom")

    boom_tool = ToolSpec(
        name="boom", description="Always fails.", input_schema=permissive_schema(), handler=boom
    )
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "boom", {})]),
            message(stop_reason="end_turn", content=[text_block("recovered")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="try the broken tool", tools=[boom_tool])

    # The loop kept going past the failure and reached a normal end_turn.
    assert result.text == "recovered"
    assert result.hit_step_cap is False
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].is_error is True
    assert "kaboom" in result.tool_calls[0].output

    # The failure was not dropped -- it went back to the model as is_error=True.
    tool_result = client.messages.calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "kaboom" in tool_result["content"]


def test_unknown_tool_name_is_a_recorded_error_not_a_crash() -> None:
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "does_not_exist", {})]),
            message(stop_reason="end_turn", content=[text_block("ok")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    result = runtime.run(system="sys", prompt="go", tools=[])

    assert result.tool_calls[0].is_error is True
    assert "does_not_exist" in result.tool_calls[0].output


def test_step_cap_is_hit_and_reported() -> None:
    noop = ToolSpec(
        name="noop",
        description="Does nothing.",
        input_schema=permissive_schema(),
        handler=lambda _: {"ok": True},
    )
    # Three scripted responses that always ask for another tool call -- with max_steps=3,
    # the loop must stop after exactly three requests, never reaching a natural end_turn.
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "noop", {})])
        for i in range(3)
    ]
    client = FakeClient(responses)
    manifest = Manifest(prompt="cap test")
    runtime = AgentRuntime(client=client, max_steps=3, manifest=manifest)

    result = runtime.run(system="sys", prompt="loop forever", tools=[noop])

    assert result.hit_step_cap is True
    assert result.steps == 3
    assert result.refused is False
    assert len(client.messages.calls) == 3
    assert any("step cap" in note for note in manifest.notes)


def test_step_cap_not_hit_when_the_model_finishes_on_the_last_allowed_step() -> None:
    client = FakeClient(
        [message(stop_reason="end_turn", content=[text_block("done right on time")])]
    )
    runtime = AgentRuntime(client=client, max_steps=1)

    result = runtime.run(system="sys", prompt="go", tools=[])

    assert result.hit_step_cap is False
    assert result.steps == 1
    assert result.text == "done right on time"


def test_refusal_is_handled_without_reading_content_as_text() -> None:
    """content is deliberately None: if the runtime ever tried to extract text from a
    refused turn's content before checking stop_reason, this would raise instead of
    quietly doing the wrong thing -- stop_details is populated only for a refusal, and
    content is not a normal answer with less in it."""
    stop_details = SimpleNamespace(category="cyber", explanation="policy")
    client = FakeClient([message(stop_reason="refusal", content=None, stop_details=stop_details)])
    manifest = Manifest(prompt="refusal test")
    runtime = AgentRuntime(client=client, manifest=manifest, max_steps=5)

    result = runtime.run(system="sys", prompt="do something refused", tools=[])

    assert result.refused is True
    assert result.refusal_category == "cyber"
    assert result.text == ""
    assert result.steps == 1
    assert result.tool_calls == []
    assert any("refused" in note for note in manifest.notes)


def test_tool_input_parsed_via_json_loads_not_string_matching() -> None:
    """The input arrives as a JSON *string*, with escaping (an escaped forward slash and a
    unicode escape) that a naive string-match or regex approach would mishandle -- this
    model family's JSON escaping is documented to vary, so json.loads must actually run."""
    received = []
    echo_tool = ToolSpec(
        name="echo",
        description="echo",
        input_schema=permissive_schema(),
        handler=lambda inp: received.append(inp) or {"ok": True},
    )
    raw_json = '{"text": "a\\/b\\u2603", "n": 3}'
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "echo", raw_json)]),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    runtime.run(system="sys", prompt="go", tools=[echo_tool])

    assert received == [{"text": "a/b☃", "n": 3}]


def test_dict_tool_input_is_passed_through_unchanged() -> None:
    """The common case: the SDK already hands back a parsed dict, not a string."""
    received = []
    echo_tool = ToolSpec(
        name="echo",
        description="echo",
        input_schema=permissive_schema(),
        handler=lambda inp: received.append(inp) or {"ok": True},
    )
    client = FakeClient(
        [
            message(stop_reason="tool_use", content=[tool_use_block("t1", "echo", {"a": 1})]),
            message(stop_reason="end_turn", content=[text_block("done")]),
        ]
    )
    runtime = AgentRuntime(client=client, max_steps=5)

    runtime.run(system="sys", prompt="go", tools=[echo_tool])

    assert received == [{"a": 1}]


def test_make_repair_issues_a_single_non_agentic_request() -> None:
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("print('fixed')")])])
    runtime = AgentRuntime(client=client, max_steps=5)
    repair = runtime.make_repair()

    fixed = repair(
        "raise ValueError()", SimpleNamespace(stdout="", stderr="ValueError", timed_out=False)
    )

    assert fixed == "print('fixed')"
    assert len(client.messages.calls) == 1
    assert client.messages.calls[0].get("tools") is None


@pytest.mark.parametrize(
    ("exc_factory", "match"),
    [
        (
            lambda: anthropic.NotFoundError(
                "not found",
                response=httpx.Response(
                    404, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                ),
                body=None,
            ),
            "not found",
        ),
        (
            lambda: anthropic.RateLimitError(
                "rate limited",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                ),
                body=None,
            ),
            "rate limited",
        ),
        (
            lambda: anthropic.APIStatusError(
                "server error",
                response=httpx.Response(
                    500, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
                ),
                body=None,
            ),
            "API request failed",
        ),
        (
            lambda: anthropic.APIConnectionError(
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            "could not reach",
        ),
    ],
)
def test_send_translates_each_sdk_exception_to_agent_runtime_error(exc_factory, match: str) -> None:
    """The most-specific-first except chain: each SDK exception type is caught by its own
    clause (not swallowed by a single broad except) and re-raised as one exception type a
    caller can catch regardless of which failure occurred."""
    client = FakeClient([exc_factory()])
    runtime = AgentRuntime(client=client, max_steps=1)

    with pytest.raises(AgentRuntimeError, match=match):
        runtime.run(system="sys", prompt="go", tools=[])


# --------------------------------------------------------------------------------------
# tools.py: list_sources / describe_source
# --------------------------------------------------------------------------------------


class _DemoSource:
    name = "demo_source"
    description = "A demonstration source for tests."

    @staticmethod
    def fetch(region: str, year: int) -> None:  # pragma: no cover - never actually called
        raise NotImplementedError


@pytest.fixture
def isolated_registry():
    """Snapshot, clear, and restore the real source registry around one test.

    ``describe_source``/``list_sources`` read the live, process-global registry, and other
    test files (or import order) may have already populated it with real sources. Clearing
    it for the duration of one test keeps that test's assertions about exactly what is
    registered independent of what else happens to be registered elsewhere in this run.
    """
    original = dict(source_registry._REGISTRY)
    source_registry._REGISTRY.clear()
    try:
        yield source_registry
    finally:
        source_registry._REGISTRY.clear()
        source_registry._REGISTRY.update(original)


def test_list_sources_reports_registered_sources(isolated_registry) -> None:
    isolated_registry.register(_DemoSource)
    tool = make_list_sources_tool()

    result = tool.handler({})

    assert result == {"demo_source": "A demonstration source for tests."}


def test_describe_source_returns_description_and_parameters(isolated_registry) -> None:
    isolated_registry.register(_DemoSource)
    tool = make_describe_source_tool()

    result = tool.handler({"name": "demo_source"})

    assert result["name"] == "demo_source"
    assert result["description"] == "A demonstration source for tests."
    assert result["parameters"] == ["region", "year"]


def test_describe_source_rejects_unknown_name(isolated_registry) -> None:
    isolated_registry.register(_DemoSource)
    tool = make_describe_source_tool()

    with pytest.raises(ToolError, match="demo_source"):
        tool.handler({"name": "not_a_real_source"})


def test_describe_source_rejects_empty_name(isolated_registry) -> None:
    tool = make_describe_source_tool()

    with pytest.raises(ToolError):
        tool.handler({"name": ""})


# --------------------------------------------------------------------------------------
# tools.py: resolve_region
# --------------------------------------------------------------------------------------


def test_resolve_region_tool_returns_canonical_fields_for_a_seeded_region() -> None:
    """Harris County, TX is one of the two counties seeded in ``region_lookup.REGIONS`` (see
    ``tests/test_region.py``'s offline seeded-region tests), so this resolves as a plain dict
    lookup -- no pygris call, no network."""
    tool = make_resolve_region_tool()

    result = tool.handler({"region_text": "Harris County, TX"})

    assert result["name"] == "Harris County, TX"
    assert result["state_fips"] == "48"
    assert result["county_fips"] == "201"
    assert result["analysis_epsg"] == 2278
    assert result["use_this_name_verbatim"] is True


def test_resolve_region_tool_raises_tool_error_with_the_underlying_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact bug this task exists to fix: a live run's FRAME stage once put a region
    string ending ", all census tracts" straight into the Frame, and ALIGN's parser (which
    splits "County Name, State" text on the last comma -- see
    ``region_lookup._split_region_text``) read "all census tracts" as the state and died with a
    ValueError naming it. This tool must carry that same message back unchanged, as a
    ToolError, rather than swallowing it or substituting a guess of its own.

    The state boundary table is faked via ``region_lookup._pygris_table``, the same offline
    pattern ``tests/test_region.py`` uses to test county resolution without the network: only
    the county text ("Harris County, Texas") is well-formed here, and the state text ("all
    census tracts") is what fails to resolve, matching the live failure exactly.
    """
    states = pd.DataFrame({"STATEFP": ["48"], "STUSPS": ["TX"], "NAME": ["Texas"]})
    monkeypatch.setattr(region_lookup, "_pygris_table", lambda kind: states)
    tool = make_resolve_region_tool()

    with pytest.raises(ToolError) as excinfo:
        tool.handler({"region_text": "Harris County, Texas, all census tracts"})

    message = str(excinfo.value)
    assert "all census tracts" in message
    assert "does not match any US state or territory" in message


# --------------------------------------------------------------------------------------
# tools.py: run_code
# --------------------------------------------------------------------------------------


def test_run_code_executes_and_returns_stdout() -> None:
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox)
        result = tool.handler({"code": "print('hello from the sandbox')"})

    assert result["ok"] is True
    assert "hello from the sandbox" in result["stdout"]
    assert result["timed_out"] is False


def test_run_code_requires_nonempty_code() -> None:
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox)
        with pytest.raises(ToolError):
            tool.handler({"code": "   "})


def test_run_code_without_repair_does_not_retry_a_failure() -> None:
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox)  # no repair configured
        result = tool.handler({"code": "raise ValueError('boom')"})

    assert result["ok"] is False
    assert "ValueError" in result["stderr"]


def test_run_code_retries_through_a_repair_strategy_until_it_succeeds() -> None:
    attempts = []

    def repair(code: str, result) -> str:
        attempts.append(result.ok)
        return "print('fixed')"

    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox, repair=repair, max_attempts=3)
        result = tool.handler({"code": "raise ValueError('boom')"})

    assert result["ok"] is True
    assert "fixed" in result["stdout"]
    assert attempts == [False]  # repair was consulted once, and the revision succeeded


def test_run_code_records_attempts_on_the_manifest() -> None:
    manifest = Manifest(prompt="run_code test")
    with ExecutionSandbox(timeout=10) as sandbox:
        tool = make_run_code_tool(sandbox=sandbox, manifest=manifest)
        tool.handler({"code": "print('ok')"})

    assert any("sandbox attempt" in note for note in manifest.notes)


# --------------------------------------------------------------------------------------
# tools.py: record_choice
# --------------------------------------------------------------------------------------


def test_record_choice_rejects_empty_alternatives() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="alternatives"):
        tool.handler(
            {
                "name": "at_risk_definition",
                "taken": "flood depth over one foot",
                "alternatives": [],
                "kind": "technical",
                "rationale": "matches a common flood-depth convention",
            }
        )
    assert manifest.choices == []


def test_record_choice_rejects_missing_fields() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="rationale"):
        tool.handler({"name": "x", "taken": "a", "alternatives": ["b"], "kind": "technical"})


def test_record_choice_rejects_unknown_kind() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    with pytest.raises(ToolError, match="kind"):
        tool.handler(
            {
                "name": "x",
                "taken": "a",
                "alternatives": ["b"],
                "kind": "vibes",
                "rationale": "because",
            }
        )


def test_record_choice_records_a_technical_choice_as_defaulted() -> None:
    manifest = Manifest(prompt="record choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    output = tool.handler(
        {
            "name": "join_predicate",
            "taken": "zonal mean",
            "alternatives": ["centroid join", "areal interpolation"],
            "kind": "technical",
            "rationale": "the hazard layer is continuous, not point data",
        }
    )

    assert output["recorded"] is True
    assert len(manifest.choices) == 1
    choice = manifest.choices[0]
    assert choice.stage == "FRAME"
    assert choice.kind is ChoiceKind.TECHNICAL
    # No measurement has run yet this early in the pipeline, so an agent-resolved
    # technical choice is recorded as a default -- the quiet risk Manifest.defaulted exists
    # to surface, not as a measurement that has not actually happened.
    assert choice.settled_by is Settlement.DEFAULT
    assert choice.alternatives == ["centroid join", "areal interpolation"]


def test_record_choice_value_kind_is_defaulted_until_a_person_answers() -> None:
    """A value-laden choice the agent makes is a default, not a completed escalation.

    Recording it as HUMAN would claim a person settled it at the moment the agent chose,
    before anyone was asked. That is the silent default the escalation design exists to
    prevent, and it hides the choice from Manifest.defaulted and from the critic.
    """
    manifest = Manifest(prompt="value choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    tool.handler(
        {
            "name": "priority_weighting",
            "taken": "life safety first",
            "alternatives": ["long-term recovery first"],
            "kind": "value",
                "question": "Which reading should settle this?",
            "rationale": "the request emphasises immediate response",
        }
    )

    assert manifest.choices[0].settled_by is Settlement.DEFAULT
    assert manifest.defaulted == manifest.choices
    assert manifest.escalated == []


def test_record_choice_rule_kind_is_settled_by_rule() -> None:
    manifest = Manifest(prompt="rule choice test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")

    tool.handler(
        {
            "name": "input_crs",
            "taken": "EPSG:4326",
            "alternatives": ["EPSG:3857"],
            "kind": "rule",
            "rationale": "GeoJSON is WGS84 by specification",
        }
    )

    assert manifest.choices[0].settled_by is Settlement.RULE


def test_record_choice_empty_alternatives_surfaces_as_is_error_in_the_loop() -> None:
    """End-to-end version of the empty-alternatives rejection: the loop does not crash, the
    model sees the failure as a normal tool error, and nothing was recorded."""
    manifest = Manifest(prompt="loop test")
    tool = make_record_choice_tool(manifest=manifest, stage="FRAME")
    bad_call = {
        "name": "x",
        "taken": "a",
        "alternatives": [],
        "kind": "technical",
        "rationale": "...",
    }
    client = FakeClient(
        [
            message(
                stop_reason="tool_use", content=[tool_use_block("t1", "record_choice", bad_call)]
            ),
            message(
                stop_reason="end_turn", content=[text_block("understood, retrying differently")]
            ),
        ]
    )
    runtime = AgentRuntime(client=client, manifest=manifest, max_steps=5)

    result = runtime.run(system="sys", prompt="go", tools=[tool])

    assert result.tool_calls[0].is_error is True
    assert manifest.choices == []


# --------------------------------------------------------------------------------------
# Picking a dead run back up
# --------------------------------------------------------------------------------------


def test_a_run_that_dies_leaves_a_checkpoint_and_the_next_one_continues_it(tmp_path):
    """The scenario this exists for: a run stops partway and the conversation is not lost.

    The layers it fetched are files and are still there. What a restart would otherwise cost is
    every tool result the agent reasoned over and every question a person already answered.
    """
    from beacon.agent import checkpoint

    # A first process that gets two steps in and then dies on a transport failure.
    dying = FakeClient([
        message(stop_reason="tool_use", content=[
            text_block("looking"), tool_use_block("t1", "echo", {"value": "one"}),
        ]),
        anthropic.APIConnectionError(
            request=httpx.Request("POST", "https://example.invalid/v1/messages")
        ),
    ])
    echo = ToolSpec(
        name="echo", description="Echo back 'value'.", input_schema=permissive_schema(),
        handler=lambda tool_input: {"echo": tool_input["value"]},
    )
    first = AgentRuntime(client=dying, max_steps=6, state_dir=tmp_path)
    with pytest.raises(AgentRuntimeError):
        first.run(system="sys", prompt="rank them", tools=[echo])

    saved = checkpoint.load(tmp_path, prompt="rank them", model=config.DEFAULT_MODEL)
    assert saved is not None, "a run that raised must leave its state behind"

    # A second process, same question, fresh client. It should not start from nothing.
    second_client = FakeClient([message(stop_reason="end_turn", content=[text_block("done")])])
    second = AgentRuntime(client=second_client, max_steps=6, state_dir=tmp_path)
    result = second.run(system="sys", prompt="rank them", tools=[echo])

    assert result.text == "done"
    sent = second_client.messages.calls[0]["messages"]
    assert len(sent) > 1, "the resumed run sent its inherited history, not a bare prompt"
    assert sent[0]["content"] == "rank them"
    # Steps already spent count against the cap rather than being handed back.
    assert result.steps > 1


def test_a_run_that_finished_leaves_nothing_to_resume_into(tmp_path):
    """A stale checkpoint would let a later run with the same prompt continue a done conversation."""
    from beacon.agent import checkpoint

    client = FakeClient([message(stop_reason="end_turn", content=[text_block("done")])])
    AgentRuntime(client=client, max_steps=3, state_dir=tmp_path).run(
        system="sys", prompt="rank them", tools=[]
    )

    assert checkpoint.load(tmp_path, prompt="rank them", model=config.DEFAULT_MODEL) is None


def test_without_a_state_dir_nothing_is_written(tmp_path):
    """Off by default. Every test and every short run wants no files left behind."""
    client = FakeClient([message(stop_reason="end_turn", content=[text_block("done")])])
    AgentRuntime(client=client, max_steps=3).run(system="sys", prompt="rank them", tools=[])

    assert not list(tmp_path.iterdir())


def test_a_step_where_every_tool_failed_is_handed_back():
    """A flaky service should cost a run time, not its answer.

    One live run lost 8 of 40 steps to a service that was down, recovered correctly by
    subdividing the county, and then reached the analysis with nothing left to spend.
    """
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("service unavailable")),
    )
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
        for i in range(3)
    ] + [message(stop_reason="end_turn", content=[text_block("finally")])]

    client = FakeClient(responses)
    result = AgentRuntime(client=client, max_steps=3, recovery_steps=2).run(
        system="sys", prompt="go", tools=[failing]
    )

    # Without the allowance the third failure exhausts the budget and there is no fourth call.
    assert result.text == "finally"
    assert not result.hit_step_cap


def test_a_step_that_achieved_something_is_not_handed_back():
    """Otherwise a run extends itself indefinitely by pairing one failure with each success."""
    ok = ToolSpec(name="ok", description="Works.", input_schema=permissive_schema(),
                  handler=lambda tool_input: {"fine": True})
    bad = ToolSpec(
        name="bad", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("nope")),
    )
    mixed = [
        message(stop_reason="tool_use", content=[
            tool_use_block(f"a{i}", "ok", {}), tool_use_block(f"b{i}", "bad", {}),
        ])
        for i in range(4)
    ]
    client = FakeClient(mixed)
    result = AgentRuntime(client=client, max_steps=2, recovery_steps=5).run(
        system="sys", prompt="go", tools=[ok, bad]
    )

    assert result.hit_step_cap
    assert result.steps == 2, "a step that did something must not be refunded"


def test_the_allowance_is_bounded_so_a_failing_run_still_ends():
    """The bound is what stops an agent that is failing at everything from running forever."""
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("down")),
    )
    client = FakeClient([
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
        for i in range(50)
    ])
    result = AgentRuntime(client=client, max_steps=4, recovery_steps=3).run(
        system="sys", prompt="go", tools=[failing]
    )

    assert result.hit_step_cap
    assert result.steps <= 7, "max_steps plus the allowance is a hard ceiling"


def test_an_agent_hitting_one_wall_repeatedly_is_told_so_mid_run():
    """End to end through the loop: the note reaches the model, and the record keeps the
    original. A run that spends its budget rediscovering one broken endpoint is the failure
    this prevents."""
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("service unavailable")),
    )
    responses = [
        message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
        for i in range(4)
    ] + [message(stop_reason="end_turn", content=[text_block("giving up on that source")])]

    client = FakeClient(responses)
    result = AgentRuntime(client=client, max_steps=8, recovery_steps=4).run(
        system="sys", prompt="go", tools=[failing]
    )

    sent = "\n".join(str(call["messages"]) for call in client.messages.calls)
    assert "attempt 3" in sent, "the loop must tell the model it is repeating itself"
    assert "service unavailable" in sent, "the original error must still be there to act on"
    assert result.text == "giving up on that source"


def test_the_recorded_trail_keeps_the_error_the_tool_actually_produced():
    """The note is for the model. An audit reading the record needs what the tool said, not a
    copy with our commentary folded into it."""
    failing = ToolSpec(
        name="flaky", description="Fails.", input_schema=permissive_schema(),
        handler=lambda tool_input: (_ for _ in ()).throw(ToolError("service unavailable")),
    )
    client = FakeClient(
        [message(stop_reason="tool_use", content=[tool_use_block(f"t{i}", "flaky", {})])
         for i in range(4)]
        + [message(stop_reason="end_turn", content=[text_block("done")])]
    )
    result = AgentRuntime(client=client, max_steps=8, recovery_steps=4).run(
        system="sys", prompt="go", tools=[failing]
    )

    # By the fourth call the model has been told it is repeating itself; the record has not.
    sent = "\n".join(str(call["messages"]) for call in client.messages.calls)
    assert "attempt 3" in sent
    assert all(r.output == "service unavailable" for r in result.tool_calls), (
        "every recorded error must be exactly what the tool produced"
    )


def test_a_repair_that_comes_back_fenced_is_unwrapped_before_it_is_run():
    """`unfence` was applied to the run_code argument and not to the repair reply -- the one
    request that asks for bare source, and so the one most likely to come back wrapped. A fence
    reaching the compiler fails on line 1 and burns the remaining attempts on the wrapper."""
    fenced = "```python\nimport beacon_ws\nprint(1)\n```"
    runtime = AgentRuntime(
        client=FakeClient([message(stop_reason="end_turn", content=[text_block(fenced)])])
    )

    class Failed:
        stdout, stderr, timed_out = "", "NameError", False

    repaired = runtime.make_repair()("print(", Failed())

    assert repaired == "import beacon_ws\nprint(1)"
    compile(repaired, "<repaired>", "exec")     # the point: it is runnable
