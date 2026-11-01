"""The manual tool-use loop the analysis runs inside.

One agent owns the workflow: it picks its sources, writes the analysis, and decides what to do
next from what came back. What bounds it is the shape of the loop, not a decomposition of the
work into fixed steps.

**A small number of well-specified tools, not a large catalogue.** Measured tool-calling accuracy
decays with trajectory length -- a 7% gap against expert trajectories at two or three steps,
widening to 56% at eleven or more -- and the same measurements find that supplying gold
tool-*order* hints recovers only 1.08-4.40% of it. Ordering is not where runs are lost; selecting
the right tool and grounding its arguments is. So the surface here stays narrow and each tool
states what it needs precisely, rather than the work being taken away from the agent and handed
to a fixed sequence.

**The step cap is a hard cap, not a suggestion.** A loop that cannot make progress spends the
budget rediscovering the same wall, so the count is bounded and a run that reaches the cap says
so rather than reporting a partial answer as a finished one. Repeated failures are noticed and
named by :mod:`beacon.agent.recall` rather than left to recur silently.

This loop is written by hand rather than built on ``client.beta.messages.tool_runner``, so that a
repository a review committee re-runs never needs a beta SDK feature to reproduce a run. The
``client`` constructor parameter is what makes the loop testable without either a key or a
network call: inject anything exposing the same ``messages.stream(...)`` shape as
``anthropic.Anthropic``, and nothing in this module ever performs I/O.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, ClassVar

import anthropic

from beacon import config
from beacon.agent import checkpoint
from beacon.agent.recall import Recall
from beacon.agent.runlog import LiveTranscript, plain
from beacon.agent.tools import ToolError, ToolSpec, unfence
from beacon.manifest import Manifest

#: The only model this runtime is verified against. Never append a date suffix: the
#: undated alias is what stays valid as the model is updated.
#: Kept as a name so existing callers still import it, but the value now comes from one place
#: (:mod:`beacon.config`) rather than being decided here. The CLI defaulted to one model and the
#: chat UI to another, and only the UI honoured ``BEACON_MODEL``, so setting it changed half the
#: system.
DEFAULT_MODEL = config.DEFAULT_MODEL

#: Hard ceiling on loop iterations. Reaching it is always reported on the returned
#: :class:`AgentResult` (``hit_step_cap=True``) and, when a manifest is attached, written to
#: it -- never passed over silently, the same fail-closed reasoning as
#: ``Manifest.require_complete``.
#:
#: The ceiling bounds a runaway loop; it is not a target. A real request spends steps before the
#: analysis begins at all -- resolving the region, listing sources, reading two or three
#: handbooks, fetching, inspecting what arrived -- and a ceiling that stops the loop mid-analysis
#: reports a failure that is the ceiling's doing rather than the agent's. Measured against a live
#: county request, acquisition alone reached the previous ceiling of 12.
DEFAULT_MAX_STEPS = 24

#: This runtime always streams (see :meth:`AgentRuntime._send`), so the SDK's non-streaming
#: timeout guard never applies; 64000 gives a multi-step tool-calling turn room to think and
#: call tools without being wasteful, since ``max_tokens`` is a ceiling the model rarely
#: reaches in full, not a spend.
DEFAULT_MAX_TOKENS = 64_000


#: Models observed to reject adaptive thinking, filled in as the endpoint says so. Asking is
#: how a model gets on this list; nothing is assumed in advance. Keyed by the model string
#: exactly as it was sent, because that is the only name the endpoint agreed to.
_REJECTS_THINKING: set[str] = set()

#: Endpoints that refused ``cache_control`` on a system block or tool. Same treatment as
#: thinking: remember, strip, retry once. An endpoint that does not cache simply pays full
#: price for every turn, which is what happened before caching was requested at all.
_REJECTS_CACHE: set[str] = set()

def _known_not_to_stream() -> set[str]:
    """Models this deployment already knows cannot stream, from ``BEACON_NO_STREAM``.

    Discovery costs one opened stream per process, and a stream that is never terminated is not
    free at the other end: a gateway counts it against a parallel-request allowance until it
    times out, so a series of short runs against such a model can exhaust that allowance and
    the runs that follow fail with a 429 that has nothing to do with them. Naming the model here
    skips the discovery attempt, and with it the abandoned connection.

    Discovery still works when this is unset. This only lets an operator who has already paid
    for the answer avoid paying again.
    """
    raw = os.environ.get("BEACON_NO_STREAM", "")
    return {name.strip() for name in raw.split(",") if name.strip()}


#: Endpoints whose streaming translation does not work, discovered the same way as the other
#: two: by asking, and reading what came back. A gateway that fronts several model families
#: can serve one of them a stream that opens and is never filled, which is not an error the
#: transport reports. Recorded per model so the fallback is paid once, not every turn.
_REJECTS_STREAMING: set[str] = _known_not_to_stream()

#: How long the fallback allows one non-streamed response to take. The SDK refuses a
#: non-streamed request whose response it estimates could outlast the client timeout, and it
#: refuses before sending, so the default timeout is what makes a large ``max_tokens`` look
#: impossible rather than any limit at the endpoint. Raising the timeout for this one request
#: lifts the refusal, which is what lets a model on the list above keep the same output budget
#: as a model that streams. Equal budgets matter: a smaller one is a different condition, and
#: comparing runs across models is the whole reason for reaching a second model family at all.
_NON_STREAM_TIMEOUT_S = 900.0


def _usage_of(response: Any) -> dict[str, int]:
    """The token counts one response reports, as plain ints, or an empty dict if it has none.

    Read defensively: the SDK returns a model with attributes, a recorded transcript replays a
    dict, and a gateway may omit the cache fields. Missing counts are absent, not zero, so a
    reader can tell "not reported" from "reported nothing".
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    out: dict[str, int] = {}
    for name in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = int(value)
    return out


def _cacheable(system: Any, api_tools: list[dict[str, Any]]) -> tuple[Any, list[dict[str, Any]]]:
    """Mark the system prompt and the tool list as a cache prefix.

    Every turn resends both in full, and in a run of thirty-odd turns they are most of what
    is sent. Marking the system block and the last tool -- the prefix up to a marked block is
    what the API caches -- lets each turn after the first read them at the cached rate. The
    request is otherwise identical, so nothing about the answer changes.
    """
    marker = {"type": "ephemeral"}
    if isinstance(system, str):
        system_out: Any = [{"type": "text", "text": system, "cache_control": marker}]
    elif isinstance(system, list) and system and isinstance(system[-1], dict):
        system_out = [*system[:-1], {**system[-1], "cache_control": marker}]
    else:
        system_out = system
    tools_out = list(api_tools)
    if tools_out and isinstance(tools_out[-1], dict):
        tools_out[-1] = {**tools_out[-1], "cache_control": marker}
    return system_out, tools_out


def _mark_last_message(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the end of the conversation so far as a cache prefix too.

    The system prompt and the tools are a fixed prefix; the conversation is a growing one, and
    by the twentieth turn it is most of what each request sends. The API caches up to the
    marked block and looks back from there for a prefix it already holds, so marking the last
    block of the last message each turn lets every turn read the previous turn's whole
    conversation at the cached rate. The first live run through the gateway read a quarter of
    its input from cache with only the fixed prefix marked; the rest was the conversation,
    resent in full forty-five times.

    Returns a shallow copy; the caller's list, which is the run's own record, is not touched.
    """
    if not messages:
        return messages
    marker = {"type": "ephemeral"}
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str):
        marked_content: Any = [{"type": "text", "text": content, "cache_control": marker}]
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        marked_content = [*content[:-1], {**content[-1], "cache_control": marker}]
    else:
        return messages
    return [*messages[:-1], {**last, "content": marked_content}]


#: Fragments that identify a 400 as being about these parameters rather than about anything
#: else in the request. Matched case-insensitively against the endpoint's own message.
_THINKING_COMPLAINTS = ("thinking", "output_config", "effort")


def _model_extras(model: str, effort: str) -> dict[str, object]:
    """Request parameters to try, unless this model has already refused them.

    Adaptive thinking is what makes multi-step work -- read a handbook, compute a distance,
    check the result -- come out as computation rather than as plausible prose about
    computation, so losing it silently is expensive in exactly the way that is hardest to see
    in the output.

    An earlier version kept an allowlist of model prefixes. That cannot work through a
    gateway, which publishes its own names: UF Navigator calls a model ``claude-4.5-sonnet``,
    which matches no prefix written in the vendor's word order, so every run through it lost
    thinking without one line anywhere saying so. Any allowlist has this failure mode, because
    the set of names is not ours to enumerate.

    So the policy is inverted. Ask for the parameters, and let the endpoint be the authority
    on whether it takes them -- it is the only party that actually knows. :meth:`_send`
    records a refusal here and retries without them, which costs one round trip, once, per
    model. The reverse mistake -- assuming refusal -- costs the thinking on every request and
    reports nothing.
    """
    if model in _REJECTS_THINKING:
        return {}
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}


def _is_truncated_stream(response: Any) -> bool:
    """Whether this accumulated message is the shape a stream leaves when it never finished.

    A completed message always carries a ``stop_reason``; the field is populated from the
    ``message_delta`` event, which is also what carries the token counts. A response with no
    ``stop_reason`` at all therefore did not merely come back empty, it came back from a stream
    that stopped before its terminal events, and the accumulated content is whatever had
    arrived by then. Observed through the gateway as ``message_start`` and
    ``content_block_start`` and then nothing: no deltas, no ``message_stop``, no usage, and no
    exception anywhere in the transport.

    Checked rather than assumed because the failure is silent. Without this the run reports
    that the model declined to act, which is a claim about the model, from evidence that is
    only about the connection.
    """
    if getattr(response, "stop_reason", None) is not None:
        return False
    text = "".join(
        getattr(block, "text", "") for block in (getattr(response, "content", None) or [])
    )
    return not text.strip() and not any(
        getattr(block, "type", None) == "tool_use"
        for block in (getattr(response, "content", None) or [])
    )


def _is_thinking_refusal(exc: Exception) -> bool:
    """Whether this 400 is the endpoint declining the thinking parameters specifically.

    A 400 naming something else -- a malformed tool schema, an over-long request -- is a real
    error and must surface as one. Retrying those without thinking would swallow the message
    that says what is actually wrong, which is the failure this system keeps meeting from the
    other side.
    """
    message = str(exc).lower()
    return any(fragment in message for fragment in _THINKING_COMPLAINTS)


class AgentRuntimeError(Exception):
    """The model could not be reached, or the request itself failed at the transport level.

    Raised out of :meth:`AgentRuntime.run` rather than folded into :class:`AgentResult`: a
    run that never got a response has produced no decision at all for an audit to read,
    which is a different kind of failure from a tool call that ran and failed (that is a
    normal, recorded event -- see :class:`ToolCallRecord` -- and the loop continues past it).
    """


@dataclass
class ToolCallRecord:
    """One executed tool call and what came back, kept for the audit trail.

    Recorded whether or not the call succeeded: ``is_error`` and ``output`` together are
    what let a reader distinguish a tool that was never tried from one that was tried and
    failed, mirroring how a failed :class:`~beacon.manifest.Fetch` stays in
    ``Manifest.fetches`` rather than being discarded.
    """

    tool_use_id: str
    name: str
    input: dict[str, Any]
    output: Any
    is_error: bool
    #: What the tool had done when a check after it refused the call, if anything: the code
    #: ran and its result stands, and only the gate's objection went back to the model.
    ran: Any = None


@dataclass
class AgentResult:
    """Everything a caller needs from one :meth:`AgentRuntime.run` call.

    Carrying the full message history, not just the final text, is deliberate: a caller that
    reads only ``text`` cannot reconstruct which tools ran, what they returned, or why the
    loop ended where it did, and that reconstruction is exactly what an audit needs later.
    """

    text: str
    messages: list[dict[str, Any]]
    steps: int
    hit_step_cap: bool
    refused: bool
    refusal_category: str | None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    #: A person asked for the run to stop and the loop honoured it between steps. Distinct
    #: from ``hit_step_cap``: the budget was not spent, the answer was abandoned.
    stopped: bool = False
    #: Token counts per model call, in order, including repair calls. What a run cost is
    #: otherwise invisible: the endpoint reports it on every response and nothing kept it. An
    #: empty entry is a call whose response reported no usage, which is unknown, not free.
    usage: list[dict[str, int]] = field(default_factory=list)
    #: Set when a harness hook ended the run at a scripted point (``question`` or ``code``),
    #: before that turn's tools ran. ``stopped`` is true too; this says it was on purpose.
    stopped_at: str | None = None


@dataclass
class TurnPoint:
    """An assistant turn a harness may look at before any of its tools run.

    ``kind`` is ``question`` when the turn calls a question tool, and ``code`` when it calls a
    code tool before anything has been asked. ``messages`` is the run's own list, ending with
    this turn: a hook that keeps it copies it, because the loop keeps appending to it.
    """

    kind: str
    blocks: list[Any]
    messages: list[dict[str, Any]]
    steps_used: int
    spent_on_failure: int
    granted: int
    tool_calls: list[ToolCallRecord]
    usage: list[dict[str, int]]
    recall: Recall
    prompt: str
    model: str
    system_md5: str
    tools_md5: str


@dataclass(frozen=True)
class Stop:
    """What a point hook returns to end the run at the point, before the turn's tools run.

    The loop reads ``action``, not the class: a module reloaded in a long-lived process (the
    suite does it to read an environment variable) leaves hooks holding the class it had before.
    """

    action: ClassVar[str] = "stop"


@dataclass(frozen=True)
class Inject:
    """What a point hook returns at a ``code`` point: hold the turn, and say this first.

    The cell is not run. The model is told it has not run and is given ``text`` as a message from
    the person it works for, in the same user turn, and goes on from there.
    """

    action: ClassVar[str] = "inject"
    text: str


@dataclass
class RunControl:
    """The hooks a harness puts on the loop. Each is off unless it is set.

    A run given none is the run it always was. The scripted point is the first assistant turn that
    calls a tool in ``question_tools`` or, with ``code_point`` set and nothing asked yet, one in
    ``code_tools``; ``on_point`` is told of it before any tool in that turn runs, and may stop the
    run there or, at a ``code`` point, hold the cell and inject a statement.

    ``save_state`` and ``restore_state`` carry what the loop cannot see (what the agent has
    declared and asked, what a person answered) in every checkpoint and back out of one.
    """

    question_tools: frozenset[str] = frozenset()
    code_tools: frozenset[str] = frozenset({"run_code"})
    code_point: bool = False
    on_point: Callable[[TurnPoint], Stop | Inject | None] | None = None
    save_state: Callable[[], dict[str, Any]] | None = None
    restore_state: Callable[[dict[str, Any]], None] | None = None


#: What a held cell's result says. The statement itself follows it in the same user turn.
HELD_CELL = (
    "Not run yet. Before this runs, the person you are working for has sent you a message, "
    "which follows. Read it, then send the cell again, changed if the message changes what it "
    "should do."
)


class AgentRuntime:
    """Runs one bounded tool-calling loop against Claude, from a prompt to a final turn.

    Constructing an :class:`AgentRuntime` never performs I/O and never requires credentials
    -- only calling :meth:`run` does, and only when no ``client`` was injected. That is what
    makes the whole class constructible and, given a fake ``client``, fully runnable in a
    test with no API key and no network.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        recovery_steps: int | None = None,
        effort: str = "high",
        sandbox: Any = None,
        manifest: Manifest | None = None,
        client: Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        on_tool_call: Callable[[Any], None] | None = None,
        on_say: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        state_dir: Any = None,
        transcript_path: Any = None,
    ) -> None:
        """Configure a runtime. ``max_steps`` is a hard cap, not a suggestion: it is
        validated eagerly, not on first use, because a bound that cannot be honoured as
        configured should fail at construction, not partway through a run that has
        already made tool calls.

        ``base_url`` points this runtime at an Anthropic-compatible endpoint other than the
        first-party API -- an institutional gateway, for instance, which is how a lab with a
        shared account reaches the same models without every project holding its own key. It
        falls back to ``ANTHROPIC_BASE_URL`` so the choice can be made by environment rather
        than in code. The model name is whatever that endpoint publishes, which for a gateway
        is usually its own alias rather than an Anthropic model id; nothing here rewrites it.
        """
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}")
        # Resolved per runtime, not at import: a default argument is bound when the module
        # loads, so a BEACON_MODEL set after that -- by a .env read at startup, say -- would
        # never be seen.
        self.model = model or config.model()
        self.max_steps = max_steps
        self.effort = effort
        self.sandbox = sandbox
        self.manifest = manifest
        self.max_tokens = max_tokens
        self.on_tool_call = on_tool_call
        self.on_say = on_say
        # Checked between steps. This loop is synchronous and usually driven from a worker
        # thread, and a Python thread cannot be cancelled from outside: cancelling the task
        # that awaits it makes the client say the run stopped while the loop keeps calling the
        # model and running code. Asking is the only way to actually stop it.
        self.should_stop = should_stop
        #: Where to save the loop's state after each step, and where to look for one to resume.
        #: ``None`` disables both, which is what every test and every short run wants.
        self.state_dir = state_dir
        #: Where to keep the transcript as the run goes (one JSON line per event, flushed as it is
        #: written, nothing clipped). ``None`` keeps none; see :class:`~beacon.agent.runlog.LiveTranscript`.
        self.transcript_path = transcript_path
        #: How many wholly-failed steps may be handed back. Half the budget by default: enough
        #: to survive a service being down through several retries, not enough for a run that
        #: is failing at everything to keep going indefinitely.
        self.recovery_steps = max_steps // 2 if recovery_steps is None else recovery_steps
        self.base_url = base_url or config.base_url()
        self._api_key = api_key or config.api_key()
        self._client = client

    @property
    def client(self) -> Any:
        """The Anthropic client this runtime calls.

        Constructed lazily, on first use, so a runtime built with ``client=None`` and never
        run (for instance, one held only to call :meth:`make_repair` against an injected
        fake) never requires credentials. A test that always injects ``client=`` at
        construction time never reaches this property at all.
        """
        if self._client is None:
            kwargs: dict[str, Any] = {}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            if self._api_key:
                kwargs["api_key"] = self._api_key
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _done(self) -> None:
        """Drop the checkpoint: the loop returned, so there is nothing left to resume into.

        Called when the loop answered or was refused, and on none of the exception paths. A
        process that raises still has its state on disk, and so does one that stopped or hit
        its step cap, since those are the runs worth continuing; one that answered does not
        need it, and a stale checkpoint would let a later run with the same prompt resume into
        a finished conversation.
        """
        if self.state_dir is not None:
            checkpoint.clear(self.state_dir)

    def run(
        self,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        *,
        before_end: Callable[[], str | None] | None = None,
        control: RunControl | None = None,
    ) -> AgentResult:
        """Run the loop from a fresh user turn to a terminal turn, a refusal, or the cap.

        ``before_end`` is asked, on each terminal turn, whether the loop may end there. A message
        it returns goes to the model as a user turn and the loop continues, with one step added
        to the cap so the turn is had even when the budget is spent; ``None`` lets the loop end.
        It decides itself how often it speaks.

        ``control`` carries a harness's hooks (:class:`RunControl`); without it the loop is as it
        always was. With a ``transcript_path`` the run's events are written as they happen.

        A terminal turn is any ``stop_reason`` other than ``tool_use`` (which triggers
        another iteration after executing the calls) and ``refusal`` (which returns
        immediately -- see below): ``end_turn``, ``max_tokens``, ``stop_sequence``, or
        anything a future SDK adds that this runtime does not special-case. All of those
        carry real assistant content worth returning, so they are treated alike rather than
        requiring an exhaustive list that would silently go stale.

        A ``refusal`` is checked, and handled, before anything else touches the response:
        ``stop_details`` (which carries the refusal category) is populated only for this
        ``stop_reason`` and is ``None`` otherwise, so it is read only inside this branch, and
        ``content`` is never passed to text extraction for a refused turn -- a refusal is not
        a normal answer with less content, it is a different kind of response.
        """
        sink = LiveTranscript(self.transcript_path) if self.transcript_path else None
        try:
            result = self._run(system, prompt, tools, before_end, control, sink)
            if sink is not None:
                sink.write({
                    "event": "run_end", "steps": result.steps, "stopped": result.stopped,
                    "stopped_at": result.stopped_at, "hit_step_cap": result.hit_step_cap,
                    "refused": result.refused,
                })
        except BaseException as exc:
            if sink is not None:
                sink.write({"event": "run_error", "error": f"{type(exc).__name__}: {exc}"[:2000]})
            raise
        finally:
            if sink is not None:
                sink.close()
        return result

    def _run(
        self,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        before_end: Callable[[], str | None] | None,
        control: RunControl | None,
        sink: LiveTranscript | None,
    ) -> AgentResult:
        tool_by_name = {tool.name: tool for tool in tools}
        api_tools = [_to_api_tool(tool) for tool in tools]
        recall = Recall()
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tool_calls: list[ToolCallRecord] = []
        steps_used = 0
        self._usage: list[dict[str, int]] = []
        # Steps that bought nothing: every tool call in them failed. A run that meets a flaky
        # service spends its budget on retries and arrives at the analysis with nothing left --
        # one live run lost 8 of 40 steps to a service that was down, recovered correctly by
        # subdividing the county, and then had no room to finish. Those steps are handed back,
        # up to a bound, so a transient outage costs time rather than the answer. The bound is
        # what stops an agent that is simply failing from running forever.
        spent_on_failure = 0
        #: Steps added for turns ``before_end`` asked for.
        granted = 0
        #: Whether the scripted point has been passed, so only the first turn is one.
        point_done = False
        #: The turn a checkpoint was taken at, whose tools this run is to carry out first.
        pending: dict[str, Any] | None = None
        system_md5, tools_md5 = _md5(system), _md5(api_tools)

        def emit(event: str, **fields: Any) -> None:
            if sink is not None:
                sink.write({"event": event, "step": steps_used, **fields})

        resumed_steps = None
        if self.state_dir is not None:
            resumed = checkpoint.load(self.state_dir, prompt=prompt, model=self.model)
            if resumed is not None:
                # The layers this run fetched are still on disk, so what is being restored is
                # the conversation about them. Steps already spent count against the cap: a
                # resumed run gets the rest of the budget, not a fresh one.
                messages = resumed.messages
                steps_used = resumed_steps = resumed.steps
                if resumed.records is not None:
                    tool_calls = [_record_from_dict(entry) for entry in resumed.records]
                counters = resumed.counters or {}
                spent_on_failure = int(counters.get("spent_on_failure") or 0)
                granted = int(counters.get("granted") or 0)
                point_done = bool(counters.get("point_done"))
                if resumed.recall:
                    recall.restore(resumed.recall)
                if control is not None and control.restore_state and resumed.analyst is not None:
                    control.restore_state(resumed.analyst)
                if self.manifest is not None and resumed.manifest:
                    checkpoint.restore_manifest(self.manifest, resumed.manifest)
                if self.manifest is not None:
                    self.manifest.note(
                        f"runtime: resumed after {resumed.steps} step(s) and "
                        f"{resumed.tool_calls_before} tool call(s) from a previous process"
                    )
                pending = resumed.pending
                if pending is not None:
                    # The prefix must be what this run would have sent itself: the same system
                    # prompt and the same tools. A different belt (an ask tool added, a prompt
                    # changed) makes the two members of a pair differ before the answer.
                    if pending.get("system_md5") != system_md5 or pending.get("tools_md5") != tools_md5:
                        raise AgentRuntimeError(
                            "the checkpoint was taken under a different system prompt or tool "
                            "list than this run has, so its prefix is not this run's prefix"
                        )
                    point_done = True
                    if self.manifest is not None:
                        self.manifest.note(
                            f"runtime: continued from a fork point ({pending.get('kind')}); "
                            "the turn's tools had not run"
                        )
        emit(
            "run_start", prompt=prompt, model=self.model, system_md5=system_md5,
            tools_md5=tools_md5, resumed_at_step=resumed_steps,
            pending=None if pending is None else pending.get("kind"),
        )

        def execute_turn(blocks: list[Any]) -> None:
            """Carry out one assistant turn's tool calls and answer them in one user message."""
            nonlocal spent_on_failure
            results = []
            failures_this_step = 0
            for block in blocks:
                record = _execute_tool(block, tool_by_name)
                tool_calls.append(record)
                # The note goes to the model, not into the record. An audit reading the
                # trail afterwards needs what the tool actually said; folding our own
                # commentary into it would make the record a paraphrase.
                shown = (
                    recall.note(record.name, str(record.output))
                    if record.is_error
                    else record.output
                )
                failures_this_step += bool(record.is_error)
                emit(
                    "tool_call", name=record.name, tool_use_id=record.tool_use_id,
                    input=record.input, output=record.output, is_error=record.is_error,
                    ran=record.ran,
                )
                if self.on_tool_call is not None:
                    # Progress is only observable from inside this loop: a caller holding
                    # the AgentResult sees the whole trace at once, after the run is over,
                    # which is no use to anyone watching a run that takes minutes or
                    # deciding whether to stop one that has gone wrong. Failures here are
                    # swallowed deliberately -- an observer is for watching the run, and
                    # letting a broken progress display abort a working analysis would make
                    # the watching more dangerous than not watching.
                    try:
                        self.on_tool_call(record)
                    except Exception:  # noqa: BLE001 -- see above
                        pass
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": record.tool_use_id,
                        "content": _stringify(shown),
                        "is_error": record.is_error,
                    }
                )
            # Every result from one assistant turn goes back in a single user message.
            # Splitting them across separate messages is what silently trains a model
            # out of making parallel tool calls.
            # Handed back only when the step achieved nothing at all. A step that fetched
            # two sources and failed on a third made progress and is not refunded, or a run
            # could extend itself indefinitely by pairing one failure with each success.
            if blocks and failures_this_step == len(blocks):
                spent_on_failure += 1
            messages.append({"role": "user", "content": results})
            emit("user", content=results)

        def hold_turn(blocks: list[Any], text: str) -> None:
            """Do not run this turn's tools; say so, and put ``text`` before the model.

            Every call in the turn is answered, as the API requires, and the statement follows
            the results in the same user turn. Nothing ran, so no tool call is recorded.
            """
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": getattr(block, "id", ""),
                    "content": HELD_CELL,
                    "is_error": False,
                }
                for block in blocks
            ]
            messages.append({"role": "user", "content": [*results, {"type": "text", "text": text}]})
            emit("injected", text=text, held=[getattr(b, "name", "") for b in blocks])
            if self.manifest is not None:
                self.manifest.note(
                    "runtime: a statement was put to the agent before its first cell ran; the "
                    "cell was held, not run"
                )

        if pending is not None:
            blocks = _tool_blocks(messages[-1])
            if pending.get("kind") == "code":
                statement = str(pending.get("statement") or "")
                if not statement:
                    raise AgentRuntimeError("a fork point at a cell needs a statement to inject")
                hold_turn(blocks, statement)
            else:
                execute_turn(blocks)

        while steps_used < self.max_steps + min(spent_on_failure, self.recovery_steps) + granted:
            if self.should_stop is not None and self.should_stop():
                # The checkpoint stays: a stopped run is one somebody may want to continue.
                return self._result(
                    text="", messages=messages, steps=steps_used, hit_step_cap=False,
                    refused=False, refusal_category=None, tool_calls=tool_calls, stopped=True,
                )
            steps_used += 1
            # Before the call, not after: the state that survives is the last complete exchange,
            # and a process that dies during a model call should not lose the step before it.
            if self.state_dir is not None:
                checkpoint.save(
                    self.state_dir, prompt=prompt, model=self.model, messages=messages,
                    steps=steps_used - 1, tool_calls=len(tool_calls), manifest=self.manifest,
                    analyst=_state_of(control), records=[_record_dict(r) for r in tool_calls],
                    counters={
                        "spent_on_failure": spent_on_failure, "granted": granted,
                        "point_done": point_done,
                    },
                    recall=recall.to_dict(),
                )
            response = self._send(system=system, messages=messages, api_tools=api_tools)

            if response.stop_reason == "refusal":
                stop_details = getattr(response, "stop_details", None)
                category = (
                    getattr(stop_details, "category", None) if stop_details is not None else None
                )
                if self.manifest is not None:
                    self.manifest.note(f"agent runtime: refused (category={category!r})")
                emit("assistant", stop_reason="refusal", category=category,
                     usage=(self._usage or [{}])[-1])
                self._done()
                return self._result(
                    text="",
                    messages=messages,
                    steps=steps_used,
                    hit_step_cap=False,
                    refused=True,
                    refusal_category=category,
                    tool_calls=tool_calls,
                )

            messages.append({"role": "assistant", "content": response.content})
            emit("assistant", stop_reason=response.stop_reason, content=response.content,
                 usage=(self._usage or [{}])[-1])

            if self.on_say is not None:
                # What the model says between tool calls is the only part of a run written in
                # its own voice. Discarding it and narrating from a table of tool names turns a
                # person watching an analyst work into a person reading a log, which is a
                # different and much worse experience of the same run.
                said = _extract_text(response.content).strip()
                if said:
                    try:
                        self.on_say(said)
                    except Exception:  # noqa: BLE001 -- a broken display must not stop a run
                        pass

            if response.stop_reason == "pause_turn":
                # A server-side tool paused mid-turn; there is nothing client-side to
                # execute, so resend as-is and let the model continue from where it stopped.
                continue

            if response.stop_reason == "tool_use":
                tool_use_blocks = [
                    block
                    for block in response.content
                    if getattr(block, "type", None) == "tool_use"
                ]
                if control is not None and not point_done:
                    names = {getattr(block, "name", "") for block in tool_use_blocks}
                    kind = None
                    if names & control.question_tools:
                        kind = "question"
                    elif control.code_point and names & control.code_tools:
                        kind = "code"
                    if kind is not None:
                        point_done = True
                        action = None
                        if control.on_point is not None:
                            action = control.on_point(
                                TurnPoint(
                                    kind=kind, blocks=tool_use_blocks, messages=messages,
                                    steps_used=steps_used, spent_on_failure=spent_on_failure,
                                    granted=granted, tool_calls=tool_calls, usage=self._usage,
                                    recall=recall, prompt=prompt, model=self.model,
                                    system_md5=system_md5, tools_md5=tools_md5,
                                )
                            )
                        if getattr(action, "action", None) == "stop":
                            emit("point", kind=kind, action="stop")
                            return self._result(
                                text="", messages=messages, steps=steps_used,
                                hit_step_cap=False, refused=False, refusal_category=None,
                                tool_calls=tool_calls, stopped=True, stopped_at=kind,
                            )
                        if getattr(action, "action", None) == "inject":
                            if kind != "code":
                                raise AgentRuntimeError(
                                    "a statement can be injected before a cell, not before a "
                                    "question: the question's own answer is where it goes"
                                )
                            emit("point", kind=kind, action="inject")
                            hold_turn(tool_use_blocks, action.text)
                            continue
                        emit("point", kind=kind, action="go")
                execute_turn(tool_use_blocks)
                continue

            # end_turn, max_tokens, stop_sequence, or anything else this runtime does not
            # special-case: a real answer exists, so this is where the loop ends, unless the
            # caller has something the model must hear first.
            reminder = before_end() if before_end is not None else None
            if reminder:
                messages.append({"role": "user", "content": reminder})
                emit("user", content=reminder)
                granted += 1
                continue
            if response.stop_reason == "max_tokens" and self.manifest is not None:
                self.manifest.note("agent runtime: response truncated at max_tokens")
            self._done()
            return self._result(
                text=_extract_text(response.content),
                messages=messages,
                steps=steps_used,
                hit_step_cap=False,
                refused=False,
                refusal_category=None,
                tool_calls=tool_calls,
            )

        if self.manifest is not None:
            refunded = min(spent_on_failure, self.recovery_steps)
            self.manifest.note(
                f"agent runtime: reached the step cap ({self.max_steps}"
                + (
                    f" plus {refunded} returned for step(s) where every tool call failed"
                    if refunded
                    else ""
                )
                + ") before a final turn"
            )
        # The checkpoint stays on disk here on purpose. A run that ran out of steps is the one
        # worth continuing: the same directory with a higher cap resumes it, with every answer a
        # person gave and every layer it fetched, and pays only for the steps it has not taken.
        return self._result(
            text=_last_assistant_text(messages),
            messages=messages,
            steps=steps_used,
            hit_step_cap=True,
            refused=False,
            refusal_category=None,
            tool_calls=tool_calls,
        )

    def make_repair(self, *, system: str | None = None) -> Callable[[str, Any], str]:
        """Build a ``run_with_repair`` callback that asks this runtime's model to fix code.

        Returns a plain ``(code, result) -> str`` function so it composes with
        ``beacon.agent.tools.make_run_code_tool`` without that module ever importing this
        one -- the tool surface stays ignorant of how repair is implemented, only that it is
        a callable with this shape. Issues a single, non-agentic request with no tools rather
        than another full loop: fixing one function from its own error output is not itself a
        multi-step task, and giving it a tool loop would spend steps for no benefit.
        """
        repair_system = system or (
            "You repair failing Python scripts. You will be given the source that was run "
            "and the stdout/stderr it produced. Reply with the complete corrected source "
            "only -- no prose, no markdown code fences, nothing but Python."
        )

        def repair(code: str, result: Any) -> str:
            request = (
                "This script failed.\n\nSource:\n"
                f"{code}\n\nstdout:\n{result.stdout}\n\nstderr:\n{result.stderr}\n\n"
                f"timed_out: {result.timed_out}\n\n"
                "Return the complete corrected source only."
            )
            response = self._send(
                system=repair_system,
                messages=[{"role": "user", "content": request}],
                api_tools=[],
            )
            # Unfenced, like any other code the model hands over. The instruction above says
            # no fences, and `unfence` exists because models emit them anyway -- it was applied
            # to the run_code argument and not here, which is the one request that asks for bare
            # source and so the one most likely to come back wrapped. A fence reaching the
            # compiler fails on line 1 and spends the remaining repair attempts on the wrapper.
            return unfence(_extract_text(response.content))

        return repair

    def _result(self, **fields: Any) -> AgentResult:
        """An :class:`AgentResult` carrying every model call's token counts from this run."""
        return AgentResult(usage=list(getattr(self, "_usage", [])), **fields)

    def _send(
        self, *, system: str, messages: list[dict[str, Any]], api_tools: list[dict[str, Any]]
    ) -> Any:
        """Issue one request and return the accumulated final message.

        Always streams (``client.messages.stream(...)`` plus ``get_final_message()``)
        instead of a plain ``create()`` call: at ``DEFAULT_MAX_TOKENS`` a non-streaming
        request risks the SDK's own timeout guard for large outputs, and streaming removes
        that ceiling entirely. Exceptions are caught most-specific-first and re-raised as a
        single :class:`AgentRuntimeError`, so a caller has one exception type to catch
        regardless of which SDK failure occurred, while the original stays attached as
        ``__cause__`` for anyone who needs the detail.
        """
        def build() -> dict[str, Any]:
            sys_block, tool_list = (
                (system, api_tools) if self.model in _REJECTS_CACHE
                else _cacheable(system, api_tools)
            )
            kwargs: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": sys_block,
                **_model_extras(self.model, self.effort),
                "messages": (
                    messages if self.model in _REJECTS_CACHE else _mark_last_message(messages)
                ),
            }
            if tool_list:
                kwargs["tools"] = tool_list
            return kwargs

        def send_once() -> Any:
            if self.model in _REJECTS_STREAMING:
                response = self._send_unstreamed(build())
            else:
                with self.client.messages.stream(**build()) as stream:
                    response = stream.get_final_message()
                # A stream that stopped before its terminal events has told us nothing about
                # what the model would have done. Record the endpoint, and ask the same
                # question again over a transport it answers on.
                if _is_truncated_stream(response):
                    _REJECTS_STREAMING.add(self.model)
                    response = self._send_unstreamed(build())
            # One entry per call, empty when the response reported no usage, so a call that
            # cost something unknown is still counted rather than missing from the record.
            getattr(self, "_usage", []).append(_usage_of(response))
            return response

        kwargs = build()
        try:
            try:
                return send_once()
            except anthropic.BadRequestError as exc:
                # The endpoint declining a parameter is not a failed run, it is this endpoint
                # telling us what it accepts. Record it so the rest of the session stops
                # asking, and send the same request again without it. Any other 400 falls
                # through to be reported as itself.
                message = str(exc).lower()
                if "cache" in message and self.model not in _REJECTS_CACHE:
                    _REJECTS_CACHE.add(self.model)
                    return send_once()
                if "thinking" not in kwargs or not _is_thinking_refusal(exc):
                    raise
                _REJECTS_THINKING.add(self.model)
                return send_once()
        except anthropic.NotFoundError as exc:
            raise AgentRuntimeError(f"model {self.model!r} or endpoint not found: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise AgentRuntimeError(
                f"rate limited and the SDK's own retries were exhausted: {exc}"
            ) from exc
        except anthropic.APIStatusError as exc:
            raise AgentRuntimeError(
                f"API request failed (status {exc.status_code}): {exc}"
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise AgentRuntimeError(f"could not reach the API: {exc}") from exc

    def _send_unstreamed(self, kwargs: dict[str, Any]) -> Any:
        """Issue the same request without streaming, for an endpoint that cannot stream.

        ``max_tokens`` is passed through untouched. The only thing this changes is the client
        timeout, which is what the SDK's refusal is actually about: it will not send a
        non-streamed request whose response it estimates could outlast that timeout. Lifting the
        timeout for this request keeps the output budget identical to the streamed path, so a
        model reached through the fallback is not quietly given less room to write than its
        peers.
        """
        return self.client.with_options(timeout=_NON_STREAM_TIMEOUT_S).messages.create(**kwargs)


def _md5(value: Any) -> str:
    """A short, stable hash of a system prompt or a tool list, as it would be sent."""
    text = value if isinstance(value, str) else json.dumps(plain(value), sort_keys=True, default=str)
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _state_of(control: RunControl | None) -> dict[str, Any] | None:
    """What the harness wants kept beside the conversation, or ``None``. Never raises."""
    if control is None or control.save_state is None:
        return None
    try:
        return control.save_state()
    except Exception:  # noqa: BLE001 -- a checkpoint must not be able to end the run
        return None


def _record_dict(record: ToolCallRecord) -> dict[str, Any]:
    """A tool call as plain data, for a checkpoint. What the tool returned may be anything."""
    return {
        "tool_use_id": record.tool_use_id, "name": record.name, "input": record.input,
        "output": record.output, "is_error": record.is_error, "ran": record.ran,
    }


def _record_from_dict(entry: dict[str, Any]) -> ToolCallRecord:
    return ToolCallRecord(
        tool_use_id=str(entry.get("tool_use_id") or ""),
        name=str(entry.get("name") or ""),
        input=entry.get("input") if isinstance(entry.get("input"), dict) else {},
        output=entry.get("output"),
        is_error=bool(entry.get("is_error")),
        ran=entry.get("ran"),
    )


def _tool_blocks(message: dict[str, Any]) -> list[Any]:
    """The tool calls in a saved assistant turn, as the objects :func:`_execute_tool` reads."""
    content = message.get("content")
    return [
        SimpleNamespace(**block)
        for block in (content if isinstance(content, list) else [])
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]


def _to_api_tool(tool: ToolSpec) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}


def _parse_tool_input(raw: Any) -> dict[str, Any]:
    """Parse one tool call's input the way this model family's API facts require.

    ``anthropic``'s accumulated final message normally hands back an already-parsed dict,
    but this model family's JSON string escaping is documented to vary, and any code path
    that sees the raw accumulated string (for instance, a client that surfaces
    ``input_json_delta`` fragments without the SDK's own accumulation) must not reconstruct
    that JSON by hand. So a string is always run through ``json.loads`` here, never matched
    or sliced, and a dict is passed through unchanged.
    """
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    raise ToolError(f"tool_use.input had an unexpected type: {type(raw).__name__}")


def _execute_tool(block: Any, tool_by_name: dict[str, ToolSpec]) -> ToolCallRecord:
    """Dispatch one ``tool_use`` block to its handler.

    Never lets the handler's failure escape as a raised exception -- a tool call that fails
    is a normal, recorded event the loop continues past, the same reasoning
    ``run_with_repair`` uses in ``beacon.sandbox.core`` for a sandboxed run that fails. Both
    :class:`ToolError` (a problem the model caused) and any other exception (a bug, or an
    infrastructure problem in the tool itself) are caught alike: either way, the model needs
    to see that the call failed, not have the whole loop crash out from under it.
    """
    tool_use_id = getattr(block, "id", "")
    name = getattr(block, "name", "")
    raw_input = getattr(block, "input", {})
    try:
        parsed_input = _parse_tool_input(raw_input)
        spec = tool_by_name.get(name)
        if spec is None:
            known = ", ".join(sorted(tool_by_name)) or "none"
            raise ToolError(f"no such tool {name!r}; available tools: {known}")
        output = spec.handler(parsed_input)
    except Exception as exc:  # noqa: BLE001 - a handler's failure must not crash the loop
        fallback_input = raw_input if isinstance(raw_input, dict) else {"raw": raw_input}
        return ToolCallRecord(
            tool_use_id=tool_use_id,
            name=name,
            input=fallback_input,
            output=str(exc),
            is_error=True,
            ran=getattr(exc, "ran", None),
        )
    return ToolCallRecord(
        tool_use_id=tool_use_id, name=name, input=parsed_input, output=output, is_error=False
    )


def _stringify(value: Any) -> str:
    """Render a handler's return value as ``tool_result`` content, which the API expects as
    text. A handler that already returns a string (an error message, typically) is passed
    through unchanged rather than re-encoded, so it reads to the model as plain text, not as
    a quoted JSON string."""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def _extract_text(content: Any) -> str:
    """Join every text block in a content list, ignoring thinking and tool-use blocks."""
    texts = [
        getattr(block, "text", "") for block in content if getattr(block, "type", None) == "text"
    ]
    return "\n".join(text for text in texts if text)


def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
    """The text of the most recent assistant turn, or "" if none exists.

    Used only when the step cap is hit: the last message in ``messages`` at that point may
    be a user message carrying tool results rather than an assistant turn, so this scans
    backward instead of assuming ``messages[-1]`` is the one to read.
    """
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return _extract_text(message.get("content", []))
    return ""
