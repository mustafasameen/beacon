"""A Chainlit view of the agent, for a planner who wants to keep talking to it.

One transcript, never cleared, that keeps growing: a greeting, the agent narrating and acting
while it works, an inline question or two if the request genuinely needs a person, a report
written in the agent's own voice once verification has run, and then -- this is the point -- the
same agent, the same workspace, the same tool belt, still there to answer whatever comes next.
"Why is that tract so high" or "what if we dropped the unpopulated ones" gets answered by writing
and running code against the data that is already staged, not by a canned response.

That last property is what selects Chainlit here. A framework whose script reruns top to bottom
on every interaction has nowhere obvious to keep a live agent sitting between reruns; Chainlit's
session model holds one alive for as long as the browser tab is. ``beacon.ui.app`` is a Streamlit
viewer that renders a finished run directory as a page, and serves a different purpose.

The mechanical problem this file solves to make that possible: the agent loop
(:class:`~beacon.agent.runtime.AgentRuntime`) is synchronous and blocking -- one Anthropic call
can take a while, ``run_code`` shells out to a subprocess, and ``ask_person`` has to sit and wait
for a human -- and it drives its progress and question hooks (``on_say``, ``on_tool_call``,
``ask_person``'s ``answerer``) as plain synchronous callbacks. Chainlit is async throughout: every
UI action is a coroutine that has to run on the one event loop the frontend is talking to. Calling
the loop directly from an ``async def on_message`` would freeze that loop for the whole run --
minutes, sometimes -- and no other message, question answer, or page update could get through
until it finished.

The fix is the pair Chainlit ships for exactly this: the whole blocking run goes into a worker
thread via ``cl.make_async`` (``asyncio.to_thread`` under it), and every synchronous callback that
needs to touch the UI calls back onto the *main* loop with ``cl.run_sync``, which blocks the
worker thread until that coroutine finishes and hands back its result. This is what lets
``ask_person`` behave as a real, blocking question: the tool handler calls ``answerer(payload)``
synchronously, ``answerer`` calls ``cl.run_sync`` on a coroutine that sends a
``cl.AskActionMessage`` and awaits the click, and the agent thread does not resume until a person
has actually answered. Context (which session, which page) rides along automatically -- Chainlit's
context is carried on Python's own ``contextvars``, and ``asyncer``/``anyio`` snapshot those into
the worker thread and back, so ``cl.Message(...).send()`` called from inside a callback lands on
the right person's page without this file ever passing a session handle around by hand.
"""

from __future__ import annotations

from beacon.hitl.model import option_key

import os
import re
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import chainlit as cl

from beacon.agent import progress as agent_progress
from beacon.agent.analyst import AnalysisFailed, build_tools
from beacon.agent.orchestrate import (
    restore_results,
    snapshot_results,
    _unit_word,
    result_meta_of,
    run_everything,
    write_outputs,
)
from beacon.agent.preflight import Preflight
from beacon import config
from beacon.agent.runtime import AgentRuntime, AgentRuntimeError
from beacon.agent.toolbelt import GAP_KINDS
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest, Settlement
from beacon.sandbox import ExecutionSandbox

#: The model this UI talks to, overridable with ``BEACON_MODEL``. A gateway that publishes its
#: own model names can be pointed at by setting that variable rather than editing this file --
#: which is what the previous hard-coded value was for, except it left the shipped default
#: invalid against the API itself. Read alongside ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_API_KEY``
#: from the environment by :class:`AgentRuntime` itself; none of the three is read or printed here.
#: Resolved by AgentRuntime at construction rather than bound here. A module-level constant is
#: fixed at import, so a BEACON_MODEL that arrives afterwards -- from a .env read at startup --
#: would never be seen, and the UI would disagree with `beacon run` about who answered.
#: At import, so every source this UI later constructs sees the same environment the CLI does.
#: Reading it lazily from the model accessor alone leaves anything that needs a different
#: variable -- a data provider's key, say -- looking at an environment the file never reached.
config.load_env()


def _model() -> str:
    return config.model()

#: 40, not AgentRuntime's own default of 12: the analyst loop carries nine tools and a
#: real run walks resolve_region, several fetches, several inspects, one or more run_code
#: attempts and a handful of record_choice calls before it is done. examples/invariance_sweep.py
#: found the same thing driving this same loop for real and settled on the same number.
MAX_STEPS = 40

#: Matches examples/invariance_sweep.py and app.py's own what-if sandbox: generous enough for a
#: geopandas join over a county's tracts and a few hundred sweep replays without being unbounded.
SANDBOX_TIMEOUT = 300.0

#: One line. An earlier version explained the whole system before the planner had asked it
#: anything -- what it ranks, that it stops to ask, that assumptions can be changed afterwards.
#: All true, all better demonstrated than announced: it does stop and ask, and the what-if
#: control appears beside the answer. The starters below carry the capability instead.
#: Matches the README's own words -- "a geospatial agent for natural-hazard risk analysis" --
#: rather than a smaller claim. Short is right; small is not. Naming a task here ("which places
#: are most at risk") would teach a reader the system only ranks, which is the assumption the
#: rest of the design is working to drop.
GREETING = (
    "**I'm BEACON**, a geospatial agent for natural-hazard risk analysis. Ask me about a "
    "hazard and a place, and I'll find the open data, write and run the analysis myself, and "
    "show you how much of the answer is the evidence and how much is my own judgement.\n\n"
    "What are you looking at, and where?"
)

#: Sent once the outputs are on screen, not in the greeting. Inviting follow-up before there is
#: anything to follow up on is a promise made to someone who has nothing to ask about yet; the
#: same words land as an offer once a person is looking at a ranking they may disagree with.
FOLLOW_UP_INVITATION = (
    "I'm not done here -- keep talking to me. Ask why a place ranked where it did, or what "
    "changes if you drop an assumption, and I'll go back into the data to answer it rather "
    "than guessing."
)

#: Offered as buttons under the greeting. Chosen to span the two axes rather than to list
#: hazards: an area unit, two facility units and a network unit, across three hazards. Each has
#: been run end to end, so a starter cannot offer something the system cannot do.
STARTERS: list[tuple[str, str]] = [
    (
        "Flood risk, Harris County TX",
        "Prioritise census tracts in Harris County, TX for flood mitigation investment, "
        "balancing expected economic loss against social vulnerability.",
    ),
    (
        "Hospitals and earthquakes, San Bernardino CA",
        "Which hospitals in San Bernardino County, California are most exposed to earthquake "
        "risk? I want the facilities themselves ranked, not the neighbourhoods they sit in.",
    ),
    (
        "Schools and wildfire, Butte County CA",
        "Which schools in Butte County, California are most exposed to wildfire risk? Rank the "
        "facilities themselves.",
    ),
    (
        "Roads and flooding, Harris County TX",
        "Which road segments in Harris County, Texas are most exposed to flooding? I need the "
        "roads themselves ranked, not the neighbourhoods they run through.",
    ),
]

#: The system prompt for a follow-up turn, once an analysis has already been delivered. Reuses
#: the same tool belt as the original run (see ``beacon.agent.analyst.build_tools``) -- the
#: difference from the analyst's own SYSTEM prompt is entirely about what the agent is *for* at
#: this point: answering a question against work already done, not producing a new ranking.
FOLLOWUP_SYSTEM = """\
You are the same spatial risk analyst, continuing a conversation with the planner after already \
delivering an analysis. Nothing has been reset: every layer you fetched, every choice you \
recorded, and the ranking you produced are still sitting in your workspace exactly as you left \
them.

You have the same tools as before -- list_sources, describe_source, resolve_region, fetch, \
inspect, run_code, record_choice, ask_person. Use them for real rather than answering from \
memory: beacon_ws.load("result") gives you the result you already produced (unit and score), \
beacon_ws.layers() lists everything else still staged. If the planner asks why a place ranked \
where it did, load the layers and look at that place's actual values rather than speculating. If \
they ask a what-if, write and run the code that answers it.

This is a follow-up question, not a new commission. You do not need to call \
beacon_ws.save_result again unless they actually want a revised result -- most follow-ups are \
questions about the answer you already gave, not requests for a different one. If you do produce \
a materially revised ranking, save it and say plainly that it replaces the earlier one.

If a figure is the clearest answer, draw it and save it as a .png in your working directory -- \
it is shown to the planner automatically, so say what it shows rather than describing where you \
put it.

When what you are drawing is a place, draw a map and not a scatter of coordinates. Plotting \
longitude against latitude on labelled x and y axes is a chart that happens to contain \
positions; it tells a planner nothing they could not read from the table. A map means: project \
the geometry (``to_crs``) rather than plotting degrees, so the shape of the county is not \
stretched; draw the area the units sit in underneath them -- whatever polygon layer you \
already staged, or the outline of the region itself -- so a reader can see where they are; \
drop the degree ticks and the axis labels; and mark what the question asked about, with a legend saying \
what the marking means. Colour carries the score, position carries the geography. Label \
sparingly: a few names at most, placed so they overlap neither each other nor the legend -- an \
unreadable label costs more than the name is worth.

Answer the way you did before: second person, plain language, no section headings or tables \
unless a table is genuinely the clearest way to show something. Say what you found, not what you \
did to find it.
"""

_REGION_NOTE = re.compile(r"region resolved:\s*([^(]+?)\s*\(")


# ---------------------------------------------------------------------------------------------
# small pure helpers
# ---------------------------------------------------------------------------------------------


def _region_name(manifest: Manifest) -> str | None:
    """The canonical place name resolve_region recorded, if the run ever called it."""
    for note in manifest.notes:
        match = _REGION_NOTE.search(note)
        if match:
            return match.group(1).strip()
    return None


def _narrative(full_run: Any) -> str:
    """The step-5 report: what verification found, in the agent's own voice.

    Deliberately not generated by another model call -- the numbers here (the robust core, the
    effect sizes, the noise floor) only exist because :func:`beacon.agent.orchestrate.run_everything`
    ran the sweep and the gate *after* the agent's own loop finished, specifically so the agent
    never sees or scores its own uncertainty. Composing this from those numbers directly, rather
    than asking a model to summarise them, keeps that separation intact and keeps every number
    traceable to the run that produced it.
    """
    v = full_run.verified
    ranking = full_run.analyst.ranking
    region = _region_name(full_run.manifest) or "the area you asked about"
    units = _unit_word(full_run)
    # This continues the agent's own account rather than restating it. The agent has just said,
    # in its own words, what it found and what it was unsure about; opening here with "I ranked
    # 1,115 census tracts in Harris County" repeats what the reader has read, in a flatter
    # register, and the two together read as two different speakers. What follows is only what
    # the agent cannot know: how far the answer moved when its own calls were varied.
    headline = str(result_meta_of(full_run).get("headline", "")).strip()
    lines: list[str] = [headline] if headline else []
    # A quantity answer has no ranking to cover anything, and no top-k to be stable. Said in
    # the ranking's words it came out as "That ranking covers 1 in Harris County".
    is_number = str(result_meta_of(full_run).get("kind", "ranking")) == "number"
    if not v.configurations and not is_number:
        lines.append(f"That ranking covers {len(ranking):,} {units} in {region}.")

    if v.configurations and is_number:
        produced = [r.value for r in full_run.sweep.results if r.ok and r.value is not None]
        if produced:
            lines.append(
                f"I reran that analysis {v.configurations} times, once for every combination of "
                f"the calls I said I could reasonably have made differently. Across those it "
                f"came out between **{min(produced):,.4g}** and **{max(produced):,.4g}**."
                + (
                    " It did not move at all, so nothing about it turns on those judgement calls."
                    if min(produced) == max(produced)
                    else " That spread is what your answer depends on."
                )
            )
    elif v.configurations:
        everywhere = v.selected_at_least(1.0)
        half = v.selected_at_least(0.5)
        if v.units_seen and len(everywhere) == len(v.units_seen):
            lines.append(
                f"To check that, I reran the analysis {v.configurations} times over "
                f"{len(ranking):,} {units} -- once for every combination of "
                f"the calls I said I could reasonably have made differently -- and the top "
                f"{v.k} did not move at all -- nothing about this answer turns on those "
                "judgement calls."
            )
        else:
            lines.append(
                f"I reran that analysis {v.configurations} times, once for every combination of "
                f"the calls I said I could reasonably have made differently. {len(everywhere)} "
                f"of the top {v.k} come up whatever I assume; {max(len(half) - len(everywhere), 0)} "
                "more show up in at least half of those reruns. The rest depend on which "
                "alternative you'd actually pick."
            )
    if v.failed_configurations:
        lines.append(
            f"{v.failed_configurations} of those reruns could not be computed at all, and are "
            "left out rather than counted as having selected nothing."
        )

    above = v.sensitivity.above_floor()
    if v.floor_measured:
        if above:
            named = ", ".join(e.choice.replace("_", " ") for e in above)
            lines.append(
                f"Against this run's own noise floor ({v.sensitivity.noise_floor:.3f} -- how "
                "far the ranking moves if you just resample the input data, no decision "
                f"changed at all), {named} moved the answer by more than that. Everything else "
                "I decided moved it less than the data's own uncertainty does."
            )
        else:
            lines.append(
                "None of the judgement calls I made moved the answer more than resampling this "
                f"run's own input data does (noise floor {v.sensitivity.noise_floor:.3f}) -- so "
                "whatever you think of my choices, they are not what is driving this ranking."
            )
    else:
        reason = (getattr(full_run, "floor_detail", None) or {}).get("reason")
        lines.append(
            "I could not measure this run's own noise floor"
            + (f" ({reason})" if reason else "")
            + ", so treat the effect sizes above as provisional rather than settled."
        )

    human = [c for c in full_run.manifest.choices if c.settled_by is Settlement.HUMAN]
    if human:
        bits = "; ".join(f"{c.question or c.name.replace('_', ' ')} -- you said {c.taken!r}" for c in human)
        lines.append(f"You settled {len(human)} of those calls yourself: {bits}.")

    one = units[:-1] if units.endswith("s") else units
    lines.append(
        f"Ask me anything about this -- why a specific {one} ranked where it did, what changes "
        "if you drop an assumption, whether a different weighting would move the top of the "
        "list -- and I'll go back into the data to answer it."
    )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------------------------
# UI plumbing: everything below is what runs on the worker thread, and the small async
# helpers it calls back onto the main loop through cl.run_sync (see the module docstring).
# ---------------------------------------------------------------------------------------------


def _attachment_dir() -> Path:
    """Where the UI framework stages every attached file.

    It is created once, at import, under the directory the app was started from. Anything that
    removes it while the app is running -- a clean, a checkout, a sync -- takes it away silently,
    and nothing recreates it.
    """
    from chainlit.config import FILES_DIRECTORY

    return Path(FILES_DIRECTORY)


def _send(content: str, elements: list | None = None) -> None:
    """Put a message on screen. A figure that cannot be staged must not lose the analysis.

    Attachments are written to a staging directory before they are served. A send carrying one
    raises if that directory has gone, and the message dies with it -- which cost a live run its
    report and both its maps while the analysis behind them had completed fine. The text carries
    the answer, so it goes out either way: recreate the directory and retry once, and failing
    that send the words alone and say on screen where the figures are on disk.
    """
    try:
        cl.run_sync(cl.Message(content=content, author="BEACON", elements=elements or []).send())
        return
    except Exception:
        if not elements:
            raise

    try:
        _attachment_dir().mkdir(parents=True, exist_ok=True)
        cl.run_sync(cl.Message(content=content, author="BEACON", elements=elements).send())
        return
    except Exception:
        pass

    paths = [str(getattr(e, "path", "")) for e in elements if getattr(e, "path", None)]
    listed = "\n".join(f"- `{p}`" for p in paths)
    cl.run_sync(
        cl.Message(
            content=(
                content
                + "\n\n---\n\n*The figures for this answer could not be attached to the "
                + "message. They were written, and they are on disk here:*\n\n"
                + listed
            ),
            author="BEACON",
        ).send()
    )


_SECRETISH = re.compile(r"(sk-[A-Za-z0-9_\-]{4})[A-Za-z0-9_\-]+|\b[0-9a-f]{32,}\b")


def _send_error(reason: str) -> None:
    """A run failed. Say so, in the conversation, with the reason -- never a blank screen.

    Upstream bodies are quoted verbatim because they are usually the only useful detail, but a
    gateway's 401 quotes the key it rejected and the hash it looked up, and this text goes on
    screen and into the transcript. Truncate anything key-shaped first, and answer the one
    error a person can actually act on with what to do about it.
    """
    reason = _SECRETISH.sub(lambda m: (m.group(1) + "..." if m.group(1) else "..."), reason)
    if "401" in reason or "authentication" in reason.lower():
        reason += (
            "\n\nThat is an authentication failure, not a problem with your question. Check "
            "`BEACON_API_KEY` (or `ANTHROPIC_API_KEY`) in `.env` -- and if you are going "
            "through a gateway, that `BEACON_BASE_URL` and `BEACON_MODEL` match what it "
            "expects. `.env.example` shows both setups."
        )
    _send(f"That didn't work: {reason}")


async def _tool_step(parent_id: str, headline: str, record: Any) -> Any:
    """One tool call, rendered as a Step nested under the message that preceded it.

    Returns the step so a consecutive repeat of the same call can relabel it with a count
    instead of adding another row.
    """
    is_code = record.name == "run_code"
    # The context manager is what closes the step. Sending one without it leaves every step open,
    # and the client then shows the task as still running after the run has finished: the send
    # button stays a stop button and the next question stops the task instead of asking it.
    async with cl.Step(
        name=headline,
        type="tool",
        parent_id=parent_id,
        language="python" if is_code else None,
    ) as step:
        if is_code and isinstance(record.input, dict):
            step.input = record.input.get("code", "")
        else:
            step.input = record.input or {}
        step.output = record.output
        step.is_error = bool(record.is_error)
    return step


def _make_callbacks() -> tuple[Callable[[str], None], Callable[[Any], None], Callable[[], None]]:
    """Build a fresh ``(on_say, on_tool_call, flush)`` triple for one agent run.

    Every tool call nests as a Step under the most recent thing the agent said -- the message
    ``on_say`` most recently sent. Most real runs open with a tool call before they say
    anything (resolve_region first, narration second), so a placeholder message is created
    lazily the first time a tool call arrives with nothing to nest under yet.
    """
    state: dict[str, Any] = {
        "parent_id": None,
        "index": 0,
        "started": time.monotonic(),
        "pending": None,
    }

    def flush() -> None:
        """Emit the held run of repeats as one step, then forget it.

        A band is only known to be finished once something else happens, so the step is
        built at that point rather than on the first call of the run. Nothing is ever
        created that will later need changing, which is what keeps a closed step closed.
        """
        held = state["pending"]
        if held is None:
            return
        state["pending"] = None
        count = held["count"]
        label = held["headline"] if count == 1 else f"{held['headline']} ({count}x)"
        cl.run_sync(_tool_step(held["parent_id"], label, held["record"]))

    def on_say(text: str) -> None:
        flush()
        message = cl.run_sync(cl.Message(content=text, author="BEACON").send())
        state["parent_id"] = message.id

    def on_tool_call(record: Any) -> None:
        state["index"] += 1
        if state["parent_id"] is None:
            placeholder = cl.run_sync(
                cl.Message(content="Getting started.", author="BEACON").send()
            )
            state["parent_id"] = placeholder.id
        elapsed = round(time.monotonic() - state["started"], 1)
        # Step.headline, never the raw tool name -- "Looking up the county", not "resolve_region".
        headline = agent_progress.Step(
            index=state["index"], seconds=elapsed, tool=record.name,
            ok=not record.is_error, detail="",
        ).headline
        # Band an unbroken run of the same call into one line. Four consecutive "Noting a
        # judgement call" rows carry less than one row saying it happened four times, and they
        # push what a person actually wants to read off the screen. Only an unbroken run bands:
        # anything said in between flushes first, so a count never spans a gap it would
        # misrepresent.
        #
        # The step is held rather than sent, and only built once the run is known to be over.
        # Editing a step after `cl.Step`'s context manager closed it left the client believing
        # a task was still running -- the send button stayed a stop button and the next question
        # stopped the task instead of asking it. Creating a fresh step per repeat avoided the
        # edit but printed a new row for every call, counting up, which is what it replaced.
        # Holding one and emitting it once does neither.
        held = state["pending"]
        if held is not None and held["headline"] == headline:
            held["count"] += 1
            held["record"] = record
            return
        flush()
        state["pending"] = {
            "headline": headline, "record": record, "count": 1, "parent_id": state["parent_id"],
        }

    return on_say, on_tool_call, flush


def _button_label(index: int, option: object, limit: int = 44) -> str:
    """A short, numbered, unambiguous label for one answer button.

    Chainlit renders an action's label inside a button, so a long option is cut wherever the
    width runs out -- *"Prioritize vulnerability: 70% social vulnerability, 30% floo"* was a real
    one. The number of the option is what disambiguates, since two options often share an
    opening phrase ("Use FEMA flood zone..." twice), and the full text of every option is listed
    in the message above the buttons, so nothing is hidden behind a tooltip a person may not
    hover.

    The label is cut at a natural break -- a dash, a colon, an opening parenthesis -- and
    otherwise at a word boundary, never mid-word.
    """
    text = str(option).strip()
    separators = (" -- ", " — ", " - ", ": ", " (", ", ")
    candidates = [text]
    for separator in separators:
        head, found, _ = text.partition(separator)
        if found and head:
            candidates.append(head.strip())

    # A split can land inside a parenthetical -- ", " turns "designation (A, AE, VE, X) at..."
    # into "designation (A", which is both longer and worse than splitting at " (".
    candidates = [c for c in candidates if c.count("(") == c.count(")")]
    fitting = [c for c in candidates if len(c) <= limit]
    if fitting:
        text = max(fitting, key=len)
    else:
        shortest = min(candidates, key=len)
        cut = shortest[:limit].rsplit(" ", 1)[0] or shortest[:limit]
        text = f"{cut.rstrip(' ,;:-(')}…"

    return f"{index}. {text}"


def _numbered_options(options: list) -> str:
    """Every option in full, numbered to match its button."""
    return "\n".join(f"{i}. {option}" for i, option in enumerate(options, start=1))


async def _ask(message: Any) -> Any:
    """Send an ask, wait for the click, and undo the task-start it leaves behind.

    ``chainlit.emitter.send_ask_user`` ends with ``finally: await self.task_start()`` -- it
    re-arms the client's running indicator on the assumption that an ``on_message`` wrapper
    will balance it with ``task_end`` when the handler returns. Work reached from an action
    callback has no such wrapper, so the indicator was never cleared: after the run finished
    the send button stayed a stop button, and the next question stopped the task instead of
    asking it. Balancing it here keeps every ask self-contained, whichever entry point it
    was reached from.
    """
    try:
        return await message.send()
    finally:
        await cl.context.emitter.task_end()


async def _ask_person(payload: dict[str, Any]) -> Any:
    """Put an ask_person question to whoever is looking at the page, and wait for an answer.

    Withholds ``payload["recommended"]`` until after the question is answered. Showing it first
    anchors the answer toward it (Echterhoff et al., CHI 2022) -- see
    ``beacon.hitl.present.render_question`` for the same reasoning applied to the terminal HITL
    panel, which this mirrors on purpose so a person gets the same fair question either way.
    """
    question = str(payload.get("question", ""))
    options = list(payload.get("options", []))
    explanation = GAP_KINDS.get(str(payload.get("gap_kind", "")), "")
    why = str(payload.get("why", ""))

    lines = [f"**{question}**"]
    if explanation:
        lines.append(f"_{explanation}_")
    if why:
        lines.append(why)
    lines.append(_numbered_options(options))
    content = "\n\n".join(lines)

    actions = [
        cl.Action(
            name="ask_person_choice",
            payload={"i": i},
            label=_button_label(i + 1, option),
            tooltip=str(option),
        )
        for i, option in enumerate(options)
    ]
    # The options are offered because a comparison is easier to answer than an open question,
    # and because the answer has to be a value the analysis can bind. Neither is a reason to
    # refuse an answer that is not on the list: a person who wants to say something else is
    # telling us the list was wrong, which is worth more than the list.
    actions.append(
        cl.Action(
            name="ask_person_choice",
            payload={"i": -1},
            label="Something else...",
            tooltip="Answer in your own words",
        )
    )
    response = await _ask(cl.AskActionMessage(content=content, actions=actions, timeout=1800))

    if response is None:
        await cl.Message(
            content="Nobody answered in time, so I'll go with my own read and say plainly in "
            "the record that nobody was actually asked.",
            author="BEACON",
        ).send()
        return None

    if response["payload"]["i"] == -1:
        typed = await _ask(
            cl.AskUserMessage(
                content="Go ahead -- what should it be? If it matches one of the options I'll "
                "use that; if it does not, I'll record exactly what you said and work out what "
                "to do with it.",
                timeout=1800,
            )
        )
        if typed is None:
            await cl.Message(
                content="Nothing came through, so I'll go with my own read and record that "
                "nobody answered.",
                author="BEACON",
            ).send()
            return None
        return (typed.get("output") or "").strip() or None

    chosen = options[response["payload"]["i"]]
    recommended = payload.get("recommended")
    if chosen == recommended:
        reveal = f"**You said `{chosen!r}`.** That's what I would have picked too."
    else:
        reveal = f"**You said `{chosen!r}`.** I would have picked `{recommended!r}` -- yours is what I'll use."
    await cl.Message(content=reveal, author="BEACON").send()
    return chosen


def _make_answerer() -> Callable[[dict[str, Any]], Any]:
    def answerer(payload: dict[str, Any]) -> Any:
        return cl.run_sync(_ask_person(payload))

    return answerer


def _present_gate_tradeoffs(full_run: Any) -> None:
    """Show the value-laden calls the sweep measured, rather than blocking on them.

    They are presented rather than asked, for two reasons, and the second is measured rather
    than argued.

    A question this late cannot change how the work was done -- it can only change a number that
    already exists, which is exploration, not clarification. And Gulati et al. (arXiv:2605.07937)
    inject clarifications at controlled points across four frontier models and 6,000+ runs and
    find that "deferring any clarification type past mid-trajectory degrades performance below
    never asking at all", with goal clarification losing nearly all its value after 10% of
    execution. They also find over-asking in 52% of unscripted sessions, which is what a run
    asking three modal questions about one decision looks like from the outside.

    So the request-level questions stay where they are -- before any data, raised by the agent
    through ``ask_person`` -- and what the sweep found is *presented* here with the control to
    change it. That is the same interaction the call asks for, "allowing emergency planners ...
    to guide scenario assumptions and trade-off exploration", without interrupting to ask
    something the person can now answer by looking.
    """
    verified = full_run.verified
    escalations = list(verified.escalations)
    if not escalations:
        return

    by_name = {c.name: c for c in full_run.manifest.choices}
    floor = verified.sensitivity.noise_floor
    effects = {e.choice: e for e in verified.sensitivity.effects}

    lines = [
        f"**{len(escalations)} judgement call{'s' if len(escalations) != 1 else ''} shaped this "
        "answer, and no measurement settles "
        f"{'them' if len(escalations) != 1 else 'it'}.**",
        "",
        "I went with my own reading. Each is listed with what it cost, so you can see whether "
        "it is worth revisiting -- and the button under the answer re-runs the analysis with "
        "any of them changed.",
        "",
    ]
    for decision in escalations:
        choice = by_name.get(decision.choice)
        if choice is None:
            continue
        asked = choice.question or _pretty(choice.name)
        effect = effects.get(choice.name)
        if effect is None:
            cost = "its effect was not measured"
        elif effect.movement is None:
            cost = "how far it moved the answer was not measured"
        elif not verified.floor_measured:
            cost = (
                f"moved the answer by {effect.movement:.3f}; no noise floor was measured for "
                "this run, so that cannot be compared with the data's own uncertainty"
            )
        elif verified.sensitivity.clears_floor(effect.movement):
            cost = (
                f"moved the answer by {effect.movement:.3f}, "
                + (f"{effect.movement / floor:.1f}x this run's noise floor ({floor:.3f})" if floor > 0
                   else "while resampling this run's inputs within their published margins "
                        "never moved it")
            )
        elif not verified.sensitivity.below_floor(effect.movement):
            cost = (
                f"moved the answer by {effect.movement:.3f}, within the uncertainty of this run's "
                f"noise floor ({floor:.3f}), so it cannot be told apart from resampling the data"
            )
        else:
            cost = (
                f"moved the answer by {effect.movement:.3f}, at or below the noise floor "
                f"({floor:.3f}) -- less than resampling the data changes it"
            )
        lines.append(f"- **{asked}**")
        lines.append(f"  - I took **{choice.taken}** — {cost}")

        # What each alternative would actually have selected. Rows joined with single newlines
        # into one block: `lines` is joined the same way here, but a table assembled row by row
        # into a blank-line-joined list renders as literal pipe characters, which is what the
        # question panel used to do.
        consequence = verified.consequences.get(decision.choice)
        if consequence is not None and consequence.per_alternative:
            options = [choice.taken, *[a for a in choice.alternatives if a != choice.taken]]
            keyed = {option_key(k): v for k, v in consequence.per_alternative.items()}
            base = set(keyed.get(option_key(options[0]), []))
            rows = [
                "",
                "  | instead | selected | new | dropped |",
                "  |---|---:|---:|---:|",
            ]
            for index, option in enumerate(options, start=1):
                label = _button_label(index, option)
                if option_key(option) in keyed:
                    got = set(keyed[option_key(option)])
                    rows.append(
                        f"  | {label} | {len(got)} | {len(got - base)} | {len(base - got)} |"
                    )
                elif option in consequence.uncomputable:
                    rows.append(f"  | {label} | could not be computed | -- | -- |")
            lines.append("\n".join(rows))

    _send("\n".join(lines))


#: Chainlit infers a file's MIME type from its extension and does not recognise `.geojson`.
#: The inference returns null, the frontend calls `.startsWith` on it, and the whole message
#: fails to render -- the outputs of a completed run replaced by "Cannot read properties of null
#: (reading 'startsWith')". Declaring the type is the fix; guessing is what broke.
_MIME_BY_SUFFIX: dict[str, str] = {
    ".csv": "text/csv",
    ".geojson": "application/geo+json",
    ".json": "application/json",
    ".md": "text/markdown",
    ".png": "image/png",
}


def _mime_for(path: Path) -> str:
    """The MIME type for an output file. Falls back to a type, never to nothing."""
    return _MIME_BY_SUFFIX.get(Path(path).suffix.lower(), "application/octet-stream")


def _figures_in(workdir: Path) -> set[Path]:
    """Every image sitting in the run's working directory, by path."""
    return {p for p in Path(workdir).glob("*.png") if p.is_file()}


#: The kinds of figure the chat window shows inline. A PDF the agent saved is kept with the run.
_SHOWN_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg")


def _attach_outputs(written: dict[str, Path], delivered: set[str] | None = None) -> list[Any]:
    """Every figure the run produced, then the files.

    Attached by looking at what the paths *are* rather than by naming the keys they arrived
    under. The agent draws its own figures now and there can be any number of them under any
    key; a fixed list of keys silently dropped everything it made beyond the first, so a run
    that drew three figures showed one -- and, because the keys were sorted, not the one it
    would have led with.
    """
    elements: list[Any] = []
    # Anything already handed over with the answer. The second message carries what the sweep
    # added -- the selection-frequency map, the per-choice alternatives -- and the data files,
    # not a repeat of the figures the reader has just scrolled past. The agent's figures were
    # handed over from where it saved them and arrive here as copies in the run's own folder, so
    # a figure is also taken as handed over when one of that name was.
    seen: set[str] = set(delivered or ())
    seen_names: set[str] = {Path(path).name for path in seen}

    def add_image(path: Any) -> None:
        if not path or str(path) in seen or Path(path).name in seen_names:
            return
        if not str(path).lower().endswith(_SHOWN_IMAGE_SUFFIXES):
            return
        seen.add(str(path))
        elements.append(cl.Image(name=Path(path).name, path=str(path), display="inline"))

    # The primary figure first when one is named, then everything else in a stable order.
    add_image(written.get("map"))
    for key in sorted(written):
        add_image(written.get(key))
    for key in ("ranking", "geojson", "priority", "sweep", "manifest", "report"):
        path = written.get(key)
        if path:
            elements.append(
                cl.File(name=Path(path).name, path=str(path), mime=_mime_for(path))
            )
    return elements


# ---------------------------------------------------------------------------------------------
# the two things a message can trigger: a fresh analysis, or a follow-up against one already run
# ---------------------------------------------------------------------------------------------


def _missing_api_key() -> bool:
    return config.api_key() is None


def _sweep_narrator() -> Any:
    """Say what the sweep is doing while it does it.

    The sweep makes no tool calls, so the progress feed -- which hooks tool calls -- shows
    nothing for its entire duration. On one run that was three and a half minutes of a screen
    that looked finished, after the agent had stopped talking. A person cannot tell that from a
    hang, and the first thing they do is stop the task.

    Reports at the start and then sparingly: a line per configuration would be its own kind of
    noise, and the point is to show the wait is expected and bounded, not to count.
    """
    state = {"announced": False}

    def report(done: int, total: int) -> None:
        if not state["announced"]:
            state["announced"] = True
            _send(
                f"Now I'm re-running the analysis {total} times -- once for each combination of "
                "the judgement calls I made -- to see how much of that answer depends on them. "
                "This is the slow part and it makes no noise; I'll be back with the outputs."
            )
            return
        if total >= 20 and done in (total // 2, total - 1):
            _send(f"Still going: {done} of {total} re-runs done.")

    return report


def _deliver_answer(workdir: Path, flush: Any, delivered: set[str]) -> Any:
    """Hand over the answer and its figures the moment they exist, before the sweep.

    The sweep is minutes of work that can fail -- a design above the configuration cap makes
    the replay refuse -- and until now a failure there took a finished analysis, its figures
    and its written report down with it. It is also simply the wrong order to read in: the
    answer and the figures that explain it belong together, and the sensitivity work belongs
    after them.
    """

    def deliver(_analyst: Any) -> None:
        flush()
        figures = sorted(_figures_in(workdir))
        delivered.update(str(p) for p in figures)
        if figures:
            _send(
                "Here is what I found, with the figures I drew for it. I'll follow with how "
                "much of it holds up when the judgement calls are varied.",
                elements=[
                    cl.Image(name=p.name, path=str(p), display="inline") for p in figures
                ],
            )

    return deliver


def _run_initial(prompt: str) -> None:
    """Checkpoints 1-5: run the agent, verify it, ask what needs asking, report what held up."""
    if _missing_api_key():
        _send_error(
            config.missing_key_hint() + " Then restart the app."
        )
        return

    workdir = Path(cl.user_session.get("workdir"))
    manifest = Manifest(prompt=prompt)
    cl.user_session.set("manifest", manifest)

    _send(
        "Starting on that now. This usually takes a few minutes -- I need to find the right "
        "data, write and test the analysis, then re-run it under every alternative I record to "
        "see how much of the answer is actually solid."
    )

    on_say, on_tool_call, flush = _make_callbacks()
    stop_flag = threading.Event()
    cl.user_session.set("stop_flag", stop_flag)
    delivered: set[str] = set()
    runtime = AgentRuntime(
        model=_model(), max_steps=MAX_STEPS, manifest=manifest, on_say=on_say,
        on_tool_call=on_tool_call, should_stop=stop_flag.is_set,
        # The session's own directory, where the layers already live. A browser tab closed
        # mid-run, or a spent budget, leaves the conversation recoverable instead of costing
        # every fetch and every question a person already answered.
        state_dir=workdir,
    )

    try:
        with ExecutionSandbox(timeout=SANDBOX_TIMEOUT, workdir=workdir) as sandbox:
            workspace = Workspace(workdir)
            full_run = run_everything(
                prompt=prompt,
                runtime=runtime,
                workspace=workspace,
                sandbox=sandbox,
                manifest=manifest,
                answerer=_make_answerer(),
                on_sweep_progress=_sweep_narrator(),
                on_analysis_ready=_deliver_answer(workdir, flush, delivered),
            )
    except AnalysisFailed as exc:
        _send_error(str(exc))
        return
    except AgentRuntimeError as exc:
        _send_error(f"I couldn't reach the model: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 -- report every failure, never a blank screen
        traceback.print_exc()
        flush()
        if stop_flag.is_set():
            # Stopping mid-analysis leaves the later stages nothing to work from, so they
            # fail. That is the stop working, not a defect, and it should not be reported
            # as one.
            _send("Stopped. Nothing was written for this run -- ask again when you're ready.")
        else:
            _send_error(f"{type(exc).__name__}: {exc}")
        return
    finally:
        # The last run of tool calls is still held when the loop ends; without this it is
        # never drawn at all.
        flush()

    cl.user_session.set("manifest", full_run.manifest)

    try:
        _present_gate_tradeoffs(full_run)
    except Exception:  # noqa: BLE001 -- a broken question panel must not lose the analysis
        traceback.print_exc()
        _send_error(
            "something went wrong while I was asking about a decision above; the analysis "
            "itself is still fine and I'm writing it up below"
        )

    try:
        Workspace(workdir).stage(
            "result", full_run.analyst.ranking, role="result", source="beacon analysis"
        )
    except Exception:  # noqa: BLE001 -- follow-up convenience only; must not lose the report
        traceback.print_exc()

    from beacon.agent.orchestrate import OutputsIncomplete

    written: dict[str, Path] = {}
    try:
        written = write_outputs(full_run, workdir)
    except OutputsIncomplete as exc:
        written = exc.written
        parts = ", ".join(failure["part"] for failure in exc.failures)
        _send_error(f"I finished the analysis and wrote its files, except: {parts}.")
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        _send_error(f"I finished the analysis but could not write the output files: {exc}")

    _send(_narrative(full_run), elements=_attach_outputs(written, delivered))
    cl.user_session.set("full_run", full_run)
    cl.run_sync(
        cl.Message(
            content=FOLLOW_UP_INVITATION,
            author="BEACON",
            actions=[
                cl.Action(
                    name="what_if",
                    payload={},
                    label="What if we'd assumed something else?",
                    tooltip="Re-run the same analysis with one assumption changed.",
                )
            ],
        ).send()
    )
    cl.user_session.set("analysis_done", True)



def _pretty(name: str) -> str:
    """A variable name a planner did not choose, said the way they would say it.

    Deliberately a copy of ``beacon.ui.app._pretty`` rather than an import: ``app`` imports
    Streamlit at module scope, and importing it here would pull Streamlit into the Chainlit
    process for the sake of one string replacement.
    """
    return str(name).replace("_", " ")


def _changeable(full_run: Any) -> list:
    """The assumptions a person can still move after the answer is on screen.

    The test is a *distinct* alternative, not merely a non-empty list. ``Choice`` already
    refuses to record an empty one, so filtering on that alone keeps everything; but a choice
    whose alternatives are all equal to the value taken has nothing to offer, and putting it on
    the menu leads to a second question with no answers on it.
    """
    return [c for c in full_run.manifest.choices if _alternatives_to(c)]


def _alternatives_to(choice: Any) -> list:
    """The recorded alternatives that actually differ from what was taken."""
    return [a for a in choice.alternatives if a != choice.taken]


def _what_if(full_run: Any, choice: Any, value: Any) -> None:
    """Checkpoint 4, in the conversation: swap one assumption and re-run.

    This re-executes the agent's own analysis code with one value changed, rather than asking
    the model again. That is what makes the difference between the two answers attributable to
    the change: a second agent run would answer a slightly different question and the diff would
    confound the two. It also costs a second of sandboxed compute instead of a fresh run.

    The Streamlit view has had this since the beginning as a grid of dropdowns. Here it is two
    questions and an answer, because that is the grain of a conversation -- and because a
    planner who is already reading a ranking wants to ask one thing about it, not fill a form.
    """
    from beacon.agent.replay import replay_once

    workdir = Path(full_run.workspace.directory)
    if not workdir.exists():
        _send_error(
            f"the working directory for that run is gone ({workdir}), so I cannot re-run the "
            "analysis against the layers it used."
        )
        return

    assignment = {c.name: c.taken for c in _changeable(full_run)}
    assignment[choice.name] = value

    _send(f"Re-running with **{_pretty(choice.name)}** set to `{value}`.")
    # A what-if is a hypothetical shown beside the answer, not a replacement for it. Re-running
    # the analysis writes its result into the same workspace, so without putting the delivered
    # one back, the next follow-up would load the hypothetical while the prompt promises it "the
    # result you already produced". The button sits in the follow-up invitation, so clicking it
    # and then asking a question is the ordinary path, not an unusual one.
    workspace = Workspace(workdir)
    delivered_state = snapshot_results(workspace)
    try:
        with ExecutionSandbox(timeout=SANDBOX_TIMEOUT, workdir=workdir) as sandbox:
            result = replay_once(
                sandbox=sandbox,
                workspace=workspace,
                code=full_run.analysis_code,
                assignment=assignment,
            )
    finally:
        restore_results(workspace, delivered_state)

    if not result.ok:
        _send_error(
            "the analysis did not run under that assumption. That is itself worth knowing -- "
            "it means this option is not merely a different answer but one the analysis cannot "
            f"produce.\n\n```\n{(result.stderr or 'no output')[-800:]}\n```"
        )
        return

    k = full_run.verified.k
    baseline = set(full_run.analyst.ranking["unit"].astype(str).head(k))
    now = set(result.top_k(k))
    entering, leaving = sorted(now - baseline), sorted(baseline - now)
    unit = _unit_word(full_run)

    if not entering and not leaving:
        _send(
            f"Nothing moved. The same {len(baseline)} {unit} are in the top set either way, so "
            f"this ranking does not depend on {_pretty(choice.name)}."
        )
        return

    lines = [
        f"**{len(now & baseline)} of {len(baseline)} {unit} stay in the top set** either way.",
        f"- **{len(entering)} newly in:** {', '.join(entering[:8]) or 'none'}"
        + (f" (+{len(entering) - 8} more)" if len(entering) > 8 else ""),
        f"- **{len(leaving)} dropped out:** {', '.join(leaving[:8]) or 'none'}"
        + (f" (+{len(leaving) - 8} more)" if len(leaving) > 8 else ""),
    ]
    _send("\n".join(lines))


def _offer_what_if(full_run: Any) -> None:
    """Ask which assumption to move, then which value, then re-run."""
    choices = _changeable(full_run)
    if not choices:
        _send("There are no recorded assumptions with alternatives, so there is nothing to vary.")
        return

    actions = [
        cl.Action(
            name="whatif_choice",
            payload={"i": i},
            label=_button_label(i + 1, _pretty(c.name)),
            tooltip=c.rationale or _pretty(c.name),
        )
        for i, c in enumerate(choices)
    ]
    listing = "\n".join(f"{i}. {_pretty(c.name)} — currently `{c.taken}`"
                         for i, c in enumerate(choices, start=1))
    response = cl.run_sync(
        _ask(cl.AskActionMessage(
            content="**Which assumption do you want to change?**\n\n" + listing,
            actions=actions,
            timeout=1800,
        ))
    )
    if response is None:
        return
    choice = choices[response["payload"]["i"]]

    options = _alternatives_to(choice)
    value_actions = [
        cl.Action(name="whatif_value", payload={"i": i}, label=_button_label(i + 1, o),
                  tooltip=str(o))
        for i, o in enumerate(options)
    ]
    value_listing = "\n".join(f"{i}. {o}" for i, o in enumerate(options, start=1))
    answer = cl.run_sync(
        _ask(cl.AskActionMessage(
            content=(
                f"**{_pretty(choice.name)}** is currently `{choice.taken}`. "
                f"What should it be instead?\n\n{value_listing}"
            ),
            actions=value_actions,
            timeout=1800,
        ))
    )
    if answer is None:
        return
    _what_if(full_run, choice, options[answer["payload"]["i"]])


def _run_followup(prompt: str) -> None:
    """Checkpoint 6: the agent, still here, still with its tools, against the same workspace."""
    if _missing_api_key():
        _send_error(config.missing_key_hint())
        return

    workdir = Path(cl.user_session.get("workdir"))
    manifest: Manifest = cl.user_session.get("manifest")

    on_say, on_tool_call, flush = _make_callbacks()
    stop_flag = threading.Event()
    cl.user_session.set("stop_flag", stop_flag)
    runtime = AgentRuntime(
        model=_model(), max_steps=MAX_STEPS, manifest=manifest, on_say=on_say,
        on_tool_call=on_tool_call, should_stop=stop_flag.is_set,
    )
    # Anything the agent draws during the follow-up is new relative to this.
    before = _figures_in(workdir)

    try:
        # A fresh ExecutionSandbox on the same workdir, same as beacon.ui.app's own what-if:
        # Workspace(workdir) adopts whatever was already staged there rather than blanking it.
        with ExecutionSandbox(timeout=SANDBOX_TIMEOUT, workdir=workdir) as sandbox:
            workspace = Workspace(workdir)
            # Preflight is satisfied up front. The gate exists so a *new* analysis declares what
            # the request leaves open before it computes; a follow-up is a question about an
            # answer that already exists, and has nothing to declare. Left unsatisfied, the
            # follow-up agent declared open questions it could not ask and every run_code was
            # refused: one "why did the top school rank there" burned 38 executions in a refusal
            # loop, apologised for "technical issues", and hit its step cap.
            tools = build_tools(
                workspace=workspace, manifest=manifest, sandbox=sandbox, runtime=runtime,
                answerer=_make_answerer(), preflight=Preflight(declared=True),
            )
            result = runtime.run(system=FOLLOWUP_SYSTEM, prompt=prompt, tools=tools)
    except AgentRuntimeError as exc:
        _send_error(f"I couldn't reach the model: {exc}")
        return
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        flush()
        if stop_flag.is_set():
            _send("Stopped. The run so far is untouched -- ask again when you're ready.")
        else:
            _send_error(f"{type(exc).__name__}: {exc}")
        return
    finally:
        flush()

    if result.stopped:
        _send("Stopped there. Ask again whenever you want to pick it back up.")
        return

    if result.refused:
        _send(f"I'm not able to help with that ({result.refusal_category or 'no reason given'}).")
        return
    if result.hit_step_cap:
        _send(
            "I hit my own step limit before I finished working through that. Try asking it as "
            "a smaller, more specific question."
        )

    # Its own words were already streamed live via on_say, including the final turn -- only
    # fall back to something here if the whole turn produced no narration at all.
    if not result.text.strip():
        _send("Done -- see the steps above for what I found.")

    # Asked for a map, the agent writes one into its workspace and says it has -- and nothing
    # appeared, because only the first run ever attached its outputs. A figure a person asked
    # for and cannot see is the same to them as one that was never drawn.
    drawn = [p for p in _figures_in(workdir) if p not in before]
    if drawn:
        _send(
            "Here " + ("is" if len(drawn) == 1 else "are") + " the figure"
            + ("" if len(drawn) == 1 else "s") + " from that:",
            elements=[
                cl.Image(name=p.name, path=str(p), display="inline")
                for p in sorted(drawn)
            ],
        )

    # If that follow-up produced a revised ranking, re-stage it so the next one sees it.
    try:
        workspace = Workspace(workdir)
        ranking = workspace.read_result()
        workspace.stage("result", ranking, role="result", source="beacon analysis (revised)")
    except (FileNotFoundError, ValueError):
        pass
    except Exception:  # noqa: BLE001 -- follow-up convenience only
        traceback.print_exc()


# ---------------------------------------------------------------------------------------------
# Chainlit entry points
# ---------------------------------------------------------------------------------------------


async def _dispatch(prompt: str) -> None:
    prompt = (prompt or "").strip()
    if not prompt:
        return
    if cl.user_session.get("busy"):
        await cl.Message(
            content="Still working on your last message -- I'll get to this right after.",
            author="BEACON",
        ).send()
        return

    cl.user_session.set("busy", True)
    try:
        if cl.user_session.get("analysis_done"):
            await cl.make_async(_run_followup)(prompt)
        else:
            await cl.make_async(_run_initial)(prompt)
    finally:
        cl.user_session.set("busy", False)


@cl.on_stop
async def on_stop() -> None:
    """Chainlit's stop button, made to actually stop the run.

    The agent loop is synchronous and runs in a worker thread, and a Python thread cannot be
    cancelled from outside. Chainlit cancels the task awaiting it and says "Task manually
    stopped", but the loop underneath carried on calling the model, fetching, and running
    code. Setting the flag the loop checks between steps is what makes the button honest.
    """
    flag = cl.user_session.get("stop_flag")
    if flag is not None:
        flag.set()
    await cl.Message(
        content="Stopping -- I'll finish the step I'm on and then stop.", author="BEACON"
    ).send()


@cl.on_chat_start
async def start() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="beacon-chat-"))
    cl.user_session.set("workdir", str(workdir))
    cl.user_session.set("manifest", None)
    cl.user_session.set("analysis_done", False)
    cl.user_session.set("busy", False)

    actions = [
        cl.Action(name="starter", payload={"prompt": prompt}, label=label)
        for label, prompt in STARTERS
    ]
    await cl.Message(content=GREETING, author="BEACON", actions=actions).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    await _dispatch(message.content)


@cl.action_callback("what_if")
async def on_what_if(action: cl.Action) -> None:
    """Checkpoint 4 from the conversation, not from a separate dashboard."""
    full_run = cl.user_session.get("full_run")
    if full_run is None:
        await cl.Message(
            content="I don't have a finished run in this conversation to vary yet.",
            author="BEACON",
        ).send()
        return
    await cl.make_async(_offer_what_if)(full_run)


@cl.action_callback("starter")
async def on_starter(action: cl.Action) -> None:
    prompt = str(action.payload.get("prompt", ""))
    if not prompt:
        return
    await cl.Message(content=prompt, author="You", type="user_message").send()
    await _dispatch(prompt)
