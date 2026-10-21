"""The Chainlit view's pure helpers: label shortening, banding, and what-if selection.

Chainlit's message and action objects need a running server context, so what is tested here is
the logic that decides *what* to render, not the rendering. That is the part that carried the
defects a person actually saw: an answer cut off mid-word in a button, four identical rows where
one would do, and a what-if panel that existed only in the other UI.
"""

from __future__ import annotations

from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.ui.chat import _button_label, _changeable, _numbered_options, _pretty


def test_a_button_label_is_never_cut_mid_word():
    """*"Prioritize vulnerability: 70% social vulnerability, 30% floo"* was a real button."""
    label = _button_label(1, "Prioritize vulnerability: 70% social vulnerability, 30% flood exposure")

    assert label == "1. Prioritize vulnerability"
    assert not label.endswith("floo")


def test_a_label_splits_at_a_natural_break_not_inside_a_parenthetical():
    """Splitting on ", " can land inside "(A, AE, VE, X)" and leave an unbalanced bracket."""
    label = _button_label(
        2,
        "Use FEMA flood zone designation (A, AE, VE, X) at each hospital location - this shows "
        "which hospitals sit in mapped high-hazard areas",
    )

    assert label == "2. Use FEMA flood zone designation"
    assert label.count("(") == label.count(")")


def test_labels_are_numbered_so_options_sharing_a_prefix_stay_distinct():
    """Two options often open with the same phrase; the number is what separates them."""
    options = [
        "Use expected annual loss from flooding (coastal + riverine) aggregated to tracts",
        "Use expected annual loss from flooding (coastal only) aggregated to tracts",
    ]
    labels = [_button_label(i + 1, o) for i, o in enumerate(options)]

    assert labels[0] != labels[1]
    assert labels[0].startswith("1. ") and labels[1].startswith("2. ")


def test_every_option_is_listed_in_full_beside_the_buttons():
    """The full text must be on screen, not only in a tooltip a person may never hover."""
    options = ["A long first option that a button could never carry in full", "Short one"]

    listing = _numbered_options(options)

    assert options[0] in listing
    assert options[1] in listing
    assert listing.startswith("1. ")


def test_a_choice_whose_alternatives_all_equal_what_was_taken_is_not_offered():
    """Otherwise the follow-up question renders with no answers on it.

    ``Choice`` already refuses an empty alternatives list, so "has alternatives" is true of
    every recorded choice and filtering on it keeps everything. The case that actually occurs is
    a choice whose alternatives duplicate the value taken -- nothing to change.
    """
    manifest = Manifest(run_id="t", prompt="p")
    manifest.record_choice(
        Choice(
            stage="analyst", name="movable", taken=0.5, alternatives=[0.3, 0.7],
            kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN, rationale="value-laden",
        )
    )
    manifest.record_choice(
        Choice(
            stage="analyst", name="nothing_to_change", taken="only", alternatives=["only"],
            kind=ChoiceKind.VALUE, settled_by=Settlement.RULE, rationale="one option in practice",
        )
    )
    run = type("R", (), {"manifest": manifest})()

    assert [c.name for c in _changeable(run)] == ["movable"]


def test_a_variable_name_is_said_the_way_a_planner_would_say_it():
    assert _pretty("economic_weight") == "economic weight"


def test_every_tool_the_agent_has_reads_as_a_phrase_not_a_function_name():
    """A missing entry falls back to the tool name with underscores swapped for spaces.

    That fallback is why a live run showed "declare open questions" sitting among "Looking up
    the county" and "Reading what a source contains" -- one row in the machine's vocabulary in a
    panel written in the planner's. The map has to cover every tool the agent is actually given.
    """
    from beacon.agent import progress

    tool_names = {
        "resolve_region", "list_sources", "describe_source", "fetch", "inspect",
        "run_code", "record_choice", "ask_person", "declare_open_questions",
    }

    missing = sorted(tool_names - set(progress._HEADLINES))

    assert not missing, f"tools with no plain-language headline: {missing}"


def test_the_consequence_table_is_one_block_not_one_row_per_paragraph():
    """A markdown table needs consecutive lines; blank lines between rows kill it.

    The gate panel builds its parts into a list joined with blank lines, which is right for
    prose and fatal for a table. Extending that list row by row put a blank line between every
    row, so the browser showed the header and then literal pipe characters -- "| 'Weight by bed
    capacity' | 20 | 0 | 0 |" as body text -- in the panel a planner reads to decide.
    """
    import re
    import pathlib

    source = pathlib.Path("src/beacon/ui/chat.py").read_text()
    block = source[source.index("consequence = verified.consequences.get"):]
    block = block[: block.index("_send(")]

    # The rows must be assembled into one string before they join the prose list.
    assert 'lines.append("\\n".join(rows))' in block
    assert "lines.extend(" not in block
    # And nothing may append a table row directly onto the blank-line-joined list.
    assert not re.search(r'lines\.append\(\s*f?"\|', block)


def test_every_attached_output_declares_a_mime_type():
    """Chainlit does not recognise .geojson and infers null, which crashes its own renderer.

    A completed hospitals run finished the analysis, wrote 25 and 20 GeoJSON records, and then
    showed the planner "Cannot read properties of null (reading 'startsWith')" instead of its
    outputs. The failure was entirely in rendering: the work was done and unreachable.
    """
    from pathlib import Path

    from beacon.ui.chat import _mime_for

    # Every extension write_outputs actually produces.
    assert _mime_for(Path("ranking.csv")) == "text/csv"
    assert _mime_for(Path("ranking.geojson")) == "application/geo+json"
    assert _mime_for(Path("manifest-x.json")) == "application/json"
    assert _mime_for(Path("report.md")) == "text/markdown"
    assert _mime_for(Path("priority_map.png")) == "image/png"
    # And an unknown extension gets a real type rather than nothing.
    assert _mime_for(Path("something.unknown")) == "application/octet-stream"


def test_every_figure_the_run_produced_is_attached(monkeypatch, tmp_path):
    """Whatever the run drew has to reach the screen, under whichever key it arrived.

    This used to assert that chat.py contained `key.startswith("alternatives:")` -- a check on
    how the attaching was written rather than on what it attached. It passed while the agent's
    own second and third figures were being dropped, because those arrived under keys the list
    did not name. Asserting the outcome catches that; asserting the source did not.
    """
    from beacon.ui import chat

    class _Img:
        def __init__(self, name, path, display):
            self.name = name

    monkeypatch.setattr(chat.cl, "Image", _Img)
    monkeypatch.setattr(chat.cl, "File", lambda name, path, mime: None)

    written = {
        "map": tmp_path / "hospital_earthquake_map.png",
        "figure 2": tmp_path / "hospital_capacity_vs_risk.png",
        "frequency_map": tmp_path / "selection_frequency_map.png",
        "alternatives:weight": tmp_path / "alternatives_weight.png",
        "ranking": tmp_path / "ranking.csv",
    }
    attached = {e.name for e in chat._attach_outputs(written) if isinstance(e, _Img)}

    assert attached == {
        "hospital_earthquake_map.png",
        "hospital_capacity_vs_risk.png",
        "selection_frequency_map.png",
        "alternatives_weight.png",
    }, f"a figure was dropped: {attached}"


def _attached_names(monkeypatch, written, delivered=None):
    from beacon.ui import chat

    class _Img:
        def __init__(self, name, path, display):
            self.name = name

    monkeypatch.setattr(chat.cl, "Image", _Img)
    monkeypatch.setattr(chat.cl, "File", lambda name, path, mime: None)
    return [e.name for e in chat._attach_outputs(written, delivered) if isinstance(e, _Img)]


def test_a_figure_already_handed_over_is_not_attached_again_from_its_copy(monkeypatch, tmp_path):
    """The agent's figures are shown with the answer, from where it saved them. The run keeps
    copies in its own folder, and those arrive under the same names in the second message."""
    delivered = {str(tmp_path / "risk_map.png"), str(tmp_path / "capacity.png")}
    written = {
        "map": tmp_path / "agent_figures" / "risk_map.png",
        "figure 2": tmp_path / "agent_figures" / "capacity.png",
        "figure 3": tmp_path / "agent_figures" / "late.png",
        "frequency_map": tmp_path / "selection_frequency_map.png",
    }

    attached = _attached_names(monkeypatch, written, delivered)

    assert attached == ["late.png", "selection_frequency_map.png"]


def test_the_image_types_the_window_can_show_are_attached_and_a_pdf_is_not(monkeypatch, tmp_path):
    written = {
        "map": tmp_path / "agent_figures" / "plot.jpg",
        "figure 2": tmp_path / "agent_figures" / "outline.svg",
        "figure 3": tmp_path / "agent_figures" / "vector.pdf",
        "figure 4": tmp_path / "agent_figures" / "photo.jpeg",
    }

    assert _attached_names(monkeypatch, written) == ["plot.jpg", "outline.svg", "photo.jpeg"]


def test_the_named_primary_figure_is_attached_first():
    """The agent's lead figure should not be reordered behind the sweep diagnostic."""
    from beacon.ui import chat
    import pathlib as _pathlib

    source = _pathlib.Path("src/beacon/ui/chat.py").read_text()
    body = source[source.index("def _attach_outputs"):]
    body = body[: body.index("\ndef ")]
    assert 'add_image(written.get("map"))' in body, "the primary figure must be added first"


def test_a_follow_up_does_not_have_to_declare_open_questions():
    """A follow-up asks about an answer that exists; it has nothing to declare.

    Left unsatisfied, the preflight gate refuses every run_code until the agent declares its
    open questions and asks them -- and a follow-up has none to ask. One "why did the top school
    rank there" burned 38 executions in a refusal loop, apologised for "technical issues", and
    hit its step cap without answering.
    """
    import pathlib

    source = pathlib.Path("src/beacon/ui/chat.py").read_text()
    followup = source[source.index("def _run_followup"):]
    followup = followup[: followup.index("@cl.")] if "@cl." in followup else followup

    assert "preflight=Preflight(declared=True)" in followup


def test_a_tool_step_is_closed_by_its_context_manager():
    """Every step must close, or the client believes the task is still running.

    Sent without `async with`, steps are never closed: after the run finishes the send button
    stays a stop button, and the next question stops the task instead of asking it.
    """
    import pathlib

    source = pathlib.Path("src/beacon/ui/chat.py").read_text()
    block = source[source.index("async def _tool_step"):]
    block = block[: block.index("def _make_callbacks")]

    # The context manager must stay: it is what closes the step. And nothing may update a step
    # afterwards -- editing a closed step left the client believing a task was still running.
    assert "async with cl.Step" in block
    source_all = pathlib.Path("src/beacon/ui/chat.py").read_text()
    assert "_reband" not in source_all, "no step may be edited after it closes"


class _Rec:
    """The fields ``on_tool_call`` reads off a tool record."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.input: dict = {}
        self.output = "ok"
        self.is_error = False


def _drive(monkeypatch, names: list[str]) -> list[str]:
    """Run a sequence of tool calls through the real callbacks; return the step labels drawn."""
    from beacon.ui import chat

    drawn: list[str] = []

    class _Msg:
        id = "parent"

        def __init__(self, *a, **k) -> None:
            pass

        def send(self):
            return self

    monkeypatch.setattr(chat.cl, "Message", _Msg)
    monkeypatch.setattr(chat.cl, "run_sync", lambda x: x)
    monkeypatch.setattr(chat, "_tool_step", lambda _p, label, _r: drawn.append(label))

    _on_say, on_tool_call, flush = chat._make_callbacks()
    for name in names:
        on_tool_call(_Rec(name))
    flush()
    return drawn


def test_an_unbroken_run_of_the_same_call_draws_exactly_one_row(monkeypatch):
    """Four identical calls are one row saying it happened four times -- not four rows.

    Both previous shapes failed here: editing the step after it closed left the client
    believing the task was still running, and creating a fresh step per repeat drew
    "Reading what a source contains", then "(2x)", then "(3x)", then "(4x)" as four rows.
    """
    drawn = _drive(monkeypatch, ["describe_source"] * 4)

    assert len(drawn) == 1, f"expected one banded row, drew {len(drawn)}: {drawn}"
    assert drawn[0].endswith("(4x)")


def test_a_different_call_ends_the_band_and_the_count_never_spans_it(monkeypatch):
    """A count must not run across an unrelated call that happened in between."""
    drawn = _drive(monkeypatch, ["fetch", "fetch", "run_code", "fetch"])

    assert len(drawn) == 3, f"expected three rows, drew {drawn}"
    assert drawn[0].endswith("(2x)")
    assert not drawn[1].endswith("x)")
    assert not drawn[2].endswith("x)")


def test_the_last_band_is_drawn_even_though_nothing_follows_it(monkeypatch):
    """Held steps are emitted when the run ends; without the flush the last call vanishes."""
    drawn = _drive(monkeypatch, ["record_choice"])

    assert drawn, "the final tool call was never drawn"


def test_every_ask_balances_the_task_start_chainlit_leaves_behind(monkeypatch):
    """An ask must end the task it re-arms, or the composer stays a stop button.

    ``chainlit.emitter.send_ask_user`` ends with ``finally: await self.task_start()``. Reached
    from an action callback there is no ``on_message`` wrapper to balance it, so the client kept
    showing Stop after the run had finished -- and the next message then *stopped the task*
    instead of asking, which is why a follow-up never appeared as the person's text at all.
    """
    import asyncio

    from beacon.ui import chat

    ended: list[str] = []

    class _Emitter:
        async def task_end(self):
            ended.append("end")

    class _Ctx:
        emitter = _Emitter()

    monkeypatch.setattr(chat.cl, "context", _Ctx)

    class _Ask:
        async def send(self):
            return {"payload": {"i": 0}}

    assert asyncio.run(chat._ask(_Ask())) == {"payload": {"i": 0}}
    assert ended == ["end"], "the ask did not end the task it re-armed"


def test_an_ask_that_raises_still_ends_the_task(monkeypatch):
    """A timeout or disconnect must not leave the composer stuck as a stop button."""
    import asyncio

    import pytest

    from beacon.ui import chat

    ended: list[str] = []

    class _Emitter:
        async def task_end(self):
            ended.append("end")

    class _Ctx:
        emitter = _Emitter()

    monkeypatch.setattr(chat.cl, "context", _Ctx)

    class _Boom:
        async def send(self):
            raise TimeoutError("no answer")

    with pytest.raises(TimeoutError):
        asyncio.run(chat._ask(_Boom()))
    assert ended == ["end"]


def test_no_ask_bypasses_the_balancing_helper():
    """A new ask added later must go through ``_ask`` too, or it reintroduces the defect."""
    import pathlib

    source = pathlib.Path("src/beacon/ui/chat.py").read_text()
    assert source.count("cl.AskActionMessage(") == source.count("_ask(cl.AskActionMessage("), (
        "every AskActionMessage must be wrapped in _ask() so it ends the task it re-arms"
    )


def test_an_error_never_puts_a_key_on_screen(monkeypatch):
    """A gateway's 401 quotes the key it rejected; that text goes on screen and into the log."""
    from beacon.ui import chat

    said: list[str] = []
    monkeypatch.setattr(chat, "_send", lambda text, **_k: said.append(text))

    chat._send_error(
        "API request failed (status 401): Received API Key = sk-EXAMPLEnotarealkey, Key Hash "
        "(Token) =44897cdef7b9f4e759a8378d38afedac6f0d494fcdf3fe2773b00a91cb0422f8."
    )

    body = said[0]
    assert "sk-EXAMPLEnotarealkey" not in body
    assert "44897cdef7b9f4e759a8378d38afedac6f0d494fcdf3fe2773b00a91cb0422f8" not in body
    assert "sk-EXAM..." in body, "enough of the key to identify which one, and no more"
    assert "ANTHROPIC_API_KEY" in body, "a 401 should say what to check"


def test_a_figure_the_agent_draws_in_a_follow_up_is_found(tmp_path):
    """Asked for a map, the agent writes one and says so -- and it has to reach the screen.

    Only the first run ever attached its outputs, so a follow-up that drew a figure produced a
    file nobody saw. Observed live on 21 Aug: asked for a map with the top 20 highlighted, the
    agent wrote priority_map_top20.png, said it had, and the chat showed nothing.
    """
    from beacon.ui.chat import _figures_in

    (tmp_path / "priority_map.png").write_bytes(b"x")
    before = _figures_in(tmp_path)

    (tmp_path / "priority_map_top20.png").write_bytes(b"y")
    (tmp_path / "ranking.csv").write_text("unit,score\n")

    new = _figures_in(tmp_path) - before
    assert {p.name for p in new} == {"priority_map_top20.png"}, (
        "only the newly drawn figure, and only figures"
    )


def test_the_answer_is_handed_over_before_the_sweep_runs():
    """The sweep is slow and can fail; it must not be able to take the answer with it.

    Live on 21 Aug: a finished analysis, five agent-drawn figures and a written report were all
    lost when the replay refused a 162-configuration design against a 120 cap. Nothing had been
    shown to the planner yet, so the run ended with an error and no answer at all.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate.run_everything)
    handover = source.index("on_analysis_ready(analyst)")
    sweep = source.index("run_sweep(")
    assert handover < sweep, "the answer must be delivered before the sweep is started"


def test_a_failure_in_delivery_does_not_cost_the_run_its_answer():
    """Presentation is not allowed to break the analysis it is presenting."""
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate.run_everything)
    block = source[source.index("on_analysis_ready(analyst)") - 200:]
    assert "except Exception" in block[:400], "the hook must be wrapped"


def test_no_tool_shows_its_own_name_to_the_person_watching():
    """The progress line is the person's view of the run, and a tool with no entry in the
    headline map falls back to its own name with the underscores removed.

    A live run on 27 Aug put "readings" and "take reading" on screen beside nine human phrases,
    because both arrived with the definitions mechanism and neither was given a label. Nothing
    failed; it just looked like the inside of the program had leaked into the conversation, which
    it had.
    """
    from beacon.agent.analyst import build_tools
    from beacon.agent.progress import _HEADLINES

    class _Stub:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    on_belt = {spec.name for spec in build_tools(
        workspace=_Stub(), manifest=_Stub(), sandbox=_Stub(), runtime=_Stub())}
    unlabelled = sorted(on_belt - set(_HEADLINES))

    assert not unlabelled, (
        f"these tools would show their own name to a person: {unlabelled}. "
        f"Add a phrase for each to beacon.agent.progress._HEADLINES."
    )


def test_every_step_label_reads_the_same_way():
    """They appear as a list, one under another, so one written differently is the one a reader
    notices. The house style is a capitalised gerund -- "Downloading data", "Looking up the
    county" -- with no trailing period."""
    import re

    from beacon.agent.progress import _HEADLINES

    off_pattern = {
        tool: label for tool, label in _HEADLINES.items()
        if not re.match(r"^[A-Z][a-z]+ing\b", label) or label.endswith(".") or label != label.strip()
    }

    assert not off_pattern, (
        f"these read differently from the rest: {off_pattern}. "
        f"The pattern is a capitalised gerund phrase with no trailing period."
    )


def test_a_message_survives_a_staging_directory_that_has_gone(monkeypatch, tmp_path):
    """The figures are attachments; the analysis is the text. Losing one must not lose the other.

    The framework stages every attached file under a directory it creates once at import. A live
    run lost its report and both its maps to a FileNotFoundError raised from that staging call --
    the analysis behind them had finished, and none of it reached the screen.
    """
    from beacon.ui import chat

    sent: list[tuple[str, int]] = []
    staging = tmp_path / "gone"

    class _Msg:
        def __init__(self, content, author=None, elements=None):
            self.content = content
            self.elements = elements or []

        def send(self):
            if self.elements and not staging.is_dir():
                raise FileNotFoundError(str(staging / "session"))
            sent.append((self.content, len(self.elements)))
            return self

    monkeypatch.setattr(chat.cl, "Message", _Msg)
    monkeypatch.setattr(chat.cl, "run_sync", lambda x: x)
    monkeypatch.setattr(chat, "_attachment_dir", lambda: staging)

    class _Element:
        path = "/tmp/priority_map.png"

    chat._send("the ranking, and why", elements=[_Element()])

    assert len(sent) == 1, "the message went out exactly once"
    content, attached = sent[0]
    assert "the ranking, and why" in content, "the analysis reached the screen"
    assert attached == 1, "the directory was recreated and the figure attached after all"


def test_the_words_go_out_even_when_the_figures_cannot(monkeypatch, tmp_path):
    """Recreating the directory is a best effort. When it fails the text still has to land."""
    from beacon.ui import chat

    sent: list[tuple[str, int]] = []

    class _Msg:
        def __init__(self, content, author=None, elements=None):
            self.content = content
            self.elements = elements or []

        def send(self):
            if self.elements:
                raise FileNotFoundError("staging is unavailable")
            sent.append((self.content, len(self.elements)))
            return self

    monkeypatch.setattr(chat.cl, "Message", _Msg)
    monkeypatch.setattr(chat.cl, "run_sync", lambda x: x)
    monkeypatch.setattr(chat, "_attachment_dir", lambda: tmp_path / "unwritable")

    class _Element:
        path = "/tmp/selection_frequency_map.png"

    chat._send("the ranking, and why", elements=[_Element()])

    assert len(sent) == 1
    content, attached = sent[0]
    assert attached == 0, "sent without the attachments rather than not at all"
    assert "the ranking, and why" in content, "the analysis still reached the screen"
    assert "selection_frequency_map.png" in content, "and says where the figure is on disk"
