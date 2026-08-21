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


def test_the_alternatives_maps_are_attached():
    """`write_outputs` keys them "alternatives:<choice>", built with an f-string.

    Worth pinning: a grep for the literal `written["alternatives` finds nothing, so this loop
    reads as dead code and is one careless cleanup away from being deleted.
    """
    import pathlib as _pathlib

    source = _pathlib.Path("src/beacon/agent/orchestrate.py").read_text()
    consumer = _pathlib.Path("src/beacon/ui/chat.py").read_text()

    assert 'written[f"alternatives:{decision.choice}"]' in source
    assert 'key.startswith("alternatives:")' in consumer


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
