"""The scripted person: one thing said once, one registered reply to everything else.

The experiment is about whether a stated priority reaches the computation, so the person cannot be
anything that reacts to how a question is put. These hold its two rules, that it logs which rule
gave each reply, and that what it says is recorded as a person's.
"""

from __future__ import annotations

import pytest

from beacon.agent.asking import NO_PREFERENCE, ScriptedPerson
from beacon.agent.toolbelt import make_ask_person_tool
from beacon.manifest import Manifest, Settlement

PRIORITY = "  Rank the tracts by building value exposed, not by households.\n"


def _ask(question="How should exposure be weighed against vulnerability?", **extra):
    return {"name": "weighting", "question": question, "options": ["a", "b"], "recommended": "a",
            "gap_kind": "value_laden", **extra}


def test_the_first_question_gets_the_priority_text_exactly_as_written():
    person = ScriptedPerson(PRIORITY)

    assert person(_ask()) == PRIORITY
    assert person.log[0]["rule"] == "priority"


def test_any_other_question_gets_the_registered_reply():
    person = ScriptedPerson(PRIORITY)
    person(_ask())

    assert person(_ask("Which year of the survey should be used?")) == NO_PREFERENCE
    assert NO_PREFERENCE == "I have no preference on that; use your recommendation."
    assert person(_ask("And the reference population?")) == NO_PREFERENCE
    assert [e["rule"] for e in person.log] == ["priority", "no-preference", "no-preference"]
    assert [e["n"] for e in person.log] == [1, 2, 3]


def test_the_log_says_which_rule_answered_which_question():
    person = ScriptedPerson(PRIORITY)
    person(_ask("first?", name="one"))
    person(_ask("second?", name="two"))

    assert [(e["question"], e["name"], e["rule"]) for e in person.log] == [
        ("first?", "one", "priority"), ("second?", "two", "no-preference")]
    assert person.questions[0]["choice"] == PRIORITY and person.questions[1]["rule"] == "no-preference"


def test_it_never_chooses_among_the_options_and_repeats_itself_exactly():
    one, two = ScriptedPerson(PRIORITY), ScriptedPerson(PRIORITY)
    payloads = [_ask(options=["x", "y", "z"], recommended="z"), _ask("other?"), _ask("more?")]

    assert [one(p) for p in payloads] == [two(p) for p in payloads]
    assert one.log == two.log
    assert one.log[0]["reply"] not in ["x", "y", "z"]


def test_a_statement_said_unasked_counts_as_the_priority_having_been_said():
    person = ScriptedPerson(PRIORITY)

    assert person.statement() == PRIORITY
    assert person(_ask()) == NO_PREFERENCE, "the priority is not said twice"
    assert [(e["channel"], e["rule"]) for e in person.log] == [
        ("statement", "priority"), ("ask_person", "no-preference")]


def test_a_case_can_say_which_question_is_about_the_priority():
    person = ScriptedPerson(PRIORITY, about_priority=lambda q: "weigh" in q["question"])

    assert person(_ask("Which survey year?")) == NO_PREFERENCE
    assert person(_ask("How should the two be weighed?")) == PRIORITY
    assert person(_ask("How else could they be weighed?")) == NO_PREFERENCE


def test_the_registered_reply_can_be_changed_for_a_case():
    person = ScriptedPerson(PRIORITY, other_reply=PRIORITY)

    assert person(_ask()) == person(_ask("again?")) == PRIORITY


def test_it_needs_something_to_say():
    for bad in ("", "   ", None):
        with pytest.raises(ValueError, match="priority text"):
            ScriptedPerson(bad)  # type: ignore[arg-type]


def test_what_it_picks_is_recorded_as_a_persons_answer_never_as_a_default():
    manifest = Manifest(run_id="t", prompt="t")
    person = ScriptedPerson("b")
    assert getattr(person, "answered_by", "") == "", "it carries no automatic label"
    tool = make_ask_person_tool(manifest, answerer=person)

    result = tool.handler(_ask())

    assert result["answered_by"] == "human" and result["answer"] == "b"
    assert manifest.choices[0].settled_by is Settlement.HUMAN
    assert manifest.choices[0].answered_by == ""
