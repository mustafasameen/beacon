"""The agent must say what the request leaves open before it computes anything.

This exists because asking politely did not work. On a live run whose request said "I have not
decided how much more", the agent recorded a choice and carried on without asking. The gate
caught it afterwards, so a person was consulted -- but only once the analysis had been built on
the agent's own guess at the parameter which, when measured, explained *all* of the variance in
the answer.
"""

from __future__ import annotations

import pytest

from beacon.agent.preflight import Preflight, make_declare_tool
from beacon.agent.tools import ToolError
from beacon.manifest import Manifest


def _manifest() -> Manifest:
    return Manifest(run_id="t", prompt="t")


def test_nothing_computes_before_the_agent_has_declared():
    with pytest.raises(ToolError, match="before you compute anything"):
        Preflight().require_ready()


def test_declaring_nothing_open_lets_the_analysis_proceed():
    preflight, manifest = Preflight(), _manifest()
    make_declare_tool(preflight, manifest).handler({"has_open_questions": False})

    preflight.require_ready()
    assert any("settles its own value questions" in n for n in manifest.notes)


def test_declaring_something_open_blocks_until_it_has_been_asked():
    preflight, manifest = Preflight(), _manifest()
    make_declare_tool(preflight, manifest).handler(
        {
            "has_open_questions": True,
            "questions": ["How much should vulnerability count against dollar losses?"],
        }
    )

    with pytest.raises(ToolError, match="have not asked about them"):
        preflight.require_ready()

    preflight.asked.add("How much should vulnerability count against dollar losses?")
    preflight.require_ready()


def test_saying_something_is_open_without_naming_it_is_refused():
    with pytest.raises(ToolError, match="listed no questions"):
        make_declare_tool(Preflight(), _manifest()).handler({"has_open_questions": True})


def test_listing_questions_while_claiming_nothing_is_open_is_refused():
    with pytest.raises(ToolError, match="If a reasonable analyst"):
        make_declare_tool(Preflight(), _manifest()).handler(
            {"has_open_questions": False, "questions": ["how much?"]}
        )


def test_asking_a_rephrased_version_of_a_declared_question_counts():
    """The agent declares in one turn and asks several turns later; it will not have kept the
    wording. Refusing to proceed over a rephrasing enforces punctuation, not consultation."""
    from beacon.agent.toolbelt import make_ask_person_tool

    preflight, manifest = Preflight(), _manifest()
    make_declare_tool(preflight, manifest).handler(
        {
            "has_open_questions": True,
            "questions": ["How should vulnerability be weighed against economic loss?"],
        }
    )
    ask = make_ask_person_tool(manifest, preflight=preflight)
    ask.handler(
        {
            "name": "vulnerability_weight",
            "question": "How much should protecting vulnerable people count against dollar loss?",
            "options": [0.5, 0.8],
            "recommended": 0.5,
            "gap_kind": "value_laden",
        }
    )

    preflight.require_ready()


def test_one_answer_can_settle_several_declared_questions(tmp_path):
    """An answer that decides two declared questions must not force the second to be asked.

    Live: a person answered "weight expected annual loss by hospital bed capacity", and the gate
    then made the agent ask "should bed capacity factor into the ranking?" -- which its own
    narration flagged as already answered. The person is asked twice and the same decision lands
    in the record twice, once human-settled and once defaulted.
    """
    from beacon.agent.preflight import Preflight
    from beacon.agent.toolbelt import make_ask_person_tool
    from beacon.manifest import Manifest

    manifest = Manifest(run_id="t", prompt="which hospitals are most exposed")
    preflight = Preflight(
        declared=True,
        open_questions=[
            "Which measure of earthquake risk should count most?",
            "Should hospital bed capacity factor into the ranking?",
        ],
    )
    tool = make_ask_person_tool(
        manifest, answerer=lambda payload: payload["options"][0], preflight=preflight
    )

    tool.handler({
        "name": "earthquake_risk_measure",
        "question": "Which measure of earthquake risk should count most?",
        "options": ["Loss weighted by bed capacity", "Loss alone"],
        "recommended": "Loss alone",
        "gap_kind": "value_laden",
        "why": "different positions about what matters",
        "also_settles": ["Should hospital bed capacity factor into the ranking?"],
    })

    assert preflight.outstanding == [], "the subsumed question must not still be outstanding"
    assert any("was settled by the answer to" in n for n in manifest.notes)


def test_a_question_nothing_settles_is_still_outstanding(tmp_path):
    """Check the checker: without also_settles the second question still has to be asked."""
    from beacon.agent.preflight import Preflight
    from beacon.agent.toolbelt import make_ask_person_tool
    from beacon.manifest import Manifest

    preflight = Preflight(
        declared=True,
        open_questions=["Which measure of risk?", "Which flood types to include?"],
    )
    tool = make_ask_person_tool(
        Manifest(run_id="t", prompt="p"),
        answerer=lambda payload: payload["options"][0],
        preflight=preflight,
    )

    tool.handler({
        "name": "risk_measure",
        "question": "Which measure of risk?",
        "options": ["a", "b"],
        "recommended": "a",
        "gap_kind": "value_laden",
        "why": "w",
    })

    assert preflight.outstanding == ["Which flood types to include?"]
