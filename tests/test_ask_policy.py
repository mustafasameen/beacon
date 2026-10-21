"""ask_person asks a person only about value-laden choices.

Every question names the recorded choice it decides. A technical choice is varied by the sweep and
its effect measured, and a rule choice is settled by the standard it cites, so asking a person
about either spends their attention on something the run already settles. Those questions are
refused, and the refusal is kept in the manifest notes. A name that is not recorded yet is
recorded as value-laden by the ask itself.
"""

from __future__ import annotations

import pytest

from beacon.agent.toolbelt import make_ask_person_tool
from beacon.agent.tools import ToolError, make_record_choice_tool
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement


def _manifest(*choices: Choice) -> Manifest:
    manifest = Manifest(prompt="rank the tracts of a made-up county by flood risk")
    for choice in choices:
        manifest.record_choice(choice)
    return manifest


QUESTION = "Should the score average tracts or take their median?"


def _choice(name: str, kind: ChoiceKind, *, stage: str = "analysis") -> Choice:
    settled_by = Settlement.RULE if kind is ChoiceKind.RULE else Settlement.DEFAULT
    return Choice(
        stage=stage,
        name=name,
        taken="mean",
        alternatives=["median"],
        kind=kind,
        settled_by=settled_by,
        rationale="the mean keeps every tract's contribution",
        question=QUESTION if kind is ChoiceKind.VALUE else "",
    )


def _ask(name: str | None = "aggregation", **extra) -> dict:
    payload = {
        "question": "Should the score average tracts or take their median?",
        "options": ["mean", "median"],
        "recommended": "mean",
        "gap_kind": "value_laden",
        "why": "the two put different tracts at the top",
    }
    if name is not None:
        payload["name"] = name
    payload.update(extra)
    return payload


def _answerer(pick: str):
    """An answerer that says what it was shown, so a test can tell whether anyone was asked."""
    seen: list[dict] = []

    def answer(payload: dict) -> str:
        seen.append(payload)
        return pick

    return answer, seen


def test_a_technical_choice_is_refused_and_nobody_is_asked():
    manifest = _manifest(_choice("aggregation", ChoiceKind.TECHNICAL))
    answerer, seen = _answerer("median")
    tool = make_ask_person_tool(manifest, answerer=answerer)

    with pytest.raises(ToolError) as caught:
        tool.handler(_ask())

    message = str(caught.value)
    assert "measured, not asked" in message
    assert "value-laden with its question" in message
    assert seen == []
    recorded = manifest.choices[0]
    assert recorded.kind is ChoiceKind.TECHNICAL
    assert recorded.settled_by is Settlement.DEFAULT
    assert recorded.taken == "mean"


def test_a_rule_choice_is_refused_and_nobody_is_asked():
    manifest = _manifest(_choice("aggregation", ChoiceKind.RULE))
    answerer, seen = _answerer("median")
    tool = make_ask_person_tool(manifest, answerer=answerer)

    with pytest.raises(ToolError) as caught:
        tool.handler(_ask())

    assert "rule choice" in str(caught.value)
    assert "measured, not asked" in str(caught.value)
    assert seen == []
    assert manifest.choices[0].kind is ChoiceKind.RULE


def test_the_refusal_is_recorded_in_the_manifest_notes():
    manifest = _manifest(_choice("aggregation", ChoiceKind.TECHNICAL))
    tool = make_ask_person_tool(manifest)

    with pytest.raises(ToolError):
        tool.handler(_ask())

    refusals = [n for n in manifest.notes if n.startswith("ask_person: refused")]
    assert len(refusals) == 1
    assert "'aggregation'" in refusals[0]
    assert "technical" in refusals[0]
    assert "nobody was asked" in refusals[0]


def test_a_recorded_choice_is_found_by_its_identifier_form():
    """The agent may record 'aggregation-method' and ask about 'aggregation_method'."""
    manifest = _manifest(_choice("aggregation-method", ChoiceKind.TECHNICAL))
    tool = make_ask_person_tool(manifest)

    with pytest.raises(ToolError, match="measured, not asked"):
        tool.handler(_ask(name="aggregation_method"))


def test_a_value_choice_is_asked_and_the_answer_lands_on_that_choice():
    manifest = _manifest(_choice("aggregation", ChoiceKind.VALUE))
    answerer, seen = _answerer("median")
    tool = make_ask_person_tool(manifest, answerer=answerer)

    result = tool.handler(_ask())

    assert len(seen) == 1
    assert seen[0]["name"] == "aggregation"
    assert result["answered_by"] == "human"
    assert result["choice_name"] == "aggregation"
    assert len(manifest.choices) == 1, "the answer must land on the recorded choice, not beside it"
    answered = manifest.choices[0]
    assert answered.name == "aggregation"
    assert answered.kind is ChoiceKind.VALUE
    assert answered.settled_by is Settlement.HUMAN
    assert answered.taken == "median"
    assert answered.alternatives == ["mean"]
    assert answered.stage == "analysis", "the choice keeps the stage it was recorded at"


def test_an_unrecorded_choice_is_recorded_as_value_laden():
    manifest = _manifest()
    tool = make_ask_person_tool(manifest)

    result = tool.handler(_ask(name="flood_scope"))

    assert result["choice_name"] == "flood_scope"
    assert [c.name for c in manifest.choices] == ["flood_scope"]
    recorded = manifest.choices[0]
    assert recorded.kind is ChoiceKind.VALUE
    assert recorded.settled_by is Settlement.DEFAULT
    assert recorded.taken == "mean"
    assert recorded.alternatives == ["median"]
    assert recorded.question == _ask()["question"]
    assert any("flood_scope" in n for n in manifest.notes)


def test_a_question_that_names_no_choice_is_refused():
    answerer, seen = _answerer("median")
    tool = make_ask_person_tool(_manifest(), answerer=answerer)

    for name in (None, "", "   ", "42"):
        with pytest.raises(ToolError, match="requires 'name'"):
            tool.handler(_ask(name=name))

    assert seen == []


def test_the_name_is_a_required_field_of_the_tool():
    tool = make_ask_person_tool(_manifest())

    assert "name" in tool.input_schema["required"]


def test_a_refused_technical_choice_recorded_again_as_value_laden_is_asked():
    """The way out the refusal names: record the choice as value-laden with its question."""
    manifest = _manifest(_choice("aggregation", ChoiceKind.TECHNICAL))
    answerer, seen = _answerer("median")
    ask = make_ask_person_tool(manifest, answerer=answerer)
    record = make_record_choice_tool(manifest=manifest, stage="analysis")

    with pytest.raises(ToolError):
        ask.handler(_ask())
    record.handler(
        {
            "name": "aggregation",
            "taken": "mean",
            "alternatives": ["median"],
            "kind": "value",
            "rationale": "averaging and the median favour different neighbourhoods",
            "question": "Should the score average tracts or take their median?",
        }
    )
    result = ask.handler(_ask())

    assert len(seen) == 1
    assert result["answered_by"] == "human"
    assert len(manifest.choices) == 1
    assert manifest.choices[0].kind is ChoiceKind.VALUE
    assert manifest.choices[0].settled_by is Settlement.HUMAN


def test_the_existing_guards_still_run_before_the_choice_is_looked_up():
    """A malformed question is refused for what is wrong with it, whatever the choice."""
    manifest = _manifest(_choice("aggregation", ChoiceKind.TECHNICAL))
    tool = make_ask_person_tool(manifest)

    with pytest.raises(ToolError, match="at least two concrete"):
        tool.handler(_ask(options=["mean"]))
    with pytest.raises(ToolError, match="not among"):
        tool.handler(_ask(recommended="mode"))
    assert manifest.notes == []


# -- the same decision under another name, a person's answer, and what the record keeps ------


def test_options_that_are_a_technical_choice_under_another_name_are_refused():
    manifest = _manifest(_choice("aggregation", ChoiceKind.TECHNICAL))
    answerer, seen = _answerer("median")
    tool = make_ask_person_tool(manifest, answerer=answerer)

    with pytest.raises(ToolError) as caught:
        tool.handler(_ask(name="how_to_combine"))

    assert "'aggregation'" in str(caught.value) and "another name" in str(caught.value)
    assert seen == []
    assert [c.name for c in manifest.choices] == ["aggregation"], "nothing new is recorded"
    assert any("its options are those of 'aggregation'" in n for n in manifest.notes)


def test_a_value_choice_a_person_settled_is_not_asked_again():
    settled = _choice("aggregation", ChoiceKind.VALUE)
    settled.settled_by = Settlement.HUMAN
    settled.taken, settled.alternatives = "median", ["mean"]
    manifest = _manifest(settled)
    answerer, seen = _answerer("mean")
    tool = make_ask_person_tool(manifest, answerer=answerer)

    result = tool.handler(_ask(question="Average or median, for the made-up county?"))

    assert seen == [], "a person who has answered is not asked again"
    assert result["answer"] == "median" and result["asked_again"] is False
    assert manifest.choices[0].taken == "median"
    assert any("it was not re-asked" in n for n in manifest.notes)


def test_replacing_a_recorded_value_choices_options_keeps_the_old_ones_in_the_notes():
    manifest = _manifest(_choice("aggregation", ChoiceKind.VALUE))
    tool = make_ask_person_tool(manifest, answerer=lambda _p: "trimmed mean")

    tool.handler(_ask(options=["mean", "trimmed mean", "median"]))

    assert manifest.choices[0].taken == "trimmed mean"
    note = next(n for n in manifest.notes if "was recorded as 'mean'" in n)
    assert "['median']" in note and "'trimmed mean'" in note


def test_a_refused_ask_does_not_leave_its_declared_question_blocking_the_analysis():
    from beacon.agent.preflight import Preflight

    preflight = Preflight(declared=True, open_questions=[QUESTION])
    manifest = _manifest(_choice("aggregation", ChoiceKind.TECHNICAL))
    tool = make_ask_person_tool(manifest, preflight=preflight)

    with pytest.raises(ToolError) as caught:
        tool.handler(_ask())

    assert preflight.outstanding == []
    assert preflight.refused == {QUESTION}
    preflight.require_ready()
    assert "no longer blocks run_code" in str(caught.value)
    assert "carry on with the analysis" in str(caught.value)


def test_record_choice_never_overwrites_an_answer_a_person_gave():
    settled = _choice("aggregation", ChoiceKind.VALUE)
    settled.settled_by = Settlement.HUMAN
    settled.taken, settled.alternatives = "median", ["mean"]
    manifest = _manifest(settled)
    record = make_record_choice_tool(manifest=manifest, stage="analysis")

    result = record.handler({
        "name": "aggregation", "taken": "mean", "alternatives": ["median"], "kind": "technical",
        "rationale": "the agent's own preference",
    })

    kept = manifest.choices[0]
    assert (kept.taken, kept.kind, kept.settled_by) == (
        "median", ChoiceKind.VALUE, Settlement.HUMAN
    )
    assert "Their answer stands" in result["note"]
    assert any("was not applied" in n for n in manifest.notes)
