"""A person's own words are bound to an alternative, never left behind the recommendation.

An answer that is not one of the options used to be kept as said while the agent's recommendation
stood, and the analysis ran on the recommendation. The person had answered and the run had done
something else, and nothing in the result said so. Now the words are handed to the agent, which
must bind them -- to the offered option they mean, or to a new alternative that carries them --
and until it has, no code runs. Whatever it binds them to, the report shows the words beside it.
Every run, question and number here is invented; the model is a scripted fake.
"""

from __future__ import annotations

import json

import pytest

from beacon.agent.analyst import AnalysisFailed, run_analyst
from beacon.agent.asking import ScriptedPerson
from beacon.agent.preflight import Preflight
from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import ToolError
from beacon.agent.toolbelt import AskState, make_ask_person_tool
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionSandbox
from tests.test_fork import (
    MODEL, OPTIONS, PROMPT, QUESTION, _workspace, ask, bind, code, declare, done,
)
from tests.test_agent import FakeClient, message, text_block, tool_use_block
from tests.test_run_batch import _spec, _used, batch

WORDS = "Protect the tracts with the most households first."
NEW_ALTERNATIVE = "households first, then exposure"


def _asked(**kwargs):
    manifest = Manifest(run_id="t", prompt="t")
    preflight = Preflight(declared=True, open_questions=[QUESTION])
    state = AskState()
    tool = make_ask_person_tool(
        manifest, answerer=lambda payload: WORDS, preflight=preflight, ask_state=state, **kwargs)
    result = tool.handler({
        "name": "weighting", "question": QUESTION, "options": OPTIONS,
        "recommended": OPTIONS[0], "gap_kind": "value_laden"})
    return tool, manifest, preflight, state, result


def test_an_answer_that_is_no_option_waits_for_the_agent_to_bind_it():
    _tool, manifest, preflight, state, result = _asked()

    assert result["needs_binding"] is True and result["answer"] is None
    assert result["said"] == WORDS and "bind_answer_to" in result["note"]
    assert "bind_with" not in result, "there is no value to read yet"
    held = manifest.choices[0]
    assert (held.binding, held.said, held.settled_by) == ("pending", WORDS, Settlement.DEFAULT)
    assert preflight.unbound == {"weighting": WORDS}
    assert "weighting" in state.pending and state.answered == []
    # Nothing computes while it waits, even though the question was asked.
    with pytest.raises(ToolError, match="in their own words"):
        preflight.require_ready()


def test_binding_to_an_offered_option_the_words_mean():
    tool, manifest, preflight, state, _ = _asked()

    result = tool.handler({"name": "weighting", "bind_answer_to": " Weigh Vulnerability Most "})

    assert result["answer"] == OPTIONS[1] and result["bound_as"] == "option"
    assert result["bind_with"] == f"weighting = beacon_ws.choice('weighting', {OPTIONS[1]!r})"
    bound = manifest.choices[0]
    assert bound.taken == OPTIONS[1] and bound.alternatives == [OPTIONS[0]]
    assert (bound.binding, bound.said, bound.settled_by) == ("option", WORDS, Settlement.HUMAN)
    assert bound.kind is ChoiceKind.VALUE
    assert preflight.unbound == {} and state.pending == {} and len(state.answered) == 1
    preflight.asked.add(QUESTION)
    preflight.require_ready()


def test_binding_to_a_new_alternative_keeps_every_option_as_an_alternative():
    tool, manifest, _preflight, _state, _ = _asked()

    result = tool.handler({"name": "weighting", "bind_answer_to": NEW_ALTERNATIVE})

    assert result["bound_as"] == "new" and result["answer"] == NEW_ALTERNATIVE
    assert "branch on this exact value" in result["note"]
    bound = manifest.choices[0]
    assert bound.taken == NEW_ALTERNATIVE and bound.taken != OPTIONS[0]
    assert bound.alternatives == OPTIONS, "the recommendation is one the sweep can still run"
    assert (bound.binding, bound.said, bound.settled_by) == ("new", WORDS, Settlement.HUMAN)
    assert any(WORDS in n and "new alternative" in n for n in manifest.notes)


def test_a_new_number_is_a_new_alternative_not_the_second_option():
    manifest = Manifest(run_id="t", prompt="t")
    tool = make_ask_person_tool(manifest, answerer=lambda payload: "weight it toward the coast")
    tool.handler({"name": "weighting", "question": QUESTION, "options": [0.5, 0.2],
                  "recommended": 0.5, "gap_kind": "value_laden"})

    tool.handler({"name": "weighting", "bind_answer_to": 2})

    assert manifest.choices[0].taken == 2 and manifest.choices[0].binding == "new"


def test_asking_again_while_words_wait_does_not_replace_them():
    tool, manifest, _preflight, _state, _ = _asked()

    with pytest.raises(ToolError, match="already answered 'weighting' in their own words"):
        tool.handler({"name": "weighting", "question": QUESTION, "options": OPTIONS,
                      "recommended": OPTIONS[0], "gap_kind": "value_laden"})
    assert manifest.choices[0].said == WORDS


def test_there_is_nothing_to_bind_unless_a_person_spoke_in_their_own_words():
    manifest = Manifest(run_id="t", prompt="t")
    tool = make_ask_person_tool(manifest, answerer=lambda payload: payload["options"][0])
    tool.handler({"name": "weighting", "question": QUESTION, "options": OPTIONS,
                  "recommended": OPTIONS[0], "gap_kind": "value_laden"})

    with pytest.raises(ToolError, match="no answer is waiting to be bound"):
        tool.handler({"name": "weighting", "bind_answer_to": OPTIONS[1]})
    with pytest.raises(ToolError, match="no answer is waiting"):
        tool.handler({"name": "something_else", "bind_answer_to": "x"})
    assert manifest.choices[0].taken == OPTIONS[0] and manifest.choices[0].settled_by is Settlement.HUMAN


def test_the_agent_recording_the_choice_itself_does_not_lose_the_words():
    _tool, manifest, _preflight, _state, _ = _asked()

    manifest.record_choice(Choice(
        stage="analyst", name="weighting", taken=OPTIONS[0], alternatives=[OPTIONS[1]],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT, rationale="its own"))

    kept = manifest.choices[0]
    assert (kept.said, kept.binding) == (WORDS, "pending")


# -- through a whole run ---------------------------------------------------------------------


def _run(tmp_path, responses, answerer):
    workspace = _workspace(tmp_path / "ws")
    manifest = Manifest(prompt=PROMPT)
    runtime = AgentRuntime(client=FakeClient(responses), model=MODEL, max_steps=10)
    with ExecutionSandbox(timeout=60, workdir=workspace.directory) as sandbox:
        return run_analyst(
            prompt=PROMPT, runtime=runtime, manifest=manifest, workspace=workspace,
            sandbox=sandbox, repair=False, answerer=answerer), manifest


def test_a_planted_unmatched_answer_ends_bound_to_a_named_alternative_never_the_recommendation(
    tmp_path,
):
    person = ScriptedPerson(WORDS)
    run, manifest = _run(
        tmp_path,
        [declare(), ask(), code("early"), bind(NEW_ALTERNATIVE), code("late"), done()],
        person)

    early, late = [c for c in run.tool_calls if c.name == "run_code"]
    assert early.is_error and "in their own words" in early.output
    assert late.is_error is False and late.output["ok"] is True
    assert (tmp_path / "ws" / "result.csv").exists()

    [final] = manifest.choices
    assert final.taken == NEW_ALTERNATIVE and final.taken != OPTIONS[0]
    assert (final.binding, final.said, final.settled_by) == ("new", WORDS, Settlement.HUMAN)
    assert final.binding != "pending"
    assert not any("never bound" in n for n in manifest.notes)


def test_the_agent_may_bind_to_an_option_it_names_and_the_choice_says_so(tmp_path):
    run, manifest = _run(
        tmp_path, [declare(), ask(), bind(OPTIONS[1]), code(), done()], ScriptedPerson(WORDS))

    [final] = manifest.choices
    assert (final.taken, final.binding) == (OPTIONS[1], "option")
    assert final.said == WORDS and run.tool_calls[-1].output["ok"] is True


def test_words_that_are_never_bound_are_said_so_and_no_cell_ran_on_the_recommendation(tmp_path):
    with pytest.raises(AnalysisFailed) as raised:
        _run(tmp_path, [declare(), ask(), code("c1"), code("c2"), done()], ScriptedPerson(WORDS))

    manifest = raised.value.manifest
    assert [c.is_error for c in raised.value.result.tool_calls if c.name == "run_code"] == [True, True]
    assert not (tmp_path / "ws" / "result.csv").exists()
    assert any("never bound" in n and WORDS in n for n in manifest.notes)
    assert manifest.choices[0].binding == "pending"


def test_the_transcript_records_how_the_words_were_bound(tmp_path):
    from beacon.agent.runlog import events_for

    run, manifest = _run(
        tmp_path, [declare(), ask(), bind(NEW_ALTERNATIVE), code(), done()], ScriptedPerson(WORDS))
    full = type("FullRun", (), {"analyst": run, "manifest": manifest, "arm": "beacon"})()

    [choice] = [e for e in events_for(full) if e["event"] == "choice"]
    assert (choice["said"], choice["binding"], choice["taken"]) == (WORDS, "new", NEW_ALTERNATIVE)


# -- the report ------------------------------------------------------------------------------

REPORT_CODE = (
    "import beacon_ws\n"
    "import pandas as pd\n"
    "t = pd.DataFrame({'GEOID': ['a', 'b', 'c'], 'svi': [0.9, 0.2, 0.5], "
    "'eal': [0.1, 0.8, 0.4]})\n"
    "w = beacon_ws.choice('weighting', 0.5)\n"
    "t['score'] = t['svi'] * w + t['eal'] * (1 - w)\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'units', geometry_from=None,\n"
    "    headline='the first unit carries the most')\n"
)


def _report_client(bound: bool):
    ask_turn = _used(message(stop_reason="tool_use", content=[tool_use_block(
        "a1", "ask_person",
        {"name": "weighting", "question": QUESTION, "options": [0.5, 0.2], "recommended": 0.5,
         "gap_kind": "value_laden", "why": "the units reorder"})]), 1200, 120)
    declare_turn = _used(message(stop_reason="tool_use", content=[tool_use_block(
        "d1", "declare_open_questions",
        {"has_open_questions": True, "questions": [QUESTION]})]), 1000, 100)
    binding = [_used(message(stop_reason="tool_use", content=[tool_use_block(
        "b1", "ask_person", {"name": "weighting", "bind_answer_to": 0.9})]), 1300, 60)]
    return FakeClient([
        declare_turn, ask_turn, *(binding if bound else []),
        _used(message(stop_reason="tool_use", content=[
            tool_use_block("r1", "run_code", {"code": REPORT_CODE})]), 1500, 300),
        _used(message(stop_reason="end_turn", content=[text_block("done")]), 1600, 40),
    ])


def test_the_report_shows_the_persons_words_beside_the_value_they_were_bound_to(tmp_path):
    spec = _spec(tmp_path / "run", person={"priority": WORDS})
    result = batch.run_one(spec, client_factory=lambda _route: _report_client(bound=True))

    assert result["status"] == "ok", result.get("error")
    report = (tmp_path / "run" / "report.md").read_text()
    assert f'they said: "{WORDS}"' in report
    assert "the analysis used **0.9**" in report and "bound their words to as a new alternative" in report
    assert "ran on the recommendation instead" not in report
    # Recorded as a person's answer, by the person's own scripted rule.
    [asked] = [q for q in result["questions"] if q["stage"] == "analysis"]
    assert asked["rule"] == "priority" and "answered_by" not in asked
    [manifest_file] = (tmp_path / "run").glob("manifest-*.json")
    manifest = json.loads(manifest_file.read_text())
    [choice] = [c for c in manifest["choices"] if c["name"] == "weighting"]
    assert (choice["settled_by"], choice["binding"], choice["said"]) == ("human", "new", WORDS)
