"""The evidence arms: held-out evidence in the prompt, tags on choices, and full rankings.

A request can carry a file of evidence about the analyst's judgement calls. The plain agent and
the BEACON agent are each shown it as one block of text appended to their prompt; the BEACON agent
also tags its recorded choices with the family of the evidence each belongs to, and is reminded
once if it leaves a family untagged. Every sweep also writes the whole ranking of each
configuration. What these tests hold fixed is the control: with no evidence file, the prompts, the
tool belts and the outputs are what they were at 1162738. Every county, number, file and model here
is invented; the model is a scripted fake and nothing reaches the network.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import importlib.util
import inspect
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from beacon.agent import checkpoint
from beacon.agent import evidence as ev_mod
from beacon.agent.analyst import (
    PLAIN_SYSTEM,
    SYSTEM,
    AnalysisFailed,
    build_tools,
    run_analyst,
)
from beacon.agent.orchestrate import sweep_full_rows, write_sweep_full
from beacon.agent.preflight import Preflight
from beacon.agent.replay import ReplayResult
from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import ToolError, make_record_choice_tool
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from beacon.verify.run_copy import report_for_reading
from tests.test_agent import FakeClient, message, text_block, tool_use_block
from tests.test_run_batch import CODE, REQUEST, _scripted_client, _used, batch
from tests.test_save_guard import FRAME, SAVE

REPLAY_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_full_rankings.py"
DOCS = Path(__file__).resolve().parents[1] / "docs" / "evidence_arm.md"

#: The fixture file. Two families; the second has a tie on the mean, and an interval whose low end
#: rounds to minus zero.
EVIDENCE = {
    "version": 1,
    "as_of": "2024-09-20",
    "county": "12057",
    "outcome": "flood damage",
    "metric": "AUC",
    "n_events": 12,
    "n_counties": 7,
    "families": {
        "exposure_measure": {
            "question": "Which exposure measure ranks tracts best?",
            "alternatives": {
                "area": {"label": "Share of the tract in the flood zone", "mean": 0.7149,
                         "lo": 0.6, "hi": 0.8},
                "eal": {"label": "Expected annual loss", "mean": 0.55, "lo": 0.5, "hi": 0.6},
                "depth": {"label": "Modelled flood depth", "mean": 0.71, "lo": 0.66, "hi": 0.76},
            },
            "not_beaten": ["depth", "area"],
        },
        "common_scale": {
            "question": "How should measures be put on a common scale?",
            "alternatives": {
                "pct": {"label": "Percentile rank", "mean": 0.66, "lo": 0.6, "hi": 0.7},
                "z": {"label": "Z-score", "mean": 0.5, "lo": -0.004, "hi": 0.58},
                "minmax": {"label": "Min-max", "mean": 0.66, "lo": 0.61, "hi": 0.71},
            },
            "not_beaten": [],
        },
    },
}

GOLDEN = """\
Evidence from earlier floods in other counties
This was computed before this request from 12 past flood events in 7 other counties; none is about this county. Each alternative is scored by how much of the later flood damage fell in the tracts it ranks highest (AUC: higher is better, about 0.5 is a random order), averaged over the events, with a 95% interval. "Not beaten" marks the alternatives that no other alternative beats with an interval excluding zero. Whether this evidence applies here is your judgement.

Which exposure measure ranks tracts best?
- Share of the tract in the flood zone: 0.71 [0.60, 0.80]  not beaten
- Modelled flood depth: 0.71 [0.66, 0.76]  not beaten
- Expected annual loss: 0.55 [0.50, 0.60]

How should measures be put on a common scale?
- Min-max: 0.66 [0.61, 0.71]
- Percentile rank: 0.66 [0.60, 0.70]
- Z-score: 0.50 [0.00, 0.58]"""

CHECKLIST = (
    "Before you write the analysis code, record each of these decisions with record_choice, with "
    "its alternatives, wherever your analysis makes it: which exposure measure; which flood "
    "components (riverine or inland, coastal, or both); how measures are put on a common scale before they "
    "are combined (percentile rank, min-max, z-score, log then min-max); the weights of any "
    "combination; how missing values are handled; which tracts are excluded. When a decision "
    "belongs to a family in the evidence above, set evidence_family and map every value you list "
    "to the library's name for it in library_alternatives."
)

#: What the prompts, the belts and the choice tool were at 1162738, as hashes computed there.
SYSTEM_SHA = "7352dc0abb78c54c330023947517e739a438f65e5d9c7d27b36a11ef1feb5c96"
PLAIN_SYSTEM_SHA = "f9f1b9c2867f75396739147916bc7261d57124fad363030a2a69b00a380b83f8"
BEACON_BELT_SHA = "b40cee277a50c7b89012454e5154dd61132c056915d98ecc9a9b47822eda84d5"
PLAIN_BELT_SHA = "3914513b7a4f9189fd2c8feb0b4f9475b8ac3c75dd51603881be286cbe6f10be"
RECORD_CHOICE_SHA = "4a90725db8b1c72b680ada594c0a9b076db39842fff986d0884535e9767f1cf1"
BEACON_TOOLS = [
    "list_sources", "describe_source", "readings", "take_reading", "resolve_region", "fetch",
    "inspect", "run_code", "record_choice", "ask_person", "declare_open_questions",
]
PLAIN_TOOLS = ["list_sources", "describe_source", "resolve_region", "fetch", "inspect", "run_code"]

BINDS_ONE = FRAME + "exposure = beacon_ws.choice('exposure', 'depth')\n" + SAVE
BINDS_BOTH = (
    FRAME + "exposure = beacon_ws.choice('exposure', 'depth')\n"
    "scale = beacon_ws.choice('scale', 'pct')\n" + SAVE
)
SAVES_PLAIN = FRAME + SAVE


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def belt_sha(tools) -> str:
    return sha(json.dumps([[t.name, t.description, t.input_schema] for t in tools], sort_keys=True))


@pytest.fixture
def evidence_file(tmp_path) -> Path:
    path = tmp_path / "evidence" / "harris.json"
    path.parent.mkdir()
    path.write_text(json.dumps(EVIDENCE))
    return path


def _ev() -> dict:
    return copy.deepcopy(EVIDENCE)


# -- the file and the block ------------------------------------------------------------------


def test_the_block_is_rendered_exactly_as_specified():
    assert ev_mod.render_evidence(_ev()) == GOLDEN


def test_the_block_depends_only_on_the_file(tmp_path):
    path = tmp_path / "e.json"
    path.write_text(json.dumps(EVIDENCE))
    again = tmp_path / "again.json"
    again.write_text(json.dumps(EVIDENCE, indent=4))

    assert ev_mod.render_evidence(ev_mod.load_evidence(path)) == GOLDEN
    assert ev_mod.render_evidence(ev_mod.load_evidence(again)) == GOLDEN


def _broken(**changes):
    value = _ev()
    for path, new in changes.items():
        target = value
        keys = path.split("__")
        for key in keys[:-1]:
            target = target[key]
        if new is ...:
            del target[keys[-1]]
        else:
            target[keys[-1]] = new
    return value


@pytest.mark.parametrize(
    ("broken", "fragment"),
    [
        (_broken(version=2), "version"),
        (_broken(as_of="2024-9-20"), "as_of"),
        (_broken(as_of="2024-13-40"), "calendar date"),
        (_broken(county="1205"), "county"),
        (_broken(county=12057), "county"),
        (_broken(outcome=""), "outcome"),
        (_broken(metric=...), "metric"),
        (_broken(n_events=0), "n_events"),
        (_broken(n_events=2.5), "n_events"),
        (_broken(n_counties=True), "n_counties"),
        (_broken(families={}), "families is empty"),
        (_broken(families__common_scale__question=""), "question"),
        (_broken(families__common_scale__alternatives={}), "alternatives is empty"),
        (_broken(families__common_scale__alternatives__z__mean="high"), "mean"),
        (_broken(families__common_scale__alternatives__z__lo=float("nan")), "lo"),
        (_broken(families__common_scale__alternatives__z__lo=0.9), "lo (0.9) is above hi"),
        (_broken(families__common_scale__alternatives__z__label=...), "label"),
        (_broken(families__common_scale__not_beaten=["pct", "log"]), "'log'"),
        (_broken(families__common_scale__not_beaten="pct"), "not_beaten"),
        (_broken(families__common_scale__not_beaten=...), "not_beaten"),
    ],
)
def test_a_file_that_does_not_fit_the_schema_is_refused_with_the_reason(broken, fragment, tmp_path):
    path = tmp_path / "e.json"
    path.write_text(json.dumps(broken))

    with pytest.raises(ev_mod.EvidenceError, match="e.json") as raised:
        ev_mod.load_evidence(path)
    assert fragment in str(raised.value)


def test_a_file_that_is_not_json_or_not_there_is_refused(tmp_path):
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ev_mod.EvidenceError, match="not valid JSON"):
        ev_mod.load_evidence(tmp_path / "bad.json")
    with pytest.raises(ev_mod.EvidenceError, match="cannot be read"):
        ev_mod.load_evidence(tmp_path / "absent.json")


# -- the default path is untouched -------------------------------------------------------------


def test_with_no_evidence_the_prompts_and_belts_are_what_they_were(tmp_path):
    assert sha(SYSTEM) == SYSTEM_SHA and sha(PLAIN_SYSTEM) == PLAIN_SYSTEM_SHA
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        belts = {
            arm: build_tools(
                workspace=Workspace(tmp_path), manifest=Manifest(run_id="t", prompt="p"),
                sandbox=sandbox, runtime=AgentRuntime(client=FakeClient([]), max_steps=4),
                repair=False, arm=arm)
            for arm in ("beacon", "plain")
        }

    assert [t.name for t in belts["beacon"]] == BEACON_TOOLS
    assert [t.name for t in belts["plain"]] == PLAIN_TOOLS
    assert belt_sha(belts["beacon"]) == BEACON_BELT_SHA
    assert belt_sha(belts["plain"]) == PLAIN_BELT_SHA
    record = next(t for t in belts["beacon"] if t.name == "record_choice")
    assert sha(json.dumps([record.description, record.input_schema], sort_keys=True)) == (
        RECORD_CHOICE_SHA)
    assert "evidence_family" not in record.input_schema["properties"]


def _system_of(client) -> str:
    system = client.messages.calls[0]["system"]
    return system if isinstance(system, str) else system[0]["text"]


def _analyse(tmp_path, responses, *, arm="beacon", evidence=None, max_steps=14):
    client = FakeClient(responses)
    manifest = Manifest(run_id="t", prompt="rank three made-up units")
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        try:
            run = run_analyst(
                prompt="rank three made-up units",
                runtime=AgentRuntime(client=client, max_steps=max_steps),
                manifest=manifest, workspace=Workspace(tmp_path), sandbox=sandbox, repair=False,
                preflight=Preflight(declared=True), arm=arm, evidence=evidence,
            )
        except AnalysisFailed as failed:
            run = failed
    return run, client, manifest


def _code(block_id, code):
    return message(stop_reason="tool_use", content=[tool_use_block(block_id, "run_code",
                                                                   {"code": code})])


def _done(text="done"):
    return message(stop_reason="end_turn", content=[text_block(text)])


def _record(block_id, name, taken, alternatives, **extra):
    return message(stop_reason="tool_use", content=[tool_use_block(block_id, "record_choice", {
        "name": name, "taken": taken, "alternatives": alternatives, "kind": "technical",
        "rationale": "made up", **extra})])


def test_with_no_evidence_the_written_prompt_is_the_prompt_as_it_was(tmp_path):
    _run, beacon, _m = _analyse(tmp_path / "b", [_code("c", FRAME + SAVE), _done()])
    _run, plain, _m = _analyse(tmp_path / "p", [_code("c", SAVES_PLAIN), _done()], arm="plain")

    assert _system_of(beacon) == SYSTEM and sha(_system_of(beacon)) == SYSTEM_SHA
    assert _system_of(plain) == PLAIN_SYSTEM and sha(_system_of(plain)) == PLAIN_SYSTEM_SHA
    assert {t["name"] for t in beacon.messages.calls[0]["tools"]} == set(BEACON_TOOLS)
    assert {t["name"] for t in plain.messages.calls[0]["tools"]} == set(PLAIN_TOOLS)


# -- the three arms --------------------------------------------------------------------------


def test_the_plain_evidence_arm_is_the_plain_prompt_and_belt_with_the_block(tmp_path):
    run, client, manifest = _analyse(
        tmp_path, [_code("c", SAVES_PLAIN), _done()], arm="plain_evidence", evidence=_ev())

    assert not isinstance(run, AnalysisFailed)
    system = _system_of(client)
    assert system == PLAIN_SYSTEM.rstrip("\n") + "\n\n" + GOLDEN + "\n"
    assert CHECKLIST not in system
    assert {t["name"] for t in client.messages.calls[0]["tools"]} == set(PLAIN_TOOLS)
    assert manifest.choices == []


def test_the_beacon_arm_with_evidence_is_the_prompt_the_block_and_the_checklist(tmp_path):
    run, client, _manifest = _analyse(tmp_path, [
        _record("r1", "exposure", "depth", ["area"], evidence_family="exposure_measure",
                library_alternatives={"depth": "depth", "area": "area"}),
        _record("r2", "scale", "pct", ["z"], evidence_family="common_scale",
                library_alternatives={"pct": "pct", "z": "z"}),
        _code("c", BINDS_BOTH), _done(),
    ], evidence=_ev())

    assert not isinstance(run, AnalysisFailed)
    system = _system_of(client)
    assert system == SYSTEM.rstrip("\n") + "\n\n" + GOLDEN + "\n\n" + CHECKLIST + "\n"
    assert {t["name"] for t in client.messages.calls[0]["tools"]} == set(BEACON_TOOLS)


def test_the_block_is_the_same_words_in_both_arms(tmp_path):
    _r, plain, _m = _analyse(
        tmp_path / "p", [_code("c", SAVES_PLAIN), _done()], arm="plain_evidence",
        evidence=_ev())
    _r, beacon, _m = _analyse(tmp_path / "b", [
        _record("r1", "exposure", "depth", ["area"], evidence_family="exposure_measure",
                library_alternatives={"depth": "depth", "area": "area"}),
        _record("r2", "scale", "pct", ["z"], evidence_family="common_scale",
                library_alternatives={"pct": "pct", "z": "z"}),
        _code("c", BINDS_BOTH), _done(),
    ], evidence=_ev())

    in_plain = _system_of(plain).removeprefix(PLAIN_SYSTEM.rstrip("\n") + "\n\n")
    in_beacon = _system_of(beacon).removeprefix(SYSTEM.rstrip("\n") + "\n\n").removesuffix(
        "\n\n" + CHECKLIST + "\n")
    assert in_plain == in_beacon + "\n" == GOLDEN + "\n"


def test_the_plain_arm_is_shown_no_evidence_and_the_evidence_arm_needs_it(tmp_path):
    with pytest.raises(ValueError, match="needs an evidence file"):
        _analyse(tmp_path / "a", [_done()], arm="plain_evidence")
    with pytest.raises(ValueError, match="shown no evidence"):
        _analyse(tmp_path / "b", [_done()], arm="plain", evidence=_ev())


def test_the_choice_tool_takes_the_tags_only_in_a_run_with_evidence(tmp_path):
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        def belt(arm, evidence):
            return build_tools(
                workspace=Workspace(tmp_path), manifest=Manifest(run_id="t", prompt="p"),
                sandbox=sandbox, runtime=AgentRuntime(client=FakeClient([]), max_steps=4),
                repair=False, arm=arm, evidence=evidence)

        tagged, plain = belt("beacon", _ev()), belt("plain_evidence", _ev())

    assert [t.name for t in tagged] == BEACON_TOOLS
    assert [t.name for t in plain] == PLAIN_TOOLS and belt_sha(plain) == PLAIN_BELT_SHA
    properties = next(t for t in tagged if t.name == "record_choice").input_schema["properties"]
    assert properties["evidence_family"]["enum"] == ["exposure_measure", "common_scale"]
    assert "depth (Modelled flood depth)" in properties["library_alternatives"]["description"]
    assert "minmax (Min-max)" in properties["library_alternatives"]["description"]
    assert "null" in properties["library_alternatives"]["description"]
    assert "Which exposure measure ranks tracts best?" in properties["evidence_family"]["description"]
    untagged = next(t for t in belt("beacon", None) if t.name == "record_choice")
    assert sha(json.dumps([untagged.description, untagged.input_schema], sort_keys=True)) == (
        RECORD_CHOICE_SHA)


# -- the tags --------------------------------------------------------------------------------


def _tool(evidence=None):
    manifest = Manifest(run_id="t", prompt="p")
    return make_record_choice_tool(manifest=manifest, stage="analyst", evidence=evidence), manifest


def _payload(**extra):
    return {"name": "exposure", "taken": "depth", "alternatives": ["area", "eal"],
            "kind": "technical", "rationale": "made up", **extra}


def test_a_valid_tag_is_stored_on_the_choice_and_written_to_the_manifest():
    tool, manifest = _tool(_ev())

    result = tool.handler(_payload(
        evidence_family="exposure_measure",
        library_alternatives={"depth": "depth", "area": "area", "eal": None}))

    assert result["recorded"] is True
    [choice] = manifest.choices
    assert choice.evidence_family == "exposure_measure"
    assert choice.library_alternatives == {"depth": "depth", "area": "area", "eal": None}
    written = json.loads(json.dumps(manifest.to_dict()))["choices"][0]
    assert written["evidence_family"] == "exposure_measure"
    assert written["library_alternatives"] == {"depth": "depth", "area": "area", "eal": None}


def test_numbers_and_booleans_are_mapped_by_their_text():
    tool, manifest = _tool(_ev())

    tool.handler({"name": "weights", "taken": 0.5, "alternatives": [True, {"w": 1}, 2],
                  "kind": "technical", "rationale": "made up",
                  "evidence_family": "common_scale",
                  "library_alternatives": {"0.5": "pct", "true": None, "{\"w\": 1}": "z",
                                          "2": "minmax"}})

    assert manifest.choices[0].library_alternatives == {
        "0.5": "pct", "true": None, '{"w": 1}': "z", "2": "minmax"}


def test_a_choice_with_no_tags_is_written_without_the_fields():
    tool, manifest = _tool(_ev())
    tool.handler(_payload())

    [choice] = manifest.choices
    assert choice.evidence_family is None and choice.library_alternatives is None
    written = manifest.to_dict()["choices"][0]
    assert "evidence_family" not in written and "library_alternatives" not in written
    assert "evidence_path" not in manifest.to_dict()


@pytest.mark.parametrize(
    ("tags", "fragments"),
    [
        ({"evidence_family": "nope", "library_alternatives": {"depth": None, "area": None,
                                                              "eal": None}},
         ["'nope'", "exposure_measure, common_scale"]),
        ({"evidence_family": "exposure_measure",
          "library_alternatives": {"depth": "depth", "area": "areas", "eal": None}},
         ["'areas'", "area, eal, depth"]),
        ({"evidence_family": "exposure_measure",
          "library_alternatives": {"depth": "depth", "area": "area"}},
         ["missing 'eal'", "area, eal, depth"]),
        ({"evidence_family": "exposure_measure",
          "library_alternatives": {"depth": "depth", "area": "area", "eal": None, "flood": None}},
         ["'flood'", "did not record"]),
        ({"evidence_family": "exposure_measure"}, ["needs library_alternatives", "area, eal, depth"]),
        ({"library_alternatives": {"depth": None, "area": None, "eal": None}},
         ["needs evidence_family", "exposure_measure, common_scale"]),
        ({"evidence_family": "exposure_measure", "library_alternatives": ["depth"]},
         ["must be an object", "area, eal, depth"]),
    ],
)
def test_a_tag_that_does_not_fit_is_refused_and_the_error_lists_the_valid_keys(tags, fragments):
    tool, manifest = _tool(_ev())

    with pytest.raises(ToolError) as raised:
        tool.handler(_payload(**tags))
    for fragment in fragments:
        assert fragment in str(raised.value)
    assert manifest.choices == [], "a refused tag records nothing"


@pytest.mark.parametrize(
    "tags",
    [
        {"evidence_family": "exposure_measure"},
        {"library_alternatives": {"depth": "depth"}},
        {"evidence_family": "exposure_measure", "library_alternatives": {"depth": "depth"}},
    ],
)
def test_in_a_run_without_an_evidence_file_either_tag_is_an_error_that_says_so(tags):
    tool, manifest = _tool(None)

    with pytest.raises(ToolError, match="no evidence file|has none"):
        tool.handler(_payload(**tags))
    assert manifest.choices == []
    tool.handler(_payload(evidence_family=None))
    assert len(manifest.choices) == 1


def test_the_tags_survive_a_checkpoint_and_a_rebuild(tmp_path):
    tool, manifest = _tool(_ev())
    tool.handler(_payload(evidence_family="exposure_measure",
                          library_alternatives={"depth": "depth", "area": None, "eal": "eal"}))

    fresh = Manifest(run_id="t2", prompt="p")
    checkpoint.restore_manifest(fresh, manifest.to_dict())
    assert fresh.choices[0].evidence_family == "exposure_measure"
    assert fresh.choices[0].library_alternatives == {"depth": "depth", "area": None, "eal": "eal"}

    from beacon.agent.reverify import _choices_from_manifest

    [rebuilt] = _choices_from_manifest(manifest.to_dict())
    assert rebuilt.evidence_family == "exposure_measure"


# -- the end-of-run reminder -----------------------------------------------------------------

REMINDER = "None of the choices you recorded is tagged with these families"


def _reminders(client) -> list[str]:
    sent = []
    for call in client.messages.calls:
        for turn in call["messages"]:
            if turn["role"] != "user":
                continue
            content = turn["content"]
            if isinstance(content, str):
                sent.append(content)
            elif isinstance(content, list):
                sent += [b.get("text", "") for b in content if isinstance(b, dict)]
    return sorted({t for t in sent if t.startswith(REMINDER)})


def _exposure_tagged():
    return _record("r1", "exposure", "depth", ["area"], evidence_family="exposure_measure",
                   library_alternatives={"depth": "depth", "area": "area"})


def test_a_beacon_run_with_an_untagged_family_is_reminded_once_and_may_then_tag_it(tmp_path):
    run, client, manifest = _analyse(tmp_path, [
        _exposure_tagged(), _code("c1", BINDS_ONE), _done("first end"),
        _record("r2", "scale", "pct", ["z"], evidence_family="common_scale",
                library_alternatives={"pct": "pct", "z": "z"}),
        _code("c2", BINDS_BOTH), _done("second end"),
    ], evidence=_ev())

    assert not isinstance(run, AnalysisFailed)
    [reminder] = _reminders(client)
    assert "- common_scale: How should measures be put on a common scale?" in reminder
    assert "exposure_measure" not in reminder
    assert len(client.messages.calls) == 6
    assert sum("the agent was told once" in n and "common_scale" in n for n in manifest.notes) == 1
    assert not any(n.startswith("evidence:") for n in manifest.notes), "nothing was left"
    assert {c.evidence_family for c in manifest.choices} == {"exposure_measure", "common_scale"}


def test_the_reminder_is_given_once_and_the_run_may_then_end_with_a_family_left(tmp_path):
    run, client, manifest = _analyse(tmp_path, [
        _exposure_tagged(), _code("c1", BINDS_ONE), _done("first end"), _done("second end"),
    ], evidence=_ev())

    assert not isinstance(run, AnalysisFailed)
    assert len(_reminders(client)) == 1
    assert len(client.messages.calls) == 4, "after the reminder the run ended"
    assert "evidence: no recorded choice is tagged with common_scale; the agent was reminded once" in (
        manifest.notes)


def test_a_run_that_tagged_every_family_is_not_reminded(tmp_path):
    run, client, manifest = _analyse(tmp_path, [
        _exposure_tagged(),
        _record("r2", "scale", "pct", ["z"], evidence_family="common_scale",
                library_alternatives={"pct": "pct", "z": "z"}),
        _code("c1", BINDS_BOTH), _done(),
    ], evidence=_ev())

    assert not isinstance(run, AnalysisFailed)
    assert _reminders(client) == [] and len(client.messages.calls) == 4
    assert not any(n.startswith("evidence:") for n in manifest.notes)


def test_a_run_with_no_saved_result_gets_no_family_reminder(tmp_path):
    run, client, _manifest = _analyse(tmp_path, [_exposure_tagged(), _done()], evidence=_ev())

    assert isinstance(run, AnalysisFailed)
    assert _reminders(client) == []


def test_the_default_path_and_the_plain_arms_are_never_reminded(tmp_path):
    for arm, evidence in (("beacon", None), ("plain", None), ("plain_evidence", _ev())):
        directory = tmp_path / f"{arm}-{evidence is not None}"
        directory.mkdir()
        code = SAVES_PLAIN if arm != "beacon" else BINDS_ONE
        responses = [_code("c", code), _done()]
        if arm == "beacon":
            responses.insert(0, _record("r", "exposure", "depth", ["area"]))
        run, client, manifest = _analyse(directory, responses, arm=arm, evidence=evidence)

        assert not isinstance(run, AnalysisFailed), arm
        assert _reminders(client) == [], arm
        assert len(client.messages.calls) == len(responses), arm
        assert not any("evidence" in n or "tagged" in n for n in manifest.notes), arm


# -- requests and the batch ------------------------------------------------------------------


def _requests(tmp_path, evidence_ref, **extra) -> Path:
    path = tmp_path / "requests.json"
    path.write_text(json.dumps([{**REQUEST, "evidence": evidence_ref, **extra}]))
    return path


def test_a_request_names_its_evidence_by_an_absolute_or_a_relative_path(tmp_path, evidence_file):
    relative = batch.load_requests(_requests(tmp_path, "evidence/harris.json"))
    absolute = batch.load_requests(_requests(tmp_path, str(evidence_file)))

    assert relative[0]["evidence"] == absolute[0]["evidence"] == str(evidence_file.resolve())
    assert batch.load_requests(tmp_path / "requests.json")[0]["evidence"].endswith("harris.json")


def test_a_request_with_a_bad_evidence_file_stops_the_batch_before_it_starts(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_broken(county="x")))

    with pytest.raises(ValueError, match="request 0 .*flood-made-up.*county"):
        batch.load_requests(_requests(tmp_path, "bad.json"))
    with pytest.raises(ValueError, match="cannot be read"):
        batch.load_requests(_requests(tmp_path, "absent.json"))
    with pytest.raises(ValueError, match="not a file path"):
        batch.load_requests(_requests(tmp_path, 7))


def test_evidence_dated_after_the_request_is_refused(tmp_path, evidence_file):
    with pytest.raises(ValueError, match="later"):
        batch.load_requests(_requests(tmp_path, str(evidence_file), as_of="2024-09-19"))
    batch.load_requests(_requests(tmp_path, str(evidence_file), as_of="2024-09-20"))


def test_the_plain_evidence_arm_refuses_a_request_with_no_evidence_at_load_time(tmp_path, evidence_file):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps([REQUEST]))

    batch.load_requests(path)
    with pytest.raises(ValueError, match="plain_evidence arm shows each request its evidence"):
        batch.load_requests(path, arm="plain_evidence")
    with pytest.raises(ValueError, match="have none"):
        batch.run_batch([REQUEST], ["anthropic:claude-test"], out=tmp_path / "out",
                        arm="plain_evidence", execute=lambda *_: pytest.fail("a run started"))
    assert not (tmp_path / "out" / batch.LOG_NAME).exists()


def test_the_command_line_refuses_plain_evidence_without_evidence(tmp_path, monkeypatch, capsys):
    for name, value in (("ANTHROPIC_API_KEY", "anthropic-made-up-key-0001"),):
        monkeypatch.setenv(name, value)
    requests, prices = tmp_path / "requests.json", tmp_path / "prices.json"
    requests.write_text(json.dumps([REQUEST]))
    prices.write_text(json.dumps({"anthropic:claude-test": {"input": 1.0, "output": 5.0}}))

    code = batch.main(["--requests", str(requests), "--models", "anthropic:claude-test",
                       "--out", str(tmp_path / "out"), "--prices", str(prices), "--max-usd", "5",
                       "--arm", "plain_evidence"])

    assert code == 2 and "batch not started" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def _beacon_client():
    """The scripted agent of the batch tests, with one more end turn for the evidence reminder."""
    client = _scripted_client()
    client.messages._responses.append(
        _used(message(stop_reason="end_turn", content=[text_block("done again")]), 1700, 20))
    return client


def _plain_client():
    return FakeClient([
        _used(message(stop_reason="tool_use", content=[
            tool_use_block("r1", "run_code", {"code": CODE})]), 1500, 300),
        _used(message(stop_reason="end_turn", content=[text_block("done")]), 1600, 40),
    ])


def _run_batch(out, request, arm, make_client):
    seen = SimpleNamespace(clients=[], specs=[])

    def execute(spec, _timeout):
        seen.specs.append(spec)

        def factory(_route):
            client = make_client()
            seen.clients.append(client)
            return client

        return batch.run_one(spec, client_factory=factory)

    summary = batch.run_batch(
        [request], ["anthropic:claude-test"], out=out, top_k=2, max_steps=12,
        measure_noise_floor=False, arm=arm, execute=execute)
    run_dir = out / "flood-made-up" / batch.safe_name("anthropic:claude-test") / "rep1"
    return seen, summary, run_dir


@pytest.fixture(scope="module")
def evidence_runs(tmp_path_factory):
    """One BEACON batch run, one plain_evidence run and one plain run, all on one request."""
    root = tmp_path_factory.mktemp("evidence-runs")
    path = root / "harris.json"
    path.write_text(json.dumps(EVIDENCE))
    request = {**REQUEST, "evidence": str(path)}
    runs = {}
    for arm, make_client in (("beacon", _beacon_client), ("plain_evidence", _plain_client),
                             ("plain", _plain_client)):
        runs[arm] = _run_batch(root / arm, request, arm, make_client)
    return SimpleNamespace(root=root, path=path, runs=runs, request=request)


def test_a_beacon_run_shown_evidence_leaves_the_block_and_its_hash(evidence_runs):
    seen, summary, run_dir = evidence_runs.runs["beacon"]

    assert summary["ran"] == 1 and summary["failed"] == 0
    assert (run_dir / "evidence_block.txt").read_text() == GOLDEN
    md5 = hashlib.md5(evidence_runs.path.read_bytes()).hexdigest()
    done = json.loads((run_dir / batch.DONE_NAME).read_text())
    assert done["evidence_path"] == str(evidence_runs.path.resolve()) and done["evidence_md5"] == md5
    manifest = json.loads(next(run_dir.glob("manifest-*.json")).read_text())
    assert manifest["evidence_path"] == done["evidence_path"] and manifest["evidence_md5"] == md5
    assert seen.specs[0]["evidence"] == done["evidence_path"], "the spec a child reads names it"
    header = json.loads((run_dir / "transcript.jsonl").read_text().splitlines()[0])
    assert header["evidence_md5"] == md5
    system = _system_of(seen.clients[0])
    assert GOLDEN in system and system.endswith(CHECKLIST + "\n")
    assert any(n.startswith("evidence: no recorded choice is tagged with") for n in manifest["notes"])


def test_a_plain_evidence_run_leaves_the_block_the_arm_and_no_beacon_files(evidence_runs):
    seen, summary, run_dir = evidence_runs.runs["plain_evidence"]

    assert summary["ran"] == 1 and summary["failed"] == 0
    assert (run_dir / "evidence_block.txt").read_text() == GOLDEN
    done = json.loads((run_dir / batch.DONE_NAME).read_text())
    assert done["arm"] == "plain_evidence" and done["evidence_md5"]
    assert _system_of(seen.clients[0]) == PLAIN_SYSTEM.rstrip("\n") + "\n\n" + GOLDEN + "\n"
    for name in ("sweep.csv", "sweep_full.csv.gz", "review.json", "choice_effects.json"):
        assert not (run_dir / name).exists(), name
    assert json.loads((run_dir / "answer.json").read_text())["arm"] == "plain_evidence"
    assert json.loads((run_dir / "delivery.json").read_text())["arm"] == "plain_evidence"
    manifest = json.loads(next(run_dir.glob("manifest-*.json")).read_text())
    assert manifest["arm"] == "plain_evidence" and manifest["evidence_md5"] == done["evidence_md5"]
    header = json.loads((run_dir / "transcript.jsonl").read_text().splitlines()[0])
    assert header["arm"] == "plain_evidence"
    report = (run_dir / "report.md").read_text()
    assert "**Arm: plain_evidence.**" in report and "Not run: plain arm." in report
    seen_by_reader = report_for_reading(report).lower()
    for needle in ("plain arm", "arm:", "plain_evidence", "evidence_block", "not run"):
        assert needle not in seen_by_reader, needle


def test_the_plain_arm_is_shown_no_evidence_even_when_its_request_carries_one(evidence_runs):
    seen, _summary, run_dir = evidence_runs.runs["plain"]

    assert seen.specs[0]["request"]["evidence"] and "evidence" not in seen.specs[0]
    assert _system_of(seen.clients[0]) == PLAIN_SYSTEM
    assert not (run_dir / "evidence_block.txt").exists()
    done = json.loads((run_dir / batch.DONE_NAME).read_text())
    assert "evidence_path" not in done and "evidence_md5" not in done
    manifest = json.loads(next(run_dir.glob("manifest-*.json")).read_text())
    assert "evidence_path" not in manifest
    assert json.loads((run_dir / "answer.json").read_text())["arm"] == "plain"


def test_the_collector_carries_the_plain_evidence_arm(evidence_runs):
    from tests.test_collect_runs import collect

    runs, choices = collect.collect(evidence_runs.root / "plain_evidence")

    assert [row["arm"] for row in runs] == ["plain_evidence"]
    assert runs[0]["choices"] == 0 and choices == []


def test_a_batch_refuses_an_out_directory_that_holds_another_arm(evidence_runs, tmp_path):
    with pytest.raises(ValueError, match="an --out of its own"):
        batch.run_batch([evidence_runs.request], ["anthropic:claude-test"],
                        out=evidence_runs.root / "plain_evidence", arm="plain",
                        execute=lambda *_: pytest.fail("a run started"))


# -- the full ranking of every replayed configuration ----------------------------------------


def _table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_the_sweep_writes_every_unit_of_every_ranking_row_for_row_with_sweep_csv(evidence_runs):
    _seen, _summary, run_dir = evidence_runs.runs["beacon"]

    sweep = _table(run_dir / "sweep.csv")
    full = _table(run_dir / "sweep_full.csv.gz")

    assert list(full.columns) == [c for c in sweep.columns if c != "top_k"] + ["ranking"]
    assert len(full) == len(sweep) >= 2
    for column in ("weighting", "ok"):
        assert list(full[column]) == list(sweep[column])
    for top, ranking in zip(sweep["top_k"], full["ranking"]):
        units = ranking.split("|")
        assert len(units) == 3 and len(top.split("|")) == 2, "all three units, not the top two"
        assert "|".join(units[:2]) == top
    delivery = json.loads((run_dir / "delivery.json").read_text())
    assert delivery["written"]["sweep_full"] == "sweep_full.csv.gz"
    assert sorted(sweep.columns) == sorted(["weighting", "ok", "top_k"]), "sweep.csv is unchanged"


def test_a_failed_replay_has_an_empty_ranking_and_the_file_has_no_timestamp(tmp_path):
    good = ReplayResult(assignment={"w": 0.5}, ok=True,
                        ranking=pd.DataFrame({"unit": ["b", "a", "c"], "score": [3, 2, 1]}))
    bad = ReplayResult(assignment={"w": 0.2}, ok=False, ranking=None)
    rows = sweep_full_rows([good, bad], 2)

    assert rows == [{"w": 0.5, "ok": True, "ranking": "b|a|c"},
                    {"w": 0.2, "ok": False, "ranking": ""}]
    write_sweep_full(tmp_path / "a.csv.gz", rows)
    write_sweep_full(tmp_path / "b.csv.gz", rows)
    assert (tmp_path / "a.csv.gz").read_bytes() == (tmp_path / "b.csv.gz").read_bytes()
    assert gzip.open(tmp_path / "a.csv.gz", "rt").read().splitlines() == [
        "w,ok,ranking", "0.5,True,b|a|c", "0.2,False,"]


def test_the_plain_arms_write_no_sweep_full(evidence_runs):
    for arm in ("plain", "plain_evidence"):
        assert not (evidence_runs.runs[arm][2] / "sweep_full.csv.gz").exists()


def _replay():
    spec = importlib.util.spec_from_file_location("replay_full_rankings", REPLAY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["replay_full_rankings"] = module
    spec.loader.exec_module(module)
    return module


def checksums(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*")) if p.is_file()
    }


def test_the_replay_script_reproduces_the_sweep_and_leaves_the_run_untouched(
    evidence_runs, tmp_path, capsys
):
    run_dir = evidence_runs.runs["beacon"][2]
    before = checksums(run_dir)
    out = tmp_path / "replayed"

    code = _replay().main([str(run_dir), str(out)])

    shown = capsys.readouterr().out
    rows = len(_table(run_dir / "sweep.csv"))
    assert code == 0, shown
    assert f"matched    {rows}" in shown and "mismatched 0" in shown and "missing    0" in shown
    assert "run dir    unchanged" in shown
    assert checksums(run_dir) == before, "the run directory is byte for byte as it was"
    replayed = _table(out / "sweep_full.csv.gz")
    original = _table(run_dir / "sweep_full.csv.gz")
    assert list(replayed["ranking"]) == list(original["ranking"])
    assert list(replayed["weighting"]) == list(original["weighting"])


def test_the_replay_script_refuses_an_existing_out_dir_and_a_run_with_no_sweep(
    evidence_runs, tmp_path, capsys
):
    run_dir = evidence_runs.runs["beacon"][2]
    existing = tmp_path / "there"
    existing.mkdir()

    assert _replay().main([str(run_dir), str(existing)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert list(existing.iterdir()) == []
    plain_dir = evidence_runs.runs["plain"][2]
    assert _replay().main([str(plain_dir), str(tmp_path / "nowhere")]) == 2
    assert "no sweep.csv" in capsys.readouterr().err
    assert not (tmp_path / "nowhere").exists()


def test_the_replay_script_reports_a_mismatch_and_a_missing_row_and_exits_nonzero(
    evidence_runs, tmp_path, capsys
):
    tampered = tmp_path / "tampered"
    shutil.copytree(evidence_runs.runs["beacon"][2], tampered)
    table = _table(tampered / "sweep.csv")
    table.loc[0, "top_k"] = "|".join(reversed(table.loc[0, "top_k"].split("|")))
    extra = table.iloc[[1]].copy()
    extra["weighting"] = "0.123"
    table = pd.concat([table, extra], ignore_index=True)
    table.to_csv(tampered / "sweep.csv", index=False)
    before = checksums(tampered)

    code = _replay().main([str(tampered), str(tmp_path / "out")])

    shown = capsys.readouterr().out
    assert code == 1, shown
    assert "mismatched 1" in shown and "missing    1" in shown and "same units, different order" in shown
    assert checksums(tampered) == before


def test_the_replay_runs_offline_from_the_files_in_the_run_directory():
    from beacon.agent import reverify

    assert inspect.signature(ExecutionSandbox).parameters["allow_network"].default is False
    assert "allow_network" not in inspect.getsource(reverify)
    assert "allow_network" not in REPLAY_SCRIPT.read_text().split('"""', 2)[2]


# -- the plain arm's report and the document -------------------------------------------------


def test_the_plain_arms_statement_of_the_arm_is_word_for_word_what_it_was():
    from beacon.agent.orchestrate import _ARM_STATEMENT

    assert _ARM_STATEMENT["plain"] == (
        "**Arm: plain.** This run is from the plain-agent arm of the comparison: the same model, "
        "data sources, code execution, step cap and answer files as a BEACON run, with none "
        "of BEACON's procedures. The agent recorded no choices, was given no written readings, "
        "was not able to ask a person anything, and nothing checked its answer afterwards.")


def test_the_document_names_the_arms_the_fields_and_the_files():
    text = DOCS.read_text()

    for needle in ("plain_evidence", "evidence_family", "library_alternatives", "evidence_block.txt",
                   "sweep_full.csv.gz", "replay_full_rankings.py", "evidence_md5", "not beaten"):
        assert needle in text, needle
    assert " ".join(CHECKLIST.split()[:15]) in " ".join(text.split())
