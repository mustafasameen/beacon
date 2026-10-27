"""The plain-agent arm: the same agent without BEACON's procedures.

The arm exists for a controlled comparison, so what these tests hold is the control: the plain
belt is the BEACON belt with the five procedure tools taken out and nothing else changed, the
plain prompt is the BEACON prompt with listed spans taken out and nothing added, the plain run is
the agent's loop alone, and what it writes is the same set of answer files with the arm in them.
Every run, request, model and number here is invented, the code runs in the real sandbox, and the
model is a scripted fake: nothing reaches a model or the network.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from beacon.agent.analyst import (
    ARMS,
    PLAIN_CUTS,
    PLAIN_REWRITES,
    PLAIN_SYSTEM,
    SYSTEM,
    build_tools,
    removed_spans,
    run_analyst,
)
from beacon.agent.orchestrate import run_everything, write_outputs
from beacon.agent.preflight import Preflight
from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import ToolError
from beacon.agent.workspace import _HELPER, Workspace
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionSandbox
from beacon.verify.run_copy import report_for_reading
from tests.test_agent import FakeClient, message, text_block, tool_use_block
from tests.test_collect_runs import MODEL, _log, _write_run, collect
from tests.test_make_label_packets import ORCHID, build, make_run
from tests.test_run_batch import CODE, REQUEST, _in_process, _used, batch
from tests.test_run_everything import _tracts
from tests.test_save_guard import (
    RAISES_BEFORE,
    SAVES,
    _code,
    _done,
    _reminders,
)

#: The tools that carry BEACON's procedures: a written reading, a recorded choice, a question
#: to a person, and the declaration of what the request leaves open.
BEACON_ONLY = {"readings", "take_reading", "record_choice", "ask_person", "declare_open_questions"}

DOCS = Path(__file__).resolve().parents[1] / "docs" / "plain_arm.md"


# -- the tool belt ---------------------------------------------------------------------------


def _belt(tmp_path, sandbox, arm, *, runtime=None, repair=False, manifest=None, state=None,
          preflight=None):
    return build_tools(
        workspace=Workspace(tmp_path), manifest=manifest or Manifest(run_id="t", prompt="p"),
        sandbox=sandbox, runtime=runtime or AgentRuntime(client=FakeClient([]), max_steps=4),
        repair=repair, preflight=preflight, state=state, arm=arm,
    )


def test_the_plain_belt_is_the_beacon_belt_without_the_five_procedure_tools(tmp_path):
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        beacon = _belt(tmp_path, sandbox, "beacon")
        plain = _belt(tmp_path, sandbox, "plain")

    beacon_names, plain_names = [t.name for t in beacon], [t.name for t in plain]
    assert BEACON_ONLY <= set(beacon_names), "the control: BEACON's belt has all five"
    assert not BEACON_ONLY & set(plain_names)
    assert plain_names == [n for n in beacon_names if n not in BEACON_ONLY]
    assert set(plain_names) == {
        "list_sources", "describe_source", "resolve_region", "fetch", "inspect", "run_code",
    }
    # The tools it keeps are the same tools, described the same way.
    by_name = {t.name: t for t in beacon}
    for tool in plain:
        assert (tool.description, tool.input_schema) == (
            by_name[tool.name].description, by_name[tool.name].input_schema)


def test_the_plain_agent_can_still_save_a_ranking_or_a_number():
    assert "def save_result(" in _HELPER and "def save_number(" in _HELPER
    assert "save_result" in PLAIN_SYSTEM and "save_number" in PLAIN_SYSTEM


def test_an_arm_that_is_not_one_of_the_known_arms_is_refused(tmp_path):
    assert ARMS == ("beacon", "plain", "plain_evidence")
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        with pytest.raises(ValueError, match="arm must be one of"):
            _belt(tmp_path, sandbox, "third")
    with pytest.raises(ValueError, match="arm must be one of"):
        run_everything(prompt="p", runtime=None, workspace=None, sandbox=None, arm="third")


def test_plain_run_code_has_no_preflight_gate_and_no_refusal_of_an_unbound_choice(tmp_path):
    manifest = Manifest(run_id="t", prompt="rank three made-up units")
    manifest.record_choice(Choice(
        stage="analyst", name="weighting", taken=0.5, alternatives=[0.2, 0.8],
        kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT, rationale="made up",
    ))
    state: dict[str, str] = {}
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        # Nothing declared, and a recorded choice the cell does not read: the BEACON belt refuses
        # the cell for the first, and would refuse the saved result for the second.
        beacon = next(t for t in _belt(tmp_path, sandbox, "beacon", manifest=manifest,
                                       preflight=Preflight()) if t.name == "run_code")
        with pytest.raises(ToolError, match="declare_open_questions"):
            beacon.handler({"code": SAVES})

        run_code = next(t for t in _belt(tmp_path, sandbox, "plain", manifest=manifest,
                                         state=state, preflight=Preflight())
                        if t.name == "run_code")
        result = run_code.handler({"code": SAVES})

    assert result["ok"] is True and "note" not in result
    assert state["saved_code"] == SAVES and "unsaved" not in state


def test_plain_run_code_notes_a_failed_save_for_the_reminder_and_adds_no_advice(tmp_path):
    state: dict[str, str] = {}
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run_code = next(t for t in _belt(tmp_path, sandbox, "plain", state=state)
                        if t.name == "run_code")
        result = run_code.handler({"code": RAISES_BEFORE})

    assert result["ok"] is False and "note" not in result
    assert "Traceback" in state["unsaved"] and "saved_code" not in state


def test_plain_run_code_keeps_the_repair_loop(tmp_path):
    broken = SAVES.replace("frame = pd", "undefined_name\nframe = pd", 1)
    assert broken != SAVES
    runtime = SimpleNamespace(make_repair=lambda: (lambda code, result: SAVES))
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run_code = next(t for t in _belt(tmp_path, sandbox, "plain", runtime=runtime, repair=True)
                        if t.name == "run_code")
        result = run_code.handler({"code": broken})

    assert result["ok"] is True and result["source"] == SAVES and "repaired" in result


def test_a_plain_run_ending_after_a_failed_save_is_told_once(tmp_path):
    """The reminder before a run ends with no answer is kept in the plain arm."""
    client = FakeClient([_code("c1", RAISES_BEFORE), _done("summary"), _code("c2", SAVES), _done()])
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        run = run_analyst(
            prompt="rank three made-up units", runtime=AgentRuntime(client=client, max_steps=12),
            manifest=Manifest(run_id="t", prompt="p"), workspace=Workspace(tmp_path),
            sandbox=sandbox, repair=False, arm="plain",
        )

    assert list(run.ranking["unit"]) == ["a", "b", "c"]
    [reminder] = _reminders(client)
    assert "save_result or save_number did not save one" in reminder


# -- the prompt ------------------------------------------------------------------------------


def test_the_plain_prompt_has_no_trace_of_the_procedures():
    # BEACON's prompt never names the declaration tool, so it is the one the control skips.
    present = ("readings(", "take_reading", "record_choice", "ask_person", "beacon_ws.choice",
               "judgement call")
    for forbidden in (*present, "declare"):
        assert forbidden not in PLAIN_SYSTEM.lower(), forbidden
    for named in present:
        assert named in SYSTEM.lower(), f"the control: BEACON's prompt has {named}"
    assert "choice(" not in PLAIN_SYSTEM
    assert "save_result" in PLAIN_SYSTEM


def test_the_plain_prompt_differs_from_beacons_only_by_its_listed_spans_and_rewrites():
    """The words it adds are inside a listed rewrite; the words it loses lie inside a listed span
    or rewrite. Words only: where a full stop sits is not what is being checked."""
    word = re.compile(r"\w+")
    before, after = list(word.finditer(SYSTEM)), [m.group() for m in word.finditer(PLAIN_SYSTEM)]
    listed: list[tuple[int, int]] = []
    for first, last in PLAIN_CUTS:
        start = SYSTEM.index(first)
        listed.append((start, SYSTEM.index(last, start) + len(last)))
    listed += [(SYSTEM.index(old), SYSTEM.index(old) + len(old)) for old, _new in PLAIN_REWRITES]
    covered = [any(a <= m.start() and m.end() <= b for a, b in listed) for m in before]
    added = " ".join(tok for _old, new in PLAIN_REWRITES for tok in word.findall(new))

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, [m.group() for m in before], after, autojunk=False
    ).get_opcodes():
        if tag in ("insert", "replace"):
            assert " ".join(after[j1:j2]) in added, " ".join(after[j1:j2])
        if tag in ("delete", "replace"):
            assert all(covered[i1:i2]), " ".join(m.group() for m in before[i1:i2])


def test_every_listed_span_and_rewrite_is_found_exactly_once_in_the_prompt():
    for first, _last in PLAIN_CUTS:
        assert SYSTEM.count(first) == 1, first
    for old, _new in PLAIN_REWRITES:
        assert SYSTEM.count(old) == 1, old
        assert old not in PLAIN_SYSTEM


def test_the_review_document_lists_every_removal_and_rewrite():
    """docs/plain_arm.md is what a reviewer checks the baseline against."""
    text = DOCS.read_text()
    for span in removed_spans():
        assert " ".join(span.split()[:15]) in text, span[:80]
    for old, new in PLAIN_REWRITES:
        assert " ".join(old.split()[:15]) in text, old[:80]
        assert " ".join(new.split()) in text, new[:80]


# -- the run ---------------------------------------------------------------------------------

RANKING = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "t['score'] = t['svi'] * 0.5 + (t['eal'] / t['eal'].max()) * 0.5\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'census tracts',\n"
    "    geometry_from='tracts', headline='the eastern tracts carry the most.',\n"
    "    sections=[{'heading': 'Where the risk concentrates', 'body': 'In the east.'}])\n"
)
QUANTITY = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "beacon_ws.save_number(int((t['svi'] > 0.5).sum()), 'tracts above the vulnerability cut')\n"
)
CLOSING = "The eastern tracts come first; I was unsure about the exposure column."


def _plain_run(tmp_path, code, *, phases=None):
    client = FakeClient([
        message(stop_reason="tool_use", content=[tool_use_block("r1", "run_code", {"code": code})]),
        message(stop_reason="end_turn", content=[text_block(CLOSING)]),
    ])
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        run = run_everything(
            prompt="which tracts carry the most risk?",
            runtime=AgentRuntime(client=client, max_steps=8),
            workspace=workspace, sandbox=sandbox,
            manifest=Manifest(run_id="t", prompt="which tracts carry the most risk?"),
            k=4, on_phase=(lambda name, event: phases.append((name, event)))
            if phases is not None else None,
            arm="plain",
        )
    return run, client


def test_a_plain_run_is_the_agent_phase_alone(tmp_path):
    phases: list = []
    run, client = _plain_run(tmp_path, RANKING, phases=phases)

    assert run.arm == "plain" and run.k == 4
    assert (run.sweep, run.verified, run.floor_detail, run.tradeoff, run.equity) == (
        None, None, None, None, None)
    assert phases == [("agent", "start"), ("agent", "end")]
    assert len(run.analyst.ranking) == 12 and run.manifest.choices == []
    assert "save_result" in run.analysis_code

    first = client.messages.calls[0]
    system = first["system"] if isinstance(first["system"], str) else first["system"][0]["text"]
    assert system == PLAIN_SYSTEM
    assert {t["name"] for t in first["tools"]} == {
        "list_sources", "describe_source", "resolve_region", "fetch", "inspect", "run_code"}


def test_the_default_arm_is_the_beacon_arm():
    import inspect

    from beacon.agent.analyst import build_tools as belt
    from beacon.agent.orchestrate import FullRun

    assert inspect.signature(run_everything).parameters["arm"].default == "beacon"
    assert inspect.signature(belt).parameters["arm"].default == "beacon"
    assert inspect.signature(run_analyst).parameters["arm"].default == "beacon"
    assert inspect.signature(batch.run_batch).parameters["arm"].default == "beacon"
    assert FullRun.__dataclass_fields__["arm"].default == "beacon"


def test_a_plain_run_writes_the_answer_files_and_none_of_the_beacon_grading(tmp_path):
    run, _client = _plain_run(tmp_path / "ws", RANKING)
    out = tmp_path / "out"

    written = write_outputs(run, out, model="a-model")

    names = {p.name for p in out.iterdir()}
    for expected in ("ranking.csv", "answer.json", "report.md", "transcript.jsonl",
                     "delivery.json", "priority_map.png", "ranking.geojson"):
        assert expected in names, expected
    assert any(n.startswith("manifest-") for n in names)
    for absent in ("sweep.csv", "review.json", "review.md", "choice_effects.json",
                   "noise_floor.json", "equity_spread.json", "selection_frequency_map.png"):
        assert absent not in names, absent
    assert not [n for n in names if n.startswith(("alternatives_", "tradeoff"))]

    with open(out / "ranking.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 and {"unit", "score"} <= set(rows[0])

    answer = json.loads((out / "answer.json").read_text())
    assert answer["arm"] == "plain" and answer["unit_column"] == "unit"
    assert answer["headline"] == "the eastern tracts carry the most."
    delivery = json.loads(written["delivery"].read_text())
    assert delivery["arm"] == "plain" and delivery["complete"] is True and delivery["failed"] == []
    manifest = json.loads(next(out.glob("manifest-*.json")).read_text())
    assert manifest["arm"] == "plain" and manifest["delivered"] is True
    header = json.loads((out / "transcript.jsonl").read_text().splitlines()[0])
    assert header["event"] == "run" and header["arm"] == "plain"


def test_the_plain_report_has_the_answer_the_closing_note_and_the_ranking_table(tmp_path):
    run, _client = _plain_run(tmp_path / "ws", RANKING)
    out = tmp_path / "out"
    write_outputs(run, out, model="a-model")

    report = (out / "report.md").read_text()

    assert report.startswith("# BEACON run report")
    assert "which tracts carry the most risk?" in report
    assert "**What this says.** the eastern tracts carry the most." in report
    assert "12 census tracts ranked by a blend" in report
    assert "## Where the risk concentrates" in report and "In the east." in report
    assert CLOSING in report
    assert "| rank | census tract | a blend |" in report
    table = [line for line in report.splitlines() if line.startswith("| ")]
    assert len(table) == 1 + 4, "the header and the top four, not the whole ranking"
    assert table[1].startswith("| 1 | 48201")
    assert "**Arm: plain.**" in report and "Not run: plain arm." in report
    for heading in ("The choices it made, and what each cost", "How stable the answer is",
                    "What was put to a person, and what they said"):
        assert f"- {heading}: not run: plain arm" in report
        assert f"## {heading}" not in report


def test_the_plain_report_says_nothing_about_the_arm_where_a_reader_looks(tmp_path):
    """Both readers' copies stop at the reliability review and drop the agent's account of its
    work, so the arm and the closing note sit where neither reads."""
    run, _client = _plain_run(tmp_path / "ws", RANKING)
    out = tmp_path / "out"
    write_outputs(run, out, model="a-model")

    seen = report_for_reading((out / "report.md").read_text())

    assert "plain arm" not in seen.lower() and "arm:" not in seen.lower()
    assert "not run" not in seen.lower()
    assert CLOSING not in seen
    assert "In the east." in seen and "the eastern tracts carry the most." in seen


def test_a_plain_run_that_answers_with_a_number_reports_the_number_and_no_table(tmp_path):
    run, _client = _plain_run(tmp_path / "ws", QUANTITY)
    out = tmp_path / "out"
    write_outputs(run, out, model="a-model")

    report = (out / "report.md").read_text()
    answer = json.loads((out / "answer.json").read_text())

    assert answer["kind"] == "number" and answer["arm"] == "plain"
    assert "tracts above the vulnerability cut" in report
    assert "### The ranking" not in report and "| rank |" not in report
    assert "Not run: plain arm." in report


def test_the_label_packets_leave_the_arm_out_of_a_number_answer(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, kind="number", ranking="unit,score\n(the answer),7\n",
             answer={"kind": "number", "what": "made-up hospitals", "value": 7, "arm": "plain"})
    dest, _key, _summary = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    answer = json.loads((folder / "stage1" / "answer.json").read_text())

    assert answer["value"] == 7 and "arm" not in answer


# -- the batch -------------------------------------------------------------------------------


def _plain_client():
    """An agent with no procedure tools: it runs one cell and stops."""
    return FakeClient([
        _used(message(stop_reason="tool_use", content=[
            tool_use_block("r1", "run_code", {"code": CODE})]), 1500, 300),
        _used(message(stop_reason="end_turn", content=[text_block("done")]), 1600, 40),
    ])


def _plain_in_process(specs: list):
    def execute(spec, _timeout):
        specs.append(spec)
        return batch.run_one(spec, client_factory=lambda _route: _plain_client())

    return execute


@pytest.fixture
def made_up_keys(monkeypatch):
    """Invented keys, so a command that checks its settings finds them."""
    for name, value in (("ANTHROPIC_API_KEY", "anthropic-made-up-key-0001"),
                        ("BEACON_API_KEY", "gateway-made-up-key-0002"),
                        ("BEACON_BASE_URL", "https://gateway.invalid/v1")):
        monkeypatch.setenv(name, value)


def _lines(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / batch.LOG_NAME).read_text().splitlines()]


def test_a_plain_batch_records_its_arm_and_settles_nothing(tmp_path, monkeypatch):
    def refuse(_run):
        raise AssertionError("the plain arm has no routing gate to settle")

    monkeypatch.setattr(batch, "_settle_by_default", refuse)
    out, specs = tmp_path / "plain", []

    summary = batch.run_batch(
        [REQUEST], ["anthropic:claude-test"], out=out, top_k=2, max_steps=8,
        measure_noise_floor=False, arm="plain", execute=_plain_in_process(specs),
    )

    assert summary["ran"] == 1 and summary["failed"] == 0
    assert [spec["arm"] for spec in specs] == ["plain"]
    run_dir = out / "flood-made-up" / batch.safe_name("anthropic:claude-test") / "rep1"
    done = json.loads((run_dir / batch.DONE_NAME).read_text())
    assert done["status"] == "ok" and done["arm"] == "plain"
    assert done["questions"] == [], "nobody was asked, and nothing was settled afterwards"
    (line,) = _lines(out)
    assert line["arm"] == "plain" and line["status"] == "ok"
    for name in ("report.md", "ranking.csv", "answer.json", "delivery.json"):
        assert (run_dir / name).exists(), name
    for name in ("sweep.csv", "review.json", "choice_effects.json"):
        assert not (run_dir / name).exists(), name
    assert "Not run: plain arm." in (run_dir / "report.md").read_text()
    assert batch.delivered(run_dir)


def test_a_beacon_batch_records_the_beacon_arm_in_the_batch_files(tmp_path):
    out = tmp_path / "beacon"

    batch.run_batch([REQUEST], ["anthropic:claude-test"], out=out, execute=_in_process([]))

    run_dir = out / "flood-made-up" / batch.safe_name("anthropic:claude-test") / "rep1"
    assert json.loads((run_dir / batch.DONE_NAME).read_text())["arm"] == "beacon"
    assert [line["arm"] for line in _lines(out)] == ["beacon"]
    assert "plain" not in (run_dir / "answer.json").read_text()


def test_a_batch_refuses_an_out_directory_that_holds_the_other_arm(tmp_path):
    out = tmp_path / "mixed"
    batch.run_batch([REQUEST], ["anthropic:claude-test"], out=out, arm="plain",
                    execute=_plain_in_process([]))

    with pytest.raises(ValueError, match="an --out of its own"):
        batch.run_batch([REQUEST], ["anthropic:claude-test"], out=out,
                        execute=lambda *_: pytest.fail("a run started"))
    with pytest.raises(ValueError, match="arm must be one of"):
        batch.run_batch([REQUEST], ["anthropic:claude-test"], out=tmp_path / "x", arm="third")


def test_the_spec_a_child_process_reads_carries_the_arm(tmp_path, made_up_keys, monkeypatch):
    monkeypatch.setattr(batch, "run_with_limit", lambda *_a, **_k: (True, 0))
    spec = {"request": REQUEST, "model": "anthropic:claude-test", "replicate": 1,
            "run_dir": str(tmp_path / "run"), "arm": "plain"}

    batch.execute_in_child(spec, 5)

    assert json.loads((tmp_path / "run" / batch.SPEC_NAME).read_text())["arm"] == "plain"


def test_the_command_line_takes_an_arm_and_defaults_to_beacon(
    tmp_path, made_up_keys, monkeypatch
):
    seen: list = []

    def fake_run_batch(*_args, **kwargs):
        seen.append(kwargs["arm"])
        return {"ran": 0, "failed": 0, "skipped": 0, "exhausted": 0, "spent_usd": 0.0,
                "stopped": False, "reason": None}

    monkeypatch.setattr(batch, "run_batch", fake_run_batch)
    requests, prices = tmp_path / "requests.json", tmp_path / "prices.json"
    requests.write_text(json.dumps([REQUEST]))
    prices.write_text(json.dumps({"anthropic:claude-test": {"input": 1.0, "output": 5.0}}))
    base = ["--requests", str(requests), "--models", "anthropic:claude-test",
            "--out", str(tmp_path / "out"), "--prices", str(prices), "--max-usd", "5"]

    assert batch.main(base) == 0
    assert batch.main([*base, "--arm", "plain"]) == 0
    assert seen == ["beacon", "plain"]
    with pytest.raises(SystemExit):
        batch.main([*base, "--arm", "third"])


# -- the collector ---------------------------------------------------------------------------


def test_the_collector_reads_the_arm_and_gives_a_plain_run_no_choices(tmp_path):
    out = tmp_path / "batch"
    batch.run_batch([REQUEST], ["anthropic:claude-test"], out=out, top_k=2, max_steps=8,
                    measure_noise_floor=False, arm="plain", execute=_plain_in_process([]))
    # A run written before the arm existed: no arm in its log line, its run file or its spec.
    old = Manifest(run_id="old", prompt="p")
    old.record_choice(Choice(stage="analyst", name="weighting", taken=0.5, alternatives=[0.2],
                             kind=ChoiceKind.TECHNICAL, settled_by=Settlement.DEFAULT,
                             rationale="invented"))
    _write_run(out, "drought-made-up", MODEL, 1, choices=old.choices, answer={"kind": "ranking"},
               done={"status": "ok"})
    _log(out, "drought-made-up", MODEL, 1)

    runs, choices = collect.collect(out)

    by_request = {row["request"]: row for row in runs}
    assert by_request["flood-made-up"]["arm"] == "plain"
    assert by_request["flood-made-up"]["choices"] == 0
    assert by_request["flood-made-up"]["configurations"] is None
    assert by_request["drought-made-up"]["arm"] == "beacon"
    assert {c["request"] for c in choices} == {"drought-made-up"}, "a plain run has no choices"

    assert collect.main([str(out)]) == 0
    with open(out / "runs.csv", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert "arm" in table[0]
    assert {row["request"]: row["arm"] for row in table} == {
        "drought-made-up": "beacon", "flood-made-up": "plain"}
    assert "arm" in collect.RUN_COLUMNS and "arm" not in collect.CHOICE_COLUMNS
