"""A run that fails while it is written up still leaves its records, and says where it failed.

Every run, choice and number here is invented: the analyses run in the real sandbox against a
scripted model, and nothing reaches the network.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from beacon.agent import orchestrate
from beacon.agent.orchestrate import OutputsIncomplete, write_outputs
from beacon.agent.workspace import Workspace
from beacon.sandbox import ExecutionSandbox
from tests.test_agent_figures import ANALYSIS, _run
from tests.test_run_batch import _scripted_client, _spec, batch, keys  # noqa: F401

SECTIONS_ERROR = "each section needs a 'heading' and a 'body', both non-empty"


def _cell(tmp_path, code):
    Workspace(tmp_path)
    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        return sandbox.run("import beacon_ws\nimport pandas as pd\n" + code)


# -- 1. sections are checked when they are saved ---------------------------------------------


def test_save_number_reads_sections_by_the_rule_save_result_uses(tmp_path):
    result = _cell(tmp_path, (
        "beacon_ws.save_number(7, 'made-up clinics', sections=[\n"
        "    ['Why seven', 'Seven made-up clinics sit in the zone.'],\n"
        "    {'heading': 'Caveat', 'text': 'The zone is made up.'}])\n"
    ))

    assert result.ok, result.stderr
    meta = json.loads((tmp_path / "result_meta.json").read_text())
    assert meta["sections"] == [
        {"heading": "Why seven", "body": "Seven made-up clinics sit in the zone."},
        {"heading": "Caveat", "body": "The zone is made up."},
    ]


@pytest.mark.parametrize("sections", ["[['only a heading']]", "[{'heading': 'no body'}]",
                                      "'one long string'"])
def test_save_number_refuses_a_malformed_section_when_it_is_saved(tmp_path, sections):
    number = _cell(tmp_path / "number",
                   f"beacon_ws.save_number(7, 'made-up clinics', sections={sections})\n")
    ranking = _cell(tmp_path / "ranking", (
        "t = pd.DataFrame({'unit': ['a', 'b'], 'score': [2.0, 1.0]})\n"
        f"beacon_ws.save_result(t, 'unit', 'score', 'a made-up score', 'units', "
        f"sections={sections})\n"
    ))

    assert not number.ok and not ranking.ok
    message = number.stderr.strip().splitlines()[-1]
    assert message == ranking.stderr.strip().splitlines()[-1], "the same error from both"
    assert SECTIONS_ERROR in message or "sections is a list of" in message
    assert not (tmp_path / "number" / "result_meta.json").exists()


# -- 2. the report never raises on a stored section ------------------------------------------


def test_a_malformed_section_from_an_older_run_is_left_out_with_a_note(tmp_path):
    run = _run(tmp_path / "ws", ANALYSIS)
    run.analyst.result_meta["sections"] = [
        ["A pair", "kept as a section"],
        ["three", "items", "here"],
        {"heading": "No body"},
        {"heading": "Kept", "body": "kept too"},
    ]

    written = write_outputs(run, tmp_path / "out", model="a-model")

    report = written["report"].read_text()
    assert "## A pair\n\nkept as a section" in report and "## Kept\n\nkept too" in report
    assert report.count("**Delivery note.**") == 2
    assert "section 2 (['three', 'items', 'here'])" in report
    assert "section 3 ({'heading': 'No body'})" in report
    notes = [n for n in run.manifest.notes if n.startswith("report: section")]
    assert len(notes) == 2
    manifest = json.loads(written["manifest"].read_text())
    assert any(n.startswith("report: section 2") for n in manifest["notes"])


def test_a_stored_sections_value_that_is_not_a_list_costs_only_the_sections(tmp_path):
    run = _run(tmp_path / "ws", ANALYSIS)
    run.analyst.result_meta["sections"] = "one long string"

    written = write_outputs(run, tmp_path / "out", model="a-model")

    report = written["report"].read_text()
    assert "the sections are a str, not a list of sections" in report


# -- 3. the records come first and a failed part costs only itself ----------------------------


def test_the_transcript_and_the_manifest_exist_before_any_other_part_is_written(
    tmp_path, monkeypatch
):
    run = _run(tmp_path / "ws", ANALYSIS)
    out = tmp_path / "out"
    seen = {}
    real = orchestrate._copy_agent_figures

    def look(*args, **kwargs):
        seen["files"] = sorted(p.name for p in out.iterdir())
        return real(*args, **kwargs)

    monkeypatch.setattr(orchestrate, "_copy_agent_figures", look)
    write_outputs(run, out, model="a-model")

    assert "transcript.jsonl" in seen["files"]
    assert any(name.startswith("manifest-") for name in seen["files"])


def test_a_report_that_fails_to_write_leaves_every_other_part(tmp_path, monkeypatch):
    run = _run(tmp_path / "ws", ANALYSIS)
    out = tmp_path / "out"

    def broken(_run):
        raise RuntimeError("a made-up failure while writing the report")

    monkeypatch.setattr(orchestrate, "_report", broken)
    with pytest.raises(OutputsIncomplete) as failed:
        write_outputs(run, out, model="a-model")

    names = {p.name for p in out.iterdir()}
    for expected in ("transcript.jsonl", "ranking.csv", "answer.json", "review.json",
                     "sweep.csv", "choice_effects.json", "priority_map.png", "delivery.json"):
        assert expected in names, expected
    assert "report.md" not in names
    assert [f["part"] for f in failed.value.failures] == ["report"]
    assert "a made-up failure while writing the report" in failed.value.failures[0]["traceback"]
    assert len(failed.value.failures[0]["traceback"].splitlines()) <= orchestrate.TRACEBACK_LINES
    delivery = json.loads((out / "delivery.json").read_text())
    assert delivery["complete"] is False and delivery["failed"][0]["part"] == "report"
    assert "report" not in delivery["written"] and delivery["written"]["sweep"] == "sweep.csv"
    manifest = json.loads(next(out.glob("manifest-*.json")).read_text())
    assert any(n.startswith("outputs: report could not be written") for n in manifest["notes"])
    assert manifest["delivered"] is True


def test_a_complete_write_says_so(tmp_path):
    run = _run(tmp_path / "ws", ANALYSIS)

    written = write_outputs(run, tmp_path / "out", model="a-model")

    delivery = json.loads(written["delivery"].read_text())
    assert delivery == {"complete": True, "written": delivery["written"], "failed": []}
    assert delivery["written"]["report"] == "report.md"


# -- 4. a failed batch run keeps its traceback ------------------------------------------------


def test_a_failed_batch_run_records_the_end_of_its_traceback(
    tmp_path, keys, monkeypatch  # noqa: F811
):
    secret = keys["ANTHROPIC_API_KEY"]
    # Sixty distinct frames, which a traceback does not fold together as it folds recursion.
    source = "\n".join(f"def f{i}():\n    return f{i + 1}()" for i in range(60))
    namespace = {"secret": secret}
    source += "\ndef f60():\n    raise RuntimeError('a made-up failure near ' + secret)"
    exec(source, namespace)  # noqa: S102

    def broken(**_kwargs):
        namespace["f0"]()

    monkeypatch.setattr(orchestrate, "run_everything", broken)
    result = batch.run_one(_spec(tmp_path / "run"), client_factory=lambda _r: _scripted_client())

    assert result["status"] == "failed"
    trace = result["traceback"]
    assert len(trace.splitlines()) == 40, "the last forty lines"
    assert trace.splitlines()[-1].startswith("RuntimeError: a made-up failure near")
    assert secret not in trace and "[redacted]" in trace
    stored = json.loads((tmp_path / "run" / batch.DONE_NAME).read_text())
    assert stored["traceback"] == trace
    log = (tmp_path / "run" / batch.CHILD_LOG_NAME).read_text()
    assert "RuntimeError: a made-up failure near [redacted]" in log and secret not in log


def test_a_run_whose_outputs_failed_is_failed_with_what_it_wrote(
    tmp_path, keys, monkeypatch  # noqa: F811
):
    def broken(_run):
        raise RuntimeError("a made-up failure while writing the report")

    monkeypatch.setattr(orchestrate, "_report", broken)
    result = batch.run_one(_spec(tmp_path / "run"), client_factory=lambda _r: _scripted_client())

    assert result["status"] == "failed"
    assert "report could not be written" in result["error"]
    assert "transcript.jsonl" in result["written"] and "sweep.csv" in result["written"]
    assert [f["part"] for f in result["output_failures"]] == ["report"]
    assert "a made-up failure while writing the report" in result["traceback"]
    assert "a made-up failure" in (tmp_path / "run" / batch.CHILD_LOG_NAME).read_text()
    assert not batch.delivered(tmp_path / "run")


# -- 5. where a run spent its time ------------------------------------------------------------


def test_a_delivered_run_records_the_seconds_of_each_phase(tmp_path, keys):  # noqa: F811
    result = batch.run_one(_spec(tmp_path / "run", measure_noise_floor=True),
                           client_factory=lambda _r: _scripted_client())

    assert result["status"] == "ok"
    assert set(result["phases"]) == {"agent", "sweep", "noise_floor", "review", "outputs"}
    assert all(isinstance(s, float) and s >= 0 for s in result["phases"].values())
    assert result["phase"] == "outputs"
    progress = json.loads((tmp_path / "run" / batch.PROGRESS_NAME).read_text())
    assert all(entry["seconds"] is not None for entry in progress["phases"].values())


def test_the_batch_log_carries_the_phases(tmp_path, keys):  # noqa: F811
    out = tmp_path / "runs"

    def execute(spec, _timeout):
        return batch.run_one(spec, client_factory=lambda _r: _scripted_client())

    batch.run_batch([{"id": "flood-made-up", "prompt": "rank three made-up units",
                      "domain": "flood"}], ["anthropic:claude-test"], out=out, max_steps=8,
                    top_k=2, measure_noise_floor=False, execute=execute,
                    say=lambda _line: None)

    [line] = [json.loads(x) for x in (out / batch.LOG_NAME).read_text().splitlines()]
    assert set(line["phases"]) == {"agent", "sweep", "review", "outputs"}
    assert line["phase"] == "outputs"


def test_progress_names_the_phase_that_is_running(tmp_path, keys, monkeypatch):  # noqa: F811
    run_dir = tmp_path / "run"
    seen = []
    real = orchestrate.run_sweep

    def spy(**kwargs):
        seen.append(json.loads((run_dir / batch.PROGRESS_NAME).read_text()))
        return real(**kwargs)

    monkeypatch.setattr(orchestrate, "run_sweep", spy)
    batch.run_one(_spec(run_dir), client_factory=lambda _r: _scripted_client())

    [during] = seen
    assert during["phase"] == "sweep"
    assert during["phases"]["agent"]["seconds"] >= 0
    assert during["phases"]["sweep"]["seconds"] is None


def test_a_killed_run_reports_the_phase_it_was_in_and_how_long_each_took(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    now = datetime.now(timezone.utc)

    def killed(command, timeout, output=None, env=None):
        # What the run had written when it was killed during its sweep.
        (run_dir / batch.PROGRESS_NAME).write_text(json.dumps({
            "usage": [{"input_tokens": 10, "output_tokens": 2}],
            "questions": [],
            "phase": "sweep",
            "phases": {
                "agent": {"started_at": (now - timedelta(seconds=20)).isoformat(),
                          "seconds": 12.3},
                "sweep": {"started_at": (now - timedelta(seconds=5)).isoformat(),
                          "seconds": None},
            },
        }))
        return False, None

    monkeypatch.setattr(batch, "run_with_limit", killed)
    outcome = batch.execute_in_child(_spec(run_dir), 3600)

    assert outcome["status"] == "timeout"
    assert outcome["phase"] == "sweep"
    assert "in the sweep phase" in outcome["error"]
    assert outcome["phases"]["agent"] == 12.3
    assert 4 <= outcome["phases"]["sweep"] < 60, "timed from its start until the kill"
