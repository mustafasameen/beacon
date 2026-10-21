"""The run collector: two tidy tables from a directory of delivered batch runs.

Every run here is a directory written to ``tmp_path`` in the layout the batch runner uses, with
the files a delivered run holds, and every request, model, number and name in them is invented
for the test. One test runs a real batch with the fake client, to hold the collector to the
files the runner actually writes. Nothing reaches a model or the network.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from beacon.agent.orchestrate import sweep_table_rows
from beacon.agent.replay import ReplayResult, Sweep
from beacon.agent.verify import verify
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from tests.test_run_batch import REQUEST, _in_process
from tests.test_verify import _choice as _verify_choice
from tests.test_verify import _manifest as _verify_manifest
from tests.test_verify import _sweep as _verify_sweep

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_runs.py"


def _load():
    spec = importlib.util.spec_from_file_location("collect_runs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["collect_runs"] = module
    spec.loader.exec_module(module)
    return module


collect = _load()

MODEL = "anthropic:model-alpha"
OTHER = "gateway:model-beta"
SENTINEL = "SENTINEL-words-from-the-conversation-0451"
TABLE_HEADER = "| choice | taken | moved the answer | share of variance | above the noise floor? |"


# -- building runs ---------------------------------------------------------------------------


def _choice(name, kind, settled_by, *, taken=0.5, alternatives=(0.2,), **effects) -> Choice:
    return Choice(
        stage="analyst", name=name, taken=taken, alternatives=list(alternatives),
        kind=kind, settled_by=settled_by, rationale="invented", **effects,
    )


def _key(request: str, model: str, replicate: int) -> str:
    return f"{request}/{collect.safe_name(model)}/rep{replicate}"


def _tokens(inp=1000, out=100, cache_read=0, cache_write=0, calls=3, unpriced=0) -> dict:
    return {
        "input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write, "calls": calls, "unpriced_calls": unpriced,
    }


def _log(out: Path, request, model, replicate, *, domain="drought", status="ok", attempt=1,
         tokens=None, cost=0.25, questions=(), phase=None, phases=None) -> None:
    """One attempt line, with the fields the batch runner writes.

    ``attempt=None`` leaves the number out and a ``phases`` of ``None`` leaves the phase record
    out, as a log written before either was recorded does. ``questions=None`` leaves the list
    of questions out.
    """
    out.mkdir(parents=True, exist_ok=True)
    line = {
        "request_id": request, "domain": domain, "model": model, "replicate": replicate,
        "attempt": attempt, "run_dir": _key(request, model, replicate), "status": status,
        "seconds": 12.5, "tokens": tokens or _tokens(), "unpriced_calls": 0,
        "cost_usd": cost, "spent_usd": 1.0, "fetches": 2, "cache_hits": 0,
        "questions": list(questions or ()), "error": None,
        "finished_at": "2026-01-01T00:00:00+00:00",
    }
    if attempt is None:
        del line["attempt"]
    if questions is None:
        del line["questions"]
    if phases is not None:
        line.update({"phase": phase, "phases": phases})
    with open(out / collect.LOG_NAME, "a") as handle:
        handle.write(json.dumps(line) + "\n")


def _question(name, stage, answered_by="batch-default") -> dict:
    return {
        "stage": stage, "name": name, "question": f"How should {name} be set?",
        "options": [0.5, 0.2], "recommended": 0.5, "choice": 0.5, "answered_by": answered_by,
    }


def _report_text(rows, trailing=()) -> str:
    """A report with the choices table the runner writes, then a note and some other rows."""
    lines = [
        "# BEACON run report", "", "**Request.** an invented request", "",
        "## The choices it made, and what each cost", "", TABLE_HEADER, "|---|---|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in rows),
        "", "Noise floor: **0.1800** (standard error 0.0120).", "", *trailing,
    ]
    return "\n".join(lines) + "\n"


def _write_run(out: Path, request: str, model: str, replicate: int, *, choices=None,
               answer=None, floor=None, sweep=None, report=None, transcript=None,
               done=None, delivery=None) -> Path:
    run_dir = out / _key(request, model, replicate)
    run_dir.mkdir(parents=True, exist_ok=True)
    if choices is not None:
        manifest = Manifest(run_id=f"id{replicate}", prompt="an invented prompt")
        for choice in choices:
            manifest.record_choice(choice)
        manifest.delivered = True
        manifest.write(run_dir / f"manifest-{manifest.run_id}.json")
    for name, value in (("answer.json", answer), ("noise_floor.json", floor),
                        ("batch_run.json", done), ("delivery.json", delivery)):
        if value is not None:
            (run_dir / name).write_text(json.dumps(value))
    if sweep is not None:
        columns, rows = sweep
        with open(run_dir / "sweep.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
    if report is not None:
        (run_dir / "report.md").write_text(report)
    if transcript is not None:
        (run_dir / "transcript.jsonl").write_text("\n".join(transcript) + "\n")
    return run_dir


def _by_name(rows):
    return {row["name"]: row for row in rows}


# -- one row per run -------------------------------------------------------------------------


def test_every_run_has_a_row_and_one_that_was_not_delivered_keeps_only_status_and_spend(tmp_path):
    out = tmp_path / "batch"
    delivered = [_choice("buffer_distance", ChoiceKind.VALUE, Settlement.DEFAULT)]
    for model, tokens, cost in ((MODEL, _tokens(5000, 400, 200, 100, 4), 0.42),
                                (OTHER, _tokens(7000, 600), 0.9)):
        _write_run(out, "drought-made-up", model, 1, choices=delivered,
                   answer={"kind": "ranking"}, floor={"floor": 0.18, "standard_error": 0.012})
        _log(out, "drought-made-up", model, 1, tokens=tokens, cost=cost)
    # A run that failed, with outputs left in its directory, and one that left no directory.
    _write_run(out, "storm-made-up", MODEL, 1, choices=delivered, answer={"kind": "ranking"},
               floor={"floor": 0.5, "standard_error": 0.1})
    _log(out, "storm-made-up", MODEL, 1, domain="coastal", status="failed",
         tokens=_tokens(300, 20, calls=1), cost=0.03)
    _log(out, "storm-made-up", MODEL, 2, domain="coastal", status="timeout", cost=None)

    runs, choices = collect.collect(out)

    assert [(r["request"], r["model"], r["replicate"], r["status"]) for r in runs] == [
        ("drought-made-up", MODEL, 1, "ok"),
        ("drought-made-up", OTHER, 1, "ok"),
        ("storm-made-up", MODEL, 1, "failed"),
        ("storm-made-up", MODEL, 2, "timeout"),
    ]
    first, _second, failed, timed_out = runs
    assert first["domain"] == "drought" and failed["domain"] == "coastal"
    assert first["answer_kind"] == "ranking" and first["floor"] == 0.18
    assert (first["input_tokens"], first["output_tokens"]) == (5000, 400)
    assert (first["cache_read_tokens"], first["cache_write_tokens"], first["model_calls"]) == (
        200, 100, 4,
    )
    assert first["cost_usd"] == pytest.approx(0.42)
    for row in (failed, timed_out):
        assert all(row.get(column) is None for column in (
            "answer_kind", "floor", "floor_standard_error", "floor_reason", "configurations",
            "choices", "choices_rule", "choices_technical", "choices_value",
        )), "nothing a failed run left behind is read"
    assert failed["input_tokens"] == 300 and failed["cost_usd"] == pytest.approx(0.03)
    assert timed_out["cost_usd"] is None
    assert {c["run_dir"] for c in choices} == {
        _key("drought-made-up", MODEL, 1), _key("drought-made-up", OTHER, 1),
    }


def test_a_run_that_was_retried_takes_the_last_status_and_the_sum_of_what_it_spent(tmp_path):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, choices=[], answer={"kind": "number"})
    _log(out, "drought-made-up", MODEL, 1, status="timeout", attempt=1,
         tokens=_tokens(1000, 100, calls=2), cost=0.1)
    _log(out, "drought-made-up", MODEL, 1, status="ok", attempt=2,
         tokens=_tokens(2500, 250, calls=5), cost=0.2)

    (row,), _ = collect.collect(out)

    assert (row["status"], row["attempts"]) == ("ok", 2)
    assert (row["input_tokens"], row["output_tokens"], row["model_calls"]) == (3500, 350, 7)
    assert row["cost_usd"] == pytest.approx(0.3)


def test_a_run_without_a_log_line_takes_its_status_and_usage_from_its_own_record(tmp_path):
    out = tmp_path / "batch"
    done = {
        "status": "ok", "error": None,
        "usage": [{"input_tokens": 100, "output_tokens": 10}, {"input_tokens": 50}],
        "questions": [_question("buffer_distance", "post_run")],
    }
    _write_run(out, "drought-made-up", MODEL, 3,
               choices=[_choice("buffer_distance", ChoiceKind.VALUE, Settlement.DEFAULT)],
               done=done)

    (row,), (choice,) = collect.collect(out)

    assert (row["request"], row["replicate"], row["status"]) == ("drought-made-up", 3, "ok")
    assert row["model"] == "" and row["domain"] == ""
    assert (row["input_tokens"], row["output_tokens"], row["model_calls"]) == (150, 10, 2)
    assert row["cost_usd"] is None, "no log, no price, no cost"
    assert (choice["answered_by"], choice["route"]) == ("batch-default", "ask")


def test_the_floor_is_read_whole_and_says_why_when_there_is_none(tmp_path):
    out = tmp_path / "batch"
    measured = {"floor": 0.2, "standard_error": 0.01, "k": 5, "answer_kind": "ranking"}
    unmeasured = {"floor": None, "reason": "no input this run staged publishes a margin",
                  "k": 5, "answer_kind": "ranking"}
    _write_run(out, "drought-made-up", MODEL, 1, choices=[], floor=measured)
    _write_run(out, "drought-made-up", MODEL, 2, choices=[], floor=unmeasured)
    _write_run(out, "drought-made-up", MODEL, 3, choices=[], floor={"floor": 0.3,
               "standard_error": float("nan")})

    runs, _ = collect.collect(out)
    first, second, third = runs

    assert (first["floor"], first["floor_standard_error"], first["floor_reason"]) == (0.2, 0.01, "")
    assert first["answer_kind"] == "ranking", "taken from the floor file when answer.json is absent"
    assert second["floor"] is None and second["floor_standard_error"] is None
    assert second["floor_reason"] == "no input this run staged publishes a margin"
    assert third["floor"] == 0.3 and third["floor_standard_error"] is None


# -- phases, delivery and attempts -----------------------------------------------------------

PHASE_COLUMNS = [f"seconds_{phase}" for phase in collect.PHASES]
NEW_COLUMNS = ["phase", *PHASE_COLUMNS, "delivery_complete", "failed_parts"]
OLD_COLUMNS = [
    "request", "domain", "model", "replicate", "run_dir", "answer_kind",
    "floor", "floor_standard_error", "floor_reason",
    "configurations", "configurations_failed",
    "choices", "choices_rule", "choices_technical", "choices_value",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "model_calls", "unpriced_calls", "cost_usd", "status", "attempts",
]
PHASE_SECONDS = {"agent": 41.2, "sweep": 130.5, "noise_floor": 22.0, "review": 3.1, "outputs": 5.4}


def _delivery(*failed_parts: str) -> dict:
    """A delivery record as the runner writes it, with an invented error for each failed part."""
    return {
        "complete": not failed_parts,
        "written": {"ranking": "ranking.csv", "report": "report.md"},
        "failed": [
            {"part": part, "error": f"ValueError: {part} was invented", "traceback": "..."}
            for part in failed_parts
        ],
    }


def test_the_columns_that_were_there_before_keep_their_order_and_the_new_ones_follow():
    assert collect.RUN_COLUMNS[:len(OLD_COLUMNS)] == OLD_COLUMNS
    assert collect.RUN_COLUMNS[len(OLD_COLUMNS):] == NEW_COLUMNS
    assert PHASE_COLUMNS == ["seconds_agent", "seconds_sweep", "seconds_noise_floor",
                             "seconds_review", "seconds_outputs"]


def test_a_run_that_recorded_its_phases_has_every_seconds_column_and_its_delivery(tmp_path):
    out = tmp_path / "batch"
    done = {"status": "ok", "phase": "outputs", "phases": PHASE_SECONDS}
    _write_run(out, "drought-made-up", MODEL, 1, choices=[], answer={"kind": "ranking"},
               done=done, delivery=_delivery())
    _log(out, "drought-made-up", MODEL, 1, phase="outputs", phases=PHASE_SECONDS)
    # With no log line the phases are read from the run's own record.
    _write_run(out, "drought-made-up", MODEL, 2, choices=[], answer={"kind": "ranking"},
               done={**done, "phases": {**PHASE_SECONDS, "agent": 7.5}}, delivery=_delivery())
    # A floor that was not measured has no phase of its own, and a phase that took no time
    # at all is zero seconds and not an empty cell.
    short = {"agent": 12.0, "sweep": 8.5, "review": 0.0, "outputs": 0.0}
    _write_run(out, "drought-made-up", MODEL, 3, choices=[], delivery=_delivery())
    _log(out, "drought-made-up", MODEL, 3, phase="outputs", phases=short)

    logged, from_record, no_floor = collect.collect(out)[0]

    assert [logged[c] for c in PHASE_COLUMNS] == [41.2, 130.5, 22.0, 3.1, 5.4]
    assert logged["phase"] == "outputs"
    assert logged["delivery_complete"] is True and logged["failed_parts"] == ""
    assert (from_record["status"], from_record["phase"]) == ("ok", "outputs")
    assert [from_record[c] for c in PHASE_COLUMNS] == [7.5, 130.5, 22.0, 3.1, 5.4]
    assert from_record["delivery_complete"] is True
    assert [no_floor[c] for c in PHASE_COLUMNS] == [12.0, 8.5, None, 0.0, 0.0]
    assert no_floor["status"] == "ok" and no_floor["attempts"] == 1


def test_a_run_killed_in_the_sweep_has_that_phase_and_the_seconds_of_the_phases_it_reached(
    tmp_path,
):
    out = tmp_path / "batch"
    # A run killed at its time limit leaves no batch_run.json, so the log is all there is. What
    # it left in its directory is partial and is not read.
    _write_run(out, "storm-made-up", MODEL, 1, answer={"kind": "ranking"},
               sweep=(["buffer_distance", "ok"], [["250", True]]))
    _log(out, "storm-made-up", MODEL, 1, status="timeout", cost=None, phase="sweep",
         phases={"agent": 55.5, "sweep": 301.2})
    # Killed before its first phase began.
    _log(out, "storm-made-up", MODEL, 2, status="timeout", cost=None, phase=None, phases={})

    sweep, early = collect.collect(out)[0]

    assert (sweep["status"], sweep["phase"]) == ("timeout", "sweep")
    assert (sweep["seconds_agent"], sweep["seconds_sweep"]) == (55.5, 301.2)
    assert [sweep[c] for c in ("seconds_noise_floor", "seconds_review", "seconds_outputs")] == [
        None, None, None], "phases it never reached"
    assert sweep["delivery_complete"] is None and sweep["failed_parts"] is None
    assert sweep["answer_kind"] is None and sweep["configurations"] is None
    assert early["status"] == "timeout"
    assert all(early[c] is None for c in NEW_COLUMNS)


def test_a_run_whose_delivery_is_incomplete_lists_the_parts_that_failed(tmp_path):
    out = tmp_path / "batch"
    phases = {**PHASE_SECONDS, "outputs": 2.5}
    # A part that failed twice is named once, in the order it first failed.
    delivery = _delivery("report", "maps", "report")
    done = {"status": "failed", "phase": "outputs", "phases": phases,
            "error": "outputs incomplete: report, maps could not be written"}
    _write_run(out, "storm-made-up", MODEL, 1, answer={"kind": "ranking"}, done=done,
               delivery=delivery)
    _log(out, "storm-made-up", MODEL, 1, status="failed", phase="outputs", phases=phases)
    _write_run(out, "storm-made-up", MODEL, 2, done={**done, "status": "ok"},
               delivery=_delivery("review"))
    _write_run(out, "storm-made-up", MODEL, 3, done={**done, "status": "ok"},
               delivery=_delivery())

    failed, partial, whole_run = collect.collect(out)[0]

    assert failed["status"] == "failed" and failed["phase"] == "outputs"
    assert failed["delivery_complete"] is False
    assert failed["failed_parts"] == "report|maps"
    assert failed["seconds_outputs"] == 2.5 and failed["seconds_agent"] == 41.2
    assert failed["answer_kind"] is None, "the outputs of a failed run are still not read"
    assert (partial["delivery_complete"], partial["failed_parts"]) == (False, "review")
    assert (whole_run["delivery_complete"], whole_run["failed_parts"]) == (True, "")


@pytest.mark.parametrize("content, expected", [
    ("{", (None, None)),
    ("[]", (None, None)),
    ('{"complete": "yes", "failed": "report"}', (None, None)),
    ('{"complete": true}', (True, None)),
    ('{"complete": false, "failed": [{"part": ""}, "report", {"error": "x"}]}', (False, "")),
])
def test_a_delivery_record_that_cannot_be_read_leaves_empty_cells(tmp_path, content, expected):
    out = tmp_path / "batch"
    run_dir = _write_run(out, "storm-made-up", MODEL, 1, answer={"kind": "ranking"})
    (run_dir / "delivery.json").write_text(content)

    (row,), _ = collect.collect(out)

    assert (row["delivery_complete"], row["failed_parts"]) == expected


def test_a_delivery_record_an_earlier_attempt_left_is_not_read_for_a_run_that_never_wrote_one(
    tmp_path,
):
    out = tmp_path / "batch"
    earlier = {"agent": 30.0, "sweep": 90.0, "noise_floor": 20.0, "review": 3.0, "outputs": 4.0}
    # The first attempt failed writing its report; the second was killed in the sweep and left
    # the first one's file where it was.
    _write_run(out, "storm-made-up", MODEL, 1, delivery=_delivery("report"))
    _log(out, "storm-made-up", MODEL, 1, status="failed", attempt=1, phase="outputs",
         phases=earlier)
    _log(out, "storm-made-up", MODEL, 1, status="timeout", attempt=2, phase="sweep",
         phases={"agent": 33.0, "sweep": 400.0})
    # The same file for a run whose last attempt did reach its outputs.
    _write_run(out, "storm-made-up", MODEL, 2, delivery=_delivery("report"))
    _log(out, "storm-made-up", MODEL, 2, status="failed", attempt=1, phase="outputs",
         phases=earlier)

    killed, reached = collect.collect(out)[0]

    assert (killed["status"], killed["phase"], killed["attempts"]) == ("timeout", "sweep", 2)
    assert killed["delivery_complete"] is None and killed["failed_parts"] is None
    assert killed["seconds_agent"] == 33.0, "the last attempt's phases, not the first's"
    assert (reached["delivery_complete"], reached["failed_parts"]) == (False, "report")


def test_an_older_run_has_empty_cells_in_every_new_column_and_the_rest_of_its_row_as_before(
    tmp_path,
):
    out = tmp_path / "batch"
    # Written before phases and delivery.json were recorded: no phase keys in batch_run.json or
    # in the log, no attempt number in the log, no delivery.json.
    older_done = {"status": "ok", "error": None, "seconds": 20.0, "usage": [], "questions": []}
    _write_run(
        out, "drought-made-up", MODEL, 1,
        choices=[_choice("buffer_distance", ChoiceKind.VALUE, Settlement.DEFAULT)],
        answer={"kind": "ranking"}, floor={"floor": 0.18, "standard_error": 0.012},
        sweep=(["buffer_distance", "ok", "top_k"],
               [["250", True, "a|b"], ["500", True, "a|c"]]),
        done=older_done,
    )
    _log(out, "drought-made-up", MODEL, 1, attempt=None, tokens=_tokens(5000, 400, 200, 100, 4),
         cost=0.42)
    _log(out, "storm-made-up", MODEL, 1, attempt=None, status="timeout", cost=None)
    _log(out, "storm-made-up", MODEL, 1, attempt=None, status="failed", cost=0.1)

    delivered, retried = collect.collect(out)[0]

    assert {column: delivered[column] for column in OLD_COLUMNS} == {
        "request": "drought-made-up", "domain": "drought", "model": MODEL, "replicate": 1,
        "run_dir": _key("drought-made-up", MODEL, 1), "answer_kind": "ranking", "floor": 0.18,
        "floor_standard_error": 0.012, "floor_reason": "", "configurations": 2,
        "configurations_failed": 0, "choices": 1, "choices_rule": 0, "choices_technical": 0,
        "choices_value": 1, "input_tokens": 5000, "output_tokens": 400,
        "cache_read_tokens": 200, "cache_write_tokens": 100, "model_calls": 4,
        "unpriced_calls": 0, "cost_usd": 0.42, "status": "ok", "attempts": 1,
    }
    assert [(c, delivered[c]) for c in NEW_COLUMNS if delivered[c] is not None] == []
    assert (retried["status"], retried["attempts"]) == ("failed", 2)
    assert [(c, retried[c]) for c in NEW_COLUMNS if retried[c] is not None] == []


@pytest.mark.parametrize("phases", [
    [],
    "slow",
    {"agent": "n/a", "sweep": None, "review": True, "outputs": float("nan")},
    {"not_a_phase": 3.0},
])
def test_a_phase_record_that_cannot_be_read_leaves_empty_cells(tmp_path, phases):
    out = tmp_path / "batch"
    _log(out, "drought-made-up", MODEL, 1, phase="sweep", phases=phases)

    (row,), _ = collect.collect(out)

    assert row["status"] == "ok"
    assert all(row[column] is None for column in PHASE_COLUMNS)


def test_attempts_counts_a_run_tried_twice_under_either_age_of_log(tmp_path):
    out = tmp_path / "batch"
    ok = {"phase": "outputs", "phases": PHASE_SECONDS}
    # A log that numbers its attempts.
    _log(out, "drought-made-up", MODEL, 1, status="timeout", attempt=1, phase="sweep",
         phases={"agent": 5.0, "sweep": 9.0})
    _log(out, "drought-made-up", MODEL, 1, status="ok", attempt=2, **ok)
    # A log that does not.
    _log(out, "drought-made-up", MODEL, 2, status="failed", attempt=None)
    _log(out, "drought-made-up", MODEL, 2, status="ok", attempt=None)
    # A numbered log that has lost the first attempt's line.
    _log(out, "drought-made-up", MODEL, 3, status="ok", attempt=2)
    # An older line followed by a numbered one.
    _log(out, "drought-made-up", MODEL, 4, status="timeout", attempt=None)
    _log(out, "drought-made-up", MODEL, 4, status="ok", attempt=2)
    # One attempt, and a run on disk that the log never mentions.
    _log(out, "drought-made-up", MODEL, 5, status="ok", attempt=1)
    _write_run(out, "drought-made-up", MODEL, 6)

    runs, _ = collect.collect(out)

    assert [r["attempts"] for r in runs] == [2, 2, 2, 2, 1, None]
    assert [r["status"] for r in runs] == ["ok", "ok", "ok", "ok", "ok", ""]
    assert runs[0]["phase"] == "outputs" and runs[0]["seconds_sweep"] == 130.5
    assert runs[1]["phase"] is None, "an older log has no phases"
    assert collect.attempt_count([]) is None


def test_a_real_run_has_its_phase_seconds_and_delivery_in_the_row(tmp_path):
    out = tmp_path / "batch"
    from tests.test_run_batch import batch

    batch.run_batch(
        [REQUEST], [MODEL], out=out, execute=_in_process([]), top_k=2, max_steps=8,
        prices={MODEL: {"input": 10.0, "output": 50.0}},
    )

    (run,), _ = collect.collect(out)

    (line,) = [json.loads(text) for text in (out / collect.LOG_NAME).read_text().splitlines()]
    assert run["phase"] == line["phase"] == "outputs"
    assert [run[column] for column in PHASE_COLUMNS] == [
        line["phases"][phase] for phase in collect.PHASES]
    assert all(isinstance(run[column], float) and run[column] >= 0 for column in PHASE_COLUMNS)
    assert (run["delivery_complete"], run["failed_parts"]) == (True, "")
    assert run["attempts"] == 1


def test_a_real_run_that_did_not_measure_the_floor_has_no_seconds_for_it(tmp_path):
    out = tmp_path / "batch"
    from tests.test_run_batch import batch

    batch.run_batch(
        [REQUEST], [MODEL], out=out, execute=_in_process([]), top_k=2, max_steps=8,
        prices={MODEL: {"input": 10.0, "output": 50.0}}, measure_noise_floor=False,
    )

    (run,), _ = collect.collect(out)

    assert run["seconds_noise_floor"] is None
    assert all(run[c] is not None for c in PHASE_COLUMNS if c != "seconds_noise_floor")


# -- choices by kind -------------------------------------------------------------------------


def test_the_recorded_choices_are_counted_by_kind(tmp_path):
    out = tmp_path / "batch"
    kinds = [ChoiceKind.RULE, ChoiceKind.VALUE, ChoiceKind.TECHNICAL, ChoiceKind.VALUE,
             ChoiceKind.RULE, ChoiceKind.VALUE]
    choices = [_choice(f"decision_{i}", kind, Settlement.DEFAULT) for i, kind in enumerate(kinds)]
    _write_run(out, "drought-made-up", MODEL, 1, choices=choices)
    _write_run(out, "drought-made-up", MODEL, 2, choices=[])
    _write_run(out, "drought-made-up", MODEL, 3)

    (counted, empty, none), rows = collect.collect(out)

    assert [counted[c] for c in ("choices", "choices_rule", "choices_technical",
                                 "choices_value")] == [6, 2, 1, 3]
    assert [empty[c] for c in ("choices", "choices_rule", "choices_technical",
                               "choices_value")] == [0, 0, 0, 0]
    assert none["choices"] is None, "no manifest, so the count is unknown and not zero"
    assert len(rows) == 6 and {r["run_dir"] for r in rows} == {counted["run_dir"]}


# -- the choices table -----------------------------------------------------------------------


def test_each_choice_joins_its_settlement_its_answerer_its_effect_its_verdict_and_its_route(
    tmp_path,
):
    out = tmp_path / "batch"
    choices = [
        _choice("crs_projection", ChoiceKind.RULE, Settlement.RULE),
        _choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT,
                movement=0.31, first_order=0.12, total_effect=0.4),
        _choice("population_weight", ChoiceKind.VALUE, Settlement.DEFAULT),
        _choice("aggregation_level", ChoiceKind.VALUE, Settlement.HUMAN,
                taken="tract", alternatives=("county",)),
        _choice("tie_rule", ChoiceKind.TECHNICAL, Settlement.DEFAULT),
    ]
    # The agent's runs leave movement and the shares empty in the manifest; the sweep holds them.
    # Two values of the weight give disjoint sets and the aggregation level changes nothing.
    sweep = (
        ["population_weight", "aggregation_level", "tie_rule", "ok", "top_k"],
        [[0.5, "tract", "first", True, "a|b"], [0.5, "county", "first", True, "a|b"],
         [0.2, "tract", "first", True, "c|d"], [0.2, "county", "first", True, "c|d"]],
    )
    report = _report_text([
        ("crs_projection", "EPSG:5070", "not varied", "--", "--"),
        ("buffer_distance", "250", "0.310", "0.400", "yes"),
        ("population_weight", "0.5", "1.000", "1.000", "at the floor"),
        ("aggregation_level", "tract", "0.000", "0.000", "no"),
        ("tie_rule", "first", "not varied", "--", "--"),
    ])
    _write_run(out, "drought-made-up", MODEL, 1, choices=choices, sweep=sweep, report=report)
    _log(out, "drought-made-up", MODEL, 1, questions=[
        _question("population_weight", "analysis"),
        _question("population_weight", "post_run"),
        _question("buffer_distance", "analysis", answered_by="batch-default"),
    ])

    _, rows = collect.collect(out)
    by_name = _by_name(rows)

    assert list(by_name) == ["crs_projection", "buffer_distance", "population_weight",
                             "aggregation_level", "tie_rule"], "in the order they were recorded"
    for row in rows:
        assert (row["request"], row["model"], row["replicate"]) == ("drought-made-up", MODEL, 1)
    assert (by_name["crs_projection"]["kind"], by_name["crs_projection"]["settled_by"]) == (
        "rule", "rule")
    assert by_name["crs_projection"]["answered_by"] == ""
    assert by_name["crs_projection"]["floor_verdict"] == "not varied"
    assert by_name["buffer_distance"]["floor_verdict"] == "above"
    assert by_name["population_weight"]["floor_verdict"] == "at the floor"
    assert by_name["aggregation_level"]["floor_verdict"] == "below"
    assert by_name["tie_rule"]["floor_verdict"] == "not varied"

    recorded = by_name["buffer_distance"]
    assert (recorded["movement"], recorded["sobol_first_order"], recorded["sobol_total"]) == (
        0.31, 0.12, 0.4), "what the manifest holds is taken as it is"
    weight = by_name["population_weight"]
    assert (weight["movement"], weight["sobol_first_order"], weight["sobol_total"]) == (
        pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0))
    inert = by_name["aggregation_level"]
    assert (inert["movement"], inert["sobol_first_order"], inert["sobol_total"]) == (
        pytest.approx(0.0), pytest.approx(0.0), pytest.approx(0.0))
    unvaried = by_name["tie_rule"]
    assert (unvaried["movement"], unvaried["sobol_first_order"], unvaried["sobol_total"]) == (
        None, None, None), "a choice the sweep never varied is empty, never zero"

    assert weight["answered_by"] == "batch-default" and weight["settled_by"] == "default"
    assert by_name["buffer_distance"]["answered_by"] == "batch-default"
    assert by_name["aggregation_level"]["answered_by"] == "human", "a person's answer"
    assert by_name["tie_rule"]["answered_by"] == "", "nothing records who settled it"
    assert [name for name, row in by_name.items() if row["asked_by_agent"]] == [
        "buffer_distance", "population_weight"], "the two the agent put to a person"
    assert [name for name, row in by_name.items() if row["route"]] == ["population_weight"]
    assert weight["route"] == "ask", "the gate put it to a question after the analysis"
    assert by_name["buffer_distance"]["route"] == "", "no route is recorded for the others"
    assert {row["effects_source"] for row in rows} == {"recomputed"}, "no choice_effects.json"


# -- choices the agent asked about ------------------------------------------------------------

GRID = "grid_spacing"
WEIGHTING = "weighting_scheme"


def _two_choices() -> list[Choice]:
    return [
        _choice(GRID, ChoiceKind.TECHNICAL, Settlement.DEFAULT),
        _choice(WEIGHTING, ChoiceKind.VALUE, Settlement.DEFAULT),
    ]


def _asked(out: Path) -> dict[tuple[int, str], bool]:
    """``asked_by_agent`` of every choice under ``out``, by replicate and choice name."""
    rows = collect.collect(out)[1]
    return {(row["replicate"], row["name"]): row["asked_by_agent"] for row in rows}


def test_the_column_follows_who_answered_it_in_the_choices_table():
    columns = collect.CHOICE_COLUMNS
    assert columns.index("asked_by_agent") == columns.index("answered_by") + 1
    assert columns.count("asked_by_agent") == 1


def test_a_choice_the_last_log_line_asks_about_in_the_analysis_is_true_and_the_other_false(
    tmp_path,
):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 1, questions=[_question(GRID, "analysis")])

    flags = _asked(out)

    assert flags == {(1, GRID): True, (1, WEIGHTING): False}
    assert all(type(flag) is bool for flag in flags.values())


def test_a_question_put_after_the_analysis_does_not_make_a_choice_true(tmp_path):
    out = tmp_path / "batch"
    # The gate escalated the weighting after the analysis; the agent asked about nothing. In the
    # second run the agent asked about the spacing and the gate escalated it as well.
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 1, questions=[_question(WEIGHTING, "post_run")])
    _write_run(out, "drought-made-up", MODEL, 2, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 2, questions=[
        _question(GRID, "analysis"), _question(GRID, "post_run"), _question(WEIGHTING, "post_run"),
    ])

    runs = collect.collect(out)[1]

    assert _asked(out) == {
        (1, GRID): False, (1, WEIGHTING): False, (2, GRID): True, (2, WEIGHTING): False,
    }
    routes = {(row["replicate"], row["name"]): row["route"] for row in runs}
    assert routes[(1, WEIGHTING)] == "ask", "the route the post-run question gives is unchanged"
    assert routes[(2, GRID)] == "ask" and routes[(1, GRID)] == ""


def test_an_analysis_question_of_an_earlier_failed_attempt_does_not_count_for_the_delivered_one(
    tmp_path,
):
    out = tmp_path / "batch"
    # Run 1: the failed first attempt asked about the spacing; the delivered second asked nothing.
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 1, status="failed", attempt=1,
         questions=[_question(GRID, "analysis")])
    _log(out, "drought-made-up", MODEL, 1, status="ok", attempt=2, questions=[])
    # Run 2: the first attempt asked about the spacing, the delivered one about the weighting.
    _write_run(out, "drought-made-up", MODEL, 2, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 2, status="timeout", attempt=1,
         questions=[_question(GRID, "analysis")])
    _log(out, "drought-made-up", MODEL, 2, status="ok", attempt=2,
         questions=[_question(WEIGHTING, "analysis")])
    # Run 3: the first attempt asked nothing, the delivered one asked about the spacing.
    _write_run(out, "drought-made-up", MODEL, 3, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 3, status="failed", attempt=1, questions=[])
    _log(out, "drought-made-up", MODEL, 3, status="ok", attempt=2,
         questions=[_question(GRID, "analysis")])

    assert _asked(out) == {
        (1, GRID): False, (1, WEIGHTING): False,
        (2, GRID): False, (2, WEIGHTING): True,
        (3, GRID): True, (3, WEIGHTING): False,
    }
    answered = {(r["replicate"], r["name"]): r["answered_by"] for r in collect.collect(out)[1]}
    assert answered[(1, GRID)] == "batch-default", "who answered still reads every attempt"


def test_the_questions_of_every_attempt_still_fill_who_answered_and_what_was_put_after():
    first = {"questions": [
        _question("a_choice", "analysis", answered_by="batch-default"),
        _question("b_choice", "post_run", answered_by="a-person"),
    ]}
    last = {"questions": [_question("c_choice", "analysis")]}

    answered_by, after_analysis, asked_by_agent = collect.question_facts([first, last], {})

    assert answered_by == {
        "a_choice": "batch-default", "b_choice": "a-person", "c_choice": "batch-default",
    }
    assert after_analysis == {"b_choice"}
    assert asked_by_agent == {"c_choice"}


def test_a_run_with_no_log_line_takes_the_questions_from_its_own_record(tmp_path):
    out = tmp_path / "batch"
    done = {"status": "ok", "questions": [
        _question(GRID, "analysis"), _question(WEIGHTING, "post_run"),
    ]}
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices(), done=done)
    # With a log line the line is what is read, and the record is not consulted.
    _write_run(out, "drought-made-up", MODEL, 2, choices=_two_choices(), done=done)
    _log(out, "drought-made-up", MODEL, 2, questions=[])

    assert _asked(out) == {
        (1, GRID): True, (1, WEIGHTING): False, (2, GRID): False, (2, WEIGHTING): False,
    }


@pytest.mark.parametrize("done", [
    {"status": "ok"},
    {"status": "ok", "questions": None},
    {"status": "ok", "questions": "none"},
    {"status": "ok", "questions": {"stage": "analysis", "name": GRID}},
    {"status": "ok", "questions": [
        "text", 7, None, {"stage": "analysis"}, {"stage": "analysis", "name": None},
        {"name": GRID}, {"name": GRID, "stage": "Analysis"}, {"name": GRID, "stage": None},
    ]},
], ids=["no key", "null", "text", "an object", "entries that name no choice at that stage"])
def test_a_record_with_no_usable_questions_asked_none_so_every_choice_is_false(tmp_path, done):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices(), done=done)

    assert _asked(out) == {(1, GRID): False, (1, WEIGHTING): False}


def test_a_log_line_with_no_questions_key_at_all_is_an_older_run_and_every_choice_is_false(
    tmp_path,
):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices(),
               done={"status": "ok", "error": None, "usage": []})
    _log(out, "drought-made-up", MODEL, 1, attempt=None, questions=None)
    # The same with the questions of an earlier attempt present and the last line without any.
    _write_run(out, "drought-made-up", MODEL, 2, choices=_two_choices())
    _log(out, "drought-made-up", MODEL, 2, status="failed", attempt=1,
         questions=[_question(GRID, "analysis")])
    _log(out, "drought-made-up", MODEL, 2, status="ok", attempt=2, questions=None)

    assert _asked(out) == {
        (1, GRID): False, (1, WEIGHTING): False, (2, GRID): False, (2, WEIGHTING): False,
    }


def test_a_question_names_a_choice_only_when_the_two_names_are_equal_as_strings(tmp_path):
    out = tmp_path / "batch"
    choices = [
        _choice("7", ChoiceKind.VALUE, Settlement.DEFAULT),
        _choice(GRID, ChoiceKind.TECHNICAL, Settlement.DEFAULT),
        _choice(WEIGHTING, ChoiceKind.VALUE, Settlement.DEFAULT),
    ]
    _write_run(out, "drought-made-up", MODEL, 1, choices=choices)
    _log(out, "drought-made-up", MODEL, 1, questions=[
        _question(7, "analysis"), _question(GRID.upper(), "analysis"),
        _question(f"{WEIGHTING} ", "analysis"), _question("another_choice", "analysis"),
    ])

    assert _asked(out) == {(1, "7"): True, (1, GRID): False, (1, WEIGHTING): False}


def test_a_choice_taken_from_choice_effects_json_is_marked_from_the_log_all_the_same(tmp_path):
    out = tmp_path / "batch"
    run_dir = _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices())
    _write_effects(run_dir, [
        _effects_entry(GRID, route="span"), _effects_entry(WEIGHTING, route="settle"),
    ])
    _log(out, "drought-made-up", MODEL, 1, questions=[_question(WEIGHTING, "analysis")])

    rows = collect.collect(out)[1]

    assert {row["effects_source"] for row in rows} == {"choice_effects.json"}
    assert [(row["name"], row["asked_by_agent"]) for row in rows] == [
        (GRID, False), (WEIGHTING, True)]


def test_the_column_is_written_the_way_the_other_booleans_are(tmp_path):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, choices=_two_choices(), delivery=_delivery())
    _log(out, "drought-made-up", MODEL, 1, questions=[_question(GRID, "analysis")])

    assert collect.main([str(out)]) == 0

    with open(out / "runs.csv", newline="") as handle:
        (run,) = list(csv.DictReader(handle))
    with open(out / "choices.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert run["delivery_complete"] == "True"
    assert [(row["name"], row["asked_by_agent"]) for row in rows] == [
        (GRID, "True"), (WEIGHTING, "False")]
    assert list(rows[0]).index("asked_by_agent") == list(rows[0]).index("answered_by") + 1


def test_the_floor_verdict_is_read_from_the_choices_table_and_only_from_there(tmp_path):
    out = tmp_path / "batch"
    names = ["w_above", "w_below", "w_edge", "w_none", "w_pinned", "w_unmeasured", "w_gap",
             "w_pipe", "w_missing"]
    choices = [_choice(name, ChoiceKind.TECHNICAL, Settlement.DEFAULT) for name in names]
    report = _report_text(
        [
            ("w_above", "1", "0.500", "0.500", "yes"),
            ("w_below", "2", "0.010", "0.010", "no"),
            ("w_edge", "3", "0.180", "0.180", "at the floor"),
            ("w_none", "4", "0.180", "0.180", "no floor"),
            ("w_pinned", "5", "not varied", "--", "--"),
            ("w_unmeasured", "6", "not measured", "--", "--"),
            ("w_gap", "7", "not measured", "0.100", "not measured"),
            ("w_pipe", "left|right", "0.400", "0.400", "yes"),
        ],
        trailing=["| w_missing | 9 | 0.9 | 0.9 | yes |", "| w_above | 9 | 0.9 | 0.9 | no |"],
    )
    _write_run(out, "drought-made-up", MODEL, 1, choices=choices, report=report)

    _, rows = collect.collect(out)

    assert {row["name"]: row["floor_verdict"] for row in rows} == {
        "w_above": "above", "w_below": "below", "w_edge": "at the floor", "w_none": "no floor",
        "w_pinned": "not varied", "w_unmeasured": "not measured", "w_gap": "not measured",
        "w_pipe": "above", "w_missing": "",
    }


def test_a_batch_run_with_the_fake_client_is_collected_from_the_files_the_runner_writes(tmp_path):
    out = tmp_path / "batch"
    from tests.test_run_batch import batch

    batch.run_batch(
        [REQUEST], [MODEL], out=out, execute=_in_process([]), top_k=2, max_steps=8,
        prices={MODEL: {"input": 10.0, "output": 50.0}},
    )

    (run,), (choice,) = collect.collect(out)

    run_dir = out / run["run_dir"]
    assert (run["request"], run["domain"], run["model"], run["replicate"]) == (
        "flood-made-up", "flood", MODEL, 1)
    assert (run["status"], run["answer_kind"], run["attempts"]) == ("ok", "ranking", 1)
    assert (run["input_tokens"], run["output_tokens"], run["model_calls"]) == (5300, 560, 4)
    assert run["cost_usd"] == pytest.approx((5300 * 10.0 + 560 * 50.0) / 1_000_000)
    assert run["floor"] is None and run["floor_standard_error"] is None
    assert run["floor_reason"] == json.loads((run_dir / "noise_floor.json").read_text())["reason"]
    assert (run["choices"], run["choices_value"], run["configurations"]) == (1, 1, 2)
    assert (choice["name"], choice["kind"], choice["settled_by"]) == (
        "weighting", "value", "default")
    assert (choice["answered_by"], choice["route"]) == ("batch-default", "ask")
    assert choice["asked_by_agent"] is True, "the agent asked about it before the gate did"
    assert choice["floor_verdict"] == "no floor"
    assert choice["effects_source"] == "choice_effects.json", "the run wrote the file"
    # Two sets of two units that share one: the movement the report prints as 0.667.
    assert choice["movement"] == pytest.approx(2 / 3)
    assert choice["sobol_first_order"] == pytest.approx(1.0)
    assert choice["sobol_total"] == pytest.approx(1.0)
    assert "| weighting | 0.5 | 0.667 | 1.000 | no floor |" in (run_dir / "report.md").read_text()


# -- choice_effects.json ---------------------------------------------------------------------


def _effects_entry(name, **values) -> dict:
    entry = {
        "name": name, "kind": "technical", "settled_by": "default", "answered_by": None,
        "movement": None, "first_order": None, "total": None, "floor": 0.18,
        "floor_standard_error": 0.012, "floor_verdict": "not measured", "route": "settle",
    }
    return entry | values


def _write_effects(run_dir: Path, entries) -> None:
    (run_dir / "choice_effects.json").write_text(json.dumps(entries))


def test_a_choice_the_run_wrote_down_is_read_from_that_file_and_nothing_is_recomputed(tmp_path):
    out = tmp_path / "batch"
    choices = [
        _choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT),
        _choice("population_weight", ChoiceKind.VALUE, Settlement.DEFAULT),
        _choice("aggregation_level", ChoiceKind.VALUE, Settlement.HUMAN),
        _choice("tie_rule", ChoiceKind.TECHNICAL, Settlement.DEFAULT),
        _choice("crs_projection", ChoiceKind.RULE, Settlement.RULE),
    ]
    # A sweep, a report and a log that all disagree with the file, to show none of them is used.
    sweep = (
        ["buffer_distance", "population_weight", "aggregation_level", "tie_rule", "crs_projection",
         "ok", "top_k"],
        [[1, 0.5, "tract", "x", "p", True, "a|b"], [2, 0.2, "county", "y", "q", True, "c|d"]],
    )
    report = _report_text([(name, "1", "0.900", "0.900", "no") for name in (
        "buffer_distance", "population_weight", "aggregation_level", "tie_rule", "crs_projection")])
    run_dir = _write_run(out, "drought-made-up", MODEL, 1, choices=choices, sweep=sweep,
                         report=report)
    _write_effects(run_dir, [
        _effects_entry("buffer_distance", movement=0.31, first_order=0.12, total=0.4,
                       floor_verdict="above", route="span"),
        _effects_entry("population_weight", kind="value", answered_by="batch-default",
                       movement=0.05, first_order=0.01, total=0.02, floor_verdict="inside",
                       route="ask"),
        _effects_entry("aggregation_level", kind="value", answered_by="human",
                       floor_verdict="not measured", route="settle"),
        _effects_entry("tie_rule", floor_verdict="not varied", route="ask"),
        _effects_entry("crs_projection", kind="rule", movement=0.0, first_order=0.0, total=0.0,
                       floor_verdict="no floor", route="settle"),
    ])
    _log(out, "drought-made-up", MODEL, 1, questions=[_question("tie_rule", "post_run")])

    _, rows = collect.collect(out)
    by_name = _by_name(rows)

    assert {row["effects_source"] for row in rows} == {"choice_effects.json"}
    assert [(r["movement"], r["sobol_first_order"], r["sobol_total"]) for r in rows] == [
        (0.31, 0.12, 0.4), (0.05, 0.01, 0.02), (None, None, None), (None, None, None),
        (0.0, 0.0, 0.0),
    ]
    assert [r["floor_verdict"] for r in rows] == [
        "above", "inside", "not measured", "not varied", "no floor"]
    assert [r["route"] for r in rows] == ["span", "ask", "settle", "ask", "settle"]
    assert [r["answered_by"] for r in rows] == ["", "batch-default", "human", "", ""]
    assert by_name["tie_rule"]["answered_by"] == "", "the log's question does not fill the file's"
    assert (by_name["tie_rule"]["kind"], by_name["tie_rule"]["settled_by"]) == (
        "technical", "default"), "the kind and the settlement are still the manifest's"


def test_the_sweep_and_the_report_are_not_opened_when_the_file_holds_every_choice(
    tmp_path, monkeypatch,
):
    out = tmp_path / "batch"
    run_dir = _write_run(out, "drought-made-up", MODEL, 1, choices=[
        _choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT)],
        sweep=(["buffer_distance", "ok", "top_k"], [[1, True, "a|b"], [2, True, "c|d"]]),
        report=_report_text([("buffer_distance", "1", "0.5", "0.5", "yes")]))
    _write_effects(run_dir, [_effects_entry("buffer_distance", movement=0.5, first_order=0.5,
                                            total=0.5, floor_verdict="above", route="span")])
    opened: list[str] = []
    monkeypatch.setattr(collect, "sweep_effects", lambda *_a: opened.append("sweep") or {})
    monkeypatch.setattr(collect, "floor_verdicts", lambda *_a: opened.append("report") or {})

    (row,) = collect.collect(out)[1]

    assert opened == [] and row["effects_source"] == "choice_effects.json"
    assert (row["movement"], row["floor_verdict"], row["route"]) == (0.5, "above", "span")


def test_a_choice_the_file_does_not_hold_is_recomputed_and_says_so(tmp_path):
    out = tmp_path / "batch"
    choices = [
        _choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT),
        _choice("tie_rule", ChoiceKind.TECHNICAL, Settlement.DEFAULT),
    ]
    sweep = (["tie_rule", "buffer_distance", "ok", "top_k"],
             [["x", 1, True, "a|b"], ["y", 1, True, "c|d"]])
    report = _report_text([("tie_rule", "x", "1.000", "1.000", "yes")])
    run_dir = _write_run(out, "drought-made-up", MODEL, 1, choices=choices, sweep=sweep,
                         report=report)
    _write_effects(run_dir, [_effects_entry("buffer_distance", movement=0.2, first_order=0.2,
                                            total=0.2, floor_verdict="above", route="span")])

    _, rows = collect.collect(out)
    by_name = _by_name(rows)

    assert by_name["buffer_distance"]["effects_source"] == "choice_effects.json"
    assert by_name["tie_rule"]["effects_source"] == "recomputed"
    assert by_name["tie_rule"]["movement"] == pytest.approx(1.0)
    assert by_name["tie_rule"]["floor_verdict"] == "above"


@pytest.mark.parametrize("content", ["{ not json", '{"name": "buffer_distance"}', "[1, 2]", ""],
                         ids=["not json", "an object", "no entries", "empty"])
def test_a_file_that_cannot_be_read_as_entries_leaves_the_run_recomputed(tmp_path, content):
    out = tmp_path / "batch"
    run_dir = _write_run(
        out, "drought-made-up", MODEL, 1,
        choices=[_choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT,
                         movement=0.31)],
        report=_report_text([("buffer_distance", "250", "0.310", "0.400", "yes")]))
    (run_dir / "choice_effects.json").write_text(content)

    (row,) = collect.collect(out)[1]

    assert row["effects_source"] == "recomputed"
    assert (row["movement"], row["floor_verdict"]) == (0.31, "above")


def test_the_table_written_to_disk_names_the_source_of_each_choice(tmp_path):
    out = tmp_path / "batch"
    run_dir = _write_run(out, "drought-made-up", MODEL, 1, choices=[
        _choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT)])
    _write_effects(run_dir, [_effects_entry("buffer_distance", movement=0.5, floor_verdict="above",
                                            route="span")])
    _write_run(out, "drought-made-up", MODEL, 2, choices=[
        _choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.MEASUREMENT)])

    assert collect.main([str(out)]) == 0

    with open(out / "choices.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["replicate"], r["effects_source"], r["route"]) for r in rows] == [
        ("1", "choice_effects.json", "span"), ("2", "recomputed", "")]
    assert list(rows[0])[-1] == "effects_source"


# -- movement and Sobol shares from the sweep ------------------------------------------------


def _decomposed(tmp_path, sweep: Sweep, choices: list[Choice], k: int):
    """A run whose sweep.csv is written the way the runner writes it, and the run's own effects."""
    out = tmp_path / "batch"
    run_dir = _write_run(out, "drought-made-up", MODEL, 1, choices=choices)
    pd.DataFrame(sweep_table_rows(sweep.results, k)).to_csv(run_dir / "sweep.csv", index=False)
    verified = verify(sweep=sweep, manifest=_verify_manifest(*[
        _verify_choice(c.name, c.taken, c.alternatives) for c in choices]), k=k)
    _, rows = collect.collect(out)
    return _by_name(rows), {e.choice: e for e in verified.sensitivity.effects}


def test_effects_taken_from_a_sweep_are_the_ones_the_run_itself_computed(tmp_path):
    def picked(weight, scale, buffer):
        top = {0.2: ["a", "b", "c"], 0.5: ["a", "b", "d"], 0.8: ["a", "e", "d"]}[weight]
        # Scale and buffer matter only together: a change in one of them alone moves the set.
        return top[:2] + ["z"] if (scale == "county") != (buffer == 2) else top

    design = [(w, s, b) for w in (0.2, 0.5, 0.8) for s in ("tract", "county") for b in (1, 2)]
    sweep = _verify_sweep(["weight", "scale", "buffer"], design,
                          [picked(*combo) for combo in design])
    sweep.results[5].ok = False
    sweep.results[5].ranking = None
    choices = [
        _choice("weight", ChoiceKind.VALUE, Settlement.DEFAULT, taken=0.2, alternatives=(0.5, 0.8)),
        _choice("scale", ChoiceKind.TECHNICAL, Settlement.DEFAULT, taken="tract",
                alternatives=("county",)),
        _choice("buffer", ChoiceKind.TECHNICAL, Settlement.DEFAULT, taken=1, alternatives=(2,)),
    ]

    rows, effects = _decomposed(tmp_path, sweep, choices, k=3)

    assert set(effects) == {"weight", "scale", "buffer"}
    for name, effect in effects.items():
        assert rows[name]["movement"] == pytest.approx(effect.movement), name
        assert rows[name]["sobol_first_order"] == pytest.approx(effect.first_order), name
        assert rows[name]["sobol_total"] == pytest.approx(effect.total_effect), name
    assert effects["scale"].total_effect > effects["scale"].first_order, "an interaction"


def test_a_single_number_answer_has_shares_and_no_movement(tmp_path):
    design = [(10, "a"), (10, "b"), (20, "a"), (20, "b"), (30, "a"), (30, "b")]
    values = [5.0, 5.5, 7.5, 8.0, 6.0, 6.25]
    results = [
        ReplayResult(assignment={"threshold": t, "method": m},
                     ranking=pd.DataFrame({"unit": ["(the answer)"], "score": [v]}),
                     ok=True, value=v)
        for (t, m), v in zip(design, values)
    ]
    sweep = Sweep(factor_names=["threshold", "method"], design=[list(d) for d in design],
                  results=results)
    choices = [
        _choice("threshold", ChoiceKind.VALUE, Settlement.DEFAULT, taken=10,
                alternatives=(20, 30)),
        _choice("method", ChoiceKind.TECHNICAL, Settlement.DEFAULT, taken="a",
                alternatives=("b",)),
    ]

    rows, effects = _decomposed(tmp_path, sweep, choices, k=3)

    for name in ("threshold", "method"):
        assert rows[name]["movement"] is None and effects[name].movement is None
        assert rows[name]["sobol_first_order"] == pytest.approx(effects[name].first_order)
        assert rows[name]["sobol_total"] == pytest.approx(effects[name].total_effect)
    assert rows["threshold"]["sobol_total"] > rows["method"]["sobol_total"]


# -- the transcript --------------------------------------------------------------------------


def test_the_transcript_is_read_for_its_models_name_and_for_nothing_else(tmp_path):
    out = tmp_path / "batch"
    header = json.dumps({"event": "run", "run_id": "id1", "model": "gateway:model-gamma"})
    garbage = f"{{ this line is not json and says {SENTINEL}"
    later = json.dumps({"event": "message", "text": f"the analyst said {SENTINEL}", "n": 7})
    _write_run(out, "drought-made-up", MODEL, 1,
               choices=[_choice("buffer_distance", ChoiceKind.VALUE, Settlement.DEFAULT)],
               answer={"kind": "ranking"}, transcript=[header, garbage, later])
    _write_run(out, "drought-made-up", MODEL, 2, choices=[], transcript=[garbage, later])
    _write_run(out, "drought-made-up", MODEL, 3, choices=[])

    runs, rows = collect.collect(out)
    dest = tmp_path / "tables"
    assert collect.main([str(out), "--dest", str(dest)]) == 0

    assert [r["model"] for r in runs] == ["gateway:model-gamma", "", ""]
    for name in ("runs.csv", "choices.csv"):
        assert SENTINEL not in (dest / name).read_text()
    assert SENTINEL not in repr(runs) + repr(rows)


def test_the_transcript_is_not_opened_when_the_log_names_the_model(tmp_path, monkeypatch):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, choices=[],
               transcript=[json.dumps({"model": "gateway:model-gamma"})])
    _log(out, "drought-made-up", MODEL, 1)

    def opened(_run_dir):
        raise AssertionError("the transcript was read although the log names the model")

    monkeypatch.setattr("beacon.verify.routing.analyst_model", opened)

    (row,), _ = collect.collect(out)

    assert row["model"] == MODEL


# -- what is missing -------------------------------------------------------------------------


def test_files_that_are_missing_or_unreadable_leave_empty_cells_and_never_a_crash(tmp_path):
    out = tmp_path / "batch"
    # Logged as delivered, with nothing on disk.
    _log(out, "drought-made-up", MODEL, 1)
    # A manifest and nothing else.
    _write_run(out, "drought-made-up", MODEL, 2,
               choices=[_choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.DEFAULT)])
    # Every other file present and unusable.
    broken = _write_run(out, "drought-made-up", MODEL, 3)
    (broken / "manifest-bad.json").write_text("{ not json")
    (broken / "answer.json").write_text("[1, 2, 3]")
    (broken / "noise_floor.json").write_text('"a string"')
    (broken / "sweep.csv").write_text("")
    (broken / "report.md").write_text("# a report with no table\n")
    (broken / "batch_run.json").write_text("{")
    # A choice the one-row sweep cannot say anything about, and a report that is not text.
    odd = _write_run(out, "drought-made-up", MODEL, 4,
                     choices=[_choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.DEFAULT)],
                     sweep=(["buffer_distance", "ok", "top_k"], [["x", "True", "a|b"]]))
    (odd / "report.md").write_bytes(b"\xff\xfe not text")

    runs, rows = collect.collect(out)

    assert [r["replicate"] for r in runs] == [1, 2, 3, 4]
    logged, manifest_only, unusable, one_row = runs
    assert (logged["status"], logged["answer_kind"], logged["choices"]) == ("ok", "", None)
    assert logged["input_tokens"] == 1000
    assert manifest_only["choices"] == 1 and manifest_only["answer_kind"] == ""
    assert manifest_only["floor"] is None and manifest_only["configurations"] is None
    assert (unusable["status"], unusable["answer_kind"], unusable["floor_reason"]) == ("", "", "")
    assert all(unusable[c] is None for c in ("floor", "choices", "choices_rule", "configurations"))
    assert (one_row["configurations"], one_row["configurations_failed"]) == (1, 0)
    assert [r["run_dir"] for r in rows] == [_key("drought-made-up", MODEL, 2),
                                            _key("drought-made-up", MODEL, 4)]
    for row in rows:
        assert [row[c] for c in ("movement", "sobol_first_order", "sobol_total")] == [None] * 3
        assert [row[c] for c in ("floor_verdict", "route", "answered_by")] == ["", "", ""]


# -- the command line ------------------------------------------------------------------------


def test_the_command_writes_both_tables_beside_the_runs_or_where_it_is_told(tmp_path, capsys):
    out = tmp_path / "batch"
    _write_run(out, "drought-made-up", MODEL, 1, answer={"kind": "ranking"},
               floor={"floor": 0.25, "standard_error": 0.02},
               choices=[_choice("buffer_distance", ChoiceKind.TECHNICAL, Settlement.DEFAULT,
                                movement=0.5, first_order=0.1, total_effect=0.6)])
    _write_run(out, "drought-made-up", MODEL, 2)
    _log(out, "drought-made-up", MODEL, 1, tokens=_tokens(10, 5, calls=1), cost=0.5)
    _log(out, "drought-made-up", MODEL, 2, status="failed")

    assert collect.main([str(out)]) == 0
    assert collect.main([str(out), "--dest", str(tmp_path / "elsewhere" / "tables")]) == 0

    assert "2 run(s) and 1 choice(s)" in capsys.readouterr().out
    for folder in (out, tmp_path / "elsewhere" / "tables"):
        with open(folder / "runs.csv", newline="") as handle:
            runs = list(csv.DictReader(handle))
        with open(folder / "choices.csv", newline="") as handle:
            choices = list(csv.DictReader(handle))
        assert list(runs[0]) == collect.RUN_COLUMNS
        assert list(choices[0]) == collect.CHOICE_COLUMNS
        assert [r["status"] for r in runs] == ["ok", "failed"]
        assert runs[0]["floor"] == "0.25" and runs[0]["cost_usd"] == "0.5"
        assert runs[1]["floor"] == "" and runs[1]["answer_kind"] == ""
        assert choices == [{
            "request": "drought-made-up", "model": MODEL, "replicate": "1",
            "run_dir": _key("drought-made-up", MODEL, 1), "name": "buffer_distance",
            "kind": "technical", "settled_by": "default", "answered_by": "",
            "asked_by_agent": "False", "movement": "0.5", "sobol_first_order": "0.1",
            "sobol_total": "0.6", "floor_verdict": "", "route": "", "effects_source": "recomputed",
        }]
    assert not (tmp_path / "batch" / "elsewhere").exists()


def test_the_command_refuses_a_directory_that_is_not_there(tmp_path, capsys):
    assert collect.main([str(tmp_path / "nowhere")]) == 2
    assert "not a directory" in capsys.readouterr().out
    assert not (tmp_path / "nowhere").exists()


def test_a_batch_with_nothing_in_it_still_gets_both_tables_with_their_headers(tmp_path):
    out = tmp_path / "batch"
    out.mkdir()

    assert collect.main([str(out)]) == 0

    assert (out / "runs.csv").read_text() == ",".join(collect.RUN_COLUMNS) + "\n"
    assert (out / "choices.csv").read_text() == ",".join(collect.CHOICE_COLUMNS) + "\n"
