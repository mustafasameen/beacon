"""The machine-readable run record.

These assert the properties an error-analysis sweep depends on: that a run which died still
leaves parseable lines, that a long tool result is shortened visibly rather than silently, and
that failures are countable without reading prose.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from beacon.agent.runlog import MAX_FIELD_CHARS, events_for, write_run_log


def _call(name: str, *, is_error: bool = False, output: object = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        tool_use_id=f"tu_{name}", name=name, input={"a": 1}, output=output, is_error=is_error
    )


def _run(**overrides) -> SimpleNamespace:
    result = SimpleNamespace(
        text="the answer",
        messages=[{"role": "user", "content": "rank them"}],
        steps=4,
        hit_step_cap=False,
        refused=False,
        refusal_category=None,
        stopped=False,
        tool_calls=[_call("fetch"), _call("run_code", is_error=True), _call("run_code")],
    )
    for key, value in overrides.items():
        setattr(result, key, value)
    manifest = SimpleNamespace(
        run_id="r1", prompt="rank them", choices=[], notes=[]
    )
    return SimpleNamespace(
        analyst=SimpleNamespace(result=result, result_meta={"units": "tracts"}),
        manifest=manifest,
    )


def test_the_run_event_carries_the_counts_a_sweep_groups_by():
    events = events_for(_run(), model="a-model")
    header = events[0]

    assert header["event"] == "run"
    assert header["run_id"] == "r1"
    assert header["model"] == "a-model"
    assert header["tool_calls"] == 3
    assert header["tool_failures"] == 1
    # Which tools fail, not just how many: the harness question is always "which one".
    assert header["failed_tools"] == ["run_code"]


def test_every_line_is_independently_parseable(tmp_path):
    """A run that dies mid-loop is the run whose record matters most.

    One JSON document would be truncated and unreadable; JSON Lines keeps every line before the
    failure valid.
    """
    path = write_run_log(_run(), tmp_path, model="a-model")
    lines = path.read_text().strip().splitlines()

    assert len(lines) > 1
    for line in lines:
        json.loads(line)

    # Truncating the file mid-way still leaves the earlier events readable.
    kept = lines[:2]
    assert [json.loads(line)["event"] for line in kept] == ["run", "tool_call"]


def test_a_long_tool_result_is_shortened_visibly():
    """One observed run put 81,406 characters through a single tool result.

    Marked rather than silently cut, so a count of failures is never quietly a count of short
    ones, and both ends survive -- a traceback's last line is the one that names the error.
    """
    huge = "x" * (MAX_FIELD_CHARS + 5_000)
    events = events_for(_run(tool_calls=[_call("run_code", output=huge)]))
    output = [e for e in events if e["event"] == "tool_call"][0]["output"]

    assert output["truncated"] is True
    assert output["original_chars"] == MAX_FIELD_CHARS + 5_000
    assert len(output["head"]) + len(output["tail"]) <= MAX_FIELD_CHARS


def test_a_short_result_is_left_exactly_as_it_was():
    events = events_for(_run(tool_calls=[_call("fetch", output={"rows": 1115})]))
    assert [e for e in events if e["event"] == "tool_call"][0]["output"] == {"rows": 1115}


def test_a_run_that_refused_or_stopped_says_which(tmp_path):
    """Three different endings that all produce no ranking, and an analysis must tell them apart."""
    events = events_for(_run(refused=True, refusal_category="scope", stopped=False, steps=2))
    header = events[0]

    assert header["refused"] is True
    assert header["refusal_category"] == "scope"
    assert header["stopped"] is False
    assert header["hit_step_cap"] is False


def test_choices_are_recorded_with_how_they_were_settled():
    run = _run()
    run.manifest.choices = [
        SimpleNamespace(
            name="flood_metric", taken="CFLD", alternatives=["IFLD"],
            kind="TECHNICAL", settled_by="HUMAN",
        )
    ]
    choices = [e for e in events_for(run) if e["event"] == "choice"]

    assert len(choices) == 1
    assert choices[0]["name"] == "flood_metric"
    assert choices[0]["settled_by"] == "HUMAN"
