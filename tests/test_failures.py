"""The transcripts are read back, and the reading is driven by the real writer.

These tests never hand-write a line of JSON. Every transcript here goes through
``write_run_log``, so the reader is tested against the format that actually gets written -- if a
field is renamed on the writing side, these fail rather than silently reading nothing.
"""

from __future__ import annotations

from types import SimpleNamespace

from beacon.agent.failures import (
    Corpus,
    RunSummary,
    find_logs,
    read_corpus,
    read_log,
    report,
    summarise_run,
)
from beacon.agent.runlog import MAX_FIELD_CHARS, write_run_log


def _call(name: str, *, is_error: bool = False, output: object = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        tool_use_id=f"tu_{name}", name=name, input={"a": 1}, output=output, is_error=is_error
    )


def _run(prompt: str = "rank them", *, calls=None, text: str = "the answer") -> SimpleNamespace:
    result = SimpleNamespace(
        text=text,
        messages=[{"role": "user", "content": prompt}],
        steps=4,
        hit_step_cap=False,
        refused=False,
        refusal_category=None,
        stopped=False,
        tool_calls=calls if calls is not None else [_call("fetch"), _call("run_code")],
    )
    return SimpleNamespace(
        analyst=SimpleNamespace(result=result, result_meta={"units": "tracts"}),
        manifest=SimpleNamespace(run_id="r1", prompt=prompt, choices=[], notes=[]),
    )


def _write(root, name, run) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    write_run_log(run, directory, model="a-model")


def test_a_transcript_reads_back_as_the_run_it_recorded(tmp_path):
    _write(tmp_path, "run-a", _run("which tracts are worst"))

    summary = summarise_run(tmp_path / "run-a" / "transcript.jsonl")

    assert summary.prompt == "which tracts are worst"
    assert summary.model == "a-model"
    assert summary.calls == 2
    assert summary.failures == []
    assert summary.answered


def test_a_run_that_produced_nothing_is_reported_as_unanswered(tmp_path):
    """Every call failed. The agent still wrote a closing sentence; that is not an answer."""
    _write(tmp_path, "run-a", _run(calls=[_call("run_code", is_error=True, output="boom")]))

    assert not summarise_run(tmp_path / "run-a" / "transcript.jsonl").answered


def test_a_truncated_last_line_does_not_cost_the_whole_transcript(tmp_path):
    """Runs die mid-write. The transcript of a run that died is the one worth reading."""
    _write(tmp_path, "run-a", _run())
    path = tmp_path / "run-a" / "transcript.jsonl"
    path.write_text(path.read_text() + '{"event": "tool_call", "nam')

    events = read_log(path)
    assert [e["event"] for e in events].count("tool_call") == 2
    assert summarise_run(path).calls == 2


def test_the_same_failure_with_a_different_number_in_it_counts_once(tmp_path):
    """Two runs, one wall. The row counts differ; the failure does not."""
    _write(tmp_path, "run-a", _run(calls=[
        _call("fetch", is_error=True, output="HTTP 500 after 12 rows"), _call("run_code")]))
    _write(tmp_path, "run-b", _run(calls=[
        _call("fetch", is_error=True, output="HTTP 500 after 466 rows"), _call("run_code")]))

    corpus = read_corpus(tmp_path)

    assert len(corpus.runs) == 2
    assert len(corpus.by_shape) == 1
    assert list(corpus.across_runs.values()) == [2]


def test_a_wall_hit_by_many_runs_outranks_one_run_hitting_a_wall_often(tmp_path):
    """The ordering is the point of the whole module: eight runs failing once each is a defect,
    one run failing eight times is an afternoon."""
    _write(tmp_path, "loud", _run(calls=[
        _call("fetch", is_error=True, output=f"only here {i}") for i in range(6)]))
    for name in ("a", "b", "c"):
        _write(tmp_path, name, _run(calls=[
            _call("run_code", is_error=True, output="undefined name"), _call("run_code")]))

    lines = report(read_corpus(tmp_path)).splitlines()
    ranked = [line for line in lines if "run(s)," in line and "time(s)" in line]

    assert "undefined name" in ranked[0]
    assert ranked[0].strip().startswith("3 run(s)")


def test_the_report_names_the_runs_that_never_answered(tmp_path):
    _write(tmp_path, "empty-handed", _run(
        "how many hospitals flood", calls=[_call("fetch", is_error=True, output="no")]))

    text = report(read_corpus(tmp_path))

    assert "Runs that reached no answer:" in text
    assert "empty-handed" in text
    assert "how many hospitals flood" in text


def test_a_clipped_error_is_still_matched_on_its_opening(tmp_path):
    """A traceback over the field cap is stored head-and-tail. The head is where the error is,
    so two runs that died the same way still group together."""
    long_error = "TypeError: expected a frame\n" + ("stack line\n" * MAX_FIELD_CHARS)
    for name in ("a", "b"):
        _write(tmp_path, name, _run(calls=[_call("run_code", is_error=True, output=long_error)]))

    corpus = read_corpus(tmp_path)

    assert len(corpus.by_shape) == 1
    assert "TypeError: expected a frame" in corpus.failures[0].excerpt


def test_an_empty_directory_says_so_rather_than_dividing_by_zero(tmp_path):
    assert report(read_corpus(tmp_path)) == "No transcripts found."
    assert Corpus().failures == []
    assert RunSummary(run="x").failure_rate == 0.0


def test_transcripts_are_found_below_the_directory_given(tmp_path):
    _write(tmp_path / "runs", "deep", _run())

    assert [p.parent.name for p in find_logs(tmp_path)] == ["deep"]
    assert [p.parent.name for p in find_logs(tmp_path / "runs" / "deep" / "transcript.jsonl")] == [
        "deep"
    ]


def test_the_subcommand_prints_the_report(tmp_path, capsys):
    from beacon.cli import main

    _write(tmp_path, "run-a", _run(calls=[_call("fetch", is_error=True, output="HTTP 500")]))

    assert main(["failures", str(tmp_path)]) == 0
    assert "HTTP 500" in capsys.readouterr().out


def test_the_subcommand_reports_a_missing_path_rather_than_raising(tmp_path, capsys):
    from beacon.cli import main

    assert main(["failures", str(tmp_path / "nope")]) == 1
    assert "no such file" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# A replay re-executes one run's own recorded calls, so it reproduces that run's failures by
# construction. Counting it as a second run doubles the evidence for exactly the shapes the
# across-runs column exists to rank.
# ---------------------------------------------------------------------------

def _replay(root, name, run) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    write_run_log(run, directory, model="replayed")


def test_a_replay_does_not_count_as_a_second_run_that_hit_the_wall(tmp_path):
    same_failure = [_call("run_code", is_error=True, output="declare_open_questions first")]
    _write(tmp_path, "run-a", _run(calls=same_failure))
    _replay(tmp_path, "run-a-replay", _run(calls=same_failure))

    corpus = read_corpus(tmp_path)
    shape = next(iter(corpus.across_runs))

    assert len(corpus.runs) == 2
    assert [r.run for r in corpus.independent] == ["run-a"]
    assert [r.run for r in corpus.replays] == ["run-a-replay"]
    assert corpus.across_runs[shape] == 1      # one run hit it, not two
    assert corpus.by_shape[shape] == 2         # and it was seen twice, which is still true


def test_the_report_says_how_many_runs_were_replays(tmp_path):
    """Otherwise a reader comparing the run count against the ranking finds numbers that do not
    add up, and has no way to learn why."""
    _write(tmp_path, "run-a", _run(calls=[_call("fetch", is_error=True, output="no geometry")]))
    _replay(tmp_path, "run-a-replay", _run(calls=[_call("fetch", is_error=True, output="no geometry")]))

    text = report(read_corpus(tmp_path))

    assert "1 replayed a recording" in text
    assert "run-a-replay" in text
    assert "  1 run(s),   2 time(s)" in text


def test_a_shape_only_a_replay_produced_is_ranked_last_rather_than_crashing(tmp_path):
    """The two counts come from different places, so a shape can be in one and not the other."""
    _write(tmp_path, "run-a", _run(calls=[_call("fetch")]))
    _replay(tmp_path, "run-a-replay", _run(calls=[_call("run_code", is_error=True, output="boom")]))

    corpus = read_corpus(tmp_path)

    assert corpus.across_runs == {}          # no independent run failed at all
    assert sum(corpus.by_shape.values()) == 1
    assert "0 run(s),   1 time(s)" in report(corpus)
