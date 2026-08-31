"""A sensitivity analysis is worth what its record is worth, and these tests measure the gap.

Each case constructs runs whose answer is known by design: runs that agree, runs that disagree in
ways their own declared alternatives reproduce, and runs that disagree in ways they do not. The
third case is the one the metric exists for, because nothing inside a single run can see it.
"""

from __future__ import annotations

from beacon.measure.coverage import Coverage, dispersion, measure, report


def test_identical_sets_are_zero_apart_and_disjoint_sets_are_one():
    assert dispersion([["a", "b"], ["a", "b"]]) == 0.0
    assert dispersion([["a", "b"], ["c", "d"]]) == 1.0


def test_a_single_set_has_nothing_to_be_compared_against():
    assert dispersion([["a", "b"]]) == 0.0
    assert dispersion([]) == 0.0


def test_configurations_that_produced_nothing_are_left_out():
    """A failed replay is not an alternative answer, and averaging it in would invent distance."""
    assert dispersion([["a", "b"], [], ["a", "b"]]) == 0.0


def test_a_record_that_explains_everything_reports_full_coverage():
    """Two runs disagree exactly as much as each run's own declared alternatives disagree."""
    result = measure([
        ("run-a", ["a", "b"], [["a", "b"], ["c", "d"]]),
        ("run-b", ["c", "d"], [["a", "b"], ["c", "d"]]),
    ])

    assert result.across == 1.0
    assert result.within == 1.0
    assert result.coverage == 1.0
    assert result.undeclared == 0.0


def test_a_record_that_explains_none_of_it_reports_the_gap():
    """The case the metric exists for: each run is internally stable and they disagree anyway,
    so something moved the answer that no run wrote down."""
    result = measure([
        ("run-a", ["a", "b"], [["a", "b"], ["a", "b"]]),
        ("run-b", ["c", "d"], [["c", "d"], ["c", "d"]]),
    ])

    assert result.across == 1.0
    assert result.within == 0.0
    assert result.coverage == 0.0
    assert result.undeclared == 1.0


def test_partial_coverage_lands_between_the_two():
    result = measure([
        ("run-a", ["a", "b"], [["a", "b"], ["a", "c"]]),
        ("run-b", ["c", "d"], [["c", "d"], ["c", "e"]]),
    ])

    assert 0.0 < result.coverage < 1.0


def test_runs_that_all_agree_leave_nothing_to_account_for():
    """Reported as undefined rather than as perfect: nothing tested the record."""
    result = measure([
        ("run-a", ["a", "b"], [["a", "b"], ["c", "d"]]),
        ("run-b", ["a", "b"], [["a", "b"], ["c", "d"]]),
    ])

    assert result.across == 0.0
    assert result.coverage is None
    assert result.undeclared is None
    assert "no variability was available to explain" in report(result)


def test_a_record_wider_than_the_observed_spread_is_not_credited_past_full():
    """Declaring more alternatives than the request actually varied by is not extra coverage."""
    result = measure([
        ("run-a", ["a", "b"], [["a", "b"], ["x", "y"]]),
        ("run-b", ["a", "c"], [["a", "c"], ["x", "y"]]),
    ])

    assert result.within > result.across
    assert result.coverage == 1.0
    assert result.undeclared == 0.0


def test_the_declared_spread_is_pooled_rather_than_taken_from_one_run():
    """One run's sweep can be narrow for reasons that say nothing about the record."""
    result = measure([
        ("narrow", ["a", "b"], [["a", "b"], ["a", "b"]]),
        ("wide", ["c", "d"], [["c", "d"], ["e", "f"]]),
    ])

    assert result.runs[0].within == 0.0
    assert result.runs[1].within == 1.0
    assert result.within == 0.5


def test_one_run_is_reported_as_not_enough_rather_than_as_a_result():
    result = measure([("only", ["a", "b"], [["a", "b"], ["c", "d"]])])

    assert "at least" in report(result)
    assert report(Coverage()) == "No runs to compare."


def test_the_report_carries_both_dispersions_and_the_per_run_configuration_counts():
    result = measure([
        ("run-a", ["a", "b"], [["a", "b"], ["a", "b"]]),
        ("run-b", ["c", "d"], [["c", "d"], []]),
    ])

    text = report(result)

    assert "spread between runs" in text and "spread declared within" in text
    assert "undeclared" in text
    assert "run-b" in text and "1 configuration" in text


# ------------------------------------------------------------------------------------------
# The CLI consumer. The module measured; nothing consumed it, so the paper's coverage slot
# named a metric no command could produce. These drive `beacon coverage` over run directories
# shaped exactly like write_outputs writes them.
# ------------------------------------------------------------------------------------------


def _write_run(directory, name, delivered, others, taken="a"):
    import json

    run = directory / name
    run.mkdir()
    rows = ["reading,ok,top_k"]
    rows.append(f"{taken},True,{'|'.join(delivered)}")
    for i, top in enumerate(others):
        rows.append(f"alt{i},True,{'|'.join(top)}")
    (run / "sweep.csv").write_text("\n".join(rows) + "\n")
    (run / f"manifest-{name}.json").write_text(
        json.dumps({"choices": [{"name": "reading", "taken": taken}]})
    )
    return run


def test_cli_coverage_reads_runs_and_reports_the_share(tmp_path, capsys):
    from beacon.cli import main

    a = _write_run(tmp_path, "r1", ["t1", "t2"], [["t3", "t4"]])
    b = _write_run(tmp_path, "r2", ["t3", "t4"], [["t1", "t2"]])

    assert main(["coverage", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "2 run(s)" in out
    assert "spread between runs" in out
    assert "coverage" in out


def test_cli_coverage_skips_a_run_whose_taken_row_is_missing(tmp_path, capsys):
    from beacon.cli import main

    good = _write_run(tmp_path, "ok1", ["t1"], [["t2"]])
    bad = _write_run(tmp_path, "bad", ["t1"], [["t2"]], taken="never-ran")
    # The bad run's manifest names a configuration its sweep does not contain.
    import json

    (bad / "manifest-bad.json").write_text(
        json.dumps({"choices": [{"name": "reading", "taken": "missing"}]})
    )

    assert main(["coverage", str(good), str(bad)]) == 0
    out = capsys.readouterr().out
    assert "skipping" in out and "delivered set cannot be identified" in out


def test_cli_coverage_prefers_the_shipped_ranking_and_survives_float_levels(tmp_path, capsys):
    """A float level round-trips through the sweep csv as "1.0" while str(1) is "1".

    The string match silently dropped such a run from the comparison. The delivered set now
    comes from ranking.csv -- the ranking the run actually shipped -- so the numeric round-trip
    cannot lose it, and the sweep match survives as a fallback with numeric-aware equality.
    """
    import json

    run = tmp_path / "float-run"
    run.mkdir()
    (run / "sweep.csv").write_text(
        "weight,ok,top_k\n1.0,True,t1|t2\n0.5,True,t3|t4\n"
    )
    (run / "manifest-float-run.json").write_text(
        json.dumps({"choices": [{"name": "weight", "taken": 1}]})
    )
    (run / "ranking.csv").write_text("unit,score\nt1,0.9\nt2,0.8\nt9,0.1\n")

    other = tmp_path / "other"
    other.mkdir()
    (other / "sweep.csv").write_text("weight,ok,top_k\n1.0,True,t3|t4\n")
    (other / "manifest-other.json").write_text(
        json.dumps({"choices": [{"name": "weight", "taken": 1}]})
    )

    from beacon.cli import main

    assert main(["coverage", str(run), str(other)]) == 0
    out = capsys.readouterr().out
    assert "skipping" not in out, "neither run may be dropped"
    assert "2 run(s)" in out
