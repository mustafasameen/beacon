"""The write-up's numbers are checked against the code that ran, not against its output.

The case that matters is a run whose prose reports measurements the code never took. Such a run
looks healthy from every other angle: the cells execute, the output contains the numbers, and the
sentences are well formed. The only place the difference is visible is between the source and the
output, which is what these tests exercise.
"""

from __future__ import annotations

from beacon.agent.runlog import MAX_FIELD_CHARS
from beacon.check.traceability import (
    Audit,
    audit,
    cells_from,
    numbers_in,
    report,
    typed_numbers,
    write_up_of,
)


def _cell(index: int, code: str, stdout: str, *, ok: bool = True, error: bool = False) -> dict:
    return {
        "event": "tool_call",
        "index": index,
        "name": "run_code",
        "is_error": error,
        "input": {"code": code},
        "output": {"ok": ok, "stdout": stdout, "returncode": 0 if ok else 1},
    }


def _run(cells: list[dict], text: str) -> list[dict]:
    return [{"event": "run", "prompt": "which tracts are worst"}, *cells,
            {"event": "final_text", "text": text}]


# A measurement the code computed, printed through an interpolation.
COMPUTED = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "print(f'mean exposure {t.exposure.mean():.1f}')\n"
)

# The shape of a fabricated measurement: the value is typed into the string that prints it,
# on a line that otherwise looks like every other reporting line in the cell.
FABRICATED = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "print(f'  mean exposure: {t.exposure.mean():.1f}')\n"
    "print(f'  Geographic pattern: scattered across 19 separate clusters')\n"
    "print(f'  Average separation: 21.1 km between high-risk tracts')\n"
)


def test_a_computed_measurement_is_traced_to_the_cell_that_produced_it():
    events = _run([_cell(0, COMPUTED, "mean exposure 7.4")], "Mean exposure is 7.4.")

    result = audit(events)

    assert result.summary == {"computed": 1, "rounded": 0, "typed": 0, "absent": 0}
    assert result.of("computed")[0].cell == 0


def test_a_measurement_typed_into_its_own_print_is_not_reported_as_computed():
    """The check-the-checker case, taken from the shape of a real fabricated write-up: the
    numbers reach the output, so anything comparing prose to output alone calls them fine."""
    events = _run(
        [_cell(0, FABRICATED,
               "  mean exposure: 7.4\n"
               "  Geographic pattern: scattered across 19 separate clusters\n"
               "  Average separation: 21.1 km between high-risk tracts")],
        "The 69 high-risk tracts form 19 separate clusters, on average 21.1 km apart.",
    )

    result = audit(events)
    typed = {c.number for c in result.of("typed")}
    absent = {c.number for c in result.of("absent")}

    assert {"19", "21.1"} <= typed          # in the output, and written into the source
    assert "69" in absent                    # printed by nothing at all
    assert result.summary["computed"] == 0


def test_a_number_no_cell_printed_is_reported_as_backed_by_nothing():
    events = _run([_cell(0, COMPUTED, "mean exposure 7.4")],
                  "Mean exposure is 7.4 and the furthest pair is 84.8 km apart.")

    assert {c.number for c in audit(events).unbacked} == {"84.8"}


def test_a_clean_write_up_produces_no_findings():
    """The null fixture: everything claimed was computed, so the audit must stay silent."""
    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "print(f'{len(t)} tracts, worst scores {t.score.max():.3f}')\n"
    )
    events = _run([_cell(0, code, "1115 tracts, worst scores 0.884")],
                  "Across 1,115 tracts the worst score is 0.884.")

    result = audit(events)

    assert result.unbacked == []
    assert result.of("typed") == []
    assert result.summary["computed"] == 2


def test_a_number_typed_in_one_cell_but_computed_in_another_counts_as_computed():
    """A run that hardcodes a threshold and later measures the same value is entitled to the
    measurement; the write-up should not be penalised for the coincidence."""
    events = _run(
        [_cell(0, "print('cut at 12')", "cut at 12"),
         _cell(1, "print(f'{len(sel)} selected')", "12 selected")],
        "Twelve tracts (12) clear the cut.",
    )

    result = audit(events)

    assert result.summary["computed"] == 1
    assert result.of("computed")[0].cell == 1


def test_a_failed_cell_backs_nothing():
    """A cell that raised printed nothing the write-up could be quoting."""
    events = _run(
        [_cell(0, "print(f'{x.mean():.1f}')", "", ok=False, error=True)],
        "Mean exposure is 7.4.",
    )

    assert audit(events).summary == {"computed": 0, "rounded": 0, "typed": 0, "absent": 1}


def test_thousands_separators_and_trailing_zeros_do_not_hide_a_match():
    events = _run([_cell(0, "print(f'{n:,}')", "85,154")], "It returned 85154 rows.")

    assert audit(events).summary["computed"] == 1


def test_a_shortened_output_field_is_searched_at_both_ends():
    """Long outputs are stored head-and-tail. A number printed near the end is still backed."""
    clipped = {"clipped": True, "head": "start of a long run", "tail": "final gap 3.7 km"}
    events = [
        {"event": "tool_call", "index": 0, "name": "run_code", "is_error": False,
         "input": {"code": "print(f'final gap {gap:.1f} km')"},
         "output": {"ok": True, "stdout": clipped}},
        {"event": "final_text", "text": "The final gap is 3.7 km."},
    ]

    assert audit(events).summary["computed"] == 1


def test_source_that_does_not_compile_backs_nothing_rather_than_raising():
    assert typed_numbers("def (:") == set()


def test_numbers_inside_an_f_strings_literal_half_are_read_as_written_down():
    typed = typed_numbers("print(f'{x} of 19 clusters at {y:.1f} km')")

    assert "19" in typed          # the literal half
    assert "1" in typed           # the format spec is literal too


def test_only_run_code_calls_are_treated_as_execution():
    """A fetch reporting a row count is not a cell whose source could have typed it."""
    events = [
        {"event": "tool_call", "index": 0, "name": "fetch", "is_error": False,
         "input": {"source": "cdc_svi_tract"}, "output": {"rows": 1115}},
        {"event": "final_text", "text": "1115 tracts were fetched."},
    ]

    assert cells_from(events) == []
    assert audit(events).summary["absent"] == 1


def test_the_write_up_defaults_to_the_agents_own_closing_account():
    events = _run([_cell(0, COMPUTED, "mean exposure 7.4")], "Mean exposure is 7.4.")

    assert write_up_of(events) == "Mean exposure is 7.4."
    assert audit(events, write_up="Nothing numeric here.").summary == {
        "computed": 0, "rounded": 0, "typed": 0, "absent": 0}


def test_the_report_names_the_sentence_each_unbacked_number_sits_in():
    events = _run([_cell(0, COMPUTED, "mean exposure 7.4")],
                  "The furthest pair sits 84.8 km apart, which requires distributed staging.")

    text = report(audit(events))

    assert "Claimed, but produced by nothing that ran:" in text
    assert "84.8" in text
    assert "requires distributed staging" in text


def test_a_number_written_to_fewer_places_is_a_rounding_not_a_fabrication():
    """Prose rounds. An analysis computing 1.603 writes "1.6x", and demanding full precision in
    a sentence would ask for a worse report."""
    events = _run([_cell(0, "print(f'{r:.3f} and {s:.3f}')", "1.603 and 1.115")],
                  "Poverty is 1.6x overrepresented and minorities 1.12x.")

    result = audit(events)

    assert result.summary["rounded"] == 2
    assert result.unbacked == []


def test_a_write_up_with_no_numbers_says_so():
    assert "No numbers" in report(audit(_run([_cell(0, "pass", "")], "It went fine.")))
    assert Audit().summary == {"computed": 0, "rounded": 0, "typed": 0, "absent": 0}


def test_numbers_are_normalised_the_same_way_wherever_they_are_read():
    assert [t for t, _ in numbers_in("1,115 tracts at 0.500 and 21.10 km")] == [
        "1115", "0.5", "21.1"]
    assert MAX_FIELD_CHARS > 0  # the field cap is what makes the head/tail case reachable
