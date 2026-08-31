"""The evaluation set is a coverage claim, so its coverage is checked rather than asserted in prose.

A request file drifts the same way a document does: entries get added for a capability that
already had one, a region gets renamed, an axis quietly loses its only entry. These tests fail
when the file stops covering what its README says it covers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

EVALUATION_SET = Path(__file__).resolve().parent.parent / "examples" / "evaluation-set" / "prompts.jsonl"

REQUIRED = {"id", "prompt", "shape", "hazard", "unit", "region", "exercises"}


def _entries() -> list[dict]:
    return [json.loads(line) for line in EVALUATION_SET.read_text().splitlines() if line.strip()]


def test_every_line_is_a_complete_entry_on_its_own():
    """One object per line, so a single request can be run without parsing the whole file."""
    entries = _entries()

    assert entries
    for entry in entries:
        assert REQUIRED <= set(entry), f"{entry.get('id')} is missing {REQUIRED - set(entry)}"
        assert entry["exercises"], f"{entry['id']} names no capability it reaches"


def test_identifiers_are_unique_so_a_run_directory_cannot_be_overwritten():
    ids = [e["id"] for e in _entries()]

    assert len(ids) == len(set(ids))


def test_every_question_shape_the_system_answers_has_a_request():
    shapes = {e["shape"] for e in _entries()}

    assert shapes >= {"ranked set", "quantity", "trade-off", "spatial pattern", "equity", "nearest"}


def test_every_hazard_and_every_unit_type_is_reached():
    entries = _entries()

    assert {e["hazard"] for e in entries} >= {"flood", "wildfire", "earthquake"}
    assert {e["unit"] for e in entries} >= {"area", "facility", "network"}


def test_the_regions_span_several_states_so_transfer_is_exercised():
    """A evaluation set inside one state would report portability it never tested."""
    regions = {e["region"] for e in _entries()}
    states = {r.rsplit(",", 1)[-1].strip() for r in regions}

    assert len(regions) >= 4
    assert len(states) >= 3


def test_each_region_is_written_the_way_region_resolution_expects():
    """County-and-state text, which is what resolves against the boundary tables."""
    for entry in _entries():
        assert "," in entry["region"], f"{entry['id']}: {entry['region']!r}"
        county, state = entry["region"].rsplit(",", 1)
        assert county.strip() and 2 <= len(state.strip()) <= 20


def test_the_prompt_names_the_place_it_asks_about():
    """The request has to carry its own region; a evaluation set entry is not run with side context."""
    for entry in _entries():
        county = entry["region"].split(",")[0].strip()
        assert county.lower() in entry["prompt"].lower(), entry["id"]


def test_prompts_read_as_questions_a_person_would_ask():
    """Not a task specification with parameters. What the system is asked is what it is given."""
    for entry in _entries():
        assert len(entry["prompt"].split()) >= 8, entry["id"]
        assert "{" not in entry["prompt"] and "TODO" not in entry["prompt"]


def test_the_optimization_clause_is_covered_at_least_twice():
    """It is the requirement most easily lost, and one entry is one accident away from zero."""
    reaching = [
        e for e in _entries()
        if any("Pareto" in x or "optimization" in x or "trade-off" in x for x in e["exercises"])
    ]

    assert len(reaching) >= 2


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: e["id"])
def test_each_entry_is_individually_well_formed(entry):
    assert entry["id"].replace("-", "").isalnum()
    assert entry["shape"] and entry["hazard"] and entry["unit"]
