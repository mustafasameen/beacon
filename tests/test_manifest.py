"""Tests for beacon.manifest: the run record, and the two rules it enforces --

a choice with no alternatives cannot be varied and must not be recorded, and a run
missing a required source must not be readable as a complete result.
"""

from __future__ import annotations

import json

import pytest

from beacon.errors import ManifestIncomplete
from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement


def test_choice_without_alternatives_raises():
    """A choice recorded with no alternatives cannot be varied and would silently drop
    out of the sensitivity analysis; construction must refuse it outright."""
    with pytest.raises(ValueError):
        Choice(
            stage="s02_frame",
            name="definition",
            taken="fema_individual_assistance",
            alternatives=[],
            kind=ChoiceKind.RULE,
            settled_by=Settlement.RULE,
            rationale="only one definition was ever considered",
        )


def test_value_choice_cannot_be_settled_by_measurement():
    """A value-laden choice settled by measurement would let a position about what
    matters be smuggled in and reported as a fact; construction must refuse it."""
    with pytest.raises(ValueError):
        Choice(
            stage="s02_frame",
            name="priority_weighting",
            taken="life_safety_first",
            alternatives=["long_term_recovery_first"],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.MEASUREMENT,
            rationale="the priority set barely moved under either weighting",
        )


def test_failures_ignores_optional_sources():
    """If an optional source's failure counted toward `failures`, a run would be
    blocked by a source it never actually needed."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_fetch(Fetch(source="census_acs", url="https://a", ok=False, seconds=0.1))
    manifest.record_fetch(
        Fetch(source="extra_context", url="https://b", ok=False, seconds=0.1, optional=True)
    )
    manifest.record_fetch(Fetch(source="fema_nfhl", url="https://c", ok=True, seconds=0.2))

    assert [f.source for f in manifest.failures] == ["census_acs"]


def test_require_complete_raises_when_a_required_fetch_failed():
    """A run missing a required source is not a run with slightly worse data; reading
    its result as whole would misattribute an answer nothing actually supports."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_fetch(
        Fetch(source="census_acs", url="https://a", ok=False, seconds=0.1, error="timed out")
    )

    with pytest.raises(ManifestIncomplete):
        manifest.require_complete()


def test_require_complete_passes_when_all_required_fetches_succeeded():
    """A run whose required sources all arrived, with only an optional source missing,
    must not be blocked from being read as complete."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_fetch(Fetch(source="census_acs", url="https://a", ok=True, seconds=0.1))
    manifest.record_fetch(
        Fetch(source="extra_context", url="https://b", ok=False, seconds=0.1, optional=True)
    )

    manifest.require_complete()  # must not raise


def test_to_dict_serialises_enums_as_strings():
    """If the enum members leaked into the dict unconverted, json.dumps would raise on
    write, and any consumer reading the dict directly would get an Enum, not a string."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_choice(
        Choice(
            stage="s02_frame",
            name="definition",
            taken="fema_individual_assistance",
            alternatives=["hud_cdbg_dr"],
            kind=ChoiceKind.RULE,
            settled_by=Settlement.RULE,
            rationale="FEMA's published definition applies to this hazard type",
        )
    )

    data = manifest.to_dict()
    kind = data["choices"][0]["kind"]
    settled_by = data["choices"][0]["settled_by"]

    assert kind == "rule" and isinstance(kind, str)
    assert settled_by == "rule" and isinstance(settled_by, str)
    json.dumps(data)  # must not raise


def test_write_round_trips_through_json(tmp_path):
    """A manifest written to disk must read back with the same run id, prompt, and
    choice fields, including through a parent directory that does not exist yet."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    manifest.record_choice(
        Choice(
            stage="s02_frame",
            name="definition",
            taken="fema_individual_assistance",
            alternatives=["hud_cdbg_dr"],
            kind=ChoiceKind.RULE,
            settled_by=Settlement.RULE,
            rationale="FEMA's published definition applies to this hazard type",
        )
    )

    out_path = manifest.write(tmp_path / "nested" / "manifest.json")

    assert out_path.exists()
    reloaded = json.loads(out_path.read_text())
    assert reloaded["run_id"] == manifest.run_id
    assert reloaded["prompt"] == manifest.prompt
    assert reloaded["choices"][0]["name"] == "definition"
    assert reloaded["choices"][0]["kind"] == "rule"
    assert reloaded["choices"][0]["settled_by"] == "rule"
