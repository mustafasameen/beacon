"""Written readings reach the agent, and a malformed file says what is wrong with it.

The files here are authored by domain experts rather than by the code that reads them, so the
loader's job is as much to explain a mistake as to parse a correct file. Every failure case below
checks the message names the term and the offending reading, because the person who reads it is
editing TOML, not a traceback.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pytest
import tomllib

from beacon.agent.tools import ToolError, make_readings_tool, make_take_reading_tool
from beacon.knowledge import (
    DEFINITIONS_DIR,
    MINIMUM_READINGS,
    DefinitionError,
    Reading,
    alternatives,
    load,
    readings_for,
    terms,
)
from beacon.manifest import Manifest

# Field names below are the published names in the 2022 CDC/ATSDR SVI tract layer and the
# December 2025 FEMA NRI tract layer. Keeping the allow-list here is intentional: a plausible
# column name is exactly the sort of error these expert-authored files are meant to prevent.
SVI_RANK_COLUMNS = {
    "RPL_THEMES",
    "RPL_THEME1",
    "RPL_THEME2",
    "RPL_THEME3",
    "RPL_THEME4",
}
SVI_PERSON_COUNT_COLUMNS = {
    "E_TOTPOP",
    "E_MINRTY",
    "E_POV150",
    "E_AGE65",
    "E_DISABL",
    "E_LIMENG",
}
SVI_HOUSEHOLD_COUNT_COLUMNS = {"E_NOVEH"}
NRI_RECOVERY_COLUMNS = {"RESL_SCORE", "RESL_VALUE", "RESL_SPCTL"}
AVAILABLE_DEFINITION_COLUMNS = (
    SVI_RANK_COLUMNS
    | SVI_PERSON_COUNT_COLUMNS
    | SVI_HOUSEHOLD_COUNT_COLUMNS
    | NRI_RECOVERY_COLUMNS
)

GOOD = """
[[reading]]
id = "first_way"
statement = "One way to read it."
columns = ["A", "B"]

[[reading]]
id = "second_way"
statement = "Another way to read it."
operation = "some_rule"
source = "Where it comes from."
"""


def _write(tmp_path, name: str, body: str):
    (tmp_path / f"{name}.toml").write_text(body)
    return tmp_path


def test_a_written_term_reaches_the_caller_with_its_readings(tmp_path):
    found = load(_write(tmp_path, "vulnerability", GOOD))

    assert terms(tmp_path) == ["vulnerability"]
    assert [r.id for r in found["vulnerability"]] == ["first_way", "second_way"]
    assert found["vulnerability"][0].columns == ("A", "B")
    assert found["vulnerability"][1].operation == "some_rule"


def test_a_reading_says_either_what_it_measures_or_how_it_combines():
    """Both forms are runnable; neither is not."""
    assert Reading("t", "a", "s", columns=("A",)).as_dict()["columns"] == ["A"]
    assert Reading("t", "b", "s", operation="maximin").as_dict()["operation"] == "maximin"
    assert "columns" not in Reading("t", "b", "s", operation="maximin").as_dict()


def test_citations_survive_parsing_and_serialisation(tmp_path):
    body = """
[[reading]]
id = "first"
statement = "First reading."
columns = ["A"]
citations = ["https://doi.org/10.1000/first", "https://example.gov/method.pdf"]

[[reading]]
id = "second"
statement = "Second reading."
operation = "other_rule"
citations = ["https://doi.org/10.1000/second"]
"""
    readings = load(_write(tmp_path, "term", body))["term"]

    assert readings[0].citations == (
        "https://doi.org/10.1000/first",
        "https://example.gov/method.pdf",
    )
    assert readings[0].as_dict()["citations"] == [
        "https://doi.org/10.1000/first",
        "https://example.gov/method.pdf",
    ]


def test_a_malformed_citations_list_is_refused(tmp_path):
    body = """
[[reading]]
id = "first"
statement = "First reading."
columns = ["A"]
citations = "https://doi.org/10.1000/not-a-list"

[[reading]]
id = "second"
statement = "Second reading."
columns = ["B"]
citations = ["https://doi.org/10.1000/second"]
"""
    with pytest.raises(DefinitionError, match="first.*malformed citations list"):
        load(_write(tmp_path, "term", body))


def test_a_reading_with_neither_columns_nor_an_operation_is_refused(tmp_path):
    body = """
[[reading]]
id = "vague"
statement = "It means what it means."

[[reading]]
id = "other"
statement = "Something else."
columns = ["A"]
"""
    with pytest.raises(DefinitionError, match="neither columns nor an operation"):
        load(_write(tmp_path, "equity", body))


def test_a_term_offering_one_reading_is_refused(tmp_path):
    """One reading is a definition handed down. It would be recorded with no alternatives, which
    is the shape the verification layer already treats as a defect."""
    body = """
[[reading]]
id = "only_way"
statement = "The one true reading."
columns = ["A"]
"""
    with pytest.raises(DefinitionError, match="only 1 reading"):
        load(_write(tmp_path, "vulnerability", body))
    assert MINIMUM_READINGS == 2


def test_two_readings_sharing_an_id_are_refused(tmp_path):
    body = """
[[reading]]
id = "same"
statement = "First."
columns = ["A"]

[[reading]]
id = "same"
statement = "Second."
columns = ["B"]
"""
    with pytest.raises(DefinitionError, match="share the id 'same'"):
        load(_write(tmp_path, "equity", body))


def test_an_id_a_run_could_not_record_is_refused(tmp_path):
    body = GOOD.replace('id = "first_way"', 'id = "first way!"')
    with pytest.raises(DefinitionError, match="letters, digits and underscores"):
        load(_write(tmp_path, "equity", body))


def test_a_reading_with_no_statement_is_refused(tmp_path):
    body = GOOD.replace('statement = "One way to read it."', 'statement = ""')
    with pytest.raises(DefinitionError, match="has no statement"):
        load(_write(tmp_path, "equity", body))


def test_a_file_that_is_not_valid_toml_names_the_file(tmp_path):
    with pytest.raises(DefinitionError, match="equity.toml is not valid TOML"):
        load(_write(tmp_path, "equity", "[[reading]\nid = "))


def test_a_file_with_no_readings_at_all_is_refused(tmp_path):
    with pytest.raises(DefinitionError, match="defines no readings"):
        load(_write(tmp_path, "equity", "title = 'nothing here'"))


def test_a_missing_directory_means_the_agent_states_its_own_reading(tmp_path):
    """No definitions written down is the behaviour without this module, not an error."""
    assert load(tmp_path / "absent") == {}
    assert readings_for("vulnerability", tmp_path / "absent") == []


def test_alternatives_are_every_other_reading(tmp_path):
    found = readings_for("vulnerability", _write(tmp_path, "vulnerability", GOOD))

    assert alternatives(found, "first_way") == ["second_way"]
    assert alternatives(found, "second_way") == ["first_way"]


def test_a_term_is_matched_however_it_is_capitalised(tmp_path):
    _write(tmp_path, "vulnerability", GOOD)

    assert [r.id for r in readings_for("  Vulnerability  ", tmp_path)] == ["first_way", "second_way"]


@pytest.mark.parametrize(
    ("surface", "canonical"),
    [
        ("vulnerable", "vulnerability"),
        ("fair", "equity"),
        ("equitable", "equity"),
        ("optimal", "optimality"),
        ("best", "optimality"),
        ("recover", "recovery"),
        ("recovery capacity", "recovery"),
        ("capacity to recover", "recovery"),
    ],
)
def test_words_the_agent_actually_sees_resolve_to_the_written_construct(surface, canonical):
    """The prompt contains adjectives and verbs, not necessarily the noun used as a filename."""
    expected = [reading.id for reading in readings_for(canonical)]

    assert len(expected) >= MINIMUM_READINGS, canonical
    assert [reading.id for reading in readings_for(surface)] == expected
    result = make_readings_tool().handler({"term": surface})
    assert result["term"] == canonical
    assert [reading["id"] for reading in result["readings"]] == expected


# -- the readings the project actually ships ----------------------------------------------------


def test_every_shipped_definitions_file_loads():
    """The files a domain expert edits are checked by the suite, so a broken edit fails here
    rather than mid-run."""
    shipped = load()

    assert set(shipped) >= {"vulnerability", "equity", "optimality", "recovery"}
    for term, readings in shipped.items():
        assert len(readings) >= MINIMUM_READINGS, term
        for reading in readings:
            assert reading.statement.endswith("."), f"{term}/{reading.id}"
            assert reading.columns or reading.operation, f"{term}/{reading.id}"


def test_every_shipped_reading_has_a_stable_citation():
    """A dataset name is provenance; a URL or DOI is the literature backing Mustafa requested."""
    for term, readings in load().items():
        for reading in readings:
            assert reading.citations, f"{term}/{reading.id} has no citation"
            for citation in reading.citations:
                assert citation.startswith(("https://", "doi:")), (
                    f"{term}/{reading.id} has no stable URL or DOI: {citation!r}"
                )


def test_vulnerability_readings_use_the_published_svi_fields_and_correct_theme_mapping():
    by_id = {reading.id: reading for reading in readings_for("vulnerable")}

    assert by_id["svi_overall"].columns == ("RPL_THEMES",)
    assert by_id["svi_themes"].columns == (
        "RPL_THEME1",
        "RPL_THEME2",
        "RPL_THEME3",
        "RPL_THEME4",
    )
    mapping = by_id["svi_themes"].note.lower()
    assert "rpl_theme1 is socioeconomic" in mapping
    assert "rpl_theme2" in mapping and "household" in mapping
    assert "rpl_theme3" in mapping and "racial" in mapping and "minority" in mapping
    assert "rpl_theme4" in mapping and "transport" in mapping

    counts = by_id["svi_group_count"]
    assert set(counts.columns) == (
        (SVI_PERSON_COUNT_COLUMNS - {"E_TOTPOP"}) | SVI_HOUSEHOLD_COUNT_COLUMNS
    )
    assert "one group at a time" in counts.note.lower()
    assert "overlap" in counts.note.lower()
    assert "e_noveh" in counts.note.lower() and "household" in counts.note.lower()


def test_fairness_readings_use_counts_not_percentages_or_one_vote_per_tract():
    readings = readings_for("fair")
    allowed = SVI_PERSON_COUNT_COLUMNS | SVI_HOUSEHOLD_COUNT_COLUMNS

    assert len(readings) >= MINIMUM_READINGS
    for reading in readings:
        assert reading.columns, reading.id
        assert set(reading.columns) <= allowed, f"{reading.id}: {reading.columns!r}"
        assert not any(
            column.startswith(("EP_", "EPL_", "RPL_")) for column in reading.columns
        ), reading.id

    representation = next(reading for reading in readings if reading.id == "representation_parity")
    assert "E_TOTPOP" in representation.columns


def test_optimality_readings_keep_preferences_and_units_explicit():
    by_id = {reading.id: reading for reading in readings_for("optimal")}

    assert set(by_id) >= {"non_dominated", "weighted_sum"}
    assert by_id["non_dominated"].operation == "non_domination"
    assert "full non-dominated frontier" in by_id["non_dominated"].note.lower()

    weighted = by_id["weighted_sum"]
    assert weighted.operation == "weighted_additive_value"
    assert "normal" in weighted.statement.lower() + weighted.note.lower()
    assert "weights" in weighted.statement.lower() + weighted.note.lower()
    assert "objective directions" in weighted.note.lower()
    assert "raw dollars" in weighted.note.lower()


def test_recovery_readings_preserve_direction_and_geographic_resolution():
    by_id = {reading.id: reading for reading in readings_for("capacity to recover")}

    assert set(by_id) >= {
        "inverse_svi_overall",
        "inverse_svi_resources_access",
    }
    # FEMA Community Resilience is deliberately NOT offered: it is constant within a county,
    # every evaluation-set request is single-county, and an untaken reading is still replayed
    # as an alternative -- a constant-ranked alternative injects arbitrary tie-broken movement.
    # The README documents it and the reason; this pins both the absence and the documentation.
    assert "nri_community_resilience" not in by_id
    readme = (
        Path(__file__).resolve().parent.parent
        / "src" / "beacon" / "definitions" / "README.md"
    ).read_text()
    assert "RESL_SCORE" in readme and "constant" in readme

    inverse = by_id["inverse_svi_overall"]
    assert inverse.columns == ("RPL_THEMES",)
    assert inverse.operation == "one_minus_svi_overall"

    focused = by_id["inverse_svi_resources_access"]
    assert focused.columns == ("RPL_THEME1", "RPL_THEME4")
    assert focused.operation == "one_minus_task_relevant_svi_themes"
    assert "rpl_theme1 is socioeconomic" in focused.note.lower()
    assert "rpl_theme4 is housing type and transportation" in focused.note.lower()


def test_all_shipped_definition_columns_exist_in_the_sources_the_repo_fetches():
    for term in ("vulnerability", "equity", "recovery"):
        for reading in readings_for(term):
            unknown = set(reading.columns) - AVAILABLE_DEFINITION_COLUMNS
            assert not unknown, f"{term}/{reading.id} names unavailable column(s): {sorted(unknown)}"


def test_the_shipped_readings_of_a_term_are_genuinely_different():
    """Two readings naming the same columns and the same operation are one reading written
    twice, and recording a choice between them would report movement that cannot happen."""
    for term, readings in load().items():
        signatures = [(r.columns, r.operation) for r in readings]
        assert len(set(signatures)) == len(signatures), f"{term} has duplicate readings"


def test_the_definitions_directory_ships_with_the_package():
    assert DEFINITIONS_DIR.is_dir()
    assert (DEFINITIONS_DIR / "README.md").exists()

    packaged = resources.files("beacon").joinpath("definitions")
    assert packaged.is_dir()
    names = {item.name for item in packaged.iterdir()}
    expected = {
        "README.md",
        "vulnerability.toml",
        "equity.toml",
        "optimality.toml",
        "recovery.toml",
    }
    assert expected <= names


def test_definition_files_are_explicit_package_data():
    """Source-tree tests pass even if a built wheel silently drops every non-Python file."""
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["beacon"]

    assert "definitions/*.toml" in patterns
    assert "definitions/README.md" in patterns


# -- the tool the agent calls -------------------------------------------------------------------


def test_the_tool_returns_readings_and_the_terms_that_have_them():
    result = make_readings_tool().handler({"term": "vulnerability"})

    assert [r["id"] for r in result["readings"]] == [
        "svi_overall",
        "svi_themes",
        "svi_group_count",
    ]
    assert "equity" in result["terms_with_readings"]
    assert "recovery" in result["terms_with_readings"]


def test_an_unwritten_term_comes_back_empty_rather_than_failing():
    """The agent then states its own reading, and a reader can tell which terms the project
    settled from which the run settled."""
    result = make_readings_tool().handler({"term": "resilience"})

    assert result["readings"] == []
    assert result["terms_with_readings"]


def test_the_tool_refuses_an_empty_term():
    with pytest.raises(ToolError, match="non-empty 'term'"):
        make_readings_tool().handler({"term": "  "})


def test_the_tool_description_tells_the_agent_to_record_what_it_takes():
    """The tool is only useful if the reading it hands back reaches the manifest."""
    description = make_readings_tool().description

    assert "take_reading" in description
    assert "beacon_ws.choice" in description


def test_take_reading_returns_the_columns_operation_note_and_citations_it_committed_to():
    manifest = Manifest(prompt="test a literature-backed reading")
    expected = readings_for("vulnerable")[0]
    result = make_take_reading_tool(manifest=manifest, stage="analyst").handler(
        {"term": "vulnerable", "reading_id": expected.id}
    )

    assert result["recorded_as"] == "vulnerability_reading"
    assert result["columns"] == list(expected.columns)
    assert result["operation"] == expected.operation
    assert result["note"] == expected.note
    assert result["citations"] == list(expected.citations)
    assert manifest.choices[0].taken == expected.id
    assert all(citation in manifest.choices[0].rationale for citation in expected.citations)


def test_the_agent_is_given_the_tool():
    import inspect

    from beacon.agent.analyst import build_tools

    assert "make_readings_tool()" in inspect.getsource(build_tools)
