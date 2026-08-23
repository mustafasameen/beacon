"""Written readings reach the agent, and a malformed file says what is wrong with it.

The files here are authored by domain experts rather than by the code that reads them, so the
loader's job is as much to explain a mistake as to parse a correct file. Every failure case below
checks the message names the term and the offending reading, because the person who reads it is
editing TOML, not a traceback.
"""

from __future__ import annotations

import pytest

from beacon.agent.tools import ToolError, make_readings_tool
from beacon.knowledge import (
    DEFINITIONS_DIR,
    DefinitionError,
    MINIMUM_READINGS,
    Reading,
    alternatives,
    load,
    readings_for,
    terms,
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


# -- the readings the project actually ships ----------------------------------------------------


def test_every_shipped_definitions_file_loads():
    """The files a domain expert edits are checked by the suite, so a broken edit fails here
    rather than mid-run."""
    shipped = load()

    assert set(shipped) >= {"vulnerability", "equity", "optimality"}
    for term, readings in shipped.items():
        assert len(readings) >= MINIMUM_READINGS, term
        for reading in readings:
            assert reading.statement.endswith("."), f"{term}/{reading.id}"
            assert reading.columns or reading.operation, f"{term}/{reading.id}"


def test_the_shipped_readings_of_a_term_are_genuinely_different():
    """Two readings naming the same columns and the same operation are one reading written
    twice, and recording a choice between them would report movement that cannot happen."""
    for term, readings in load().items():
        signatures = [(r.columns, r.operation) for r in readings]
        assert len(set(signatures)) == len(signatures), f"{term} has duplicate readings"


def test_the_definitions_directory_ships_with_the_package():
    assert DEFINITIONS_DIR.is_dir()
    assert (DEFINITIONS_DIR / "README.md").exists()


# -- the tool the agent calls -------------------------------------------------------------------


def test_the_tool_returns_readings_and_the_terms_that_have_them():
    result = make_readings_tool().handler({"term": "vulnerability"})

    assert [r["id"] for r in result["readings"]] == ["svi_overall", "svi_themes", "svi_components"]
    assert "equity" in result["terms_with_readings"]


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

    assert "record_choice" in description
    assert "beacon_ws.choice" in description


def test_the_agent_is_given_the_tool():
    from beacon.agent.analyst import build_tools

    import inspect

    assert "make_readings_tool()" in inspect.getsource(build_tools)
