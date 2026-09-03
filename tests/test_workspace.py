"""The workspace generated code works in, and the round trip through the real sandbox.

The round-trip test is the one that matters. Every other test here can pass while the thing the
workspace exists for -- generated code opening staged data and handing a result back -- is broken,
because staging and reading are testable in-process and the import path that connects them is not.
"""

from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from beacon.agent.workspace import Workspace
from beacon.sandbox import ExecutionSandbox


def _tracts() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "GEOID": ["48201001", "48201002", "48201003"],
            "svi": [0.9, 0.2, 0.6],
            "eal": [10.0, 500.0, 50.0],
        },
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs="EPSG:4326",
    )


def test_staging_a_geodataframe_records_what_generated_code_needs(tmp_path):
    workspace = Workspace(tmp_path)
    layer = workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")

    assert layer.format == "geoparquet"
    assert layer.rows == 3
    assert layer.epsg == 4326
    assert "GEOID" in layer.fields
    assert layer.path.exists()


def test_staging_a_plain_dataframe_uses_parquet_and_records_no_crs(tmp_path):
    workspace = Workspace(tmp_path)
    layer = workspace.stage("svi", pd.DataFrame({"GEOID": ["1"], "RPL_THEMES": [0.5]}))

    assert layer.format == "parquet"
    assert layer.epsg is None


def test_restaging_a_name_replaces_it(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())
    workspace.stage("tracts", _tracts().iloc[:1])

    assert workspace.layers["tracts"].rows == 1


def test_an_empty_name_raises(tmp_path):
    with pytest.raises(ValueError, match="non-empty name"):
        Workspace(tmp_path).stage("  ", _tracts())


def test_reading_a_result_that_was_never_saved_raises_and_says_what_to_call(tmp_path):
    with pytest.raises(FileNotFoundError, match="save_result"):
        Workspace(tmp_path).read_result()


def test_a_result_missing_its_columns_raises(tmp_path):
    workspace = Workspace(tmp_path)
    (tmp_path / "result.csv").write_text("unit,whatever\n1,2\n")
    with pytest.raises(ValueError, match="unit and score"):
        workspace.read_result()


def test_generated_code_round_trips_through_the_sandbox(tmp_path):
    """Stage a layer, run code that opens it, and read back what that code produced.

    This exercises the import path the sandbox bootstrap sets up for the workspace helper and
    the allowlist entry that permits it, neither of which any in-process test reaches.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")

    code = (
        "import beacon_ws\n"
        "tracts = beacon_ws.load('tracts')\n"
        "tracts['score'] = tracts['svi']\n"
        "beacon_ws.save_result(tracts, 'GEOID', 'score', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    ranking = workspace.read_result()
    assert list(ranking["unit"]) == ["48201001", "48201003", "48201002"]
    assert ranking["score"].is_monotonic_decreasing


def test_generated_code_that_computes_but_never_saves_is_a_failed_run(tmp_path):
    """Clean exit, no ranking. The pipeline must treat this as failure, not as an empty result."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run("import beacon_ws\ntracts = beacon_ws.load('tracts')\n")

    assert result.ok
    with pytest.raises(FileNotFoundError):
        workspace.read_result()


def test_asking_for_a_layer_that_was_not_staged_names_the_ones_that_were(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run("import beacon_ws\nbeacon_ws.path('svi')\n")

    assert not result.ok
    assert "tracts" in result.stderr


def test_reopening_a_workspace_keeps_the_layers_already_staged(tmp_path):
    """Constructing a Workspace on an existing directory must not blank its index.

    It used to. Reopening a finished run to re-execute its analysis -- which is what a what-if
    does -- rewrote layers.json from an empty in-memory index, and the generated code then
    failed with "no layer named ...". The parquet files were still on disk the whole time; only
    the index pointing at them had been thrown away.
    """
    first = Workspace(tmp_path)
    first.stage("tracts", _tracts(), role="boundary", source="tigerweb")
    first.stage("svi", pd.DataFrame({"GEOID": ["1"], "RPL_THEMES": [0.5]}))

    reopened = Workspace(tmp_path)

    assert set(reopened.layers) == {"tracts", "svi"}
    assert reopened.layers["tracts"].rows == 3
    assert reopened.layers["tracts"].epsg == 4326
    assert "RPL_THEMES" in reopened.layers["svi"].fields


def test_a_reopened_workspace_serves_its_layers_to_generated_code(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("units", pd.DataFrame({"GEOID": ["a", "b"], "v": [2.0, 1.0]}))

    reopened = Workspace(tmp_path)
    code = (
        "import beacon_ws\n"
        "units = beacon_ws.load('units')\n"
        "beacon_ws.save_result(units, 'GEOID', 'v', 'a test score', 'units', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    assert list(reopened.read_result()["unit"]) == ["a", "b"]


def test_an_index_pointing_at_missing_files_drops_those_entries(tmp_path):
    """A stale index must not promise layers whose files are gone."""
    workspace = Workspace(tmp_path)
    workspace.stage("gone", pd.DataFrame({"GEOID": ["1"]}))
    workspace.layers["gone"].path.unlink()

    assert Workspace(tmp_path).layers == {}


def test_an_emptied_index_is_rebuilt_from_the_staged_files(tmp_path):
    """A directory with layers on disk and an empty index has lost a pointer, not a dataset."""
    first = Workspace(tmp_path)
    first.stage("tracts", _tracts())
    first.stage("svi", pd.DataFrame({"GEOID": ["1"], "RPL_THEMES": [0.5]}))
    (tmp_path / "layers.json").write_text("{}")

    recovered = Workspace(tmp_path)

    assert set(recovered.layers) == {"tracts", "svi"}
    assert recovered.layers["tracts"].epsg == 4326
    assert recovered.layers["tracts"].format == "geoparquet"
    assert recovered.layers["svi"].format == "parquet"
    assert "recovered" in recovered.layers["svi"].source


def test_the_unit_of_analysis_is_a_parameter_not_a_census_tract(tmp_path):
    """A signature naming the output freezes the task whatever the prompt allows.

    `save_ranking` required a GEOID, so a request about hospitals, road segments or shelters had
    nowhere to put its answer whatever the prompt said. Track A's own text asks for "flood risk
    assessment for critical urban infrastructure", whose unit is a facility.
    """
    workspace = Workspace(tmp_path)
    workspace.stage(
        "hospitals",
        pd.DataFrame({"FACILITY_ID": ["A", "B"], "expected_loss": [2.0, 5.0]}),
    )
    code = (
        "import beacon_ws\n"
        "h = beacon_ws.load('hospitals')\n"
        "beacon_ws.save_result(h, 'FACILITY_ID', 'expected_loss',\n"
        "                      'annual loss in dollars', 'hospitals', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        assert sandbox.run(code).ok

    result = workspace.read_result()
    assert list(result["unit"]) == ["B", "A"]
    meta = workspace.result_meta()
    assert meta["unit_column"] == "unit", "the metadata names the delivered column"
    assert meta["source_unit_column"] == "FACILITY_ID", "and keeps the agent's own name"
    assert meta["what"] == "annual loss in dollars"


def test_what_the_score_means_is_recorded_beside_it(tmp_path):
    """A column called "score" says nothing about what a high one means."""
    workspace = Workspace(tmp_path)
    workspace.stage("u", pd.DataFrame({"seg": ["a"], "hours": [3.0]}))
    code = (
        "import beacon_ws\n"
        "beacon_ws.save_result(beacon_ws.load('u'), 'seg', 'hours', 'hours until egress',\n                      'road segments', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        assert sandbox.run(code).ok

    assert workspace.result_meta()["what"] == "hours until egress"


def test_the_analysis_names_what_it_scored_in_plain_words(tmp_path):
    """"3 facility ids ranked" is not a sentence anyone would write.

    The column name is for the join; the noun is for the reader. The analysis knows both.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("h", pd.DataFrame({"FACILITY_ID": ["A"], "exposure": [1.0]}))
    code = (
        "import beacon_ws\n"
        "beacon_ws.save_result(beacon_ws.load('h'), 'FACILITY_ID', 'exposure',\n"
        "                      'beds in the floodplain', 'hospitals', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        assert sandbox.run(code).ok

    assert workspace.result_meta()["units"] == "hospitals"


def test_an_analysis_that_will_not_say_what_it_scored_is_refused(tmp_path):
    """Every default here is a guess about the task.

    Deriving the noun from the column gave "3 facility ids ranked"; special-casing GEOID back to
    "census tracts" put the assumption this function exists to remove into its own fallback.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("t", pd.DataFrame({"GEOID": ["1"], "s": [1.0]}))
    code = (
        "import beacon_ws\n"
        "beacon_ws.save_result(beacon_ws.load('t'), 'GEOID', 's', 'a score', '', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert not result.ok
    assert "say what you scored" in result.stderr


def test_an_analysis_that_will_not_say_what_the_score_means_is_refused(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("t", pd.DataFrame({"GEOID": ["1"], "s": [1.0]}))
    code = (
        "import beacon_ws\n"
        "beacon_ws.save_result(beacon_ws.load('t'), 'GEOID', 's', '', 'census tracts', geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert not result.ok
    assert "say what the score is" in result.stderr


# --------------------------------------------------------------------------------------
# Competing objectives: the channel a trade-off curve comes back through
# --------------------------------------------------------------------------------------


def _save_with(objectives: str) -> str:
    """Generated code that ranks the fixture and declares ``objectives``."""
    return (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "t['score'] = t['svi'] * 0.5 + (t['eal'] / t['eal'].max()) * 0.5\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'tracts', geometry_from=None,\n"
        f"    headline='a headline that says something', objectives={objectives})\n"
    )


def test_declared_objectives_round_trip_as_raw_columns(tmp_path):
    """The frontier is computed from the raw columns, so those are what must survive.

    Saving the blended score under two names would produce a frontier where every unit is
    non-dominated, which looks like a rich answer and means nothing.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")

    code = _save_with(
        "[{'name': 'social vulnerability', 'column': 'svi', 'direction': 'max'},"
        " {'name': 'economic loss', 'column': 'eal', 'direction': 'max'}]"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)
    assert result.ok, result.stderr

    objectives = workspace.read_objectives()
    assert objectives is not None
    assert set(objectives.columns) == {"unit", "social vulnerability", "economic loss"}
    # Raw values, not the blend.
    assert sorted(objectives["economic loss"]) == [10.0, 50.0, 500.0]

    declared = workspace.result_meta()["objectives"]
    assert [o["direction"] for o in declared] == ["max", "max"]


def test_no_objectives_is_the_ordinary_case_and_not_an_error(tmp_path):
    """Most requests measure one thing. ``None`` distinguishes that from a failed computation."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "beacon_ws.save_result(t, 'GEOID', 'svi', 'a score', 'tracts')\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    assert workspace.read_objectives() is None
    assert workspace.result_meta()["objectives"] is None


@pytest.mark.parametrize(
    ("objectives", "expected"),
    [
        (
            "[{'name': 'only one', 'column': 'svi', 'direction': 'max'}]",
            "at least two",
        ),
        (
            "[{'name': 'a', 'column': 'svi', 'direction': 'max'},"
            " {'name': 'b', 'column': 'eal'}]",
            "direction",
        ),
        (
            "[{'name': 'a', 'column': 'svi', 'direction': 'max'},"
            " {'name': 'b', 'column': 'eal', 'direction': 'sideways'}]",
            "could mean either thing",
        ),
        (
            "[{'name': 'a', 'column': 'svi', 'direction': 'max'},"
            " {'name': 'b', 'column': 'not_a_column', 'direction': 'max'}]",
            "not in the frame",
        ),
    ],
)
def test_malformed_objectives_are_refused_with_a_message_naming_the_fix(
    tmp_path, objectives, expected
):
    """Refused rather than reported, unlike headline and geometry_from.

    Those only make a run thinner. A frontier built from the wrong column, or with a direction
    inverted, is a confident wrong answer about what the analysis traded away, and a refusal is
    warranted only for that class.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(_save_with(objectives))

    assert not result.ok
    assert expected in result.stderr
    # Nothing half-written: a refused declaration must not leave a partial frontier behind.
    assert workspace.read_objectives() is None


# --------------------------------------------------------------------------------------
# The harness failure modes, applied to the new argument
# --------------------------------------------------------------------------------------
#
# A validated argument is a behavioural change to something the suite does not control: every
# test here calls the function correctly, and the caller that matters does not. So each shape a
# model plausibly writes is enumerated and asserted to be either accepted or answered with a
# message naming the fix. An argument refused in words that do not say what to write instead
# leaves the caller with nothing to do but retry the same thing.


@pytest.mark.parametrize(
    ("objectives", "accepted"),
    [
        # Unambiguous alternative spellings: translated, not refused.
        ("[('loss', 'eal', 'max'), ('vulnerability', 'svi', 'max')]", True),
        ("[{'name': 'a', 'column': 'eal', 'direction': 'maximize'},"
         " {'name': 'b', 'column': 'svi', 'direction': 'maximise'}]", True),
        ("[{'name': 'a', 'column': 'eal', 'direction': 'higher'},"
         " {'name': 'b', 'column': 'svi', 'direction': 'LOWER'}]", True),
        # Genuinely ambiguous or wrong: refused.
        ("{'loss': 'eal', 'vulnerability': 'svi'}", False),
        ("[{'name': 'a', 'column': 'eal', 'direction': 'up'},"
         " {'name': 'b', 'column': 'svi', 'direction': 'down'}]", False),
    ],
)
def test_objective_shapes_a_model_actually_writes(tmp_path, objectives, accepted):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(_save_with(objectives))

    assert result.ok is accepted, result.stderr
    if accepted:
        assert workspace.read_objectives() is not None
    else:
        # Whatever else it says, it must contain the literal the agent should write.
        assert "'max'" in result.stderr and "'min'" in result.stderr


def test_pointing_an_objective_at_the_blended_score_is_named_as_such(tmp_path):
    """The mistake that produces a frontier holding everything, which reads as a rich answer.

    With only three units the non-dominated share cannot distinguish that mistake from an
    analysis legitimately ranking by one of its own objectives, so the refusal stands: too few
    units to judge is not evidence that the frontier is informative."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            _save_with(
                "[{'name': 'blend', 'column': 'score', 'direction': 'max'},"
                " {'name': 'vulnerability', 'column': 'svi', 'direction': 'max'}]"
            )
        )

    assert not result.ok
    assert "the column you ranked by" in result.stderr
    assert "RAW" in result.stderr


def test_ranking_by_one_of_two_real_objectives_is_allowed_when_the_frontier_discriminates(tmp_path):
    """An analysis that filters on one quantity and ranks the survivors by a second is ranking
    by one of its own objectives. That is a legitimate shape, and refusing it on the column name
    alone rejected a complete analysis after it had run, along with every configuration of its
    replay."""
    import geopandas as gpd
    from shapely.geometry import Point

    n = 40
    frame = gpd.GeoDataFrame(
        {
            "GEOID": [f"4820100{i:02d}" for i in range(n)],
            "svi": [round((i * 17 % 100) / 100, 2) for i in range(n)],
            "eal": [float((i * 31) % 97) for i in range(n)],
        },
        geometry=[Point(i % 8, i // 8) for i in range(n)],
        crs="EPSG:4326",
    )
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", frame)

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "beacon_ws.save_result(t, 'GEOID', 'svi', 'ranked by vulnerability', 'tracts',\n"
        "    geometry_from=None, headline='a headline that says something',\n"
        "    objectives=[{'name': 'vulnerability', 'column': 'svi', 'direction': 'max'},\n"
        "                {'name': 'loss', 'column': 'eal', 'direction': 'max'}])\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr


def test_two_objectives_reading_one_column_cannot_trade(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            _save_with(
                "[{'name': 'a', 'column': 'svi', 'direction': 'max'},"
                " {'name': 'b', 'column': 'svi', 'direction': 'min'}]"
            )
        )

    assert not result.ok
    assert "already names" in result.stderr


def test_objectives_survive_the_fence_and_whitespace_paths(tmp_path):
    """The formatting defects that cost three separate rounds must not reappear here.

    A markdown fence, a BOM and trailing prose each defeated ``run_code`` once, and each time
    the agent was told something that did not name the real problem. This asserts the new
    argument rides through the same unfencing path rather than reintroducing a shape check.
    """
    from beacon.agent.tools import unfence

    body = _save_with(
        "[{'name': 'a', 'column': 'eal', 'direction': 'max'},"
        " {'name': 'b', 'column': 'svi', 'direction': 'max'}]"
    )
    fenced = "﻿Here is the analysis:\n\n```python\n" + body + "```\n\nThat should do it."
    assert unfence(fenced).strip() == body.strip()

    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(unfence(fenced))
    assert result.ok, result.stderr
    assert workspace.read_objectives() is not None


# --------------------------------------------------------------------------------------
# The agent's own account of the answer
# --------------------------------------------------------------------------------------


def test_the_agent_can_structure_the_part_of_the_report_that_is_the_answer(tmp_path):
    """The parts an answer needs are a property of the question, not of the harness.

    A fixed set of headings answers whichever question it was written for. What follows the
    agent's sections stays fixed on purpose: those are the evidence rather than the answer, and
    a reader comparing two runs has to find them in the same place.
    """
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "beacon_ws.save_result(t, 'GEOID', 'svi', 'a score', 'tracts', sections=[\n"
        "    {'heading': 'Where the risk concentrates', 'body': 'Along the eastern edge.'},\n"
        "    {'heading': 'What I could not settle', 'body': 'Whether renters count separately.'},\n"
        "])\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    sections = workspace.result_meta()["sections"]
    assert [s["heading"] for s in sections] == [
        "Where the risk concentrates", "What I could not settle",
    ]
    assert sections[0]["body"] == "Along the eastern edge."


def test_a_run_without_sections_still_produces_a_report(tmp_path):
    """Optional, so an agent that says nothing extra is not a failed run."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "t = beacon_ws.load('tracts')\n"
            "beacon_ws.save_result(t, 'GEOID', 'svi', 'a score', 'tracts')\n"
        )

    assert result.ok, result.stderr
    assert workspace.result_meta()["sections"] is None


@pytest.mark.parametrize(
    "sections",
    [
        "[{'heading': 'Only a heading'}]",
        "[{'body': 'Only a body'}]",
        "[{'heading': '', 'body': 'empty heading'}]",
        "'not a list at all'",
    ],
)
def test_a_half_written_section_is_refused_with_the_shape_to_write(tmp_path, sections):
    """A heading with no body renders as an empty promise in the delivered report."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "t = beacon_ws.load('tracts')\n"
            f"beacon_ws.save_result(t, 'GEOID', 'svi', 'a score', 'tracts', sections={sections})\n"
        )

    assert not result.ok
    assert "heading" in result.stderr and "body" in result.stderr


def test_a_heading_body_pair_is_accepted_as_well_as_a_dict(tmp_path):
    """Unambiguous, so translated rather than refused."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "t = beacon_ws.load('tracts')\n"
            "beacon_ws.save_result(t, 'GEOID', 'svi', 'a score', 'tracts',\n"
            "    sections=[('Where the risk sits', 'On the eastern edge.')])\n"
        )

    assert result.ok, result.stderr
    assert workspace.result_meta()["sections"][0]["heading"] == "Where the risk sits"


# --------------------------------------------------------------------------------------
# An answer that is a quantity, not a list of places
# --------------------------------------------------------------------------------------


def test_a_question_asking_for_a_quantity_is_answered_with_one(tmp_path):
    """Returning a ranking for "how many hospitals are in the floodplain" answers a different
    question. The unit column and the score column are not optional in save_result for good
    reasons, and neither exists for a quantity."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "threshold = beacon_ws.choice('svi_threshold', 0.5)\n"
        "beacon_ws.save_number(int((t['svi'] > threshold).sum()),\n"
        "    'tracts above the vulnerability threshold')\n"
    )
    workspace.write_choices({"svi_threshold": 0.5})
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    meta = workspace.result_meta()
    assert meta["kind"] == "number"
    assert meta["value"] == 2.0
    assert meta["what"] == "tracts above the vulnerability threshold"
    # Still readable by everything that reads a result, so nothing downstream has to special-case
    # its existence -- only its meaning.
    assert len(workspace.read_result()) == 1


def test_a_ranking_still_declares_itself_a_ranking(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "t = beacon_ws.load('tracts')\n"
            "beacon_ws.save_result(t, 'GEOID', 'svi', 'a score', 'tracts')\n"
        )

    assert result.ok, result.stderr
    assert workspace.result_meta()["kind"] == "ranking"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("'not a number'", "takes a single number"),
        ("float('nan')", "not a usable number"),
        ("float('inf')", "not a usable number"),
    ],
)
def test_an_answer_that_is_not_a_usable_number_is_refused(tmp_path, value, expected):
    """A NaN answer is a computation that went wrong upstream, not a result to report."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts())

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            f"beacon_ws.save_number({value}, 'a count')\n"
        )

    assert not result.ok
    assert expected in result.stderr


def test_a_number_with_no_description_is_refused(tmp_path):
    workspace = Workspace(tmp_path)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run("import beacon_ws\nbeacon_ws.save_number(42, '')\n")

    assert not result.ok
    assert "say what the number is" in result.stderr


# --------------------------------------------------------------------------------------
# Moving a value between polygons that do not line up
# --------------------------------------------------------------------------------------


def _county_and_tracts():
    """One county worth 100, split into two equal-area tracts with 90% of people in the west."""
    from shapely.geometry import box

    county = gpd.GeoDataFrame(
        {"county": ["A"], "loss": [100.0]}, geometry=[box(0, 0, 2, 1)], crs="EPSG:3857"
    )
    tracts = gpd.GeoDataFrame(
        {"GEOID": ["west", "east"], "pop": [900.0, 100.0]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:3857",
    )
    return county, tracts


def _run(tmp_path, body: str):
    workspace = Workspace(tmp_path)
    county, tracts = _county_and_tracts()
    workspace.stage("county", county)
    workspace.stage("tracts", tracts)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        return sandbox.run(
            "import beacon_ws\n"
            "county = beacon_ws.load('county')\n"
            "tracts = beacon_ws.load('tracts')\n" + body
        )


def test_area_weighting_and_population_weighting_disagree_and_both_are_computed(tmp_path):
    """The whole reason this is a recorded choice rather than a detail.

    Equal areas, nine tenths of the people in one of them. Splitting by area sends half the loss
    to each; following the population sends nine tenths west. Same data, same county.
    """
    result = _run(tmp_path, (
        "for m in ('areal', 'population_and_area'):\n"
        "    out = beacon_ws.areal_interpolate(county, tracts, 'loss', kind='extensive',\n"
        "        method=m, weights=tracts, weight_column='pop')\n"
        "    print(m, list(out['loss'].round(1)))\n"
    ))

    assert result.ok, result.stderr
    assert "areal [50.0, 50.0]" in result.stdout
    assert "population_and_area [90.0, 10.0]" in result.stdout


def test_a_rate_is_averaged_and_never_split(tmp_path):
    """Half a percentile is not a thing. Splitting an intensive value invents quantities."""
    result = _run(tmp_path, (
        "rate = county.copy(); rate['svi'] = 0.8\n"
        "out = beacon_ws.areal_interpolate(rate, tracts, 'svi', kind='intensive', method='areal')\n"
        "print(list(out['svi'].round(3)))\n"
    ))

    assert result.ok, result.stderr
    assert "[0.8, 0.8]" in result.stdout


def test_an_extensive_value_is_conserved_across_the_target(tmp_path):
    """What went in comes out. A method that loses or invents totals is wrong however
    plausible each individual number looks."""
    result = _run(tmp_path, (
        "out = beacon_ws.areal_interpolate(county, tracts, 'loss', kind='extensive',\n"
        "    method='population_and_area', weights=tracts, weight_column='pop')\n"
        "print('total', round(out['loss'].sum(), 6))\n"
    ))

    assert result.ok, result.stderr
    assert "total 100.0" in result.stdout


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("'loss', kind='counts', method='areal'", "kind must be"),
        ("'loss', kind='extensive', method='magic'", "method must be"),
        ("'loss', kind='extensive', method='population_and_area'", "needs weights="),
        ("'not_a_column', kind='extensive', method='areal'", "no column"),
    ],
)
def test_the_arguments_that_change_the_arithmetic_have_no_defaults(tmp_path, call, expected):
    """Both kind and method silently produce a plausible number if guessed wrong, so neither
    may be inferred. Same reason `units` and `direction` are required elsewhere."""
    result = _run(
        tmp_path,
        f"beacon_ws.areal_interpolate(county, tracts, {call})\n",
    )

    assert not result.ok
    assert expected in result.stderr


def test_layers_that_do_not_overlap_are_refused_rather_than_returning_zeros(tmp_path):
    """Zeros everywhere is a result. "These cover different places" is the actual problem."""
    result = _run(tmp_path, (
        "far = county.copy(); far['geometry'] = far.translate(1000, 1000)\n"
        "beacon_ws.areal_interpolate(far, tracts, 'loss', kind='extensive', method='areal')\n"
    ))

    assert not result.ok
    assert "do not overlap" in result.stderr


# --------------------------------------------------------------------------------------
# Spatial pattern, margins, and who the answer serves
# --------------------------------------------------------------------------------------


def _grid():
    """A 5x4 grid of 1 km cells, with a corridor and a scattered set marked."""
    from shapely.geometry import box

    cells, ids = [], []
    for row in range(4):
        for col in range(5):
            cells.append(box(col * 1000, row * 1000, (col + 1) * 1000, (row + 1) * 1000))
            ids.append(f"{row}{col}")
    grid = gpd.GeoDataFrame({"id": ids}, geometry=cells, crs="EPSG:3857")
    grid["corridor"] = grid["id"].isin(["00", "01", "02", "03"])
    grid["scattered"] = grid["id"].isin(["00", "04", "30", "34"])
    return grid


def _in_sandbox(tmp_path, body: str):
    workspace = Workspace(tmp_path)
    workspace.stage("cells", _grid())
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        return sandbox.run("import beacon_ws, json\ncells = beacon_ws.load('cells')\n" + body)


def test_a_corridor_and_a_scattered_set_are_told_apart_by_computed_numbers(tmp_path):
    """Twelve touching units are a corridor to stage around; twelve scattered ones are twelve
    separate problems. That difference is what a ranking alone cannot show, and it is the kind
    of statement a model will otherwise invent."""
    result = _in_sandbox(tmp_path, (
        "for name in ('corridor', 'scattered'):\n"
        "    print(name, json.dumps(beacon_ws.spatial_pattern(cells, selected_column=name)))\n"
    ))
    assert result.ok, result.stderr

    lines = dict(line.split(" ", 1) for line in result.stdout.strip().splitlines())
    corridor, scattered = json.loads(lines["corridor"]), json.loads(lines["scattered"])

    assert corridor["pieces"] == 1 and corridor["touching"] == 4
    # They touch, so the true gap is zero. A centroid comparison would say 1 km and overstate
    # how separated they are -- the two are reported apart for exactly that reason.
    assert corridor["gap_km_mean"] == 0.0
    assert corridor["centre_km_mean"] == 1.0
    assert corridor["spread_km"] == 3.0 and corridor["bearing"] == "south"

    assert scattered["pieces"] == 4 and scattered["touching"] == 0
    # Corners of a 5x4 km grid: the nearest edge-to-edge gap is the 2 km vertical one, not the
    # 3 km centre-to-centre distance.
    assert scattered["gap_km_mean"] == 2.0
    assert scattered["centre_km_mean"] == 3.0
    assert scattered["spread_km"] == 5.0 and scattered["bearing"] == "centred"


def test_a_selection_that_does_not_exist_is_refused_rather_than_described(tmp_path):
    result = _in_sandbox(tmp_path, (
        "cells['none'] = False\n"
        "beacon_ws.spatial_pattern(cells, selected_column='none')\n"
    ))
    assert not result.ok
    assert "no units were selected" in result.stderr


def test_estimates_within_their_margins_are_reported_as_indistinguishable(tmp_path):
    """The check nobody runs. At tract level ACS margins are routinely wider than the gap
    between two tracts, and ranking on point estimates treats that gap as real."""
    workspace = Workspace(tmp_path)
    workspace.stage("cells", _grid())
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws, json\n"
            "print(json.dumps(beacon_ws.differs_beyond_margin(1200, 300, 1160, 280)))\n"
            "print(json.dumps(beacon_ws.differs_beyond_margin(1200, 50, 900, 40)))\n"
        )
    assert result.ok, result.stderr

    close, apart = [json.loads(line) for line in result.stdout.strip().splitlines()]
    # 40 apart, margins of 300 and 280: not separable.
    assert close["differs"] is False and close["difference"] == 40.0
    # 300 apart, margins of 50 and 40: separable.
    assert apart["differs"] is True


def test_who_the_answer_serves_is_computed_against_everywhere_else(tmp_path):
    """A priority set that never checks who it selected has skipped the part that matters."""
    grid = _grid()
    # Everyone in the corridor is in group A; everyone outside is in group B.
    grid["group_a"] = [100 if c else 10 for c in grid["corridor"]]
    grid["group_b"] = [10 if c else 100 for c in grid["corridor"]]

    workspace = Workspace(tmp_path)
    workspace.stage("cells", grid)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws, json\n"
            "cells = beacon_ws.load('cells')\n"
            "print(json.dumps(beacon_ws.who_it_serves(cells, 'corridor', ['group_a','group_b'])))\n"
        )
    assert result.ok, result.stderr

    served = json.loads(result.stdout.strip())
    assert served["group_a"]["ratio"] > 1, "group A must read as overrepresented in the selection"
    assert served["group_b"]["ratio"] < 1


def test_comparing_a_selection_to_itself_is_refused(tmp_path):
    """Selecting everything leaves nothing to compare against, and a ratio of 1.0 would read
    as a finding of perfect balance rather than as an absent comparison."""
    grid = _grid()
    grid["all"] = True
    grid["pop"] = 10

    workspace = Workspace(tmp_path)
    workspace.stage("cells", grid)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "cells = beacon_ws.load('cells')\n"
            "beacon_ws.who_it_serves(cells, 'all', ['pop'])\n"
        )
    assert not result.ok
    assert "no comparison to make" in result.stderr


def test_a_join_that_matched_nothing_is_refused_not_carried_forward(tmp_path):
    """The classic "it ran fine" disaster: the frame keeps its rows, the joined column is all
    null, every later step runs cleanly, and the answer is computed from nothing."""
    workspace = Workspace(tmp_path)
    workspace.stage("cells", _grid())
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "cells = beacon_ws.load('cells')\n"
            "cells['from_the_other_side'] = None\n"
            "beacon_ws.joined_well(cells, ['from_the_other_side'])\n"
        )

    assert not result.ok
    assert "matched nothing" in result.stderr
    assert "coordinate reference system" in result.stderr


def test_a_partial_join_is_reported_rather_than_refused(tmp_path):
    """A source genuinely lacking data for some units is an ordinary outcome. The number is
    what a reader needs; refusing it would fail runs that are merely thin."""
    grid = _grid()
    grid["value"] = [1.0 if i % 2 == 0 else None for i in range(len(grid))]

    workspace = Workspace(tmp_path)
    workspace.stage("cells", grid)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws, json\n"
            "cells = beacon_ws.load('cells')\n"
            "print(json.dumps(beacon_ws.joined_well(cells, ['value'])))\n"
        )

    assert result.ok, result.stderr
    reported = json.loads(result.stdout.strip())["value"]
    assert reported["matched"] == 10 and reported["of"] == 20
    assert reported["coverage"] == 0.5


# --------------------------------------------------------------------------------------
# The rest of the spatial operator set: size, topology, and the comparative question
# --------------------------------------------------------------------------------------

UTM = "EPSG:32617"


def _zone_and_shelters():
    from shapely.geometry import LineString, Point, box

    zone = gpd.GeoDataFrame({"id": ["z"]}, geometry=[box(0, 0, 2000, 2000)], crs=UTM)
    shelters = gpd.GeoDataFrame(
        {"name": ["inside", "edge", "far"]},
        geometry=[Point(1000, 1000), Point(2000, 1000), Point(9000, 1000)], crs=UTM,
    )
    road = gpd.GeoDataFrame(
        {"name": ["main"]}, geometry=[LineString([(0, 0), (3000, 4000)])], crs=UTM
    )
    return zone, shelters, road


def _with_zone(tmp_path, body):
    workspace = Workspace(tmp_path)
    zone, shelters, road = _zone_and_shelters()
    for name, layer in (("zone", zone), ("shelters", shelters), ("road", road)):
        workspace.stage(name, layer)
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        return sandbox.run(
            "import beacon_ws, json\n"
            "zone, shelters, road = (beacon_ws.load(n) for n in ('zone','shelters','road'))\n"
            + body
        )


def test_a_line_is_measured_by_length_and_a_polygon_by_area(tmp_path):
    """A road segment has a length and no meaningful area. Reporting its area is a category
    error rather than an approximation, and units of analysis here include road segments."""
    result = _with_zone(tmp_path, (
        "print(round(float(beacon_ws.measure(zone, 'area_km2').iloc[0]), 3))\n"
        "print(round(float(beacon_ws.measure(road, 'length_km').iloc[0]), 3))\n"
    ))
    assert result.ok, result.stderr
    area, length = result.stdout.split()
    assert float(area) == 4.0        # a 2 km square
    assert float(length) == 5.0      # a 3-4-5 triangle


def test_web_mercator_is_refused_for_area(tmp_path):
    """It is conformal, so area inflates with latitude and the number looks entirely
    reasonable. This is the guard that catches it, reached from the agent's own code."""
    workspace = Workspace(tmp_path)
    zone, _, _ = _zone_and_shelters()
    workspace.stage("zone", zone.to_crs("EPSG:3857"))
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "beacon_ws.measure(beacon_ws.load('zone'), 'area_km2')\n"
        )
    assert not result.ok
    assert "conformal" in result.stderr


@pytest.mark.parametrize(
    ("how", "expected"),
    [
        ("within", {"inside": True, "edge": False, "far": False}),
        ("touches", {"inside": False, "edge": True, "far": False}),
        ("intersects", {"inside": True, "edge": True, "far": False}),
    ],
)
def test_the_predicates_separate_inside_from_on_the_edge(tmp_path, how, expected):
    """A shelter inside a flood zone and a shelter on its boundary are different situations,
    and only the predicate distinguishes them. These are easy to swap by accident."""
    result = _with_zone(tmp_path, (
        f"print(json.dumps(dict(zip(shelters['name'], "
        f"map(bool, beacon_ws.relates(shelters, zone, '{how}'))))))\n"
    ))
    assert result.ok, result.stderr
    assert json.loads(result.stdout.strip()) == expected


def test_the_comparative_question_is_computed_for_every_candidate(tmp_path):
    """"Which of these is nearest to that" needs a distance per pair and then a comparison --
    the multi-step shape a model otherwise asserts from the look of a map. It is also the
    question operational work actually asks: which shelters serve the worst-hit areas."""
    result = _with_zone(tmp_path, (
        "n = beacon_ws.nearest_to(zone, shelters, target_id='id', candidate_id='name', k=3)\n"
        "print(json.dumps([[r.candidate, r['rank'], r.km] for _, r in n.iterrows()]))\n"
    ))
    assert result.ok, result.stderr

    ranked = json.loads(result.stdout.strip())
    assert [row[0] for row in ranked] == ["inside", "edge", "far"]
    assert ranked[0][2] == 0.0                      # inside the polygon
    assert ranked[2][2] == 7.0                      # 9 km out, from a boundary at 2 km


def test_asking_for_the_nearest_none_is_refused(tmp_path):
    result = _with_zone(tmp_path, "beacon_ws.nearest_to(zone, shelters, k=0)\n")
    assert not result.ok
    assert "at least 1" in result.stderr


def test_a_section_body_written_as_text_is_still_a_body(tmp_path):
    """A run was lost at its last step for calling the field 'text' rather than 'body'. The
    intent is unambiguous, and a naming preference is not worth a failed analysis."""
    import geopandas as gpd
    from shapely.geometry import Point

    from beacon.agent.workspace import Workspace
    from beacon.sandbox import ExecutionSandbox

    space = Workspace(tmp_path)
    space.stage(
        "tracts",
        gpd.GeoDataFrame(
            {"GEOID": ["a", "b"], "score": [0.9, 0.1]},
            geometry=[Point(0, 0), Point(1, 1)],
            crs="EPSG:4326",
        ),
        role="boundary",
        source="test",
    )

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'a score', 'tracts',\n"
        "    sections=[{'heading': 'Where it concentrates', 'text': 'Two tracts.'}])\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    assert space.result_meta()["sections"][0]["body"] == "Two tracts."


# ---------------------------------------------------------------------------
# Reading the saved result back. The follow-up instructions name both spellings, and both went
# through the staged-layer index, which the result is not in.
# ---------------------------------------------------------------------------

SAVE_THEN_READ_BACK = (
    "import beacon_ws\n"
    "t = beacon_ws.load('tracts')\n"
    "t['score'] = t['svi']\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a test score', 'units',\n"
    "    geometry_from=None, headline='top units cluster in the highest-loss tracts')\n"
    "print('load_result', '|'.join(beacon_ws.load_result()['unit'].astype(str)))\n"
    "print('load result', '|'.join(beacon_ws.load('result')['unit'].astype(str)))\n"
)


def test_the_saved_result_reads_back_under_both_names_an_agent_reaches_for(tmp_path):
    """`load_result()` exists because an agent guessed it, got an AttributeError, and told the
    planner it had "a technical issue with code execution". It then delegated to `load("result")`,
    which resolves names through the staged-layer index -- so it raised a KeyError listing every
    layer except the one asked for. The same exchange, one error type further on."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(SAVE_THEN_READ_BACK)

    assert result.ok, result.stderr
    expected = "|".join(workspace.read_result()["unit"].astype(str))
    assert f"load_result {expected}" in result.stdout
    assert f"load result {expected}" in result.stdout


def test_asking_for_a_result_before_one_is_saved_says_that_and_not_a_missing_layer(tmp_path):
    """The null case. Naming the layers is right when a layer was asked for; it is misleading
    when the result was."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run("import beacon_ws\nbeacon_ws.load_result()\n")

    assert not result.ok
    assert "no result has been saved yet" in result.stderr
    assert "save_result" in result.stderr


# ---------------------------------------------------------------------------
# `pieces` counts contiguous GROUPS. It counted polygon parts until 27 Aug, which is a different
# quantity and disagrees badly: on one real selection of 71 tracts it said 60 where the groups
# numbered 11, and on a selection of 10 it said 12 -- more pieces than units, which cannot happen.
# ---------------------------------------------------------------------------

def _groups(geoms):
    import importlib.util
    import tempfile
    from pathlib import Path

    from beacon.agent.workspace import _HELPER

    directory = Path(tempfile.mkdtemp())
    (directory / "beacon_ws.py").write_text(_HELPER)
    spec = importlib.util.spec_from_file_location("beacon_ws", directory / "beacon_ws.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._contiguous_groups(geoms)


def test_units_meeting_at_a_single_point_are_one_group_not_two():
    """Two squares cornered together are adjacent, and cannot union into one polygon: a valid
    polygon may not be pinched at a point. Counting the union's parts calls them two."""
    from shapely.geometry import box

    assert _groups([box(0, 0, 1, 1), box(1, 1, 2, 2)]) == 1


def test_a_unit_drawn_as_several_polygons_is_still_one_unit():
    """A tract split by water, a key, an island. Counting parts calls one such tract two."""
    from shapely.geometry import MultiPolygon, box

    assert _groups([MultiPolygon([box(0, 0, 1, 1), box(9, 9, 10, 10)])]) == 1


def test_separate_units_are_counted_separately():
    from shapely.geometry import box

    assert _groups([box(0, 0, 1, 1), box(5, 5, 6, 6)]) == 2
    assert _groups([box(0, 0, 1, 1), box(1, 0, 2, 1)]) == 1     # sharing an edge
    assert _groups([]) == 0


def test_the_group_count_can_never_exceed_the_number_of_units(tmp_path):
    """The invariant that would have caught this the day it shipped: a selection cannot form
    more groups than it has members. The old implementation broke it on real data."""
    from shapely.geometry import MultiPolygon, box

    scattered = [MultiPolygon([box(i * 10, 0, i * 10 + 1, 1),
                               box(i * 10 + 5, 5, i * 10 + 6, 6)]) for i in range(6)]

    assert _groups(scattered) <= len(scattered)


def test_the_pattern_report_agrees_with_itself(tmp_path):
    """`touching` and `pieces` use the same predicate, so they cannot contradict: if every unit
    adjoins another, the selection is one group."""
    import geopandas as gpd
    from shapely.geometry import box

    row = gpd.GeoDataFrame(
        {"id": list("abcd"), "pick": [True] * 4},
        geometry=[box(i, 0, i + 1, 1) for i in range(4)], crs="EPSG:32617",
    )
    workspace = Workspace(tmp_path)
    workspace.stage("row", row, role="boundary", source="test")

    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(
            "import beacon_ws\n"
            "p = beacon_ws.spatial_pattern(beacon_ws.load('row'), selected_column='pick')\n"
            "print(p['units_selected'], p['touching'], p['pieces'])\n"
        )

    assert result.ok, result.stderr
    selected, touching, pieces = (int(x) for x in result.stdout.split())
    assert (selected, touching, pieces) == (4, 4, 1)


def test_an_objective_triple_is_read_by_what_each_item_is(tmp_path):
    """The documented order is (name, column, direction). What gets written, run after run, is
    (column, direction, plain words), and a turn spent on that refusal buys nothing: the three
    items tell themselves apart. Either order must land the same objective."""
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", _tracts(), role="boundary", source="tigerweb")

    code = _save_with(
        "[('svi', 'higher', 'social vulnerability'), ('economic loss', 'eal', 'max')]"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)
    assert result.ok, result.stderr

    objectives = workspace.read_objectives()
    assert set(objectives.columns) == {"unit", "social vulnerability", "economic loss"}
    declared = {o["name"]: o for o in workspace.result_meta()["objectives"]}
    assert declared["social vulnerability"]["column"] == "svi"
    assert declared["social vulnerability"]["direction"] == "max"
    assert declared["economic loss"]["column"] == "eal"


def test_a_workspace_copied_elsewhere_keeps_its_layers_and_their_records(tmp_path):
    """Would fail by dropping every layer of a run opened on another machine.

    The index records absolute paths. A shipped or copied run finds its files beside the
    index under the recorded name, with the role and source the run gave them, rather than
    rebuilding an index that calls every layer recovered and unknown.
    """
    import shutil

    origin = Workspace(tmp_path / "origin")
    origin.stage("tracts", _tracts(), role="boundary", source="tigerweb_census_tracts")
    shutil.copytree(tmp_path / "origin", tmp_path / "elsewhere")
    # The copy still points at the origin; a relocated run's origin is gone.
    shutil.rmtree(tmp_path / "origin")

    reopened = Workspace(tmp_path / "elsewhere")

    layer = reopened.layers["tracts"]
    assert layer.path == tmp_path / "elsewhere" / "tracts.parquet"
    assert (layer.role, layer.source) == ("boundary", "tigerweb_census_tracts")
    index = json.loads((tmp_path / "elsewhere" / "layers.json").read_text())
    assert index["tracts"]["path"] == "tracts.parquet"


def test_a_relative_path_in_the_index_is_resolved_beside_it(tmp_path):
    """Would fail by refusing an index written with paths relative to its own directory."""
    origin = Workspace(tmp_path / "run")
    origin.stage("tracts", _tracts(), role="boundary", source="test")
    index_path = tmp_path / "run" / "layers.json"
    index = json.loads(index_path.read_text())
    index["tracts"]["path"] = "tracts.parquet"
    index_path.write_text(json.dumps(index))

    reopened = Workspace(tmp_path / "run")

    assert reopened.layers["tracts"].path == tmp_path / "run" / "tracts.parquet"
    assert reopened.layers["tracts"].source == "test"


def test_the_index_records_staged_files_by_name_and_generated_code_still_loads_them(tmp_path):
    """Would fail by writing this machine's paths into an index that ships with the run."""
    import subprocess
    import sys

    space = Workspace(tmp_path / "run")
    space.stage("tracts", _tracts(), role="boundary", source="test")

    index = json.loads((tmp_path / "run" / "layers.json").read_text())
    assert index["tracts"]["path"] == "tracts.parquet"
    assert space.layers["tracts"].path == tmp_path / "run" / "tracts.parquet"

    probe = "import beacon_ws; print(len(beacon_ws.load('tracts')), beacon_ws.path('tracts'))"
    out = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, capture_output=True,
                         text=True, env={"PYTHONPATH": str(tmp_path / "run"), "PATH": ""})
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[0] == str(len(_tracts()))
    assert out.stdout.split()[1] == str(tmp_path / "run" / "tracts.parquet")
