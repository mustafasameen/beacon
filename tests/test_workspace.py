"""The workspace generated code works in, and the round trip through the real sandbox.

The round-trip test is the one that matters. Every other test here can pass while the thing the
workspace exists for -- generated code opening staged data and handing a result back -- is broken,
because staging and reading are testable in-process and the import path that connects them is not.
"""

from __future__ import annotations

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
    """The system used to be able to answer exactly one question: rank census tracts.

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
    assert meta["unit_column"] == "FACILITY_ID"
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
