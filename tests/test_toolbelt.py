"""fetch and inspect: the tools an agent uses to get data and find out what is in it.

``inspect`` carries the generality claim. A pipeline that hard-codes which column holds a
hazard's expected annual loss serves only the hazards someone wrote a branch for; an agent that
reads the field list binds whichever hazard the request names. The test that matters here is the
one showing a wide layer's hazard columns being found by pattern rather than by prior knowledge.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from beacon.agent.toolbelt import UNSCOPED_ROW_LIMIT, make_fetch_tool, make_inspect_tool
from beacon.agent.tools import ToolError
from beacon.agent.workspace import Workspace
from beacon.manifest import Fetch, Manifest
from beacon.sources.base import Payload


def _count_payload(n: int, source: str = "fema_nri_tract") -> Payload:
    """What an ArcGIS count-only probe returns."""
    return Payload(
        data={"count": n},
        source=source,
        url="https://example.invalid",
        body_type="json",
        n_records=n,
    )


@contextmanager
def _service(payload: Payload, *, count: int | None = None):
    """Patch both the count probe and the real fetch for one source.

    ``fetch`` is patched as well as ``fetch_all`` because ``fetch`` now takes a count-only
    probe before downloading anything; a test that patches only ``fetch_all`` would send that
    probe to the live service.
    """
    rows = count if count is not None else len(payload.data.get("features", []))
    with patch("beacon.sources.base.Source.fetch", return_value=_count_payload(rows)):
        with patch("beacon.sources.base.ArcGISFeatureSource.fetch_all", return_value=payload):
            yield


def _manifest() -> Manifest:
    return Manifest(run_id="test", prompt="test")


def _geojson_payload(source: str = "tigerweb_census_tracts") -> Payload:
    return Payload(
        data={
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [0, 0]},
                    "properties": {"GEOID": "48201001", "NAME": "one"},
                }
            ]
        },
        source=source,
        url="https://example.invalid",
        body_type="geojson",
        epsg=4326,
    )


def _nri_like_payload() -> Payload:
    """A payload shaped like FEMA's National Risk Index: many columns, hazard-prefixed."""
    properties = {"GEOID": "48201001", "EAL_VALT": 5000.0, "RISK_VALUE": 12.0}
    for prefix in ("IFLD", "CFLD", "WFIR", "ERQK", "HRCN"):
        properties[f"{prefix}_EALT"] = 100.0
        properties[f"{prefix}_RISKS"] = 50.0
    return Payload(
        data={
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [0, 0]},
                    "properties": properties,
                }
            ]
        },
        source="fema_nri_tract",
        url="https://example.invalid",
        body_type="geojson",
        epsg=4326,
    )


# -- fetch ---------------------------------------------------------------------------------


def test_fetch_stages_a_source_and_reports_what_it_staged(tmp_path):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_geojson_payload()):
        result = tool.handler({"source": "tigerweb_census_tracts", "stage_as": "tracts"})

    assert result["staged_as"] == "tracts"
    assert result["rows"] == 1
    assert result["epsg"] == 4326
    assert "inspect" in result["note"]
    assert "tracts" in workspace.layers


def test_fetch_defaults_the_staged_name_to_the_source_name(tmp_path):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_geojson_payload()):
        tool.handler({"source": "tigerweb_census_tracts"})

    assert "tigerweb_census_tracts" in workspace.layers


def test_fetch_rejects_an_unregistered_source_and_says_what_is_registered(tmp_path):
    tool = make_fetch_tool(Workspace(tmp_path), _manifest())
    with pytest.raises(ToolError, match="cdc_svi_tract"):
        tool.handler({"source": "not_a_source"})


def test_fetch_reports_bad_parameters_rather_than_failing_opaquely(tmp_path):
    tool = make_fetch_tool(Workspace(tmp_path), _manifest())

    with patch("beacon.sources.base.ArcGISFeatureSource.fetch_all", side_effect=TypeError("unexpected 'nope'")):
        with pytest.raises(ToolError, match="describe_source"):
            tool.handler({"source": "cdc_svi_tract", "params": {"nope": 1}})


def test_fetch_raises_when_acquisition_returns_no_payload(tmp_path):
    tool = make_fetch_tool(Workspace(tmp_path), _manifest())

    with patch("beacon.sources.base.Source.fetch", return_value=_count_payload(10)):
        with patch("beacon.sources.base.ArcGISFeatureSource.fetch_all", return_value=None):
            with pytest.raises(ToolError, match="no payload"):
                tool.handler({"source": "cdc_svi_tract"})


def test_fetch_rejects_a_payload_shape_it_does_not_know_rather_than_coercing(tmp_path):
    tool = make_fetch_tool(Workspace(tmp_path), _manifest())
    payload = Payload(
        data="not a shape this stages", source="cdc_svi_tract", url="x", body_type="geojson"
    )
    with patch("beacon.sources.base.Source.fetch", return_value=_count_payload(10)):
        with patch("beacon.sources.base.ArcGISFeatureSource.fetch_all", return_value=payload):
            with pytest.raises(ToolError, match="does not know how to stage"):
                tool.handler({"source": "cdc_svi_tract"})


# -- inspect -------------------------------------------------------------------------------


def test_inspect_finds_hazard_columns_by_pattern_without_being_told_they_exist(tmp_path):
    """The generality claim, in miniature.

    Nothing here names a hazard prefix in advance. The agent asks a wide layer which of its
    columns are per-hazard expected annual loss totals, and the layer answers.
    """
    workspace = Workspace(tmp_path)
    fetch = make_fetch_tool(workspace, _manifest())
    inspect = make_inspect_tool(workspace)

    with _service(_nri_like_payload()):
        fetch.handler({"source": "fema_nri_tract", "stage_as": "nri"})

    result = inspect.handler({"layer": "nri", "pattern": r"^[A-Z]{4}_EALT$"})

    assert result["matched_field_count"] == 5
    assert result["matched_field_count"] < result["field_count"]
    prefixes = sorted({f.split("_")[0] for f in result["fields"]})
    assert prefixes == ["CFLD", "ERQK", "HRCN", "IFLD", "WFIR"]


def test_inspect_without_a_pattern_returns_every_field(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("t", pd.DataFrame({"a": [1], "b": [2]}))
    result = make_inspect_tool(workspace).handler({"layer": "t"})

    assert result["matched_field_count"] == result["field_count"] == 2


def test_inspect_reports_sample_values_so_a_name_is_not_the_only_evidence(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("t", pd.DataFrame({"rating": ["Relatively High", "Very High", None]}))
    result = make_inspect_tool(workspace).handler({"layer": "t"})

    assert result["sample_values"]["rating"] == ["Relatively High", "Very High"]


def test_inspect_reports_geometry_types_and_crs_for_a_vector_layer(tmp_path):
    workspace = Workspace(tmp_path)
    frame = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    workspace.stage("t", frame)
    result = make_inspect_tool(workspace).handler({"layer": "t"})

    assert result["geometry_types"] == ["Point"]
    assert result["epsg"] == 4326


def test_inspect_names_the_staged_layers_when_asked_for_one_that_is_not(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("tracts", pd.DataFrame({"a": [1]}))
    with pytest.raises(ToolError, match="tracts"):
        make_inspect_tool(workspace).handler({"layer": "svi"})


def test_inspect_rejects_an_invalid_pattern_rather_than_matching_nothing(tmp_path):
    workspace = Workspace(tmp_path)
    workspace.stage("t", pd.DataFrame({"a": [1]}))
    with pytest.raises(ToolError, match="not a valid regular expression"):
        make_inspect_tool(workspace).handler({"layer": "t", "pattern": "([unclosed"})


def test_fetch_uses_a_plain_fetch_for_a_source_that_cannot_page(tmp_path):
    """Five registered sources have no fetch_all, among them the earthquake catalogue.

    Dispatching on the source's own capability rather than assuming paging is what keeps a
    hazard other than flood reachable at all: calling fetch_all unconditionally would fail on
    every non-ArcGIS source in the registry.
    """
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())
    payload = _geojson_payload(source="usgs_earthquake_catalog")

    assert not hasattr(
        __import__("beacon.sources", fromlist=["registry"]).registry.get(
            "usgs_earthquake_catalog"
        ),
        "fetch_all",
    )
    with patch("beacon.sources.base.Source.fetch", return_value=payload) as fetch:
        result = tool.handler({"source": "usgs_earthquake_catalog", "stage_as": "quakes"})

    assert fetch.called
    assert result["paged"] is False
    assert result["staged_as"] == "quakes"


def test_fetch_reports_that_a_paged_source_was_paged(tmp_path):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_geojson_payload()):
        result = tool.handler({"source": "tigerweb_census_tracts"})

    assert result["paged"] is True


def _wide_payload(rows: int) -> Payload:
    """A payload the size of a national table rather than a county's."""
    return Payload(
        data={
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [0, 0]},
                    "properties": {"GEOID": str(i)},
                }
                for i in range(rows)
            ]
        },
        source="fema_nri_tract",
        url="https://example.invalid",
        body_type="geojson",
        epsg=4326,
    )


def test_an_unscoped_fetch_is_refused_and_stages_nothing(tmp_path):
    """The failure the first live run hit: a county asked for, a nation returned, nothing wrong.

    Every tool reported success and the analysis would have proceeded on a study area 76 times
    the intended size. The guard makes it loud, and the message names the parameters that were
    actually sent so the agent can see the gap rather than guess at it.
    """
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_wide_payload(UNSCOPED_ROW_LIMIT + 1)):
        with pytest.raises(ToolError, match="no parameters at all"):
            tool.handler({"source": "fema_nri_tract"})

    assert workspace.layers == {}


def test_the_refusal_names_the_parameters_that_were_sent(tmp_path):
    tool = make_fetch_tool(Workspace(tmp_path), _manifest())

    with _service(_wide_payload(UNSCOPED_ROW_LIMIT + 1)):
        with pytest.raises(ToolError, match="this fetch sent: where"):
            tool.handler({"source": "fema_nri_tract", "params": {"where": "1=1"}})


def test_a_large_fetch_is_allowed_when_the_caller_says_it_meant_it(tmp_path):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_wide_payload(UNSCOPED_ROW_LIMIT + 1)):
        result = tool.handler({"source": "fema_nri_tract", "allow_unscoped": True})

    assert result["rows"] == UNSCOPED_ROW_LIMIT + 1


def test_a_county_sized_fetch_passes_without_the_flag(tmp_path):
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_wide_payload(1115)):
        result = tool.handler({"source": "fema_nri_tract", "params": {"where": "STCOFIPS='48201'"}})

    assert result["rows"] == 1115


def test_an_unscoped_query_is_refused_before_anything_is_downloaded(tmp_path):
    """The count probe, which is the difference between a fast refusal and a slow one.

    Watching a live run climb past three gigabytes of resident memory over several minutes,
    only to be refused once the payload was already in hand, is what this exists to prevent.
    ``fetch_all`` is patched to raise: if the probe does its job, it is never reached.
    """
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with patch(
        "beacon.sources.base.Source.fetch",
        return_value=_count_payload(85_154),
    ):
        with patch(
            "beacon.sources.base.ArcGISFeatureSource.fetch_all",
            side_effect=AssertionError("the full fetch must not be reached"),
        ):
            with pytest.raises(ToolError, match="85,154 records match"):
                tool.handler({"source": "fema_nri_tract"})

    assert workspace.layers == {}


def test_a_failed_count_probe_falls_through_to_the_slower_check(tmp_path):
    """A source with no usable count endpoint must still be fetchable."""
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with patch("beacon.sources.base.Source.fetch", side_effect=RuntimeError("no count endpoint")):
        with patch(
            "beacon.sources.base.ArcGISFeatureSource.fetch_all", return_value=_wide_payload(20)
        ):
            result = tool.handler({"source": "fema_nri_tract"})

    assert result["rows"] == 20


# -- fetch: rejecting parameters a source's own PARAMETERS contract does not declare -------


def test_fetch_rejects_the_exact_bad_params_from_the_real_run(tmp_path):
    """state_fips/county_fips: the first of four guesses a live agent run actually made.

    ``ArcGISFeatureSource.build_request`` reads only the keys it knows and silently drops
    everything else, so this exact call ran unfiltered against the whole national table and
    came back with all 85,154 tracts -- no error, no warning. The fix rejects both keys before
    any request is built. Wrapped in ``_service`` anyway, as a belt-and-braces guarantee this
    stays offline even if a future change moved the rejection later than the count probe --
    if that happened this test should fail loudly on a real HTTP call, not hang on one.
    """
    tool = make_fetch_tool(Workspace(tmp_path), _manifest())

    with _service(_wide_payload(1115)):
        with pytest.raises(ToolError) as exc_info:
            tool.handler(
                {
                    "source": "fema_nri_tract",
                    "params": {"state_fips": "48", "county_fips": "201"},
                }
            )

    message = str(exc_info.value)
    assert "state_fips" in message
    assert "county_fips" in message
    assert "where" in message


def test_fetch_does_not_reject_the_sources_own_declared_parameters(tmp_path):
    """The other side of the gate: a source's own declared parameters must keep working.

    ``fema_nri_tract`` declares both ``where`` and ``out_fields`` in
    ``ArcGISFeatureSource.PARAMETERS``; sending them must still reach the real fetch rather
    than being rejected as unknown, or every legitimate scoped query would break alongside the
    unscoped ones this gate exists to catch.
    """
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with _service(_wide_payload(5)):
        result = tool.handler(
            {
                "source": "fema_nri_tract",
                "params": {"where": "STCOFIPS='48201'", "out_fields": "GEOID,EAL_VALT"},
            }
        )

    assert result["rows"] == 5


def test_fetch_leaves_an_undeclared_sources_params_unvalidated(tmp_path):
    """A source with no enforceable PARAMETERS contract must still pass its params through.

    Every registered source now declares ``PARAMETERS``, but ``nhc_active_storms`` genuinely
    takes none and declares an empty mapping, which is falsy -- so ``fetch`` has nothing to
    check against and must not start rejecting arguments it cannot adjudicate.
    """
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())
    payload = _geojson_payload(source="nhc_active_storms")

    with patch("beacon.sources.base.Source.fetch", return_value=payload) as fetch:
        result = tool.handler(
            {"source": "nhc_active_storms", "params": {"totally_made_up_param": "still passes"}}
        )

    assert fetch.call_args.kwargs["totally_made_up_param"] == "still passes"
    assert result["staged_as"] == "nhc_active_storms"


def test_fetch_rejects_an_unknown_param_once_a_source_declares_its_contract(tmp_path):
    """The other half of the same rule: a declared contract is enforced.

    ``usgs_earthquake_catalog`` declares its four real parameters, so a misspelled or invented
    argument is caught at the tool boundary instead of being dropped silently by
    ``build_request`` -- the defect class that produced an unscoped national fetch.
    """
    workspace = Workspace(tmp_path)
    tool = make_fetch_tool(workspace, _manifest())

    with pytest.raises(ToolError) as caught:
        tool.handler(
            {
                "source": "usgs_earthquake_catalog",
                "params": {"min_magnitude": 2.5, "totally_made_up_param": "caught"},
            }
        )

    assert "totally_made_up_param" in str(caught.value)


# -- ask_person ----------------------------------------------------------------------------


def test_a_question_needs_at_least_two_concrete_options(tmp_path):
    """An open question hands the analyst's job back to the person being asked.

    Chakraborty et al. find comparative presentation speeds convergence on a preference, so the
    tool refuses to carry anything that is not a choice between stated alternatives.
    """
    from beacon.agent.toolbelt import make_ask_person_tool

    tool = make_ask_person_tool(_manifest())
    with pytest.raises(ToolError, match="at least two concrete"):
        tool.handler(
            {"name": "what_to_do", "question": "what should I do?", "options": ["one"],
             "recommended": "one", "gap_kind": "ambiguous"}
        )


def test_the_agent_must_say_which_option_it_would_pick(tmp_path):
    """Storing only the final answer makes the agent's own accuracy uncomputable afterwards."""
    from beacon.agent.toolbelt import make_ask_person_tool

    tool = make_ask_person_tool(_manifest())
    with pytest.raises(ToolError, match="not among"):
        tool.handler(
            {"name": "a_or_b", "question": "a or b?", "options": ["a", "b"], "recommended": "c",
             "gap_kind": "ambiguous"}
        )


def test_asking_is_triggered_by_the_kind_of_gap_not_by_confidence(tmp_path):
    """A confidence trigger fails in exactly the retrieval-heavy setting this pipeline runs in."""
    from beacon.agent.toolbelt import make_ask_person_tool

    tool = make_ask_person_tool(_manifest())
    with pytest.raises(ToolError, match="not because you feel"):
        tool.handler(
            {"name": "a_or_b", "question": "a or b?", "options": ["a", "b"], "recommended": "a",
             "gap_kind": "i am not sure"}
        )


def test_with_nobody_reachable_the_agents_answer_stands_and_the_run_says_so(tmp_path):
    """Blocking a batch run forever on an unanswerable question is worse than proceeding loudly."""
    from beacon.agent.toolbelt import make_ask_person_tool

    manifest = _manifest()
    tool = make_ask_person_tool(manifest)
    result = tool.handler(
        {"name": "flood_scope", "question": "Count coastal flooding too?",
         "options": ["both", "riverine"], "recommended": "both", "gap_kind": "ambiguous"}
    )

    assert result["answer"] == "both"
    assert result["answered_by"] == "nobody"
    assert manifest.choices[0].settled_by.value == "default"
    assert any("nobody was asked" in n for n in manifest.notes)


def test_a_person_who_answers_is_recorded_as_having_answered(tmp_path):
    from beacon.agent.toolbelt import make_ask_person_tool

    manifest = _manifest()
    tool = make_ask_person_tool(manifest, answerer=lambda payload: "riverine")
    result = tool.handler(
        {"name": "flood_scope", "question": "Count coastal flooding too?",
         "options": ["both", "riverine"], "recommended": "both", "gap_kind": "ambiguous"}
    )

    assert result["answer"] == "riverine"
    assert result["answered_by"] == "human"
    assert manifest.choices[0].settled_by.value == "human"
    # The agent's own proposal survives as an alternative, so agreement stays computable.
    assert "both" in manifest.choices[0].alternatives


def test_an_unreachable_answerer_does_not_crash_the_run(tmp_path):
    from beacon.agent.toolbelt import make_ask_person_tool

    def explode(_payload):
        raise RuntimeError("nobody home")

    manifest = _manifest()
    tool = make_ask_person_tool(manifest, answerer=explode)
    result = tool.handler(
        {"name": "a_or_b", "question": "a or b?", "options": ["a", "b"], "recommended": "a",
         "gap_kind": "contradictory"}
    )

    assert result["answered_by"] == "nobody"
    assert any("could not reach a person" in n for n in manifest.notes)


# ------------------------------------------------------------------------------------------
# Staging an object payload -- the shape that cost a live run ten tool calls
# ------------------------------------------------------------------------------------------


def test_staging_unwraps_a_records_envelope_into_rows(tmp_path):
    """A JSON envelope must be unwrapped, not staged as one row containing a blob.

    Observed live: CMS returned ``{results: [...], count, schema, query}`` and staging wrote a
    1x4 table whose single row held the whole response. The agent then spent ten ``run_code``
    calls trying to parse a frame that had nothing in it, misdiagnosing itself as an "encoding
    issue" the whole way. A one-row envelope is indistinguishable from a one-row result, which
    is the same failure shape as a silently truncated layer.
    """
    from beacon.agent.toolbelt import _to_frame

    payload = Payload(
        data={
            "results": [{"name": "Ben Taub", "city": "Houston"}, {"name": "Katy", "city": "Katy"}],
            "count": 2,
            "schema": {},
            "query": {},
        },
        source="cms_hospitals",
        url="https://data.cms.gov/provider-data/api/1/datastore/query/xubh-q36u/0",
        body_type="json",
        epsg=None,
    )

    frame = _to_frame(payload)

    assert len(frame) == 2
    assert list(frame.columns) == ["name", "city"]


def test_staging_keeps_a_genuine_single_record_as_one_row():
    """Unwrapping must not fire on a source whose answer really is one record."""
    from beacon.agent.toolbelt import _to_frame

    frame = _to_frame(
        Payload(data={"value": 12.4, "units": "m"}, source="x", url="u", body_type="json", epsg=None)
    )

    assert len(frame) == 1
    assert set(frame.columns) == {"value", "units"}


def test_staging_refuses_an_ambiguous_envelope_rather_than_guessing():
    """Two candidate record lists means which one holds the data is a guess."""
    from beacon.agent.toolbelt import _to_frame

    payload = Payload(
        data={"a": [{"x": 1}], "b": [{"y": 2}]},
        source="hypothetical",
        url="u",
        body_type="json",
        epsg=None,
    )

    with pytest.raises(ToolError) as caught:
        _to_frame(payload)

    assert "more than one list of records" in str(caught.value)


def test_a_source_that_arrives_after_a_failure_is_marked_recovered(tmp_path):
    """A staged source must stop being reported as one that never arrived.

    Without ``mark_recovered`` on this path, a failed attempt never clears. A source retried
    with a corrected field list can return its rows, have a whole ranking computed from them,
    and still carry a blocking finding saying it never arrived.
    """
    workspace = Workspace(tmp_path)
    manifest = _manifest()
    manifest.record_fetch(
        Fetch(
            source="fema_nri_tract",
            url="https://example.invalid/query",
            ok=False,
            seconds=0.1,
            http_status=400,
            attempts=1,
            error="'outFields' parameter is invalid",
        )
    )
    tool = make_fetch_tool(workspace, manifest)
    payload = _geojson_payload(source="fema_nri_tract")

    with _service(payload):
        tool.handler({"source": "fema_nri_tract", "params": {"where": "STCOFIPS = '06071'"}})

    failed = [f for f in manifest.fetches if not f.ok]
    assert len(failed) == 1, "the failed attempt must stay in the record"
    assert failed[0].recovered is True, "and must be marked recovered once the source arrived"


# --------------------------------------------------------------------------------------
# Asking the same decision twice
# --------------------------------------------------------------------------------------


def _counting_answerer(picks):
    """An answerer that records how many times a person was actually reached."""
    seen = []

    def answer(payload):
        seen.append(payload["question"])
        return picks[min(len(seen) - 1, len(picks) - 1)]

    return answer, seen


def test_a_rephrased_repeat_reuses_the_answer_and_does_not_ask_again():
    """A person asked something they have already answered stops reading the next question."""
    from beacon.agent.toolbelt import make_ask_person_tool

    answerer, seen = _counting_answerer(["weight loss and vulnerability equally"])
    manifest = _manifest()
    tool = make_ask_person_tool(manifest, answerer=answerer)

    first = tool.handler({
        "name": "loss_weight",
        "question": "How should economic loss be weighed against social vulnerability?",
        "options": ["weight loss and vulnerability equally", "favour economic loss"],
        "recommended": "favour economic loss", "gap_kind": "ambiguous",
    })
    second = tool.handler({
        "name": "loss_weight",
        "question": "What balance should social vulnerability and economic loss be given?",
        "options": ["favour economic loss", "weight loss and vulnerability equally"],
        "recommended": "favour economic loss", "gap_kind": "ambiguous",
    })

    assert len(seen) == 1, "a person was asked the same decision twice"
    assert second["answer"] == first["answer"] == "weight loss and vulnerability equally"
    assert second["asked_again"] is False
    assert any("repeats a decision already answered" in n for n in manifest.notes)


def test_a_different_decision_sharing_words_is_still_asked():
    """Suppressing a genuine second question silently denies a person a say.

    That is worse than a duplicate, so both the wording and the options must match before an
    answer is reused. Here the options differ, so it is a different decision.
    """
    from beacon.agent.toolbelt import make_ask_person_tool

    answerer, seen = _counting_answerer(["yes", "by bed capacity"])
    tool = make_ask_person_tool(_manifest(), answerer=answerer)

    tool.handler({
        "name": "capacity_in_ranking",
        "question": "Should hospital capacity affect the ranking?",
        "options": ["yes", "no"], "recommended": "yes", "gap_kind": "ambiguous",
    })
    second = tool.handler({
        "name": "capacity_measure",
        "question": "How should hospital capacity affect the ranking?",
        "options": ["by bed capacity", "by staffed beds"],
        "recommended": "by bed capacity", "gap_kind": "ambiguous",
    })

    assert len(seen) == 2, "a genuinely different decision must still reach a person"
    assert second["answer"] == "by bed capacity"


def test_the_same_options_under_an_unrelated_question_is_still_asked():
    """Matching options alone is not enough -- yes/no fits almost any question."""
    from beacon.agent.toolbelt import make_ask_person_tool

    answerer, seen = _counting_answerer(["yes"])
    tool = make_ask_person_tool(_manifest(), answerer=answerer)

    tool.handler({
        "name": "mobile_home_scope",
        "question": "Should mobile homes be counted as residential structures?",
        "options": ["yes", "no"], "recommended": "yes", "gap_kind": "ambiguous",
    })
    tool.handler({
        "name": "empty_tract_handling",
        "question": "Should tracts with no population be dropped entirely?",
        "options": ["yes", "no"], "recommended": "yes", "gap_kind": "ambiguous",
    })

    assert len(seen) == 2


def test_a_repeat_still_names_the_binding_the_agent_has_to_write():
    """The agent asked again because it lost track; it needs the binding line, not a scolding."""
    from beacon.agent.toolbelt import make_ask_person_tool

    answerer, _ = _counting_answerer(["equally"])
    tool = make_ask_person_tool(_manifest(), answerer=answerer)

    payload = {
        "name": "loss_weight",
        "question": "How should loss be weighed against vulnerability?",
        "options": ["equally", "favour loss"], "recommended": "equally",
        "gap_kind": "ambiguous",
    }
    first = tool.handler(dict(payload))
    repeat = tool.handler(dict(payload, question="Weigh vulnerability against loss how?"))

    assert repeat["bind_with"] == first["bind_with"]
    assert repeat["choice_name"] == first["choice_name"]
    assert "beacon_ws.choice" in repeat["note"]


# --------------------------------------------------------------------------------------
# Answering in your own words
# --------------------------------------------------------------------------------------

OPTIONS = ["weight them equally", "favour economic loss", "favour social vulnerability"]


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("favour economic loss", "favour economic loss"),       # exact
        ("  Favour Economic Loss  ", "favour economic loss"),   # case and padding
        ("2", "favour economic loss"),                          # the number beside it
        ("option 3", "favour social vulnerability"),            # the number, spelled out
        ("economic loss", "favour economic loss"),              # their words inside one option
    ],
)
def test_what_a_person_types_is_mapped_onto_the_option_they_meant(typed, expected):
    """An answer dropped for not matching a string exactly is the system failing the person."""
    from beacon.agent.toolbelt import resolve_answer

    assert resolve_answer(typed, OPTIONS) == expected


@pytest.mark.parametrize(
    "typed",
    [
        "favour",                       # fits two options; identifies neither
        "weight it toward the coast",   # a requirement, not one of these options
        "",
        None,
        "9",                            # no such option
    ],
)
def test_an_answer_that_identifies_no_single_option_resolves_to_none(typed):
    """Guessing between two candidates would decide the thing we stopped to ask about."""
    from beacon.agent.toolbelt import resolve_answer

    assert resolve_answer(typed, OPTIONS) is None


def test_a_typed_answer_that_names_an_option_is_recorded_as_the_person_s():
    from beacon.agent.toolbelt import make_ask_person_tool
    from beacon.manifest import Settlement

    manifest = _manifest()
    tool = make_ask_person_tool(manifest, answerer=lambda payload: "2")
    result = tool.handler({
        "name": "loss_balance",
        "question": "How should the two be balanced?", "options": OPTIONS,
        "recommended": "weight them equally", "gap_kind": "ambiguous",
    })

    assert result["answer"] == "favour economic loss"
    assert result["answered_by"] == "human"
    assert manifest.choices[-1].settled_by is Settlement.HUMAN
    assert manifest.choices[-1].said == ""


def test_words_that_match_no_option_are_kept_and_the_recommendation_does_not_stand_in():
    """A person answered. Dropping what they said would leave the run with no record of it.

    A sentence is not something the analysis can bind or the sweep can vary, so the agent must
    bind it (tests/test_unmatched_answer.py). Until it does the choice is recorded as waiting, and
    the recommendation is held in the record only because a choice must hold something: the result
    does not offer it as the answer.
    """
    from beacon.agent.toolbelt import make_ask_person_tool
    from beacon.manifest import Settlement

    manifest = _manifest()
    tool = make_ask_person_tool(
        manifest, answerer=lambda payload: "whatever protects the hospitals nearest the coast"
    )
    result = tool.handler({
        "name": "loss_balance",
        "question": "How should the two be balanced?", "options": OPTIONS,
        "recommended": "weight them equally", "gap_kind": "ambiguous",
    })

    assert result["answer"] is None and result["needs_binding"] is True
    assert result["answered_by"] == "unmatched"
    assert result["said"] == "whatever protects the hospitals nearest the coast"

    recorded = manifest.choices[-1]
    assert recorded.said == "whatever protects the hospitals nearest the coast"
    assert recorded.binding == "pending"
    # Not HUMAN: their view has not been applied, so the gate is right to raise this again.
    assert recorded.settled_by is Settlement.DEFAULT
    assert any("not one of the options" in n for n in manifest.notes)


def test_the_agent_is_told_to_bind_what_was_said_not_to_ask_again():
    """The person's words are the requirement; the agent's job is to say what they mean."""
    from beacon.agent.toolbelt import make_ask_person_tool

    tool = make_ask_person_tool(_manifest(), answerer=lambda payload: "only the coastal ones")
    result = tool.handler({
        "name": "loss_balance",
        "question": "How should the two be balanced?", "options": OPTIONS,
        "recommended": "weight them equally", "gap_kind": "ambiguous",
    })

    assert "only the coastal ones" in result["note"]
    assert "bind_answer_to" in result["note"]
    assert "does NOT stand" in result["note"]


def test_nobody_answering_is_still_distinct_from_answering_something_unmatched():
    """Two different facts about a run, and a report that conflates them is wrong about one."""
    from beacon.agent.toolbelt import make_ask_person_tool

    silent = make_ask_person_tool(_manifest(), answerer=lambda payload: None)
    result = silent.handler({
        "name": "loss_balance",
        "question": "How should the two be balanced?", "options": OPTIONS,
        "recommended": "weight them equally", "gap_kind": "ambiguous",
    })

    assert result["answered_by"] == "nobody"
    assert result["said"] == ""


# --------------------------------------------------------------------------------------
# What the agent reads on stderr
# --------------------------------------------------------------------------------------

LIBRARY_WARNING = (
    "/opt/anaconda3/lib/python3.12/site-packages/pyogrio/__init__.py:7: DeprecationWarning: "
    "The 'shapely.geos' module is deprecated\n"
    "  import shapely.geos  # noqa: F401\n"
)
OWN_WARNING = "<sandboxed>:12: UserWarning: divided by a column with zeros\n  ratio = a / b\n"
TRACEBACK = 'Traceback (most recent call last):\n  File "<sandboxed>", line 20\nKeyError: x\n'


def test_a_library_warning_is_not_shown_to_the_agent():
    """It is addressed to whoever maintains the library, and arrives looking like a problem
    with the code just submitted. An agent that reads one reasonably tries to fix it."""
    from beacon.agent.tools import agent_visible_stderr

    shown, hidden = agent_visible_stderr(LIBRARY_WARNING)

    assert hidden == 1
    assert shown.strip() == ""


def test_a_warning_the_agent_s_own_code_raised_is_kept():
    """That one really is about what it wrote."""
    from beacon.agent.tools import agent_visible_stderr

    shown, hidden = agent_visible_stderr(OWN_WARNING)

    assert hidden == 0
    assert "divided by a column with zeros" in shown
    assert "ratio = a / b" in shown


def test_a_traceback_is_never_touched():
    """The one thing on stderr the agent must always see in full."""
    from beacon.agent.tools import agent_visible_stderr

    shown, hidden = agent_visible_stderr(LIBRARY_WARNING + TRACEBACK)

    assert hidden == 1
    assert shown.strip().startswith("Traceback")
    assert "KeyError: x" in shown


def test_the_agent_s_own_warning_survives_beside_a_library_one():
    from beacon.agent.tools import agent_visible_stderr

    shown, hidden = agent_visible_stderr(LIBRARY_WARNING + OWN_WARNING + TRACEBACK)

    assert hidden == 1
    assert "pyogrio" not in shown
    assert "divided by a column with zeros" in shown
    assert "KeyError: x" in shown


def test_empty_and_ordinary_output_pass_through_unchanged():
    from beacon.agent.tools import agent_visible_stderr

    assert agent_visible_stderr("") == ("", 0)
    assert agent_visible_stderr("just some text\n") == ("just some text\n", 0)


def _mark_asked(preflight, question):
    """What ask_person does to the preflight when a person answers, isolated."""
    from beacon.agent.toolbelt import _looks_like

    for declared in list(preflight.open_questions):
        if declared in preflight.asked:
            continue
        if _looks_like(declared, question):
            preflight.asked.add(declared)
            return


def test_an_unmatched_question_does_not_consume_another_declared_slot(tmp_path):
    """The 27 Aug run-2 defect, which cost ten turns.

    When no declared question loosely matched, the old code marked the first unasked one anyway.
    That assigned one topic's answer to another's slot, and because the matching loop skips
    anything already asked, the question that genuinely belonged to that slot could never tick
    it -- it stayed outstanding however it was worded, including verbatim.
    """
    from beacon.agent.preflight import Preflight

    preflight = Preflight(declared=True, open_questions=[
        "which flood-loss column should the ranking use",
        "should vulnerability be ranked against the county or the state",
    ])

    # An answer about something else entirely must not tick either slot.
    _mark_asked(preflight, "what colour should the map be")
    assert len(preflight.outstanding) == 2

    # The real question then ticks its own slot, as it could not before.
    _mark_asked(preflight, "should vulnerability be ranked against the county or the state")
    assert preflight.outstanding == ["which flood-loss column should the ranking use"]


def test_the_gate_names_also_settles_when_it_refuses(tmp_path):
    """Removing the fallback is only safe because the agent is told how to recover."""
    import pytest

    from beacon.agent.preflight import Preflight
    from beacon.agent.tools import ToolError

    preflight = Preflight(declared=True, open_questions=["a question nobody asked"])

    with pytest.raises(ToolError) as raised:
        preflight.require_ready()

    assert "also_settles" in str(raised.value)
    assert "a question nobody asked" in str(raised.value)


def test_a_county_filter_on_a_source_without_a_county_field_becomes_the_regions_box(tmp_path):
    """FEMA's flood zones have no county field and say so; an agent still writes one. The
    query is scoped by the staged boundary's bounding box instead, and the record says why."""
    workspace = Workspace(tmp_path)
    boundary = gpd.GeoDataFrame(
        {"GEOID": ["48201001", "48201002"]},
        geometry=[Point(-95.9, 29.5), Point(-94.9, 30.2)], crs="EPSG:4326",
    )
    workspace.stage("tracts", boundary, role="boundary", source="tigerweb")
    manifest = _manifest()
    tool = make_fetch_tool(workspace, manifest)

    with _service(_geojson_payload("fema_nfhl_flood_zones")):
        tool.handler({"source": "fema_nfhl_flood_zones", "params": {"where": "STCOFIPS='48201'"}, "stage_as": "zones"})

    notes = [n for n in manifest.notes if n.startswith("fetch: fema_nfhl_flood_zones")]
    assert notes and "no county field" in notes[0] and "STCOFIPS='48201'" in notes[0]
    assert "(-95.9, 29.5, -94.9, 30.2)" in notes[0]
