"""Tests for the OUTPUTS stage, and for the small INPUTS and REPAIR stubs it ships beside.

Everything here is offline and in memory: a small synthetic GeoDataFrame stands in for
``state.units``, and a :class:`~beacon.stages.contracts.PrioritySet` is built by hand rather
than produced by a real pipeline run. Where the exact content of a file matters, the fixture
is built so the expected content follows by hand from how it was constructed.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement
from beacon.stages import s01_inputs, s08a_repair, s10_outputs
from beacon.stages.contracts import (
    Analysis,
    Decision,
    Effect,
    Finding,
    Frame,
    PrioritySet,
    Ranking,
    Request,
    Sensitivity,
    State,
)

N_UNITS = 6
_IDS = [f"T{i:03d}" for i in range(N_UNITS)]

# --------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------


def _units() -> gpd.GeoDataFrame:
    geoms = [box(i, 0, i + 1, 1) for i in range(N_UNITS)]
    return gpd.GeoDataFrame(
        {"GEOID": _IDS, "name": [f"Tract {i}" for i in range(N_UNITS)]},
        geometry=geoms,
        crs="EPSG:4326",
    )


def _state() -> State:
    return State(layers={}, units=_units(), epsg=4326)


def _request() -> Request:
    return Request(
        prompt="prioritise flood shelters in Test County",
        priorities=["protect life safety first"],
        constraints=["fixed budget of 3 shelters"],
    )


def _frame() -> Frame:
    return Frame(
        objective="site emergency shelters",
        hazard="flood",
        region="Test County",
        gaps=["no confirmed shelter capacity data"],
        conflicts=[],
    )


def _rankings(*, disagree: bool) -> list[Ranking]:
    scores_a = {uid: float(i) for i, uid in enumerate(_IDS)}
    if disagree:
        scores_b = {uid: float(N_UNITS - 1 - i) for i, uid in enumerate(_IDS)}
    else:
        scores_b = dict(scores_a)
    top_a = sorted(_IDS, key=lambda u: -scores_a[u])[:3]
    top_b = sorted(_IDS, key=lambda u: -scores_b[u])[:3]
    return [
        Ranking(definition="vulnerability-led", scores=scores_a, top_k=top_a),
        Ranking(definition="loss-led", scores=scores_b, top_k=top_b),
    ]


def _analysis(*, disagree: bool) -> Analysis:
    rankings = _rankings(disagree=disagree)
    robust = sorted(set(rankings[0].top_k) & set(rankings[1].top_k))
    return Analysis(rankings=rankings, robust_core=robust)


def _manifest() -> Manifest:
    manifest = Manifest(prompt="prioritise flood shelters in Test County")
    manifest.record_fetch(
        Fetch(source="cdc_svi", url="https://example.test/svi", ok=True, seconds=0.4,
              from_cache=True)
    )
    manifest.record_fetch(
        Fetch(source="fema_nri", url="https://example.test/nri", ok=True, seconds=1.1,
              from_cache=False)
    )
    manifest.record_choice(
        Choice(
            stage="align",
            name="join_predicate",
            taken="centroid",
            alternatives=["areal interpolation"],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale="no operator has reviewed this choice yet",
        )
    )
    return manifest


def _decisions() -> list[Decision]:
    return [
        Decision(choice="crs", route="settle", basis="GeoJSON payload is WGS84 by spec"),
        Decision(
            choice="operating_weight", route="span",
            basis="weight sweep traced across the full [0, 1] range",
        ),
        Decision(
            choice="life_safety_vs_recovery", route="ask",
            basis="no measurement settles a value trade-off between two protected goods",
        ),
    ]


def _findings() -> list[Finding]:
    return [
        Finding(severity="note", stage="align", message="minor coverage gap on one tract"),
        Finding(
            severity="blocking", stage="acquire", message="required source did not arrive",
            remedy="retry the fetch",
        ),
        Finding(severity="warning", stage="measure", message="wide confidence interval"),
    ]


def _sensitivity() -> Sensitivity:
    return Sensitivity(
        noise_floor=0.05,
        converged=True,
        effects=[
            Effect(choice="join_predicate", first_order=0.02, total_effect=0.03),
            Effect(choice="operating_weight", first_order=0.30, total_effect=0.42),
        ],
    )


def _priority_set(
    *,
    disagree: bool = True,
    with_sensitivity: bool = True,
    with_manifest: bool = True,
    with_decisions: bool = True,
    with_findings: bool = True,
) -> PrioritySet:
    return PrioritySet(
        request=_request(),
        frame=_frame(),
        analysis=_analysis(disagree=disagree),
        sensitivity=_sensitivity() if with_sensitivity else None,
        decisions=_decisions() if with_decisions else [],
        findings=_findings() if with_findings else [],
        manifest=_manifest() if with_manifest else None,
    )


# --------------------------------------------------------------------------------------
# OUTPUTS: spatial files
# --------------------------------------------------------------------------------------


def test_writes_a_file_for_every_definition(tmp_path: Path) -> None:
    ps = _priority_set()
    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    assert artifacts["priority_vulnerability_led"].exists()
    assert artifacts["priority_loss_led"].exists()

    gdf = gpd.read_file(artifacts["priority_vulnerability_led"])
    assert set(gdf["unit_id"]) == set(ps.analysis.rankings[0].top_k)
    assert len(gdf) == len(ps.analysis.rankings[0].top_k)


def test_robust_core_file_written_even_when_empty(tmp_path: Path) -> None:
    ps = _priority_set(disagree=True)
    assert ps.analysis.robust_core == []  # fully opposed rankings share no top-k unit

    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    assert artifacts["robust_core"].exists()
    gdf = gpd.read_file(artifacts["robust_core"])
    assert len(gdf) == 0

    report = artifacts["report_markdown"].read_text()
    assert "robust core is empty" in report.lower()
    assert "not a missing file or a failed step" in report.lower()


def test_robust_core_file_nonempty_when_definitions_agree(tmp_path: Path) -> None:
    ps = _priority_set(disagree=False)
    assert ps.analysis.robust_core  # identical rankings agree on every unit

    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    gdf = gpd.read_file(artifacts["robust_core"])
    assert len(gdf) == len(ps.analysis.robust_core)


def test_geopackage_has_one_layer_per_definition(tmp_path: Path) -> None:
    ps = _priority_set()
    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    assert "geopackage" in artifacts, "GPKG driver is available in this environment"
    layers = gpd.list_layers(artifacts["geopackage"])["name"].tolist()
    assert set(layers) == {"vulnerability_led", "loss_led"}


# --------------------------------------------------------------------------------------
# OUTPUTS: figures
# --------------------------------------------------------------------------------------


def test_figures_are_produced_and_non_trivial(tmp_path: Path) -> None:
    ps = _priority_set(disagree=True, with_sensitivity=True)
    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    tradeoff = artifacts["figure_tradeoff"]
    effects = artifacts["figure_effects"]
    assert tradeoff.exists() and tradeoff.stat().st_size > 3_000
    assert effects.exists() and effects.stat().st_size > 3_000


def test_tradeoff_figure_honest_when_objectives_aligned(tmp_path: Path) -> None:
    ps = _priority_set(disagree=False)  # identical scores: nothing to trade off
    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    data = json.loads(artifacts["report_json"].read_text())

    caption = data["figures"]["tradeoff"]
    assert "no switch point" in caption.lower()
    assert "aligned" in caption.lower()


def test_tradeoff_figure_marks_switch_point_when_objectives_conflict(tmp_path: Path) -> None:
    ps = _priority_set(disagree=True)  # fully opposed scores: something to trade off
    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    data = json.loads(artifacts["report_json"].read_text())

    caption = data["figures"]["tradeoff"]
    assert "switch point" in caption.lower()
    assert "no switch point" not in caption.lower()


def test_none_sensitivity_skips_effects_figure_and_report_explains(tmp_path: Path) -> None:
    ps = _priority_set(with_sensitivity=False)
    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    assert "figure_effects" not in artifacts
    report = artifacts["report_markdown"].read_text()
    assert "no sensitivity analysis was attached" in report.lower()
    assert "not measured" in report.lower()
    # No claim of a zero floor should appear when nothing was measured.
    assert "measured noise floor: 0.0000" not in report.lower()


def test_zero_noise_floor_reported_as_not_measured(tmp_path: Path) -> None:
    ps = _priority_set(with_sensitivity=False)
    ps.sensitivity = Sensitivity(noise_floor=0.0, converged=True, effects=[])
    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    report = artifacts["report_markdown"].read_text()
    assert "not measured" in report.lower()
    assert "measured noise floor: 0.0000" not in report.lower()


# --------------------------------------------------------------------------------------
# OUTPUTS: report content
# --------------------------------------------------------------------------------------


def test_report_names_settled_spanned_and_escalated_choices(tmp_path: Path) -> None:
    ps = _priority_set()
    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    report = artifacts["report_markdown"].read_text()

    assert "### Settled (1)" in report
    assert "crs" in report
    assert "### Spanned (1)" in report
    assert "operating_weight" in report
    assert "### Escalated (1)" in report
    assert "life_safety_vs_recovery" in report

    data = json.loads(artifacts["report_json"].read_text())
    assert [d["choice"] for d in data["decisions"]["settle"]] == ["crs"]
    assert [d["choice"] for d in data["decisions"]["span"]] == ["operating_weight"]
    assert [d["choice"] for d in data["decisions"]["ask"]] == ["life_safety_vs_recovery"]


def test_hazard_detail_survives_into_the_report(tmp_path: Path) -> None:
    """``frame.hazard`` carries only the canonical routing token; the scope caveat FRAME
    actually recorded about what was asked for -- which flood mechanisms are, and are not,
    represented -- lives in ``hazard_detail`` instead. That caveat is exactly the kind of
    thing a reader of the finished report needs and cannot get from the token alone, so it
    must reach both the JSON report and the markdown one, not stop at the ``Frame`` object."""
    frame = Frame(
        objective="site emergency shelters",
        hazard="flood",
        region="Test County",
        hazard_detail=(
            "riverine + coastal, per NRI hazard subtypes; pluvial/urban drainage flooding "
            "not represented in available sources"
        ),
        gaps=["no confirmed shelter capacity data"],
        conflicts=[],
    )
    ps = PrioritySet(
        request=_request(),
        frame=frame,
        analysis=_analysis(disagree=True),
        sensitivity=_sensitivity(),
        decisions=_decisions(),
        findings=_findings(),
        manifest=_manifest(),
    )

    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    data = json.loads(artifacts["report_json"].read_text())
    assert data["frame"]["hazard"] == "flood"
    assert data["frame"]["hazard_detail"] == frame.hazard_detail

    report = artifacts["report_markdown"].read_text()
    assert "**Hazard detail:**" in report
    assert frame.hazard_detail in report


def test_report_omits_hazard_detail_line_when_absent(tmp_path: Path) -> None:
    """The default Frame built by ``_frame()`` leaves ``hazard_detail`` at "" -- exactly what
    every Frame built before this field existed would carry -- and the report must render
    exactly as it did before: no "Hazard detail:" line cluttering a report that has nothing
    to say there."""
    ps = _priority_set()
    assert ps.frame.hazard_detail == ""

    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    report = artifacts["report_markdown"].read_text()

    assert "**Hazard detail:**" not in report
    data = json.loads(artifacts["report_json"].read_text())
    assert data["frame"]["hazard_detail"] == ""


def test_defaulted_choices_appear_separately_from_decisions(tmp_path: Path) -> None:
    ps = _priority_set()
    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    report = artifacts["report_markdown"].read_text()

    quiet_risk = report.split("## Choices nothing settled")[1].split("## Sensitivity")[0]
    assert "join_predicate" in quiet_risk
    assert "no operator has reviewed" in quiet_risk

    # The defaulted choice must not be mistaken for one of the routed Decisions.
    settled_section = report.split("## Choices: settled")[1].split("## Choices nothing")[0]
    assert "join_predicate" not in settled_section


def test_findings_sorted_most_severe_first(tmp_path: Path) -> None:
    ps = _priority_set()
    artifacts = s10_outputs.run(ps, _state(), tmp_path)
    data = json.loads(artifacts["report_json"].read_text())

    severities = [f["severity"] for f in data["findings"]]
    assert severities == ["blocking", "warning", "note"]


def test_manifest_marked_delivered_and_status_reported(tmp_path: Path) -> None:
    ps = _priority_set()
    assert ps.manifest is not None
    assert ps.manifest.delivered is False

    artifacts = s10_outputs.run(ps, _state(), tmp_path)

    assert ps.manifest.delivered is True
    assert ps.manifest.status == "delivered"
    report = artifacts["report_markdown"].read_text()
    assert "**Run status:** delivered" in report
    assert "cdc_svi" in report
    assert "fema_nri" in report


def test_out_dir_created_if_absent(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "run_001"
    assert not target.exists()
    s10_outputs.run(_priority_set(), _state(), target)
    assert target.exists()


# --------------------------------------------------------------------------------------
# INPUTS
# --------------------------------------------------------------------------------------


def test_inputs_carries_all_three_fields_through_unchanged() -> None:
    request = s01_inputs.run(
        "prioritise flood shelters",
        ["protect life safety first"],
        ["fixed budget of 3 shelters"],
    )
    assert request.prompt == "prioritise flood shelters"
    assert request.priorities == ["protect life safety first"]
    assert request.constraints == ["fixed budget of 3 shelters"]


def test_inputs_treats_none_as_empty() -> None:
    request = s01_inputs.run("prioritise flood shelters", None, None)
    assert request.priorities == []
    assert request.constraints == []


def test_inputs_does_not_alias_caller_lists() -> None:
    priorities = ["life safety"]
    request = s01_inputs.run("p", priorities, None)
    request.priorities.append("mutated")
    assert priorities == ["life safety"]


# --------------------------------------------------------------------------------------
# REPAIR
# --------------------------------------------------------------------------------------


def test_repair_stops_at_max_attempts_and_returns_unresolved() -> None:
    manifest = Manifest(prompt="test")
    finding = Finding(
        severity="blocking",
        stage="acquire",
        message="required source did not arrive",
        remedy="retry the fetch against the mirrored endpoint",
    )

    unresolved = s08a_repair.run([finding], manifest, max_attempts=2)

    assert unresolved == [finding]
    attempt_notes = [n for n in manifest.notes if "attempt 1/2" in n or "attempt 2/2" in n]
    assert len(attempt_notes) == 2
    assert any("escalated after 2 failed attempt" in n for n in manifest.notes)


def test_repair_never_claims_success_it_cannot_verify() -> None:
    manifest = Manifest(prompt="test")
    findings = [
        Finding(severity="warning", stage="measure", message="a", remedy="recompute the stat"),
        Finding(severity="warning", stage="measure", message="b", remedy="recompute the stat"),
    ]
    unresolved = s08a_repair.run(findings, manifest, max_attempts=3)
    assert unresolved == findings
    for note in manifest.notes:
        assert "resolved" not in note or "not resolved" in note or "escalated" in note


def test_repair_skips_findings_needing_a_human_decision() -> None:
    manifest = Manifest(prompt="test")
    finding = Finding(
        severity="blocking",
        stage="frame",
        message="two objectives conflict",
        remedy="ask a human operator to decide which objective to prioritise",
    )

    unresolved = s08a_repair.run([finding], manifest, max_attempts=2)

    assert unresolved == [finding]
    skip_notes = [n for n in manifest.notes if "skipped" in n]
    assert len(skip_notes) == 1
    attempt_notes = [n for n in manifest.notes if "attempt 1/2" in n or "attempt 2/2" in n]
    assert not attempt_notes


def test_repair_skips_findings_with_no_remedy() -> None:
    manifest = Manifest(prompt="test")
    finding = Finding(severity="note", stage="align", message="unexplained gap")
    unresolved = s08a_repair.run([finding], manifest, max_attempts=2)
    assert unresolved == [finding]
    assert any("skipped" in n for n in manifest.notes)


def test_repair_rejects_max_attempts_below_one() -> None:
    manifest = Manifest(prompt="test")
    with pytest.raises(ValueError):
        s08a_repair.run([], manifest, max_attempts=0)


def test_the_floor_is_not_claimed_for_an_analysis_that_does_not_read_svi():
    """A floor measured on SVI describes an SVI-dependent ranking, and no other.

    A Butte County wildfire run ranked tracts by a deterministic sort of WFIR_EALT. SVI was never
    an input. The floor machinery fetched SVI anyway -- it is the only input of ours that
    publishes margins -- measured 0.462, and the transcript then told the reader that
    "resampling the input data within its published margins of error" moved the ranking by that
    much. Every wildfire effect was declared below a floor taken on data the analysis never read.
    """
    from types import SimpleNamespace

    from beacon.agent.transcript import _floor_describes_this_analysis

    svi_layer = SimpleNamespace(source="cdc_svi_tract")
    nri_layer = SimpleNamespace(source="fema_nri_tract")

    reads_svi = SimpleNamespace(
        analysis_code="svi = beacon_ws.load('svi')\nnri = beacon_ws.load('nri')",
        workspace=SimpleNamespace(layers={"svi": svi_layer, "nri": nri_layer}),
    )
    ignores_svi = SimpleNamespace(
        analysis_code="nri = beacon_ws.load('nri')\nnri.sort_values('WFIR_EALT')",
        workspace=SimpleNamespace(layers={"svi": svi_layer, "nri": nri_layer}),
    )

    assert _floor_describes_this_analysis(reads_svi)
    assert not _floor_describes_this_analysis(ignores_svi)


def _hard_coded_unit_words(path) -> list[str]:
    """String literals mentioning a census tract that are rendered, not documented.

    Docstrings are excluded by identifying them structurally, and comments never appear in the
    tree at all. What is left is text the program prints. Both f-strings and plain literals are
    checked: the first version of this guard skipped plain literals to avoid docstrings, and a
    plain literal -- "why a specific tract ranked where it did" -- shipped to a planner looking
    at a ranking of hospitals.
    """
    import ast

    tree = ast.parse(path.read_text())
    exempt = set()
    # STARTERS are example prompts in the *user's* words, offered as buttons. One of them is
    # legitimately about census tracts, because that is a real thing to ask for. They describe
    # a request, not the program's own account of what it ranked.
    for node in ast.walk(tree):
        # `STARTERS: list[...] = [...]` is an AnnAssign, not an Assign -- checking only the
        # latter silently exempted nothing.
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "STARTERS" for t in targets):
            exempt |= {id(n) for n in ast.walk(node)}

    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings or id(node) in exempt:
                continue
            if "tract" not in node.value.lower():
                continue
            found.append(f"{path.name}:{node.lineno}: {node.value.strip()[:70]}")
        elif isinstance(node, ast.JoinedStr) and id(node) not in exempt:
            text = "".join(
                v.value for v in node.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if "tract" in text.lower():
                found.append(f"{path.name}:{node.lineno}: {text.strip()[:70]}")
    return found


def test_no_reader_facing_output_hard_codes_a_census_tract():
    """The failure mode we have been told matters most, checked mechanically.

    A facility run's transcript said "20 tracts selected" beside "20 hospitals appear in at least
    half"; the chat summary opened with "I ranked 25 census tracts" over 25 hospitals; the
    selection-frequency map's title carried the same assumption. In each case ``unit_word`` was
    available and ignored. Prose that *teaches* the range lives in docstrings and comments, which
    this does not read.
    """
    import pathlib

    offenders = []
    for path in (
        pathlib.Path("src/beacon/agent/transcript.py"),
        pathlib.Path("src/beacon/agent/orchestrate.py"),
        # chat.py was missing from this list, and said "I ranked 25 census tracts" over a
        # ranking of 25 hospitals -- in the first sentence of the summary a planner reads.
        pathlib.Path("src/beacon/ui/chat.py"),
    ):
        offenders += _hard_coded_unit_words(path)

    assert not offenders, "hard-coded unit word in rendered output:\n" + "\n".join(offenders)


def test_the_report_says_when_an_output_could_not_be_produced():
    """A missing map must be stated, not left to be inferred from a shorter file list.

    A Butte County schools run produced no map at all: the analysis renamed its unit column to
    `school_name`, no staged layer carried that name, and the geometry search found nothing. The
    run recorded why in the manifest and the report never mentioned it, so a reader saw a report,
    a ranking and a sweep, and no reason to think a map had been expected.
    """
    import pathlib

    source = pathlib.Path("src/beacon/agent/orchestrate.py").read_text()

    assert "Outputs that could not be produced" in source
    assert 'n.startswith("map:")' in source


def test_the_agent_s_own_figure_is_used_instead_of_the_default_map(tmp_path):
    """Asked to draw what answers the question, the agent's figure is the answer.

    A fixed choropleth written regardless is the harness deciding the output, which is exactly
    what "why does it make the same plots every time" was pointing at. The default still exists
    so a run never ends with no figure -- it is a fallback, not the deliverable.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate.write_outputs)
    assert "drawn_by_agent" in source, "agent figures must be collected before ours are written"
    # the default map is drawn only in the else branch
    before, _, after = source.partition("if drawn_by_agent:")
    assert "_write_map(" not in before, "the default map must not be drawn unconditionally"
    assert "_write_map(" in after, "the default map must remain as a fallback"


def test_agent_figures_are_collected_before_any_of_ours_are_written(tmp_path):
    """Ordering matters: collect first, or our own figures are counted as the agent's."""
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate.write_outputs)
    assert source.index("drawn_by_agent = ") < source.index("_write_frequency_map("), (
        "the glob must run before we write any figure of our own"
    )


def test_the_agent_s_figures_survive_a_run_whose_geometry_cannot_be_matched():
    """Whether OUR map can be drawn says nothing about whether the agent's should be shown.

    Live on 21 Aug: a run declared `unit_column="tract_id"`, no staged layer carried both that
    column and geometry, so `_geometry_for` returned None -- and because the agent-figure
    handling sat inside `if geometry is not None`, three figures it had drawn were never
    registered and the chat displayed nothing at all.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate.write_outputs)
    registered = source.index('written["map"] = drawn_by_agent[0]')
    branch = source.index("geometry = _geometry_for(run)")
    assert registered < branch, (
        "the agent's figures must be registered before, and outside, the geometry branch"
    )


# --------------------------------------------------------------------------------------
# The run log and the trade-off curve
# --------------------------------------------------------------------------------------


def test_the_transcript_is_written_after_the_analysis_products(tmp_path):
    """A logging failure must never cost a run its answer.

    Ordering plus the try/except is the whole guarantee: everything a reader opens is already on
    disk before the record of how it got there is attempted.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate.write_outputs)
    assert source.index('written["report"]') < source.index("write_run_log"), (
        "the report must be written before the transcript is attempted"
    )
    after = source.partition("write_run_log")[2]
    assert "except Exception" in source.partition("write_run_log")[0][-400:] or (
        "except Exception" in after[:400]
    ), "the transcript write must be wrapped"


def test_the_tradeoff_curve_is_drawn_from_achieved_totals_on_both_objectives(tmp_path):
    """Both objectives on the axes, not weight against a blended score.

    The question a person moving a slider asks is "what do I give up", and that is only visible
    when the two quantities are shown against each other. Weight-against-score answers the
    easier question of how the blend moves, which decides nothing.
    """
    import pandas as pd

    from beacon.agent import tradeoffs
    from beacon.agent.orchestrate import _write_tradeoff_curve

    frame = pd.DataFrame(
        {
            "unit": ["a", "b", "c", "d"],
            "economic loss": [500.0, 10.0, 50.0, 100.0],
            "social vulnerability": [0.2, 0.9, 0.1, 0.5],
        }
    )
    trade = tradeoffs.compute(
        frame,
        [
            {"name": "economic loss", "column": "eal", "direction": "max"},
            {"name": "social vulnerability", "column": "svi", "direction": "max"},
        ],
        k=2,
    )

    path = _write_tradeoff_curve(trade, tmp_path / "tradeoff_curve.png")
    assert path is not None and path.exists()
    assert path.stat().st_size > 0


def test_no_curve_is_drawn_for_a_single_point_or_three_objectives(tmp_path):
    """A figure implying a trade-off that was never computed is worse than no figure."""
    from beacon.agent.orchestrate import _write_tradeoff_curve
    from beacon.agent.tradeoffs import TradeOff

    two = [
        {"name": "a", "column": "x", "direction": "max"},
        {"name": "b", "column": "y", "direction": "max"},
    ]
    assert _write_tradeoff_curve(TradeOff(objectives=two, frontier=[]), tmp_path / "a.png") is None

    three = two + [{"name": "c", "column": "z", "direction": "min"}]
    assert (
        _write_tradeoff_curve(TradeOff(objectives=three, frontier=[]), tmp_path / "b.png") is None
    )


def test_the_report_puts_the_weighting_before_the_statistical_stability(tmp_path):
    """A weighting between competing goods is a position about what matters, not uncertainty.

    transcript.py sets out why: Ash et al. found conventional outputs rated more useful than
    confidence figures, which is why the statistics sit late -- but that is a finding about
    *statistical* uncertainty and is not a reason to demote the one thing a planner is entitled
    to decide.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate._report)
    assert source.index("## What the weighting decides") < source.index(
        "## How stable the answer is"
    )


def test_the_report_never_says_nobody_was_asked_beside_what_somebody_said():
    """A person answering in their own words is a person being asked.

    The fallback line exists for a run where nobody appears in the record at all. Printed under
    a quotation of what somebody said, it contradicts the section it sits in.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate._report)
    assert "if not answered and not unmatched:" in source, (
        "the no-person fallback must consider unmatched answers too"
    )
    quoted = source.index("they said:")
    fallback = source.index("Nobody was asked anything in this run")
    assert quoted < fallback, "what a person said must be listed before any claim that none was"


def test_the_agent_s_sections_come_before_the_evidence_and_the_evidence_is_fixed():
    """Two halves with different owners.

    What the answer is belongs to the agent and should look different for a different question.
    What the answer rests on -- the choices, what each moved, what a person was asked, what the
    checks found -- is the audit, and an audit whose shape changes per run cannot be compared
    across runs.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate._report)
    agent_sections = source.index('result_meta_of(run).get("sections")')
    for fixed in (
        '"## What the agent did"',
        '"## The choices it made, and what each cost"',
        '"## What was put to a person, and what they said"',
    ):
        assert source.index(fixed) > agent_sections, (
            f"{fixed} must stay after the agent's own account"
        )


def test_selection_counts_are_not_presented_as_probabilities():
    """A count over configurations is not a likelihood, and the report has to say so.

    Reading "appeared in half the configurations" as "50% likely to belong" assumes every
    configuration is equally likely to be correct and that they are interchangeable. Neither
    holds here: the alternatives were proposed by the agent and never weighed against each
    other. The counts are still worth reporting, and the interpretation has to travel with them.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate._report)
    assert "not probabilities" in source
    assert "equally likely" in source
    # The lead is what was preserved and what was contested, not a frequency band.
    preserved = source.index("under every \"\n            \"configuration tried")
    band = source.index("at least 90%")
    assert preserved < band, "the possibility statement must lead, not the frequency bands"


def test_every_renderer_asks_what_kind_of_answer_it_is_holding():
    """A standing audit, added because the same defect appeared in three places at once.

    When answers could only be ranked sets, every renderer could assume one. They now cannot,
    and a renderer that forgets produces confident nonsense rather than an error: "1 units
    ranked", "That ranking covers 1", "3 of the top 20 come up whatever I assume" about a
    single number. Each of those reads as an answer.
    """
    import pathlib

    unaware = []
    for path in (
        pathlib.Path("src/beacon/agent/orchestrate.py"),
        pathlib.Path("src/beacon/agent/transcript.py"),
        pathlib.Path("src/beacon/ui/chat.py"),
    ):
        source = path.read_text()
        renders_a_ranking = "ranked" in source or "ranking covers" in source
        checks_the_kind = '"kind"' in source or "_answers_with_a_number" in source
        if renders_a_ranking and not checks_the_kind:
            unaware.append(str(path))

    assert not unaware, (
        "renders an answer as a ranking without checking whether it is one:\n"
        + "\n".join(unaware)
    )


def test_the_report_names_the_sources_passed_over_and_says_they_were_not_varied():
    """Which data to use is the first judgement call and the one the sweep cannot reach.

    Varying it means fetching a different dataset for every configuration rather than re-running
    the same code, so it is reported instead of measured. Omitting it would let a report that
    accounts for every judgement call quietly skip the earliest and possibly largest one.
    """
    import inspect

    from beacon.agent import orchestrate

    source = inspect.getsource(orchestrate._report)
    assert "Which data it chose, and what it passed over" in source
    assert "Registered and not used" in source
    # It must say plainly that this one is outside the sensitivity analysis.
    assert "does **not** cover" in source
    # And it must come before the choices that were measured, not after them as a footnote.
    assert source.index("Which data it chose") < source.index("The choices it made")
