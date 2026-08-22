"""Tests for the OUTPUTS stage, and for the small INPUTS and REPAIR stubs it ships beside.

Everything here is offline and in memory: a small synthetic GeoDataFrame stands in for
``state.units``, and a :class:`~beacon.contracts.PrioritySet` is built by hand rather
than produced by a real pipeline run. Where the exact content of a file matters, the fixture
is built so the expected content follows by hand from how it was constructed.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement
from beacon.contracts import (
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










# --------------------------------------------------------------------------------------
# OUTPUTS: figures
# --------------------------------------------------------------------------------------












# --------------------------------------------------------------------------------------
# OUTPUTS: report content
# --------------------------------------------------------------------------------------
















# --------------------------------------------------------------------------------------
# INPUTS
# --------------------------------------------------------------------------------------








# --------------------------------------------------------------------------------------
# REPAIR
# --------------------------------------------------------------------------------------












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


@pytest.mark.parametrize(
    ("kind", "geometries"),
    [
        ("polygons", [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)]),
        ("points", [Point(0, 0), Point(1, 1), Point(2, 2)]),
        ("lines", [LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 0)]),
                   LineString([(2, 0), (3, 2)])]),
    ],
)
def test_the_map_is_drawn_for_every_unit_geometry(tmp_path, kind, geometries):
    """Behavioural, because the highlight is wrong for two of the three otherwise.

    A point has no boundary and plotting one raises. A line's boundary is its two endpoints, so
    a road ranking highlighted by boundary marks a pair of dots per segment and leaves the
    segment itself unmarked -- a figure that looks drawn and shows the wrong thing.
    """
    from beacon.agent.orchestrate import _write_map

    joined = gpd.GeoDataFrame(
        {"unit": ["a", "b", "c"], "score": [3.0, 2.0, 1.0]},
        geometry=geometries, crs="EPSG:32617",
    )
    path = _write_map(joined, tmp_path / f"{kind}.png", "which units are most exposed?", 2)

    assert path is not None and path.exists(), f"no map drawn for {kind}"
    assert path.stat().st_size > 0
