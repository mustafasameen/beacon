"""Missing-data and filtering decisions written as literals are caught before they are replayed.

A fill value, a missing-value code, a threshold that drops rows and a clip bound each decide which
data the answer is computed from. Written as a literal, such a decision cannot be varied by the
sweep and is reported as having no effect. The scan is deterministic: it parses the code and
applies fixed rules. Every snippet and number here is invented for the test.
"""

from __future__ import annotations

import pandas as pd
import pytest

from beacon.agent.analyst import build_tools
from beacon.agent.data_handling import note_for, scan
from beacon.agent.preflight import Preflight
from beacon.agent.runtime import AgentRuntime
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_agent import FakeClient


# -- each flagged form ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "form", "literal"),
    [
        # fills
        ("frame['beds'] = frame['beds'].fillna(0)", "fill", "0"),
        ("frame.fillna(value=-1, inplace=True)", "fill", "-1"),
        ("frame = frame.fillna({'beds': 0, 'name': 'none'})", "fill",
         "{'beds': 0, 'name': 'none'}"),
        ("beds = frame.beds.where(frame.beds.notna(), 0)", "fill", "0"),
        ("beds = frame['beds'].mask(frame['beds'].isna(), other=3)", "fill", "3"),
        ("beds = np.where(frame['beds'].isna(), 0, frame['beds'])", "fill", "0"),
        ("beds = np.nan_to_num(frame['beds'].to_numpy())", "fill", "0 (the default)"),
        ("beds = np.nan_to_num(frame['beds'].to_numpy(), nan=-5)", "fill", "-5"),
        # sentinel codes, masked or replaced
        ("frame = frame.replace(-999, np.nan)", "sentinel", "-999"),
        ("frame = frame.replace(to_replace=[-777, -333], value=np.nan)", "sentinel", "-777, -333"),
        ("frame['score'] = frame['score'].replace({-999: np.nan})", "sentinel", "-999"),
        ("frame = frame.replace({'score': {-444444: None}})", "sentinel", "-444444"),
        ("frame['score'] = frame['score'].replace(0, np.nan)", "sentinel", "0"),
        ("frame['score'] = frame['score'].replace('n/a', float('nan'))", "sentinel", "'n/a'"),
        ("frame.loc[frame['score'] == -999, 'score'] = np.nan", "sentinel", "-999"),
        ("frame = frame[frame['score'] != -888]", "sentinel", "-888"),
        ("frame = frame[~frame['score'].isin([-999, -222222222])]", "sentinel", "-999, -222222222"),
        ("table = pd.read_csv(path, na_values=[-99])", "sentinel", "-99"),
        # value filters on a data column
        ("frame = frame[frame['population'] > 0]", "filter", "0"),
        ("frame = frame[frame.population >= 25]", "filter", "25"),
        ("frame = frame[frame['income'] < 250000.5]", "filter", "250000.5"),
        ("frame = frame[(frame['share'] * 100) <= 40]", "filter", "40"),
        ("frame = frame[frame['population'].gt(10)]", "filter", "10"),
        ("frame = frame[frame['share'].between(0.1, 0.9)]", "filter", "0.1, 0.9"),
        ("frame = frame.query('population > 30 and share < 0.5')", "filter", "30, 0.5"),
        ("frame = frame[frame['area'].abs() > 2]", "filter", "2"),
        ("score = frame['score']\nscore = score.where(score >= 0)", "filter", "0"),
        ("MIN_PEOPLE = 75\nframe = frame[frame['population'] >= MIN_PEOPLE]", "filter",
         "MIN_PEOPLE = 75"),
        # clip with literal bounds
        ("frame['share'] = frame['share'].clip(0, 1)", "clip", "0, 1"),
        ("frame['share'] = frame['share'].clip(upper=0.95)", "clip", "0.95"),
        ("share = np.clip(frame['share'], 0, 1)", "clip", "0, 1"),
    ],
)
def test_each_literal_handling_form_is_flagged(code, form, literal):
    found = scan(code)

    assert [(f.form, f.literal) for f in found.flagged] == [(form, literal)]
    assert found.structural == []


def test_a_flag_names_the_line_it_is_on():
    code = (
        "import beacon_ws\n"
        "frame = beacon_ws.load('units')\n"
        "frame = frame[frame['population'] > 0]\n"
        "frame['beds'] = frame['beds'].fillna(0)\n"
    )

    found = scan(code)

    assert [f.line for f in found.flagged] == [3, 4]
    assert "line 3" in note_for(found.flagged)
    assert "line 4" in note_for(found.flagged)


def test_a_named_constant_is_reported_with_the_line_that_assigns_it():
    code = "CUTOFF = 12\nframe = frame[frame['population'] > CUTOFF]\n"

    flag = scan(code).flagged[0]

    assert flag.line == 2
    assert flag.constant_line == 1
    assert "constant assigned on line 1" in flag.describe()


def test_the_note_asks_for_a_recorded_choice_with_its_alternatives():
    message = note_for(scan("frame = frame.replace(-999, np.nan)").flagged)

    assert "record_choice" in message
    assert "alternatives" in message
    assert "beacon_ws.choice" in message
    assert "# structural: <reason>" in message


# -- what is not a data-handling decision ---------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        # column names
        "pair = frame[['population', 'beds']]\ntotal = frame['population'] + frame['beds']",
        "frame = frame.rename(columns={'POP': 'population'})",
        # indices
        "first = frame.iloc[0]\nsecond = values[1]\nrows = frame.iloc[2:5]",
        "for i in range(3):\n    pass",
        # rounding digits
        "frame['share'] = frame['share'].round(2)\nshown = round(value, 3)",
        # unit conversions
        "frame['percent'] = frame['share'] * 100\nframe['thousands'] = frame['dollars'] / 1000",
        "frame['km2'] = frame.geometry.area / 1_000_000",
        # plotting parameters
        "ax.plot(x, y, alpha=0.5, linewidth=2)\nax.set_ylim(0, 1)\nplt.figure(figsize=(8, 6))",
        "frame.plot(column='score', vmin=0, vmax=1, cmap='viridis')",
        # the size of the top set
        "top = frame.nlargest(20, 'score')\nhead = frame.sort_values('score').head(10)",
        "top = frame[frame['rank'] <= 15]\nalso = frame[frame['score'].rank() < 12]",
        "top = frame.query('rank <= 10')\nband = frame[frame['rank'].between(1, 25)]",
        # checks that read the data without changing it
        "assert (frame['share'] >= 0).all()",
        "if (frame['share'] > 1).any():\n    raise ValueError('a share above one')",
        "print((frame['population'] > 0).sum())\nprint(f\"{(frame.share < 0).mean():.2f}\")",
        "if len(frame) > 0:\n    pass\nwide = frame.shape[1] > 3",
        # text edits, not value codes
        "frame['name'] = frame['name'].str.replace(' County', '')\nkey = 'a-b'.replace('-', '_')",
        # aggregates and comparisons that are not with a number
        "total = frame['population'].sum()\nbig = frame['population'] > frame['median']",
        "frame = frame.dropna(subset=['population'])",
    ],
)
def test_structural_literals_are_not_flagged(code):
    assert scan(code).flagged == []


@pytest.mark.parametrize(
    "code",
    [
        "fill = beacon_ws.choice('missing_fill', 0)\nframe['beds'] = frame['beds'].fillna(fill)",
        "frame['beds'] = frame['beds'].fillna(beacon_ws.choice('missing_fill', 0))",
        "frame = frame[frame['population'] > beacon_ws.choice('min_population', 0)]",
        "codes = beacon_ws.choice('missing_codes', [-999])\nframe = frame.replace(codes, np.nan)",
        "frame = frame.replace(beacon_ws.choice('missing_codes', [-999]), np.nan)",
        "low, high = beacon_ws.choice('share_bounds', [0, 1])\n"
        "frame['s'] = frame['s'].clip(low, high)",
        "from beacon_ws import choice\nframe = frame[frame['share'] < choice('max_share', 0.9)]",
    ],
)
def test_a_literal_read_through_beacon_ws_choice_passes(code):
    assert scan(code).flagged == []


# -- the structural escape ------------------------------------------------------------------


def test_a_line_marked_structural_passes_and_carries_its_reason():
    code = "frame = frame.replace(-999, np.nan)  # structural: the publisher's code for missing\n"

    found = scan(code)

    assert found.flagged == []
    assert [(f.form, reason) for f, reason in found.structural] == [
        ("sentinel", "the publisher's code for missing")
    ]


def test_the_mark_can_sit_on_any_line_of_the_expression_or_on_its_constant():
    spread = (
        "frame = frame[\n"
        "    frame['population'] > 0  # structural: a tract with no residents has no rate\n"
        "]\n"
    )
    constant = (
        "FLOOR = 0  # structural: a count cannot be negative\n"
        "keep = frame[frame.n >= FLOOR]\n"
    )

    assert scan(spread).flagged == [] and len(scan(spread).structural) == 1
    assert scan(constant).flagged == [] and len(scan(constant).structural) == 1


def test_a_mark_without_a_reason_does_not_pass():
    found = scan("frame = frame.replace(-999, np.nan)  # structural:\n")

    assert [f.form for f in found.flagged] == ["sentinel"]
    assert found.structural == []


def test_code_that_does_not_parse_flags_nothing():
    """The sandbox reports the syntax error, which is what the agent needs to see first."""
    assert scan("frame = frame[frame['x'] > 0").flagged == []


# -- the run_code gate ----------------------------------------------------------------------


SAVE = (
    "beacon_ws.save_result(units, 'GEOID', 'v', 'a test score', 'units', geometry_from=None, "
    "headline='the highest scores sit in the first units')\n"
)


def _cell(middle: str) -> str:
    return "import beacon_ws\nunits = beacon_ws.load('units')\n" + middle + SAVE


@pytest.fixture
def gate(tmp_path):
    """The analyst's guarded run_code on a tiny staged layer, and the manifest it writes to."""
    workspace = Workspace(tmp_path)
    workspace.stage(
        "units",
        pd.DataFrame({"GEOID": ["a", "b", "c"], "v": [3.0, -999.0, 1.0]}),
    )
    manifest = Manifest(run_id="t", prompt="rank three made-up units")
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        tools = build_tools(
            workspace=workspace,
            manifest=manifest,
            sandbox=sandbox,
            runtime=AgentRuntime(client=FakeClient([]), max_steps=2),
            repair=False,
            preflight=Preflight(declared=True),
        )
        run_code = next(t for t in tools if t.name == "run_code")
        yield run_code, manifest, workspace


def test_a_literal_is_noted_and_the_result_stands_as_a_success(gate):
    run_code, manifest, workspace = gate
    code = _cell("units = units[units['v'] != -999]\n")

    result = run_code.handler({"code": code})

    assert result["ok"] is True, "the call stays a success, so the sweep replays this cell"
    assert "line 3" in result["note"] and "record_choice" in result["note"]
    assert "# structural: <reason>" in result["note"]
    assert list(workspace.read_result()["unit"]) == ["a", "c"]

    run_code.handler({"code": code})
    noted = [n for n in manifest.notes if n.startswith("data handling:")]
    assert len(noted) == 1 and "the sweep cannot vary it" in noted[0]


def test_a_line_marked_structural_is_not_flagged_and_its_reason_is_noted(gate):
    run_code, manifest, _ = gate
    marked = _cell("units = units[units['v'] != -999]  # structural: -999 marks a missing value\n")

    result = run_code.handler({"code": marked})

    assert result["ok"] is True and "note" not in result
    assert any(
        n.startswith("data handling:") and n.endswith("structural: -999 marks a missing value")
        for n in manifest.notes
    )


def test_a_literal_read_through_a_recorded_choice_runs_without_a_note(gate):
    run_code, manifest, workspace = gate
    workspace.write_choices({"missing_code": -999})
    code = _cell(
        "missing_code = beacon_ws.choice('missing_code', -999)\n"
        "units = units[units['v'] != missing_code]\n"
    )

    result = run_code.handler({"code": code})

    assert result["ok"] is True and "note" not in result
    assert not [n for n in manifest.notes if n.startswith("data handling:")]


def test_a_cell_that_saves_no_answer_is_not_scanned(gate):
    run_code, manifest, _ = gate

    result = run_code.handler(
        {"code": "import beacon_ws\nu = beacon_ws.load('units')\nprint(u[u['v'] > 0].shape)\n"}
    )

    assert result["ok"] is True
    assert not [n for n in manifest.notes if n.startswith("data handling:")]


def test_a_cell_that_failed_is_not_scanned(gate):
    run_code, manifest, _ = gate
    broken = _cell("units = units[units['v'] != -999]\nraise RuntimeError('not yet')\n")

    result = run_code.handler({"code": broken})

    assert result["ok"] is False and "note" not in result
    assert not [n for n in manifest.notes if n.startswith("data handling:")]


# -- column keys held in variables, conditional tests, text fills ----------------------------


@pytest.mark.parametrize(
    ("code", "literal"),
    [
        ("frame = beacon_ws.load('units')\ncol = 'population'\nkeep = frame[frame[col] > 0]", "0"),
        ("frame = pd.read_parquet('t.parquet')\nfor c in cols:\n    frame = frame[frame[c] >= -9]",
         "-9"),
    ],
)
def test_a_column_named_by_a_variable_is_still_a_column(code, literal):
    assert [f.literal for f in scan(code).flagged] == [literal]


@pytest.mark.parametrize(
    "code",
    [
        "label = 'high' if frame['share'].mean() > 0.5 else 'low'",
        "frame['v'] = frame.apply(lambda r: r.a if r.population > 10 else r.b, axis=1)",
        "frame['label'] = frame['label'].fillna('unknown')",
        "frame = frame.fillna({'name': 'none', 'kind': 'other'})",
        "items = [1, 2]\ni = 0\nfirst_positive = items[i] > 0",
    ],
)
def test_conditional_tests_text_fills_and_list_indexing_are_not_flagged(code):
    assert scan(code).flagged == []
