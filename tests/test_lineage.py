"""The lineage of a derived answer: which documented columns it is made of, and in what degree.

Each case builds a run directory the way a real run leaves one (a transcript holding the cell that
saved the answer, a manifest, a workspace with a staged layer, and answer.json) and replays the
cell on scaled copies of the layer. Every source, column and number here is invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from beacon.agent.workspace import Workspace
from beacon.check.claims_audit import LinkedClaim, audit_answer_label, audit_claim
from beacon.check.field_dictionary import FieldDictionary
from beacon.check.lineage import (
    LINEAGE_FILE,
    UNITLESS,
    choice_reads,
    derived_kind,
    subscript_strings,
    trace_lineage,
    write_lineage,
)

SOURCE = "made_up_hazard"


def _entry(definition: str, unit: str, quantity: str) -> dict:
    return {
        "definition": definition,
        "unit": unit,
        "quantity": quantity,
        "documented_at": "https://example.invalid/made-up-docs",
    }


FIELDS = {
    SOURCE: {
        "LOSS_B": _entry("Expected yearly loss to buildings", "USD", "money"),
        "LOSS_C": _entry("Expected yearly loss to crops", "USD", "money"),
        "RISK_S": _entry("Percentile of a made-up hazard", "", "score"),
        "POP_N": _entry("Residents counted in the unit", "persons", "count"),
    },
}
DICTIONARY = FieldDictionary.from_mapping(FIELDS)

TABLE = pd.DataFrame({
    "UID": [f"U{i:02d}" for i in range(8)],
    "LOSS_B": [120.0, 340.0, 75.5, 910.0, 15.0, 480.0, 260.0, 33.0],
    "LOSS_C": [10.0, 4.5, 88.0, 2.0, 61.0, 19.0, 7.25, 140.0],
    "RISK_S": [0.31, 0.77, 0.12, 0.95, 0.48, 0.66, 0.22, 0.85],
    "POP_N": [1500, 2300, 800, 4100, 950, 3000, 1200, 600],
})

HEAD = "import beacon_ws\nt = beacon_ws.load('hazard')\n"
SAVE = "beacon_ws.save_result(t, 'UID', 'score', {what!r}, 'made-up units')\n"

SUM = "t['score'] = t['LOSS_B'] + t['LOSS_C']\n"
RATIO = "t['score'] = t['LOSS_B'] / (t['LOSS_B'] + t['LOSS_C'])\n"
PRODUCT = "t['score'] = t['LOSS_B'] * t['RISK_S']\n"
NORMALISED = (
    "w = beacon_ws.choice('loss_weight', 0.6)\n"
    "m = (t['LOSS_B'] - t['LOSS_B'].min()) / (t['LOSS_B'].max() - t['LOSS_B'].min())\n"
    "s = (t['RISK_S'] - t['RISK_S'].min()) / (t['RISK_S'].max() - t['RISK_S'].min())\n"
    "t['score'] = w * m + (1 - w) * s\n"
)
UNUSED = "print(t['POP_N'].sum())\nt['score'] = t['LOSS_B'] + t['LOSS_C']\n"
#: Runs at the delivered values and raises once any loss column is perturbed.
FRAGILE = (
    "assert (t['LOSS_C'] == t['LOSS_C'].round(2)).all(), 'unexpected precision'\n"
    "t['score'] = t['LOSS_B'] + t['LOSS_C']\n"
)


LOSS_WEIGHT = {
    "name": "loss_weight", "taken": 0.6, "alternatives": [0.4], "kind": "technical",
    "rationale": "made up", "stage": "analyst", "settled_by": "default",
}

#: The column arrives through a recorded choice, never as a string subscript.
CHOSEN = "col = beacon_ws.choice('metric', 'LOSS_B')\nt['score'] = t[col] * 2\n"
METRIC = {
    "name": "metric", "taken": "LOSS_B", "alternatives": ["RISK_S"], "kind": "value",
    "rationale": "made up", "stage": "analyst", "settled_by": "default",
}


def _run(tmp_path: Path, body: str, what: str, choices: list[dict] | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    space = Workspace(run / "workspace")
    space.stage("hazard", TABLE, role="hazard", source=SOURCE)
    code = HEAD + body + SAVE.format(what=what)
    events = [
        {"event": "run", "prompt": "which units are worst"},
        {
            "event": "tool_call", "index": 0, "name": "run_code", "is_error": False,
            "input": {"code": code}, "output": {"ok": True, "stdout": ""},
        },
    ]
    (run / "transcript.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (run / "manifest-abc123.json").write_text(json.dumps({
        "run_id": "abc123",
        "prompt": "which units are worst",
        "choices": choices if choices is not None else [LOSS_WEIGHT],
        "fetches": [{"source": SOURCE, "ok": True}],
        "notes": [],
    }))
    (run / "answer.json").write_text(json.dumps({
        "kind": "ranking", "score_column": "score", "source_score_column": None,
        "what": what, "units": "made-up units",
    }))
    return run


def _label(run: Path, text: str) -> str:
    claim = LinkedClaim("c1", text, "metric_label", "answer")
    return audit_claim(run, claim, DICTIONARY).verdict


def test_a_sum_of_two_money_columns_is_money(tmp_path):
    run = _run(tmp_path, SUM, "loss in dollars")

    record = write_lineage(run, DICTIONARY)

    assert record["derived_kind"] == "money"
    assert record["degrees"]["money"] == pytest.approx(1.0)
    assert [c["column"] for c in record["candidates"] if c["input"]] == ["LOSS_B", "LOSS_C"]
    assert _label(run, "loss in dollars") == "consistent"
    assert audit_answer_label(run, DICTIONARY).verdict == "consistent"
    assert audit_answer_label(run, DICTIONARY).claim_id == "answer.what"


def test_a_normalised_blend_of_money_and_a_score_is_unitless(tmp_path):
    run = _run(tmp_path, NORMALISED, "expected annual loss in dollars")

    record = write_lineage(run, DICTIONARY)

    assert record["degrees"] == {
        "money": pytest.approx(0.0, abs=1e-6), "score": pytest.approx(0.0, abs=1e-6),
    }
    assert record["derived_kind"] == UNITLESS
    assert _label(run, "expected annual loss in dollars") == "inconsistent"
    assert audit_answer_label(run, DICTIONARY).verdict == "inconsistent"
    assert _label(run, "weighted hazard score") == "consistent"


def test_a_ratio_of_two_money_columns_is_a_share(tmp_path):
    run = _run(tmp_path, RATIO, "share of loss")

    record = write_lineage(run, DICTIONARY)

    assert record["derived_kind"] == UNITLESS
    assert _label(run, "share of loss") == "consistent"


def test_a_product_of_money_and_a_score_has_no_kind(tmp_path):
    run = _run(tmp_path, PRODUCT, "risk weighted loss in dollars")

    record = write_lineage(run, DICTIONARY)

    assert record["derived_kind"] is None
    assert record["degrees"] == {
        "money": pytest.approx(1.0), "score": pytest.approx(1.0),
    }
    result = audit_claim(
        run, LinkedClaim("c1", "risk weighted loss in dollars", "metric_label", "answer"),
        DICTIONARY,
    )
    assert result.verdict == "undecidable"
    assert result.evidence["lineage"]["degrees"]["score"] == pytest.approx(1.0)


def test_a_column_read_but_unused_is_not_an_input(tmp_path):
    run = _run(tmp_path, UNUSED, "loss in dollars")

    record = trace_lineage(run, DICTIONARY)

    inputs = {c["column"]: c["input"] for c in record["candidates"]}
    assert inputs == {"POP_N": False, "LOSS_B": True, "LOSS_C": True}
    assert record["derived_kind"] == "money"


def test_a_replay_that_raises_is_reported_and_the_label_is_undecidable(tmp_path):
    run = _run(tmp_path, FRAGILE, "loss in dollars")

    record = write_lineage(run, DICTIONARY)

    failed = [r for r in record["replays"] if not r["ok"]]
    assert failed and "unexpected precision" in failed[0]["error"]
    assert record["derived_kind"] is None and "failed" in record["reason"]
    assert _label(run, "loss in dollars") == "undecidable"


def test_each_replay_is_recorded_with_its_inputs_degree_seed_and_seconds(tmp_path):
    run = _run(tmp_path, SUM, "loss in dollars")

    record = write_lineage(run, DICTIONARY, seed=7)

    written = json.loads((run / LINEAGE_FILE).read_text())
    assert written["replay_count"] == len(written["replays"]) == 4
    purposes = [r["purpose"] for r in written["replays"]]
    assert purposes == ["baseline", "input", "input", "scale"]
    assert [r["seed"] for r in written["replays"] if r["purpose"] == "input"] == [7, 8]
    scale = written["replays"][-1]
    assert scale["inputs"] == ["LOSS_B", "LOSS_C"] and scale["degree"] == pytest.approx(1.0)
    assert all(r["seconds"] >= 0 for r in written["replays"])
    assert written["seconds"] >= 0 and record["seed"] == 7


def test_the_workspace_is_put_back_after_the_replays(tmp_path):
    run = _run(tmp_path, SUM, "loss in dollars")
    space = run / "workspace"
    (space / "result.csv").write_text("unit,score\nU01,1.0\n")
    before = {p.name: p.read_bytes() for p in space.iterdir() if p.is_file()}

    write_lineage(run, DICTIONARY)

    after = {p.name: p.read_bytes() for p in space.iterdir() if p.is_file()}
    assert after == before


def test_a_run_that_cannot_be_rebuilt_is_reported_not_raised(tmp_path):
    run = tmp_path / "empty"
    run.mkdir()

    record = trace_lineage(run, DICTIONARY)

    assert record["derived_kind"] is None and "could not be rebuilt" in record["reason"]
    assert record["replay_count"] == 0


def test_without_a_lineage_an_undocumented_score_stays_undecidable(tmp_path):
    run = _run(tmp_path, SUM, "loss in dollars")

    assert _label(run, "loss in dollars") == "undecidable"


def test_a_column_taken_through_a_recorded_choice_is_traced(tmp_path):
    run = _run(tmp_path, CHOSEN, "loss in dollars", choices=[METRIC])

    record = write_lineage(run, DICTIONARY)

    [candidate] = record["candidates"]
    assert (candidate["column"], candidate["via"]) == ("LOSS_B", "choice:metric")
    assert candidate["input"] is True and candidate["kind"] == "money"
    assert record["derived_kind"] == "money"
    assert _label(run, "loss in dollars") == "consistent"


def test_a_choice_the_cell_does_not_read_is_not_a_candidate(tmp_path):
    unread = dict(METRIC, name="unused_metric")
    run = _run(tmp_path, SUM, "loss in dollars", choices=[unread])

    record = trace_lineage(run, DICTIONARY)

    assert [c["via"] for c in record["candidates"]] == ["subscript", "subscript"]


def test_choice_reads_are_found_by_name():
    code = (
        "import beacon_ws\nfrom beacon_ws import choice\n"
        "a = beacon_ws.choice('first', 1)\nb = choice('second')\n"
        "c = beacon_ws.choice(name='third', default=2)\nd = other('fourth')\n"
    )

    assert choice_reads(code) == ["first", "second", "third"]


def test_subscripts_are_read_from_the_cell_alone():
    code = "a = t['X']\nb = t[['Y', 'Z']]\nc = t.loc[:, 'W']\nd = {'V': 1}\nprint('U')\n"

    assert subscript_strings(code) == ["X", "Y", "Z", "W"]


def test_the_derived_kind_follows_the_degrees():
    assert derived_kind({"money": 1.01, "score": 0.02}) == "money"
    assert derived_kind({"money": 0.0, "people": -0.03}) == UNITLESS
    assert derived_kind({"money": 1.0, "people": -1.0}) is None
    assert derived_kind({"money": 0.5}) is None
    assert derived_kind({"money": None}) is None


def test_the_command_writes_lineage_json_and_prints_the_audit(tmp_path, capsys):
    from beacon.cli import main

    run = _run(tmp_path, NORMALISED, "expected annual loss in dollars")
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps(FIELDS))

    assert main(["lineage", str(run), "--dictionary", str(dictionary)]) == 0

    out = capsys.readouterr().out
    assert (run / LINEAGE_FILE).exists()
    assert "kind       unitless" in out
    assert "answer.what inconsistent" in out
