"""A delivered run's noise floor re-measured under another way of drawing its inputs.

Every run, tract, variable code and number here is invented. Most cases replay the analysis in
this process, reading the layer each worker was given, so a thousand draws take seconds; one case
replays it in the real sandbox. Nothing reaches a model or the network.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from beacon.agent import orchestrate
from beacon.agent.orchestrate import measure_run_floor
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox
from tests.test_run_batch import _scripted_client, _spec, batch, keys  # noqa: F401

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "floor_variants.py"


def _load():
    spec = importlib.util.spec_from_file_location("floor_variants", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["floor_variants"] = module
    spec.loader.exec_module(module)
    return module


variants = _load()

ESTIMATE, MARGIN = "B99001_001E", "B99001_001M"
CHOICE = "made_up_cutoff"
CODE = (
    "import beacon_ws\n"
    "import pandas as pd\n"
    "t = beacon_ws.load('acs_made_up')\n"
    f"c = beacon_ws.choice('{CHOICE}', 1.0)\n"
    f"t['score'] = pd.to_numeric(t['{ESTIMATE}']) * c\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a made-up count', 'tracts')\n"
)


def _layer(estimates, margins, **extra) -> pd.DataFrame:
    frame = pd.DataFrame({
        "GEOID": [f"99001{i:06d}" for i in range(1, len(estimates) + 1)],
        ESTIMATE: [str(e) for e in estimates],
        MARGIN: [str(m) for m in margins],
    })
    for column, values in extra.items():
        frame[column] = [str(v) for v in values]
    return frame


def _ranked(frame: pd.DataFrame) -> list[str]:
    """The tracts by estimate, highest first and ties in file order, as the analysis ranks them."""
    order = pd.to_numeric(frame[ESTIMATE]).sort_values(ascending=False, kind="mergesort")
    return [str(g) for g in frame.loc[order.index, "GEOID"]]


def _in_process(sandbox, workspace, code, assignment):
    """The analysis, run here on the layer this worker was given."""
    index = json.loads((Path(workspace.directory) / "layers.json").read_text())
    path = Path(index["acs_made_up"]["path"])
    frame = pd.read_parquet(path if path.is_absolute() else Path(workspace.directory) / path)
    top = _ranked(frame)
    return SimpleNamespace(ok=True, top_k=lambda k: top[:k])


@pytest.fixture
def in_process(monkeypatch):
    monkeypatch.setattr(orchestrate, "replay_once", _in_process)


def _effect(name, movement, verdict, kind="technical"):
    return {"name": name, "kind": kind, "settled_by": "default", "answered_by": None,
            "movement": movement, "first_order": None, "total": None, "floor": None,
            "floor_standard_error": None, "floor_verdict": verdict, "route": "settle"}


def _run(tmp_path, frame, *, k=1, effects=(), measure=True, absolute=False) -> Path:
    """A delivered run's directory, laid out as the batch leaves one."""
    run = tmp_path / "batch" / "made-up-request" / "made-up-model" / "rep1"
    space = Workspace(run / "workspace")
    space.stage("acs_made_up", frame, source="census_acs")
    if absolute:
        # A run indexed on the machine it ran on records the layer by its absolute path.
        index_path = run / "workspace" / "layers.json"
        index = json.loads(index_path.read_text())
        index["acs_made_up"]["path"] = str(run / "workspace" / "acs_made_up.parquet")
        index_path.write_text(json.dumps(index))
    events = [
        {"event": "run", "prompt": "which made-up tracts count most"},
        {"event": "tool_call", "index": 0, "name": "run_code", "is_error": False,
         "input": {"code": CODE}, "output": {"ok": True, "stdout": ""}},
    ]
    (run / "transcript.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (run / "manifest-2026.json").write_text(json.dumps({
        "run_id": "made-up-run", "prompt": "which made-up tracts count most", "notes": [],
        "choices": [{"name": CHOICE, "taken": 1.0, "alternatives": [0.5], "kind": "technical",
                     "rationale": "a made-up cutoff", "stage": "analyst",
                     "settled_by": "default"}],
    }))
    ranked = _ranked(frame)
    pd.DataFrame({"unit": ranked, "score": range(len(ranked), 0, -1)}).to_csv(
        run / "ranking.csv", index=False
    )
    (run / "answer.json").write_text(json.dumps({"kind": "ranking", "unit_column": "GEOID"}))
    if measure:
        with ExecutionSandbox(timeout=60, workdir=space.directory) as sandbox:
            _floor, detail, _frame, _resample = measure_run_floor(
                Manifest(run_id="made-up-run", prompt="p"), workspace=space, sandbox=sandbox,
                code=CODE, delivered=ranked[:k], k=k, draws=200,
            )
        (run / "noise_floor.json").write_text(json.dumps(detail, default=str))
    (run / "choice_effects.json").write_text(json.dumps(list(effects)))
    return run


def _measure(run, *args) -> dict:
    """Measure one variant through the command line, and read the file it wrote."""
    assert variants.main([str(run), *args]) == 0
    folder = run.parent / f"{run.name}.floor_variants" / "floor_variants"
    newest = max(folder.glob("*.json"), key=lambda path: path.stat().st_mtime_ns)
    return json.loads(newest.read_text())


# -- the number of draws ----------------------------------------------------------------------


def test_a_thousand_draws_reproduce_the_two_hundred_draw_floor(tmp_path, in_process):
    # Two tracts with the same estimate and margin: either is on top with probability one half,
    # so the floor, the share of draws whose top tract is not the delivered one, is 0.5.
    run = _run(tmp_path, _layer([50.5, 50.5], [16.45, 16.45]), k=1)

    at_200 = _measure(run)
    at_1000 = _measure(run, "--draws", "1000")

    assert at_200["variant"] == "draws200-zeros_hold-seed0" and at_200["run_setting"]
    assert at_200["reproduces_run"] is True, "the run's own setting gives the run's own floor"
    assert at_1000["variant"] == "draws1000-zeros_hold-seed0" and not at_1000["run_setting"]
    assert at_1000["draws"] == 1000 and at_200["draws"] == 200
    assert abs(at_1000["floor"] - at_200["floor"]) <= at_200["standard_error"]
    assert abs(at_200["floor"] - 0.5) <= 2 * at_200["standard_error"]
    assert abs(at_1000["floor"] - 0.5) <= 2 * at_1000["standard_error"]
    assert at_1000["standard_error"] < at_200["standard_error"]
    assert at_1000["seconds"] >= 0 and at_1000["layers_perturbed"] == ["acs_made_up"]
    assert at_1000["run_floor"]["floor"] == at_200["floor"]


# -- zero margins -----------------------------------------------------------------------------


def test_perturbing_zero_margins_reports_the_verdict_that_flips(tmp_path, in_process):
    # The two leading tracts publish margins of zero, so held at zero nothing can overtake the
    # leader and the floor is 0. Drawn with the column's smallest non-zero margin, 16.45, the
    # second overtakes the first in about a quarter of the draws. The last tract's estimate is
    # controlled, held in both variants and counted in both.
    effects = [
        _effect(CHOICE, 0.1, "above"),
        _effect("made_up_weight", 0.9, "above"),
        _effect("made_up_source", None, "not varied", kind="rule"),
    ]
    run = _run(tmp_path, _layer([100.5, 90.5, 10.5, 5.5], [0, 0, 16.45, -555555555]),
               effects=effects)

    held = _measure(run)
    perturbed = _measure(run, "--zero-margins", "perturb")

    assert held["floor"] == 0.0 and held["reproduces_run"] is True
    assert held["controlled_margins"] == perturbed["controlled_margins"] == {
        "acs_made_up": {MARGIN: 1}
    }
    assert held["verdicts_changed"] == []
    assert perturbed["variant"] == "draws200-zeros_perturb-seed0"
    assert 0.15 < perturbed["floor"] < 0.35
    assert perturbed["zero_margins"] == {
        "acs_made_up": {MARGIN: {"zeros": 2, "drawn_with": 16.45}}
    }
    by_name = {c["name"]: c for c in perturbed["choices"]}
    assert by_name[CHOICE] == {
        "name": CHOICE, "kind": "technical", "movement": 0.1, "run_verdict": "above",
        "verdict": "inside", "comparison": "below", "changed": True,
    }
    assert by_name["made_up_weight"]["verdict"] == "above"
    assert not by_name["made_up_weight"]["changed"]
    assert by_name["made_up_source"]["verdict"] == "not varied"
    assert perturbed["verdicts_changed"] == [CHOICE]


def test_perturbing_a_layer_with_no_zero_margin_draws_what_holding_draws(tmp_path, in_process):
    run = _run(tmp_path, _layer([50.5, 45.5, 40.5], [16.45, 8.2, 3.3]), k=2)

    held = _measure(run, "--draws", "50")
    perturbed = _measure(run, "--draws", "50", "--zero-margins", "perturb")

    assert perturbed["zero_margins"] == {}
    assert (perturbed["floor"], perturbed["standard_error"]) == (
        held["floor"], held["standard_error"]
    )


def test_the_analysis_still_reads_the_published_margins_when_zeros_are_drawn(
    tmp_path, monkeypatch
):
    seen = []

    def reading_margins(sandbox, workspace, code, assignment):
        index = json.loads((Path(workspace.directory) / "layers.json").read_text())
        seen.append(list(pd.read_parquet(index["acs_made_up"]["path"])[MARGIN]))
        return _in_process(sandbox, workspace, code, assignment)

    monkeypatch.setattr(orchestrate, "replay_once", _in_process)
    run = _run(tmp_path, _layer([100.5, 90.5, 10.5], [0, 0, 16.45]))
    monkeypatch.setattr(orchestrate, "replay_once", reading_margins)

    result = _measure(run, "--zero-margins", "perturb", "--draws", "20")

    assert result["floor"] > 0.0, "the zero margins were drawn"
    assert len(seen) == 21, "the published layer and twenty draws"
    assert all(margins == ["0", "0", "16.45"] for margins in seen)


def test_widening_leaves_codes_missing_margins_and_lone_zeros_alone():
    frame = pd.DataFrame({
        "GEOID": list("abcde"),
        ESTIMATE: ["10", "20", "-666666666", "40", "50"],
        MARGIN: ["0", "7", "0", None, "-555555555"],
        "B99002_001E": ["1", "2", "3", "4", "5"],
        "B99002_001M": ["0", "0", "0", "0", "0"],
    })

    widened, changed = variants.widen_zero_margins(frame)

    margins = list(widened[MARGIN])
    assert margins[:3] + margins[4:] == ["7", "7", "0", "-555555555"]
    assert pd.isna(margins[3]) and widened[MARGIN].dtype == frame[MARGIN].dtype
    assert list(widened["B99002_001M"]) == ["0"] * 5, "no non-zero margin to borrow"
    assert changed == {MARGIN: {"zeros": 1, "drawn_with": 7.0}}


# -- the run is never written to --------------------------------------------------------------


def _state(directory: Path) -> dict[str, tuple[bytes | None, int]]:
    state = {}
    for root, dirs, files in os.walk(directory):
        for name in dirs + files:
            path = Path(root) / name
            data = path.read_bytes() if path.is_file() else None
            state[str(path.relative_to(directory))] = (data, path.stat().st_mtime_ns)
    return state


def test_the_run_directory_is_byte_identical_afterwards(tmp_path):
    # The real sandbox, and a layer the run indexed by its absolute path: the copy must read
    # its own file, never the run's.
    frame = _layer([60.5, 50.5, 40.5], [16.45, 16.45, 16.45])
    run = _run(tmp_path, frame, effects=[_effect(CHOICE, 0.4, "above")], measure=False,
               absolute=True)
    before = _state(run)

    result = _measure(run, "--draws", "3", "--zero-margins", "perturb", "--k", "1")

    assert result["outcome"] == "measured" and result["draws"] == 3
    assert _state(run) == before
    copy = Path(result["copy"])
    assert copy.parent == run.parent / "rep1.floor_variants" and copy.is_dir()
    index = json.loads((copy / "workspace" / "layers.json").read_text())
    assert index["acs_made_up"]["path"] == "acs_made_up.parquet"
    assert (run.parent / "rep1.floor_variants" / "floor_variants" /
            "draws3-zeros_perturb-seed0.json").exists()


def test_a_work_folder_inside_the_run_is_refused(tmp_path, capsys):
    run = _run(tmp_path, _layer([2.5, 1.5], [1, 1]), measure=False)
    before = _state(run)

    assert variants.main([str(run), "--work", str(run / "inside")]) == 2

    assert "inside the run" in capsys.readouterr().err
    assert _state(run) == before


# -- a run with no input that publishes a margin ----------------------------------------------


def _replicate_table(path: Path, rows: list[tuple[str, int, float, list[float]]],
                     table: str = "B99001") -> None:
    records = []
    for geoid, line, estimate, replicates in rows:
        record = {"TBLID": table, "GEOID": f"1400000US{geoid}", "NAME": "a made-up tract",
                  "ORDER": line, "TITLE": "Made-up count", "CME": "1", "ESTIMATE": estimate,
                  "MOE": 1.0, "SE": 0.6}
        record.update({f"Var_Rep{r}": value for r, value in enumerate(replicates, start=1)})
        records.append(record)
    pd.DataFrame(records).to_csv(path, index=False)


def test_a_run_with_no_margin_bearing_input_reports_no_floor_for_every_variant(
    tmp_path, keys  # noqa: F811
):
    run = tmp_path / "batch" / "made-up-request" / "made-up-model" / "rep1"
    result = batch.run_one(_spec(run, measure_noise_floor=True),
                           client_factory=lambda _r: _scripted_client())
    assert result["status"] == "ok"
    folder = tmp_path / "replicates"
    folder.mkdir()
    _replicate_table(folder / "B99001_99.csv", [("99001000001", 1, 5.0, [5.0] * 80)])

    outcomes = [
        _measure(run),
        _measure(run, "--draws", "1000"),
        _measure(run, "--zero-margins", "perturb"),
        _measure(run, "--replicates", str(folder)),
    ]

    for outcome in outcomes:
        assert outcome["outcome"] == "no floor measured", outcome["variant"]
        assert outcome["floor"] is None and outcome["reason"]
        assert all(c["verdict"] in ("no floor", "not measured", "not varied")
                   for c in outcome["choices"])
    assert "no input this run staged publishes a margin of error" in outcomes[0]["reason"]
    assert "no ACS layer" in outcomes[3]["reason"]
    assert outcomes[3]["variant"] == "replicates-zeros_hold-seed0"


# -- replicate tables -------------------------------------------------------------------------


def test_replicate_draws_take_each_of_the_eighty_replicates_once(tmp_path, in_process):
    # The replicates alternate which of two equal tracts leads, so exactly half the draws
    # deliver the other one and the floor is 0.5. A second variable has no table and is drawn
    # from its margin; the zipped table's estimate differs from the layer's for one tract.
    frame = _layer([50.5, 50.5], [16.45, 16.45], B99002_001E=[3, 4], B99002_001M=[1, 1])
    run = _run(tmp_path, frame, effects=[_effect(CHOICE, 0.3, "above")])
    first = [51.5 if r % 2 else 49.5 for r in range(1, 81)]
    second = [49.5 if r % 2 else 51.5 for r in range(1, 81)]
    folder = tmp_path / "replicates"
    folder.mkdir()
    _replicate_table(folder / "unzipped.csv", [("99001000001", 1, 50.5, first)])
    _replicate_table(folder / "B99001_99.csv", [("99001000001", 1, 50.5, first),
                                                ("99001000002", 1, 51.5, second)])
    zipped = folder / "B99001_99.csv"
    pd.read_csv(zipped).to_csv(folder / "B99001_99.csv.zip", index=False, compression="zip")
    zipped.unlink()

    result = _measure(run, "--replicates", str(folder))

    assert result["variant"] == "replicates-zeros_hold-seed0"
    assert result["settings"]["draws"] == 80 and result["draws"] == 80
    assert result["floor"] == 0.5
    assert result["replicates"] == {
        "tables_read": ["B99001_99.csv.zip"],
        "tables_left_out": [],
        "variables": [ESTIMATE],
        "variables_without_replicates": ["B99002_001E"],
        "rows": 2,
        "estimate_mismatches": 1,
    }
    assert result["verdicts_changed"] == [CHOICE]


def test_a_replicate_draw_doubles_the_deviation_and_keeps_the_column_type():
    frame = _layer([100, 7], [10, 0])
    replicates = {("B99001", 1): {
        "99001000001": (100.0, np.array([103.0] * 80)),
        "99001000002": (7.0, np.array([9.0] * 80)),
    }}
    draws = variants.ReplicateDraws({"acs": frame}, replicates, variants.hold_zero_margins)

    drawn = draws("acs", frame, 3, lambda _name, f, _draw: f.copy())

    assert list(drawn[ESTIMATE]) == ["106", "7"], "a zero margin holds its estimate"
    assert draws.rows == 2 and draws.mismatches == 0


def test_replicates_that_match_nothing_are_skipped_with_the_reason(tmp_path, in_process):
    run = _run(tmp_path, _layer([50.5, 40.5], [16.45, 16.45]))
    folder = tmp_path / "replicates"
    folder.mkdir()
    _replicate_table(folder / "B99001_99.csv", [("99001000777", 1, 5.0, [5.0] * 80)])

    result = _measure(run, "--replicates", str(folder))

    assert result["outcome"] == "no floor measured" and result["seconds"] is None
    assert "no replicate table" in result["reason"] and ESTIMATE in result["reason"]


def test_replicates_take_their_own_number_of_draws(tmp_path):
    with pytest.raises(SystemExit) as refused:
        variants.main([str(tmp_path), "--replicates", str(tmp_path), "--draws", "200"])

    assert refused.value.code == 2
