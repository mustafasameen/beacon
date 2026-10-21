#!/usr/bin/env python3
"""Re-measure a delivered run's noise floor under one variant of how its inputs are drawn.

    python3 scripts/floor_variants.py RUN_DIR [--draws N] [--seed S]
        [--zero-margins hold|perturb] [--replicates PATH] [--work DIR] [--k K]

The run itself is never touched. It is copied into a work folder, ``RUN_DIR.floor_variants``
beside it unless ``--work`` names another, and the floor is measured on the copy by
:func:`beacon.agent.orchestrate.measure_run_floor`, the function a run measures its own floor
with: the delivered analysis is replayed, every recorded choice at its delivered value, on
resampled copies of every staged layer that publishes margins of error. Each variant gets its own
copy, ``copy-<variant>``, so several variants of one run can be measured at once, and the result
is written beside the copies as ``floor_variants/<variant>.json``.

What a variant changes:

- ``--draws``: how many replays the floor is the mean of. A run uses 200.
- ``--seed``: the seed of the draws. A run uses 0, and the first N draws of a seed are the same
  whatever N is.
- ``--zero-margins``: ``hold`` keeps an estimate whose published margin is exactly zero at its
  published value, as a run does. ``perturb`` draws it with the smallest non-zero margin
  published in the same column. Missing margins and negative publisher codes stay as they are,
  and the analysis still reads the published margins. An estimate whose margin is the ACS code
  for a controlled estimate, -555555555, has no sampling error by construction and is held in
  every variant; each file counts those cells.
- ``--replicates``: a folder of Census variance replicate tables. Each estimate of the run's ACS
  layers that has replicates for its tract is drawn from them instead of from its margin: draw
  ``i`` takes replicate ``i + 1`` for every such estimate at once, so the estimates move together
  as the survey's own replicates do, and the draws are the 80 replicates, once each. The ACS
  variance is 4/80 of the sum of the squared replicate deviations, so a deviation spreads half as
  far as the sampling error; each is doubled, and the draw is the published estimate plus twice
  the replicate's deviation from the table's estimate, clipped at zero. Estimates with no
  replicate, and every layer that is not an ACS layer, are drawn as ``--zero-margins`` says.

Each file holds the floor, its standard error, the draws, the seconds the measurement took, the
run's own floor for comparison, and every choice in ``choice_effects.json``: its movement as the
run recorded it, the run's floor verdict, the verdict against the new floor by the gate's own
tests (:meth:`beacon.contracts.Sensitivity.floor_verdict`), and whether it changed. A variant that
cannot be measured says ``"outcome": "no floor measured"`` and why.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
# Only supply the package if nothing on the path already does, so a run from another worktree
# with PYTHONPATH pointing at it measures that worktree's code.
if importlib.util.find_spec("beacon") is None:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd

from beacon.agent.orchestrate import (
    _FLOOR_VERDICT_WORDS,
    _read_staged_layers,
    measure_run_floor,
)
from beacon.agent.reverify import CannotRebuild, rebuild
from beacon.contracts import Sensitivity
from beacon.measure.noise_floor import (
    LayerDraw,
    _usable,
    _written_like,
    estimate_margin_pairs,
    usable_margin_count,
)
from beacon.sandbox import ExecutionSandbox
from beacon.sources.census_acs import acs_margin_of

#: The draws a run measures its floor with, and what a choice is given when nobody says.
RUN_DRAWS = 200
RUN_SEED = 0
DEFAULT_K = 20

#: The ACS margin of an estimate controlled to have no sampling error, such as a population total
#: fixed to the official estimate.
CONTROLLED = -555555555

#: How many variance replicates the Census Bureau publishes for each ACS estimate.
REPLICATES = 80

#: A replicate deviation spreads half as far as the sampling error (the ACS variance is 4/80 of
#: the sum of 80 squared deviations), so a draw doubles it.
REPLICATE_SCALE = 2.0

#: A detailed-table estimate, the only kind with replicate tables: ``B19013_001E``,
#: ``C17002_003E``, ``B01001A_001E``.
DETAILED = re.compile(r"^(?P<table>[BC]\d{5}[A-Z]*)_(?P<line>\d{3})E$")

#: The replicate columns, however the file capitalises them: ``Var_Rep1`` to ``Var_Rep80``.
REPLICATE_COLUMN = re.compile(r"^var_?rep_?(\d+)$", re.IGNORECASE)

#: The suffixes a replicate table is published or saved with.
TABLE_SUFFIXES = (".csv", ".zip", ".gz")

FOLDER = "floor_variants"


def variant_name(draws: int, seed: int, zero_margins: str, replicates: Path | None) -> str:
    """The file name a variant is written under, which says every setting it was measured with."""
    drawn = "replicates" if replicates is not None else f"draws{draws}"
    return f"{drawn}-zeros_{zero_margins}-seed{seed}"


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _numbers(column: pd.Series) -> np.ndarray:
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


# -- the copy ---------------------------------------------------------------------------------


def copy_run(run_dir: Path, copy: Path) -> None:
    """Copy the run into ``copy``, every link replaced by the file it points to.

    The copy's layer index is then pointed at the copy's own files: a run can record a layer by
    the absolute path it had on the machine it ran on, and a path still pointing into the run
    would have the measurement read from it and write it back.
    """
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(run_dir, copy, symlinks=False)
    index_path = copy / "workspace" / "layers.json"
    index = read_json(index_path)
    if not isinstance(index, dict):
        return
    for entry in index.values():
        if not isinstance(entry, dict):
            continue
        recorded = Path(str(entry.get("path", "")))
        beside = index_path.parent / recorded.name
        if recorded.is_absolute() and recorded.name and beside.exists():
            entry["path"] = recorded.name
    index_path.write_text(json.dumps(index, indent=2))


# -- zero margins -----------------------------------------------------------------------------


def controlled_margins(frame: pd.DataFrame) -> dict[str, int]:
    """How many cells of each margin column carry the code for a controlled estimate."""
    counts = {}
    for _estimate, margin in estimate_margin_pairs(list(frame.columns)):
        found = int((_numbers(frame[margin]) == CONTROLLED).sum())
        if found:
            counts[margin] = found
    return counts


def widen_zero_margins(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """``frame`` with each margin of exactly zero set to the smallest non-zero one in its column.

    Only a zero beside a valid estimate (a number that is not negative) is replaced; a missing
    margin and a negative code are left as published. A column with no non-zero margin keeps
    its zeros. Returns the frame and, for each column changed, how many zeros were replaced and
    by what.
    """
    out = frame.copy()
    changed: dict[str, dict[str, Any]] = {}
    for estimate, margin in estimate_margin_pairs(list(frame.columns)):
        e, m = _numbers(frame[estimate]), _numbers(frame[margin])
        positive = m[~np.isnan(m) & (m > 0)]
        zero = (m == 0) & ~np.isnan(e) & (e >= 0)
        if not positive.size or not zero.any():
            continue
        smallest = float(positive.min())
        column = frame[margin]
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            values = column.to_numpy(dtype=float, copy=True)
            values[zero] = smallest
            out[margin] = values
        else:
            texts = column.astype(object).to_numpy(copy=True)
            texts[zero] = f"{smallest:g}"
            out[margin] = pd.Series(texts, index=column.index, name=margin).astype(column.dtype)
        changed[margin] = {"zeros": int(zero.sum()), "drawn_with": smallest}
    return out, changed


def perturb_zero_margins(
    name: str, frame: pd.DataFrame, draw: int, published: LayerDraw
) -> pd.DataFrame:
    """A draw by the published rule from ``frame`` with its zero margins widened.

    The margins themselves are put back as published, so the replayed analysis reads the same
    margins it read when the run delivered.
    """
    widened, _changed = widen_zero_margins(frame)
    drawn = published(name, widened, draw)
    margins = [margin for _estimate, margin in estimate_margin_pairs(list(frame.columns))]
    drawn[margins] = frame[margins]
    return drawn


def hold_zero_margins(
    name: str, frame: pd.DataFrame, draw: int, published: LayerDraw
) -> pd.DataFrame:
    return published(name, frame, draw)


# -- replicate tables -------------------------------------------------------------------------


def tract_ids(frame: pd.DataFrame) -> list[str] | None:
    """Each row's 11-digit tract code, or ``None`` when the frame names no tract.

    Read from a ``GEOID``, ``GEO_ID`` or ``FIPS`` column, with any ``1400000US`` prefix dropped
    and a leading zero a number lost put back, or from the API's ``state``, ``county`` and
    ``tract`` columns.
    """
    for key in ("GEOID", "GEO_ID", "FIPS"):
        if key in frame:
            return [_tract_code(value) for value in frame[key]]
    if all(part in frame for part in ("state", "county", "tract")):
        return [
            f"{_digits(s).zfill(2)}{_digits(c).zfill(3)}{_digits(t).zfill(6)}"
            for s, c, t in zip(frame["state"], frame["county"], frame["tract"])
        ]
    return None


def _digits(value: Any) -> str:
    text = str(value).strip()
    return text.removesuffix(".0")


def _tract_code(value: Any) -> str:
    code = _digits(value).rpartition("US")[2]
    return code.zfill(11) if code.isdigit() and len(code) == 10 else code


def detailed_estimates(frame: pd.DataFrame) -> dict[str, tuple[str, int]]:
    """Each detailed-table estimate column with its margin present: column -> (table, line)."""
    found = {}
    for estimate, _margin in estimate_margin_pairs(list(frame.columns)):
        match = DETAILED.match(estimate)
        if match is not None:
            found[estimate] = (match["table"], int(match["line"]))
    return found


def _table_files(folder: Path, tables: set[str]) -> list[Path]:
    """The files under ``folder`` whose name holds one of the tables wanted."""
    wanted = {table.lower() for table in tables}
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file()
        and path.name.lower().endswith(TABLE_SUFFIXES)
        and any(table in path.name.lower() for table in wanted)
    )


def read_replicate_tables(
    folder: Path, wanted: set[tuple[str, int]], tracts: set[str]
) -> tuple[dict[tuple[str, int], dict[str, tuple[float, np.ndarray]]], list[str], list[str]]:
    """The replicates of every (table, line) wanted, for the tracts wanted.

    A file is read when its name holds a wanted table, and must carry ``GEOID``, ``ORDER``,
    ``ESTIMATE`` and ``Var_Rep1`` to ``Var_Rep80`` in any capitalisation; its table is its
    ``TBLID`` column, or the table its name holds. Returns
    ``{(table, line): {tract: (estimate, replicates)}}``, the files read, and the files left out
    with the reason.
    """
    tables = {table for table, _line in wanted}
    found: dict[tuple[str, int], dict[str, tuple[float, np.ndarray]]] = {}
    read: list[str] = []
    skipped: list[str] = []
    for path in _table_files(folder, tables):
        named = next((t for t in sorted(tables, key=len, reverse=True)
                      if t.lower() in path.name.lower()), None)
        try:
            chunks = pd.read_csv(path, dtype=str, chunksize=50_000)
            for chunk in chunks:
                columns = {str(c).strip().lower(): c for c in chunk.columns}
                replicate = {
                    int(m.group(1)): c for c in chunk.columns
                    if (m := REPLICATE_COLUMN.match(str(c).strip()))
                }
                missing = [c for c in ("geoid", "order", "estimate") if c not in columns]
                if missing or sorted(replicate) != list(range(1, REPLICATES + 1)):
                    skipped.append(
                        f"{path.name}: needs GEOID, ORDER, ESTIMATE and Var_Rep1 to "
                        f"Var_Rep{REPLICATES}"
                    )
                    break
                table = (
                    chunk[columns["tblid"]].astype(str).str.strip()
                    if "tblid" in columns else pd.Series(named, index=chunk.index)
                )
                line = pd.to_numeric(chunk[columns["order"]], errors="coerce")
                tract = chunk[columns["geoid"]].map(_tract_code)
                keep = [
                    (t, int(n)) in wanted and g in tracts if pd.notna(n) else False
                    for t, n, g in zip(table, line, tract)
                ]
                if not any(keep):
                    continue
                rows = chunk[keep]
                estimates = _numbers(rows[columns["estimate"]])
                values = np.column_stack(
                    [_numbers(rows[replicate[r]]) for r in range(1, REPLICATES + 1)]
                )
                for t, n, g, e, reps in zip(
                    table[keep], line[keep], tract[keep], estimates, values
                ):
                    found.setdefault((t, int(n)), {})[g] = (float(e), reps)
            else:
                read.append(path.name)
        except (OSError, ValueError) as exc:
            skipped.append(f"{path.name}: {type(exc).__name__}: {exc}"[:200])
    return found, read, skipped


class ReplicateDraws:
    """Draws of a run's ACS estimates from their variance replicates.

    Built from the frames the run's floor would draw, so it knows which layer, column and row
    each replicate belongs to. Called as a redraw, it makes the published draw and then replaces
    every estimate with a replicate by the replicate draw.
    """

    def __init__(
        self,
        frames: dict[str, pd.DataFrame],
        replicates: dict[tuple[str, int], dict[str, tuple[float, np.ndarray]]],
        rest: Any,
    ) -> None:
        self.rest = rest
        self.columns: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.rows = 0
        self.mismatches = 0
        for name, frame in frames.items():
            ids = tract_ids(frame)
            if ids is None:
                continue
            for column, key in detailed_estimates(frame).items():
                by_tract = replicates.get(key)
                if not by_tract:
                    continue
                centre = np.full(len(frame), np.nan)
                reps = np.full((len(frame), REPLICATES), np.nan)
                for row, tract in enumerate(ids):
                    if tract in by_tract:
                        centre[row], reps[row] = by_tract[tract]
                matched = ~np.isnan(centre)
                if not matched.any():
                    continue
                published = _numbers(frame[column])
                self.rows += int(matched.sum())
                differs = matched & ~np.isnan(published) & (published != centre)
                self.mismatches += int(differs.sum())
                self.columns.setdefault(name, {})[column] = (centre, reps)

    @property
    def variables(self) -> list[str]:
        return sorted({column for columns in self.columns.values() for column in columns})

    def __call__(
        self, name: str, frame: pd.DataFrame, draw: int, published: LayerDraw
    ) -> pd.DataFrame:
        drawn = self.rest(name, frame, draw, published)
        for column, (centre, reps) in self.columns.get(name, {}).items():
            estimate = _numbers(frame[column])
            margin = _numbers(frame[acs_margin_of(column)])
            replicate = reps[:, draw % REPLICATES]
            movable = _usable(estimate, margin) & ~np.isnan(replicate) & ~np.isnan(centre)
            values = np.where(
                movable, estimate + REPLICATE_SCALE * (np.nan_to_num(replicate - centre)), 0.0
            )
            values = np.maximum(values, 0.0)
            valid = estimate[~np.isnan(estimate) & (estimate >= 0)]
            if valid.size and np.all(valid == np.round(valid)):
                values = np.round(values)
            drawn[column] = _written_like(drawn[column], values, movable)
        return drawn


# -- the measurement --------------------------------------------------------------------------


def _floor_layers(workspace: Any) -> tuple[dict[str, pd.DataFrame], str | None]:
    """The staged frames the floor would draw, as measure_run_floor chooses them."""
    _staged, svi_name, frames = _read_staged_layers(workspace)
    frames = {name: frame for name, frame in frames.items() if usable_margin_count(frame) > 0}
    return frames, svi_name if svi_name in frames else None


def _delivered(copy: Path, k: int) -> list[str]:
    ranking = copy / "ranking.csv"
    if not ranking.exists():
        return []
    table = pd.read_csv(ranking, dtype={"unit": str})
    return [str(u) for u in table["unit"].head(k)] if "unit" in table else []


def choice_verdicts(
    effects: Any, floor: float | None, standard_error: float | None
) -> list[dict[str, Any]]:
    """Each recorded choice's floor verdict against this floor, beside the run's own."""
    sensitivity = Sensitivity(
        noise_floor=floor if floor is not None else 0.0,
        noise_floor_se=standard_error or 0.0,
        noise_floor_measured=floor is not None,
    )
    entries = []
    for entry in effects if isinstance(effects, list) else []:
        if not isinstance(entry, dict):
            continue
        movement = _finite(entry.get("movement"))
        before = entry.get("floor_verdict")
        if before == "not varied":
            comparison, verdict = None, "not varied"
        else:
            comparison = sensitivity.floor_verdict(movement)
            verdict = _FLOOR_VERDICT_WORDS[comparison]
        entries.append({
            "name": entry.get("name"),
            "kind": entry.get("kind"),
            "movement": movement,
            "run_verdict": before,
            "verdict": verdict,
            "comparison": comparison,
            "changed": verdict != before,
        })
    return entries


def measure_variant(
    run_dir: Path,
    *,
    draws: int,
    seed: int,
    zero_margins: str,
    replicates: Path | None,
    work: Path,
    k: int | None = None,
) -> dict[str, Any]:
    """Measure one variant of ``run_dir``'s floor on a copy, and write and return the result."""
    run_dir = run_dir.resolve()
    work = work.resolve()
    if work == run_dir or run_dir in work.parents:
        raise ValueError(f"the work folder {work} is inside the run, which is never written to")
    if replicates is not None:
        draws = REPLICATES
    name = variant_name(draws, seed, zero_margins, replicates)
    copy = work / f"copy-{name}"
    work.mkdir(parents=True, exist_ok=True)
    copy_run(run_dir, copy)
    rebuilt = rebuild(copy)

    recorded = read_json(copy / "noise_floor.json")
    recorded = recorded if isinstance(recorded, dict) else {}
    answer = read_json(copy / "answer.json")
    answer_is_number = recorded.get("answer_kind") == "number" or (
        isinstance(answer, dict) and answer.get("kind") == "number"
    )
    k = int(recorded.get("k") or k or DEFAULT_K)
    delivered = _delivered(copy, k)

    result: dict[str, Any] = {
        "variant": name,
        "run_dir": str(run_dir),
        "copy": str(copy),
        "settings": {
            "draws": draws, "seed": seed, "zero_margins": zero_margins,
            "replicates": str(replicates) if replicates is not None else None,
        },
        "outcome": "no floor measured",
        "reason": None,
        "floor": None,
        "standard_error": None,
        "draws": None,
        "seconds": None,
        "k": k,
        "answer_kind": "number" if answer_is_number else "ranking",
        "layers_perturbed": [],
        "run_floor": {
            "floor": _finite(recorded.get("floor")),
            "standard_error": _finite(recorded.get("standard_error")),
            "draws": recorded.get("draws"),
            "seed": recorded.get("seed"),
        },
    }
    result["run_setting"] = (
        replicates is None and zero_margins == "hold"
        and draws == (recorded.get("draws") or RUN_DRAWS)
        and seed == (recorded.get("seed") if recorded.get("seed") is not None else RUN_SEED)
    )

    rest = perturb_zero_margins if zero_margins == "perturb" else hold_zero_margins
    # The run's own rule is no redraw at all, so its setting is measured exactly as a run is.
    redraw: Any = perturb_zero_margins if zero_margins == "perturb" else None
    skipped = None
    if not answer_is_number:
        try:
            frames, svi_name = _floor_layers(rebuilt.workspace)
            result["controlled_margins"] = {
                layer: counts for layer, frame in sorted(frames.items())
                if (counts := controlled_margins(frame))
            }
        except Exception as exc:  # noqa: BLE001 -- measure_run_floor names the same failure
            frames, svi_name = {}, None
            result["controlled_margins"] = None
            # The run's own rule goes on to measure_run_floor, which gives its own reason.
            if zero_margins == "perturb" or replicates is not None:
                skipped = f"the staged layers could not be read: {type(exc).__name__}: {exc}"
                skipped = skipped[:300]
        if zero_margins == "perturb":
            result["zero_margins"] = {
                layer: changed for layer, frame in sorted(frames.items())
                if (changed := widen_zero_margins(frame)[1])
            }
        if replicates is not None and skipped is None:
            redraw, skipped = _replicate_redraw(frames, svi_name, replicates, rest, result)
    if skipped is not None:
        result["reason"] = skipped
    elif not delivered and not answer_is_number:
        result["reason"] = "the run delivered no ranking.csv, so it has no top set to move"
    else:
        started = time.monotonic()
        with ExecutionSandbox(timeout=300, workdir=rebuilt.workspace.directory) as sandbox:
            floor, detail, _frame, _resample = measure_run_floor(
                rebuilt.manifest, workspace=rebuilt.workspace, sandbox=sandbox,
                code=rebuilt.code, delivered=delivered, k=k, draws=draws,
                answer_is_number=answer_is_number, seed=seed, redraw=redraw,
            )
        result["seconds"] = round(time.monotonic() - started, 2)
        detail = detail or {}
        if floor is None:
            result["reason"] = detail.get("reason")
        else:
            result.update({
                "outcome": "measured",
                "floor": float(floor),
                "standard_error": _finite(detail.get("standard_error")),
                "draws": detail.get("draws"),
                "layers_perturbed": detail.get("layers_perturbed", []),
                "replay_failures": detail.get("replay_failures"),
                **{key: _finite(detail.get(key)) for key in ("p50", "p90", "max")},
                "identical_share": _finite(detail.get("identical_share")),
            })
    if result["run_setting"] and result["floor"] is not None:
        result["reproduces_run"] = result["floor"] == result["run_floor"]["floor"]

    effects = read_json(copy / "choice_effects.json")
    if not isinstance(effects, list):
        result["choices_reason"] = "the run wrote no readable choice_effects.json"
    result["choices"] = choice_verdicts(effects, result["floor"], result["standard_error"])
    result["verdicts_changed"] = [c["name"] for c in result["choices"] if c["changed"]]

    folder = work / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def _replicate_redraw(
    frames: dict[str, pd.DataFrame],
    svi_name: str | None,
    folder: Path,
    rest: Any,
    result: dict[str, Any],
) -> tuple[Any, str | None]:
    """The replicate draws for this run, or the reason there are none."""
    acs = {
        name: frame for name, frame in frames.items()
        if name != svi_name and any(
            acs_margin_of(e) is not None for e, _m in estimate_margin_pairs(list(frame.columns))
        )
    }
    if not acs:
        return rest, (
            "the run staged no ACS layer with margins of error, so no replicate table applies"
        )
    wanted = {key for frame in acs.values() for key in detailed_estimates(frame).values()}
    tracts = {t for frame in acs.values() for t in (tract_ids(frame) or [])}
    if not folder.is_dir():
        return rest, f"the replicate folder {folder} does not exist"
    found, read, left_out = read_replicate_tables(folder, wanted, tracts)
    draws = ReplicateDraws(acs, found, rest)
    estimates = sorted({
        e for frame in acs.values()
        for e, _m in estimate_margin_pairs(list(frame.columns)) if acs_margin_of(e) is not None
    })
    result["replicates"] = {
        "tables_read": read,
        "tables_left_out": left_out,
        "variables": draws.variables,
        "variables_without_replicates": [e for e in estimates if e not in draws.variables],
        "rows": draws.rows,
        "estimate_mismatches": draws.mismatches,
    }
    if not draws.columns:
        return rest, (
            f"no replicate table in {folder} matches the run's ACS variables "
            f"({', '.join(estimates)}); replicate tables are published for detailed (B and C) "
            "tables only"
        )
    return draws, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, help="a delivered run's directory")
    parser.add_argument("--draws", type=int, default=None,
                        help=f"replays the floor is the mean of (a run uses {RUN_DRAWS})")
    parser.add_argument("--seed", type=int, default=RUN_SEED, help="the seed of the draws")
    parser.add_argument("--zero-margins", choices=("hold", "perturb"), default="hold",
                        dest="zero_margins",
                        help="hold a published zero margin at zero, or draw it with the "
                             "smallest non-zero margin in its column")
    parser.add_argument("--replicates", type=Path, default=None,
                        help="a folder of Census variance replicate tables for the run's ACS "
                             "variables")
    parser.add_argument("--work", type=Path, default=None,
                        help="where the copies and floor_variants/ go "
                             "(default: RUN_DIR.floor_variants beside the run)")
    parser.add_argument("--k", type=int, default=None,
                        help=f"the top set's size when the run recorded none (default {DEFAULT_K})")
    args = parser.parse_args(argv)

    if args.replicates is not None and args.draws not in (None, REPLICATES):
        parser.error(f"--replicates draws once from each of the {REPLICATES} replicates, "
                     "so --draws does not apply")
    draws = args.draws if args.draws is not None else RUN_DRAWS
    if draws < 2:
        parser.error("--draws needs at least 2 draws for a standard error")
    run_dir = args.run_dir.resolve()
    work = args.work or run_dir.parent / f"{run_dir.name}.floor_variants"
    try:
        result = measure_variant(
            run_dir, draws=draws, seed=args.seed, zero_margins=args.zero_margins,
            replicates=args.replicates, work=work, k=args.k,
        )
    except (CannotRebuild, ValueError, OSError) as exc:
        print(f"floor_variants: {exc}", file=sys.stderr)
        return 2

    if result["outcome"] == "measured":
        print(f"{result['variant']}: floor {result['floor']:.4f} "
              f"(standard error {result['standard_error']:.4f}) over {result['draws']} draws "
              f"in {result['seconds']} s")
    else:
        print(f"{result['variant']}: no floor measured: {result['reason']}")
    changed = result["verdicts_changed"]
    print(f"verdicts changed: {', '.join(changed) if changed else 'none'}")
    print(f"wrote {Path(work) / FOLDER / (result['variant'] + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
