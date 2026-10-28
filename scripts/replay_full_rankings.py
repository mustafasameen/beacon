#!/usr/bin/env python3
"""Replay a finished run's sweep and keep every configuration's whole ranking.

    python scripts/replay_full_rankings.py RUN_DIR OUT_DIR [--max-configurations N] [--allow-extra]

``RUN_DIR`` is a finished BEACON run directory (it needs ``sweep.csv``, ``transcript.jsonl``, a
manifest and ``workspace/``). ``OUT_DIR`` must not exist, and neither directory may be inside the
other. The script copies ``RUN_DIR`` to ``OUT_DIR``, rebuilds the run there and replays its sweep
the way ``beacon reverify`` does (:func:`beacon.agent.reverify.rebuild` and
:func:`beacon.agent.reverify.replay`), and writes ``OUT_DIR/sweep_full.csv.gz``: one row per
replayed configuration, with a ``ranking`` column that holds every unit in rank order,
``|``-joined, and a ``scores`` column with the score each of those units got.

``beacon reverify`` writes into the directory it is given, so a replay of a finished run must work
on a copy; ``RUN_DIR`` is only read. The script checks that it is unchanged (every file's size and
modification time, before and after), in a ``finally``, so it says so even when the replay raises.

Then it checks the replay against the original. ``k`` is the number of units in the original
``sweep.csv``'s ``top_k`` column (the largest over its rows). For every row of the original
``sweep.csv``, found in the replay by its choice values, the replayed top ``k`` must equal the
original ``top_k`` exactly (same units, same order), and ``ok`` must agree. It prints how many rows
matched, mismatched, or were missing from the replay, and how many replayed configurations the
original did not have (extra). The exit code is 1 if any row mismatched, is missing, or is extra
(``--allow-extra`` lets extra ones pass), 2 if the replay could not be run, and 3 if ``RUN_DIR``
changed.

**No network, no writes elsewhere.** The replay runs the analysis code in the sandbox with the
network off and with file access confined to the copy: the code reads the copy's ``workspace/``,
the Python installation and beacon's source, and writes only in the copy's ``workspace/``. (The
sweep's parallel workers write in temporary directories of their own, confined the same way, and
read the copy's workspace.) It needs no fetch and no model call. A staged layer whose recorded path
is absolute and points into ``RUN_DIR/workspace`` is repointed at the copy; if one points anywhere
else the script refuses before copying, since the replay would not be confined to the copy.

``--max-configurations`` defaults to the cap a run itself uses (400, or ``BEACON_MAX_CONFIGURATIONS``)
and not to the larger default of ``beacon reverify``, so that a sweep that was screened or narrowed
in the run is screened and narrowed the same way here. Only the choices the agent recorded in the
loop (stage ``analyst``) are varied, as in the run.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

#: Columns of ``sweep.csv`` that are not recorded choices.
NOT_CHOICES = frozenset({"ok", "top_k", "answer_value"})


def tree_state(directory: Path) -> dict[str, tuple[int, int]]:
    """Every file under ``directory`` as ``relative path -> (size, mtime in ns)``."""
    state: dict[str, tuple[int, int]] = {}
    for root, _dirs, files in os.walk(directory):
        for name in files:
            path = Path(root) / name
            try:
                stat = path.stat()
            except OSError:
                continue
            state[str(path.relative_to(directory))] = (stat.st_size, stat.st_mtime_ns)
    return state


def normal(cell: str) -> str:
    """A table cell as a comparable string: numbers by value, everything else as written."""
    text = (cell or "").strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if math.isfinite(number):
        return repr(number)
    return text


def read_table(text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return list(reader.fieldnames or []), [dict(row) for row in reader]


def nested(first: Path, second: Path) -> bool:
    """Whether either directory is the other or inside it (resolved, so links do not hide it)."""
    a, b = first.resolve(), second.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def layers_outside(run_dir: Path) -> list[str]:
    """Names of the run's staged layers that sit outside ``RUN_DIR/workspace`` and exist there.

    A layer recorded by an absolute path that is not in the workspace, and is there on disk, is
    read from where it is; a replay confined to its copy could not read it. A recorded path that
    leads nowhere is not counted: the workspace looks for such a file beside its index instead.
    """
    index = run_dir / "workspace" / "layers.json"
    if not index.is_file():
        return []
    original = (run_dir / "workspace").resolve()
    outside = []
    for name, entry in json.loads(index.read_text()).items():
        recorded = Path(str(entry.get("path", ""))) if isinstance(entry, dict) else Path("")
        if not recorded.is_absolute() or not recorded.exists():
            continue
        if not recorded.resolve().is_relative_to(original):
            outside.append(name)
    return outside


def localize_layers(run_dir: Path, out_dir: Path) -> None:
    """Repoint the copy's absolute layer paths that lead into ``RUN_DIR`` at the copy."""
    index = out_dir / "workspace" / "layers.json"
    if not index.is_file():
        return
    layers = json.loads(index.read_text())
    original = (run_dir / "workspace").resolve()
    changed = False
    for entry in layers.values():
        recorded = Path(str(entry.get("path", ""))) if isinstance(entry, dict) else Path("")
        if not recorded.is_absolute():
            continue
        try:
            entry["path"] = str(recorded.resolve().relative_to(original))
            changed = True
        except ValueError:
            continue
    if changed:
        index.write_text(json.dumps(layers, indent=2))


def compare(
    original: list[dict[str, str]],
    replayed: list[dict[str, str]],
    columns: list[str],
    k: int,
) -> dict[str, Any]:
    """Match each original row to a replayed one by its choice values and compare the two."""
    pool: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in replayed:
        pool.setdefault(tuple(normal(row.get(c, "")) for c in columns), []).append(row)
    matched, mismatched, missing = 0, [], []
    for row in original:
        key = tuple(normal(row.get(c, "")) for c in columns)
        candidates = pool.get(key)
        if not candidates:
            missing.append({c: row.get(c, "") for c in columns})
            continue
        other = candidates.pop(0)
        problems = []
        if normal(row.get("ok", "")) != normal(other.get("ok", "")):
            problems.append(f"ok {row.get('ok')} in the run, {other.get('ok')} in the replay")
        expected = row.get("top_k", "") or ""
        ranking = other.get("ranking", "") or ""
        found = "|".join(ranking.split("|")[:k]) if ranking else ""
        if expected != found:
            same_set = sorted(expected.split("|")) == sorted(found.split("|"))
            problems.append(
                "top k differs" + (" (same units, different order)" if same_set else "")
            )
        if "answer_value" in row and normal(row.get("answer_value", "")) != normal(
            other.get("answer_value", "")
        ):
            problems.append(
                f"answer_value {row.get('answer_value')} in the run, "
                f"{other.get('answer_value')} in the replay"
            )
        if problems:
            mismatched.append(
                {"choices": {c: row.get(c, "") for c in columns}, "problems": problems}
            )
        else:
            matched += 1
    extra = [
        {c: other.get(c, "") for c in columns} for rows in pool.values() for other in rows
    ]
    return {"matched": matched, "mismatched": mismatched, "missing": missing, "extra": extra}


def replay_and_compare(
    run_dir: Path, out_dir: Path, args: argparse.Namespace, columns: list[str],
    original_rows: list[dict[str, str]], k: int,
) -> tuple[int, dict[str, Any] | None]:
    """Copy, rebuild, replay, write the full rankings and compare. Returns the exit code so far."""
    shutil.copytree(run_dir, out_dir, ignore_dangling_symlinks=True)
    localize_layers(run_dir, out_dir)

    from beacon.agent import reverify as rebuild_run
    from beacon.agent.orchestrate import (
        _configuration_cap,
        sweep_full_rows,
        sweep_table_rows,
        write_sweep_full,
    )
    from beacon.agent.replay import choices_from

    try:
        rebuilt = rebuild_run.rebuild(out_dir)
    except rebuild_run.CannotRebuild as exc:
        print(f"cannot rebuild: {exc}", file=sys.stderr)
        return 2, None
    rebuilt = dataclasses.replace(rebuilt, choices=choices_from(rebuilt.manifest, stage="analyst"))
    print(f"run        {run_dir}")
    print(f"copy       {out_dir}")
    print(f"choices    {len(rebuilt.choices)} recorded")

    try:
        swept = rebuild_run.replay(
            rebuilt,
            max_configurations=args.max_configurations or _configuration_cap(None),
            confine_files=True,
        )
    except Exception as exc:  # noqa: BLE001 -- a replay that cannot run is reported, not raised
        print(f"replay failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2, None
    ran = sum(1 for r in swept.results if r.ok)
    print(f"replayed   {ran} of {len(swept.results)} configuration(s) ran")

    full_path = out_dir / "sweep_full.csv.gz"
    write_sweep_full(full_path, sweep_full_rows(swept.results, k))
    print(f"wrote      {full_path}")

    # The replay's table, written and read back the way the run's own sweep.csv is, so that a
    # value is compared as the file would show it.
    import pandas as pd

    replayed_columns, replayed_rows = read_table(
        pd.DataFrame(sweep_table_rows(swept.results, k)).to_csv(index=False)
    )
    replayed_full = {
        tuple(normal(r.get(c, "")) for c in columns): r
        for r in read_table(pd.DataFrame(sweep_full_rows(swept.results, k)).to_csv(index=False))[1]
    }
    for row in replayed_rows:
        row["ranking"] = replayed_full.get(
            tuple(normal(row.get(c, "")) for c in columns), {}
        ).get("ranking", "")
    if set(columns) != {c for c in replayed_columns if c not in NOT_CHOICES}:
        print(
            "choices    the replay varies different choices from the run's sweep.csv: "
            f"{sorted(set(columns))} in the run, "
            f"{sorted(c for c in replayed_columns if c not in NOT_CHOICES)} in the replay"
        )
        outcome = {
            "matched": 0, "mismatched": [], "extra": [],
            "missing": [{c: r.get(c, "") for c in columns} for r in original_rows],
        }
    else:
        outcome = compare(original_rows, replayed_rows, columns, k)
    return 0, outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("run_dir", type=Path, help="a finished run directory (only read)")
    parser.add_argument("out_dir", type=Path, help="where the copy and the replay go; must not exist")
    parser.add_argument(
        "--max-configurations", type=int, default=None, metavar="N", dest="max_configurations",
        help="the sweep's configuration cap (default: the cap a run itself uses)",
    )
    parser.add_argument(
        "--allow-extra", action="store_true", dest="allow_extra",
        help="do not fail when the replay has configurations the run's sweep.csv does not",
    )
    args = parser.parse_args(argv)

    run_dir, out_dir = args.run_dir, args.out_dir
    if not run_dir.is_dir():
        print(f"{run_dir} is not a directory", file=sys.stderr)
        return 2
    if out_dir.exists():
        print(f"{out_dir} already exists; give an OUT_DIR that does not", file=sys.stderr)
        return 2
    if nested(run_dir, out_dir):
        print(
            f"{out_dir} and {run_dir} are the same directory or one is inside the other; give an "
            "OUT_DIR beside the run, not in it or around it",
            file=sys.stderr,
        )
        return 2
    sweep_csv = run_dir / "sweep.csv"
    if not sweep_csv.is_file():
        print(
            f"{run_dir} holds no sweep.csv, so there is no sweep to replay (a plain-arm run "
            "has none)",
            file=sys.stderr,
        )
        return 2
    outside = layers_outside(run_dir)
    if outside:
        print(
            f"layers {', '.join(outside)} are staged outside {run_dir / 'workspace'}, so a replay "
            "confined to the copy could not read them; copy them into the workspace first",
            file=sys.stderr,
        )
        return 2
    original_columns, original_rows = read_table(sweep_csv.read_text(encoding="utf-8"))
    columns = [c for c in original_columns if c not in NOT_CHOICES]
    k = max((len(r["top_k"].split("|")) for r in original_rows if r.get("top_k")), default=0)

    before = tree_state(run_dir)
    unchanged = True
    code, outcome = 2, None
    try:
        code, outcome = replay_and_compare(run_dir, out_dir, args, columns, original_rows, k)
    finally:
        # Whatever happened, including an exception on its way out, the run directory is checked.
        unchanged = tree_state(run_dir) == before
        print(f"run dir    {'unchanged' if unchanged else 'CHANGED'}")
    if not unchanged:
        return 3
    if outcome is None:
        return code
    print(f"k          {k}")
    print(f"matched    {outcome['matched']}")
    print(f"mismatched {len(outcome['mismatched'])}")
    print(f"missing    {len(outcome['missing'])}")
    print(
        f"extra      {len(outcome['extra'])} replayed configuration(s) not in the run's sweep.csv"
        + (" (allowed)" if outcome["extra"] and args.allow_extra else "")
    )
    for item in outcome["mismatched"][:10]:
        print(f"  mismatch {item['choices']}: {'; '.join(item['problems'])}")
    for item in outcome["missing"][:10]:
        print(f"  missing  {item}")
    for item in outcome["extra"][:10]:
        print(f"  extra    {item}")
    extra = bool(outcome["extra"]) and not args.allow_extra
    return 1 if outcome["mismatched"] or outcome["missing"] or extra else 0


if __name__ == "__main__":
    sys.exit(main())
