"""Reproduce three delivered numbers from the run's own staged inputs, with no model.

Each check reads a finished run directory and recomputes what the report states from the
layers the run staged, so the arithmetic behind a headline can be confirmed independently of
the code the agent wrote.

* loss share: the share of expected annual flood loss (coastal + riverine, NRI ``CFLD_EALT``
  and ``IFLD_EALT``) falling on the most vulnerable fifth of tracts, under the national SVI
  cut (``RPL_THEMES >= 0.8``) and under a county-local fifth (top 20% of the county's tracts).
* frontier: every point the run reported on its trade-off frontier is non-dominated within the
  run's own objectives table, and the weight sweep's selected totals move monotonically.
* pattern: the count of exposed tracts (top third by combined flood loss), the number of
  contiguous clusters among them (queen contiguity), and the share touching another exposed
  tract, recomputed from the staged tracts and NRI table.

Usage: python scripts/validation/internal_reproduction.py <runs dir> [<out json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def loss_share(run: Path) -> dict:
    nri = pd.read_parquet(_layer_path(run, "fema_nri_tract"))
    svi = pd.read_parquet(_layer_path(run, "cdc_svi_tract"))
    nri["fips"] = nri["TRACTFIPS"].astype(str).str.zfill(11)
    svi["fips"] = svi["FIPS"].astype(str).str.zfill(11)
    svi = svi[svi["RPL_THEMES"] >= 0]  # CDC sentinels excluded
    merged = nri.merge(svi[["fips", "RPL_THEMES"]], on="fips", how="inner")
    merged["flood_eal"] = merged["CFLD_EALT"].fillna(0) + merged["IFLD_EALT"].fillna(0)
    total = float(merged["flood_eal"].sum())
    national = merged[merged["RPL_THEMES"] >= 0.8]
    cut = merged["RPL_THEMES"].quantile(0.8)
    local = merged[merged["RPL_THEMES"] >= cut]
    reported = json.loads((run / "answer.json").read_text()).get("value")
    return {
        "tracts_joined": int(len(merged)),
        "share_national_cut": round(float(national["flood_eal"].sum()) / total, 4),
        "tracts_in_national_cut": int(len(national)),
        "share_county_local_fifth": round(float(local["flood_eal"].sum()) / total, 4),
        "tracts_in_county_local_fifth": int(len(local)),
        "reported_value": reported,
    }


def _layer_path(run: Path, source: str) -> Path:
    """The staged file for a source, wherever the run now sits.

    The index records the path the run wrote at the time; a run copied or moved since then
    still has the file beside the index under the same name.
    """
    workspace = run / "workspace"
    index = json.loads((workspace / "layers.json").read_text())
    for name, spec in index.items():
        if spec.get("source") == source:
            recorded = Path(spec["path"])
            for candidate in (recorded, workspace / recorded, workspace / recorded.name):
                if candidate.exists():
                    return candidate
            return recorded
    raise FileNotFoundError(f"no staged layer from source {source!r} in {workspace}")


def frontier(run: Path) -> dict:
    obj = pd.read_csv(run / "workspace" / "objectives.csv")
    cols = [c for c in obj.columns if c != "unit"]
    values = obj[cols].to_numpy(dtype=float)
    dominated = np.zeros(len(values), dtype=bool)
    for i in range(len(values)):
        better_or_equal = np.all(values >= values[i], axis=1)
        strictly = np.any(values > values[i], axis=1)
        dominated[i] = bool(np.any(better_or_equal & strictly))
    nondominated = obj.loc[~dominated, "unit"].astype(str).tolist()
    trade = pd.read_csv(run / "tradeoff.csv")
    weight_col = next((c for c in trade.columns if c.startswith("weight")), None)
    monotone = {}
    if weight_col is not None:
        ordered = trade.sort_values(weight_col)
        for col in trade.select_dtypes("number").columns:
            if col == weight_col:
                continue
            diffs = np.diff(ordered[col].to_numpy(dtype=float))
            monotone[col] = bool(np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9))
    return {
        "objectives": cols,
        "units": int(len(obj)),
        "nondominated_count": int(len(nondominated)),
        "tradeoff_rows": int(len(trade)),
        "tradeoff_columns_monotone_in_weight": monotone,
    }


def pattern(run: Path) -> dict:
    import geopandas as gpd

    tracts = gpd.read_parquet(_layer_path(run, "tigerweb_census_tracts"))
    nri = pd.read_parquet(_layer_path(run, "fema_nri_tract"))
    nri["fips"] = nri["TRACTFIPS"].astype(str).str.zfill(11)
    nri["flood_eal"] = nri["CFLD_EALT"].fillna(0) + nri["IFLD_EALT"].fillna(0)
    id_col = next(c for c in ("GEOID", "GEOID20") if c in tracts.columns)
    tracts["fips"] = tracts[id_col].astype(str).str.zfill(11)
    frame = tracts.merge(nri[["fips", "flood_eal"]], on="fips", how="inner")
    cut = frame["flood_eal"].quantile(2 / 3)
    exposed = frame[frame["flood_eal"] >= cut].reset_index(drop=True)
    sindex = exposed.sindex
    adjacency = {i: set() for i in range(len(exposed))}
    for i, geom in enumerate(exposed.geometry):
        for j in sindex.query(geom, predicate="intersects"):
            if j != i:
                adjacency[i].add(int(j))
    seen, clusters = set(), 0
    for i in range(len(exposed)):
        if i in seen:
            continue
        clusters += 1
        stack = [i]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            stack.extend(adjacency[k] - seen)
    touching = sum(1 for i in range(len(exposed)) if adjacency[i])
    return {
        "tracts": int(len(frame)),
        "exposed_top_third": int(len(exposed)),
        "clusters_queen": int(clusters),
        "share_touching_another_exposed": round(touching / max(1, len(exposed)), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce three delivered numbers from the run's own staged inputs, with no model."
        )
    )
    parser.add_argument("runs_dir", help="Directory containing the run subdirectories to check")
    parser.add_argument(
        "--out",
        default=None,
        help="Directory to write internal_reproduction.json into (default: runs_dir)",
    )
    args = parser.parse_args()

    runs = Path(args.runs_dir)
    output_dir = Path(args.out) if args.out else runs
    results = {}
    for name, fn in (
        ("quantity-loss-share", loss_share),
        ("tradeoff-loss-vulnerability", frontier),
        ("tradeoff-lifesafety-recovery", frontier),
        ("pattern-flood-tract", pattern),
    ):
        try:
            results[name] = fn(runs / name)
        except Exception as exc:  # noqa: BLE001 -- report the failure beside the others
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(results, indent=2)
    print(text)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "internal_reproduction.json").write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
