"""Compare BEACON's ranked Miami-Dade County, FL hospital flood-exposure output against
per-hospital storm-surge flooding flags from a published reference dataset.

Reference: Tarabochia-Gast, A., Michel, K., & Bernstein, A. (2022). "Flood risk to
hospitals on the United States Atlantic and Gulf Coasts from hurricanes and sea level
rise." GeoHealth, 6(10), e2022GH000651. https://doi.org/10.1029/2022GH000651

Public data (Harvard Dataverse dataset "Hurricane risk to healthcare on the United
States Atlantic and Gulf Coasts", DOI 10.7910/DVN/TYOHSF):
https://doi.org/10.7910/DVN/TYOHSF -- file "Supplemental data.xlsx", sheet
"Hospital-level". Each of 682 hospitals carries a 0/1 flood indicator for 12
storm-surge scenarios (Category 1-4 hurricane, at baseline sea level and with +1.64ft
and +2.69ft of added sea-level rise) and the percent of roadway within 1 mile flooded
under each scenario.

This script matches BEACON's 35 scored Miami-Dade hospitals (rank-flood-facility run)
to that reference by normalized name, falling back to nearest coordinates (<= 500 m)
for names that don't resolve. It then reports: match counts by method; how many
matched hospitals the reference flags as flooding under three definitions (any of the
12 scenarios, the Category-2 baseline storm-surge scenario, all 12 scenarios); the
overlap between BEACON's top-10 by score and the reference's flagged set under each
definition (count and Jaccard); and the Spearman rank correlation between BEACON's
score and the reference's flood-scenario count (0-12).

Usage: python3 hospital_flood_flags.py [<run dir>] [<out json>]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "beacon-validation"

# Harvard Dataverse, dataset doi:10.7910/DVN/TYOHSF, file "Supplemental data.xlsx"
# (datafile id 6285779). Cached locally after the first download.
REFERENCE_FILENAME = "tarabochia_gast_2022_hospital_supplemental_data.xlsx"
REFERENCE_FILE_URL = "https://dataverse.harvard.edu/api/access/datafile/6285779"
REFERENCE_DOI = "10.7910/DVN/TYOHSF"
REFERENCE_DATASET_TITLE = "Hurricane risk to healthcare on the United States Atlantic and Gulf Coasts"
REFERENCE_PAPER_CITATION = (
    "Tarabochia-Gast, Michel & Bernstein (2022), GeoHealth, "
    "https://doi.org/10.1029/2022GH000651"
)

SCENARIO_COLUMNS = [
    "SS_Cat1", "SS_Cat2", "SS_Cat3", "SS_Cat4",
    "SS+1.64ft_Cat1", "SS+1.64ft_Cat2", "SS+1.64ft_Cat3", "SS+1.64ft_Cat4",
    "SS+2.69ft_Cat1", "SS+2.69ft_Cat2", "SS+2.69ft_Cat3", "SS+2.69ft_Cat4",
]
# "The Category-2 scenario" = baseline storm surge (no added sea-level rise) from a
# category 2 hurricane. The reference also has SLR-augmented Cat2 variants
# (SS+1.64ft_Cat2, SS+2.69ft_Cat2) that are not used for this particular slice.
CATEGORY2_COLUMN = "SS_Cat2"
COORD_MATCH_RADIUS_M = 500.0


def fetch_reference(cache_dir: Path, url: str = REFERENCE_FILE_URL) -> Path:
    """Download the Dataverse supplemental-data file once and cache it locally."""
    path = cache_dir / REFERENCE_FILENAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Dataverse's access endpoint 403s on urllib's default "Python-urllib/x.y" UA.
        request = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(request) as response, open(path, "wb") as fh:
            fh.write(response.read())
    return path


def normalize_name(name: object) -> str:
    """Fold case and common punctuation variants so equivalent hospital names compare equal."""
    s = str(name).upper()
    s = s.replace("&", " AND ")
    s = re.sub(r"[’'`]", "", s)  # drop apostrophes (straight and curly)
    s = re.sub(r"[.,]", "", s)  # drop periods/commas
    s = re.sub(r"[-/]", " ", s)  # hyphen/slash -> space
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_reference(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Hospital-level")
    df = df[df["Hospital Name"].notna()].reset_index(drop=True)
    df["scenario_count"] = df[SCENARIO_COLUMNS].sum(axis=1)
    df["flag_any"] = df["scenario_count"] > 0
    df["flag_cat2"] = df[CATEGORY2_COLUMN] == 1
    df["flag_all"] = df["scenario_count"] == len(SCENARIO_COLUMNS)
    df["_norm_name"] = df["Hospital Name"].map(normalize_name)
    return df


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def match_hospitals(ours: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Match each of our hospitals to a reference row.

    Tries normalized-name equality first (ties on a repeated name broken by
    agreement with our hospital's STATE). Names that don't resolve fall back to
    the nearest reference hospital by great-circle distance, accepted only within
    ``COORD_MATCH_RADIUS_M``.
    """
    ref_coords = ref[ref["LATITUDE"].notna() & ref["LONGITUDE"].notna()]
    rows = []
    for _, o in ours.iterrows():
        norm = normalize_name(o["NAME"])
        cands = ref[ref["_norm_name"] == norm]
        method = None
        ref_idx = None
        distance_m = None

        if len(cands) == 1:
            ref_idx = cands.index[0]
            method = "name"
        elif len(cands) > 1:
            state_cands = cands[cands["STATE"] == o.get("STATE")]
            if len(state_cands) == 1:
                ref_idx = state_cands.index[0]
                method = "name"

        if ref_idx is None and len(ref_coords):
            dists = ref_coords.apply(
                lambda r: haversine_m(o["_lat"], o["_lon"], r["LATITUDE"], r["LONGITUDE"]),
                axis=1,
            )
            best_idx = dists.idxmin()
            if dists.loc[best_idx] <= COORD_MATCH_RADIUS_M:
                ref_idx = best_idx
                method = "coordinate"
                distance_m = round(float(dists.loc[best_idx]), 1)

        rows.append(
            {
                "NAME": o["NAME"],
                "match_method": method,
                "ref_index": ref_idx,
                "ref_name": ref.loc[ref_idx, "Hospital Name"] if ref_idx is not None else None,
                "coord_distance_m": distance_m,
            }
        )
    return ours.merge(pd.DataFrame(rows), on="NAME", how="left")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare BEACON's ranked Miami-Dade County, FL hospital flood-exposure output "
            "against per-hospital storm-surge flooding flags from a published reference dataset."
        )
    )
    parser.add_argument("run_dir")
    parser.add_argument("--out", default=None)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    hospitals_parquet = run_dir / "workspace" / "hospitals.parquet"
    ranking_csv = run_dir / "ranking.csv"
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out) if args.out else run_dir
    out_json = out_dir / "hospital_flood_flags.json"

    ref_path = fetch_reference(cache_dir)
    ref = load_reference(ref_path)

    hosp = gpd.read_parquet(hospitals_parquet)
    hosp["_lat"] = hosp.geometry.y
    hosp["_lon"] = hosp.geometry.x
    ranking = pd.read_csv(ranking_csv)

    ours = hosp.merge(ranking, left_on="NAME", right_on="unit", how="inner")
    if not (len(ours) == len(hosp) == len(ranking)):
        raise ValueError(
            f"expected hospitals/ranking to align 1:1, got {len(hosp)} hospitals, "
            f"{len(ranking)} ranked units, {len(ours)} joined"
        )

    matched = match_hospitals(ours, ref)

    by_name = matched[matched["match_method"] == "name"]
    by_coord = matched[matched["match_method"] == "coordinate"]
    unmatched = matched[matched["match_method"].isna()]

    have_ref = matched[matched["ref_index"].notna()].copy()
    have_ref["ref_index"] = have_ref["ref_index"].astype(int)
    for col in ("flag_any", "flag_cat2", "flag_all", "scenario_count"):
        have_ref[col] = have_ref["ref_index"].map(ref[col])

    top10 = set(matched.sort_values("score", ascending=False).head(10)["NAME"])

    definitions = {
        "any_scenario": "flag_any",
        "category2_baseline": "flag_cat2",
        "all_12_scenarios": "flag_all",
    }
    flagged_vs_top10 = {"matched_with_reference_record": int(len(have_ref))}
    for label, col in definitions.items():
        flagged = set(have_ref.loc[have_ref[col].astype(bool), "NAME"])
        inter = top10 & flagged
        union = top10 | flagged
        flagged_vs_top10[label] = {
            "flagged_among_matched": len(flagged),
            "top10_overlap_count": len(inter),
            "jaccard_top10_vs_flagged": round(len(inter) / len(union), 4) if union else None,
        }

    spearman = {"n": 0, "rho": None, "p_value": None, "note": "fewer than 3 matched hospitals"}
    sub = have_ref.dropna(subset=["score", "scenario_count"])
    if len(sub) >= 3:
        rho, p = spearmanr(sub["score"], sub["scenario_count"])
        spearman = {"n": int(len(sub)), "rho": round(float(rho), 4), "p_value": round(float(p), 6)}

    results = {
        "reference": {
            "dataset_title": REFERENCE_DATASET_TITLE,
            "dataset_doi": REFERENCE_DOI,
            "dataset_url": f"https://doi.org/{REFERENCE_DOI}",
            "paper_citation": REFERENCE_PAPER_CITATION,
            "cached_file": str(ref_path),
            "sheet": "Hospital-level",
            "reference_hospital_rows": int(len(ref)),
            "category2_column_used": CATEGORY2_COLUMN,
        },
        "matching": {
            "ours_total": int(len(matched)),
            "matched_by_name": int(len(by_name)),
            "matched_by_coordinate": int(len(by_coord)),
            "matched_total": int(len(by_name) + len(by_coord)),
            "unmatched_names": sorted(unmatched["NAME"].tolist()),
            "coordinate_match_detail": [
                {
                    "our_name": r["NAME"],
                    "reference_name": r["ref_name"],
                    "distance_m": r["coord_distance_m"],
                }
                for _, r in by_coord.sort_values("NAME").iterrows()
            ],
        },
        "flagged_vs_top10": flagged_vs_top10,
        "spearman_score_vs_scenario_count": spearman,
        "top10_by_score": sorted(top10),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, default=str)
    out_json.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
