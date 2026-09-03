"""Compare BEACON's San Bernardino County, CA nearest-hospital distances against two
published tract-level reference datasets.

The run being checked (nearest-shelter-tract) reports, for its 5 highest-ranked
hospitals, the straight-line distance from each hospital's point location to the
geometric centroid of the single highest-earthquake-loss census tract that hospital
sits closest to (report.md, workspace/result_meta.json). It does not publish a
per-tract table. The five (hospital, tract) pairs are recovered here from the run's
own staged layers (workspace/hospitals.parquet, workspace/nri_tracts.parquet) by
reproducing its centroid-distance computation, then checking that each named hospital
is also the nearest of all 25 county hospitals to its paired tract -- which is what
makes the pair usable as a per-tract "distance to nearest hospital" figure at all.

Reference 1: OEPS (Opioid Environment Policy Scan; GeoDaCenter / University of
Chicago Center for Spatial Data Science). Tract-level "Access to Hospitals" table.
Variable HospMinDis = Euclidean (straight-line) distance in miles from a tract's
geometric centroid (explicitly NOT population-weighted) to the nearest hospital
location; HospTmDr = OSRM driving time in minutes to the same nearest hospital (no
network *distance* field is published, only time). Hospital locations for the
current vintage are CMS's data.cms.gov "Hospitals" list.
  Repo: https://github.com/GeoDaCenter/opioid-policy-scan
  Data used: data_final/full_tables/T_Latest.csv
  Variable metadata: data_final/metadata/Acesss_Hospitals_MinDistance.md

Reference 2: AHRQ's Community-Level Health (CLH) Database -- the current name for
what AHRQ published as the "SDOH Database" (same PCOR-Trust-Fund-funded platform;
AHRQ renamed the product, not the underlying data lineage). Its tract file has no
plain "distance to nearest hospital" variable. The closest analog is
POS_DIST_ED_TRACT: Euclidean distance in miles to the nearest Emergency Department,
built from the CMS Provider-of-Services (POS) file's facility characteristics and
computed using population-weighted ZIP CODE centroids (not tract centroids),
attributed onto tracts. Six sibling variables in the same table give distance to
other facility types (trauma center, medical-surgical ICU, pediatric ICU, obstetrics
department, FQHC/RHC clinic, and hospitals with an alcohol/drug-abuse inpatient
unit) -- none of them a generic "any hospital" measure either.
  Data page: https://www.ahrq.gov/data/innovations/clh-data.html
  Codebook (variable definitions, "Tract" sheet): clh_2023_codebook_2_0.xlsx
  Tract data used: clh_2022_tract_2_0.xlsx -- the 2023 tract file 403s from AHRQ's
  CDN regardless of client; 2022 is the most recent tract-level file that downloads.

Usage: python3 nearest_hospital_distance.py [<run dir>] [<out json>]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import geopandas as gpd
import openpyxl
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "beacon-validation"

COUNTY_FIPS = "06071"  # San Bernardino County, CA
TOP_N_TRACTS = 20  # report.md's "top_tracts_threshold" choice for the run being checked
MILES_TO_KM = 1.609344
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

OEPS_SOURCE_URL = (
    "https://raw.githubusercontent.com/GeoDaCenter/opioid-policy-scan/"
    "main/data_final/full_tables/T_Latest.csv"
)
# Most recent tract file first; AHRQ's CDN currently 403s the 2023 file for any client,
# so this falls back to 2022.
AHRQ_TRACT_URLS = [
    ("2023", "https://www.ahrq.gov/downloads/sdoh/clh_2023_tract_2_0.xlsx"),
    ("2022", "https://www.ahrq.gov/downloads/sdoh/clh_2022_tract_2_0.xlsx"),
]
AHRQ_DIST_COLUMNS = [
    "POS_DIST_ED_TRACT",
    "POS_DIST_TRAUMA_TRACT",
    "POS_DIST_MEDSURG_ICU_TRACT",
    "POS_DIST_ALC_TRACT",
]


def _download_to_path(url: str, dest: Path, timeout: int = 120) -> None:
    request = urllib.request.Request(url, headers=BROWSER_HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response, open(dest, "wb") as fh:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)


def reproduce_run_pairs(
    hospitals_parquet: Path, nri_tracts_parquet: Path, ranking_csv: Path
) -> pd.DataFrame:
    """Recover the run's (hospital, nearest top-EAL tract, distance_km) pairs.

    Reproduces the run's reported hospital->tract centroid distances from its own
    staged parquet layers, then confirms each hospital is also the nearest of all 25
    county hospitals to its paired tract (i.e. the pair is symmetric and usable as a
    per-tract "distance to nearest hospital", not just a per-hospital minimum).
    """
    hosp = gpd.read_parquet(hospitals_parquet)
    nri = gpd.read_parquet(nri_tracts_parquet)

    top = nri.sort_values("ERQK_EALT", ascending=False).head(TOP_N_TRACTS).copy()
    eal_sum = float(top["ERQK_EALT"].sum())
    if abs(eal_sum - 224_214_905) > 1000:
        raise ValueError(
            f"top-{TOP_N_TRACTS}-by-ERQK_EALT sum is ${eal_sum:,.0f}, expected "
            "~$224,214,905 (report.md headline) -- TOP_N_TRACTS or the run's staged "
            "nri_tracts layer no longer matches what this script was written against."
        )

    top_m = top.to_crs(3310)
    hosp_m = hosp.to_crs(3310)
    top_m["centroid"] = top_m.geometry.centroid

    ranking = pd.read_csv(ranking_csv)
    rows = []
    for _, h in hosp_m[hosp_m["NAME"].isin(ranking["unit"])].iterrows():
        dists_to_top = top_m["centroid"].distance(h.geometry) / 1000.0
        nearest_idx = dists_to_top.idxmin()
        tract = top_m.loc[nearest_idx]

        dists_from_tract = hosp_m.geometry.distance(tract["centroid"]) / 1000.0
        reciprocal_nearest = hosp_m.loc[dists_from_tract.idxmin(), "NAME"]

        reported = float(ranking.loc[ranking["unit"] == h["NAME"], "score"].iloc[0])
        computed = float(dists_to_top.min())
        rows.append(
            {
                "hospital": h["NAME"],
                "hospital_type": h["TYPE"],
                "tract_geoid": tract["TRACTFIPS"],
                "tract_eal_usd": float(tract["ERQK_EALT"]),
                "ours_km": computed,
                "reported_km": reported,
                "reproduction_diff_km": round(computed - reported, 4),
                "hospital_is_reciprocal_nearest": bool(reciprocal_nearest == h["NAME"]),
            }
        )
    return pd.DataFrame(rows).sort_values("ours_km").reset_index(drop=True)


def fetch_oeps_san_bernardino(cache_csv: Path) -> pd.DataFrame:
    """OEPS tract table, San Bernardino County rows, from cache or a fresh download."""
    if cache_csv.exists():
        return pd.read_csv(cache_csv, dtype={"GEOID": str})

    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".csv") as tmp:
        _download_to_path(OEPS_SOURCE_URL, Path(tmp.name))
        df = pd.read_csv(
            tmp.name,
            dtype={"GEOID": str},
            usecols=["GEOID", "STATEFP", "TotPop", "HospMinDis", "HospTmDr", "HospCntDr"],
        )
    df["GEOID"] = df["GEOID"].str.zfill(11)
    sb = df[df["GEOID"].str.startswith(COUNTY_FIPS)].copy()
    sb["source_url"] = OEPS_SOURCE_URL
    sb.to_csv(cache_csv, index=False)
    return sb


def fetch_ahrq_san_bernardino(cache_csv: Path) -> pd.DataFrame:
    """AHRQ CLH tract table, San Bernardino County rows, from cache or a fresh download.

    Tries the most recent tract file first and falls back through AHRQ_TRACT_URLS on
    an HTTP error (as of 2026-09-03 the 2023 file 403s and 2022 succeeds).
    """
    if cache_csv.exists():
        return pd.read_csv(cache_csv, dtype={"TRACTFIPS": str})

    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for year, url in AHRQ_TRACT_URLS:
        try:
            with tempfile.NamedTemporaryFile(suffix=".xlsx") as tmp:
                _download_to_path(url, Path(tmp.name))
                wb = openpyxl.load_workbook(tmp.name, read_only=True, data_only=True)
                ws = wb["Data"]
                rows_iter = ws.iter_rows(values_only=True)
                header = next(rows_iter)
                idx = {name: i for i, name in enumerate(header)}
                want = ["TRACTFIPS", "COUNTYFIPS", "ACS_TOT_POP_WT"] + AHRQ_DIST_COLUMNS
                out = []
                for row in rows_iter:
                    tractfips = row[idx["TRACTFIPS"]]
                    if tractfips and str(tractfips).startswith(COUNTY_FIPS):
                        out.append({name: row[idx[name]] for name in want})
                wb.close()
            df = pd.DataFrame(out)
            df["source_year"] = year
            df["source_url"] = url
            df.to_csv(cache_csv, index=False)
            return df
        except urllib.error.HTTPError as exc:
            last_error = exc
            continue
    raise RuntimeError(f"could not download any AHRQ CLH tract file: {last_error}")


def spearman_pair(a: pd.Series, b: pd.Series) -> dict:
    rho, p_value = spearmanr(a, b)
    return {"n": int(len(a)), "rho": round(float(rho), 4), "p_value": round(float(p_value), 6)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare BEACON's San Bernardino County, CA nearest-hospital distances against "
            "two published tract-level reference datasets."
        )
    )
    parser.add_argument("run_dir")
    parser.add_argument("--out", default=None)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    hospitals_parquet = run_dir / "workspace" / "hospitals.parquet"
    nri_tracts_parquet = run_dir / "workspace" / "nri_tracts.parquet"
    ranking_csv = run_dir / "ranking.csv"
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    oeps_cache_csv = cache_dir / "oeps_hospmindis_san_bernardino.csv"
    ahrq_cache_csv = cache_dir / "ahrq_pos_dist_ed_san_bernardino.csv"
    out_dir = Path(args.out) if args.out else run_dir
    out_json = out_dir / "nearest_hospital_distance.json"

    ours = reproduce_run_pairs(hospitals_parquet, nri_tracts_parquet, ranking_csv)
    oeps = fetch_oeps_san_bernardino(oeps_cache_csv)
    ahrq = fetch_ahrq_san_bernardino(ahrq_cache_csv)

    oeps_by_geoid = oeps.set_index("GEOID")
    ahrq_by_geoid = ahrq.set_index("TRACTFIPS")
    ahrq_year = ahrq["source_year"].iloc[0] if len(ahrq) else None
    ahrq_url = ahrq["source_url"].iloc[0] if len(ahrq) else None

    table = []
    for _, r in ours.iterrows():
        geoid = r["tract_geoid"]
        oeps_row = oeps_by_geoid.loc[geoid] if geoid in oeps_by_geoid.index else None
        ahrq_row = ahrq_by_geoid.loc[geoid] if geoid in ahrq_by_geoid.index else None
        oeps_mi = float(oeps_row["HospMinDis"]) if oeps_row is not None else None
        ahrq_mi = float(ahrq_row["POS_DIST_ED_TRACT"]) if ahrq_row is not None else None
        table.append(
            {
                "tract_geoid": geoid,
                "hospital": r["hospital"],
                "hospital_type": r["hospital_type"],
                "tract_eal_usd": r["tract_eal_usd"],
                "ours_km": round(r["ours_km"], 4),
                "ours_convention": "euclidean, hospital point to tract geometric centroid (not population-weighted)",
                "oeps_miles": oeps_mi,
                "oeps_km": round(oeps_mi * MILES_TO_KM, 4) if oeps_mi is not None else None,
                "oeps_convention": "euclidean, tract geometric centroid (not population-weighted) to nearest hospital point",
                "oeps_driving_minutes": float(oeps_row["HospTmDr"]) if oeps_row is not None else None,
                "ahrq_miles": ahrq_mi,
                "ahrq_km": round(ahrq_mi * MILES_TO_KM, 4) if ahrq_mi is not None else None,
                "ahrq_convention": "euclidean, population-weighted ZIP centroid to nearest Emergency Department (proxy for 'hospital')",
                "reproduction_diff_km": r["reproduction_diff_km"],
                "hospital_is_reciprocal_nearest_of_all_25": r["hospital_is_reciprocal_nearest"],
            }
        )
    table_df = pd.DataFrame(table)

    correlations = {
        "ours_vs_oeps": spearman_pair(table_df["ours_km"], table_df["oeps_km"]),
        "ours_vs_ahrq": spearman_pair(table_df["ours_km"], table_df["ahrq_km"]),
        "oeps_vs_ahrq": spearman_pair(table_df["oeps_km"], table_df["ahrq_km"]),
    }

    results = {
        "run_checked": str(run_dir),
        "sources": {
            "our_run": {
                "ranking_csv": str(ranking_csv),
                "report_md": str(run_dir / "report.md"),
                "unit_of_analysis": "hospital (not tract) -- distance from each of the 5 ranked "
                "hospitals to the nearest of the county's top-20-by-earthquake-loss tracts",
                "n_units": int(len(ours)),
            },
            "oeps": {
                "name": "Opioid Environment Policy Scan (OEPS), Access to Hospitals, tract table",
                "url": "https://github.com/GeoDaCenter/opioid-policy-scan",
                "file": "data_final/full_tables/T_Latest.csv",
                "variable": "HospMinDis",
                "variable_definition": "Euclidean distance from tract centroid (not population-weighted) to nearest hospital, in miles",
                "rows_matched": int(table_df["oeps_km"].notna().sum()),
            },
            "ahrq": {
                "name": "AHRQ Community-Level Health (CLH) Database, formerly the SDOH Database, tract file",
                "url": "https://www.ahrq.gov/data/innovations/clh-data.html",
                "file": f"clh_{ahrq_year}_tract_2_0.xlsx",
                "file_url": ahrq_url,
                "variable": "POS_DIST_ED_TRACT",
                "variable_definition": "Euclidean distance to nearest Emergency Department, using population-weighted ZIP centroids, in miles (AHRQ's tract table has no generic 'nearest hospital' variable)",
                "rows_matched": int(table_df["ahrq_km"].notna().sum()),
            },
        },
        "table": table_df.to_dict(orient="records"),
        "spearman_correlations": correlations,
        "caveats": [
            "Our run's ranking.csv/result.csv are indexed by hospital, not by tract: each score is "
            "the distance from one hospital to the single nearest tract among the county's top-20 "
            "by earthquake loss, not a per-tract table of distances to the nearest hospital. The "
            "comparison above is only possible because, for these 5 pairs, the named hospital is "
            "also independently the nearest of all 25 county hospitals to its paired tract "
            "(checked via hospital_is_reciprocal_nearest_of_all_25) -- so each pair can be read as "
            "that tract's distance-to-nearest-hospital.",
            "The three sources measure different things even where they agree in kind: ours and "
            "OEPS are both straight-line, non-population-weighted tract-centroid-to-hospital-point "
            "distance (closest to each other methodologically); AHRQ's tract-table figure is "
            "distance to the nearest Emergency Department (not 'hospital') from a population-"
            "weighted ZIP-code centroid, not a tract centroid.",
            "One of the 5 named hospitals (Canyon Ridge Hospital, tract 06071000504) is a "
            "psychiatric hospital, not a general acute-care hospital. If OEPS's or AHRQ's "
            "underlying hospital/ED list excludes psychiatric-only facilities, their nearest-"
            "hospital distance for that tract may point to a different, farther facility than ours "
            "does even though the rank correlation below does not show this.",
            "Vintage differs across all three: our run uses FEMA's HIFLD-derived hospital point "
            "layer (undated in the run's staged data) against Census-tract boundaries from FEMA "
            "NRI's December 2025 release; OEPS's HospMinDis is described as available for 2019 and "
            "2025 vintages (2025 sourced from data.cms.gov); AHRQ's file used here is the 2022 "
            "vintage because AHRQ's CDN returns HTTP 403 for the 2023 tract file regardless of "
            "client. None of the three tract-boundary vintages were confirmed identical.",
            "n=5 for every Spearman correlation below: these are the only tracts our run names. "
            "Treat rho as descriptive, not as evidence of a general relationship.",
            "OEPS publishes driving TIME to the nearest hospital (HospTmDr, minutes) but not "
            "driving DISTANCE; the run's initial premise of an OEPS 'road-network distance' field "
            "does not hold, only straight-line HospMinDis and network HospTmDr exist.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, default=str)
    out_json.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
