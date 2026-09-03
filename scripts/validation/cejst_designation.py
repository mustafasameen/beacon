"""Check the CEJST "Identified as disadvantaged" tract flag against its published rule.

Reference: Council on Environmental Quality, "Version 2.0 of the CEJST: Technical Support
Document" (Nov/Dec 2024), Section II.A "Methodology Overview" and Table 1, pp. 4-6.
https://climateprogramportal.org/wp-content/uploads/2025/02/cejst-technical-support-document.pdf
(mirrored copy; the original was hosted at whitehouse.gov and CEQ discontinued public access
to screeningtool.geoplatform.gov on Jan. 22, 2025).

Published rule (Table 1): a census tract is disadvantaged if any of the following holds --

  1. It is at or above the 90th percentile for at least one burden in at least one of the
     tool's eight categories (climate change, energy, health, housing, legacy pollution,
     transportation, water/wastewater, workforce development) AND meets that category's
     associated socioeconomic threshold. For seven categories the socioeconomic threshold is
     "low income" (>= 65th percentile for share of households at or below 200% of the federal
     poverty line); for workforce development it is instead ">10% of adults 25+ without a high
     school diploma."
  2. It is on land within the boundaries of a Federally Recognized Tribe.
  3. It was identified as disadvantaged in CEJST version 1.0 ("grandfathered").
  4. It is completely surrounded by disadvantaged tracts and is at or above an adjusted,
     relaxed low-income threshold (>= 50th percentile).

The downloadable "communities" file already publishes one boolean per burden that combines
the 90th-percentile-burden test with its category's socioeconomic test (e.g. "... and is low
income?"), plus the tribal-overlap, v1.0, and neighbor-rule flags used in items 2-4 above. This
script ORs those published per-indicator booleans back together and checks the result against
the file's own final "Identified as disadvantaged" column -- i.e. it reproduces the rule from
its documented published inputs rather than re-deriving percentiles or geographic adjacency
from scratch. One burden (lack of indoor plumbing) ships only as a raw percentile column with
no precombined boolean, so it is thresholded here at the documented 90th percentile and
combined with the published "Is low income?" flag.

Data file: CEJST version 2.0 "communities.csv" (score/downloadable/2.0-communities.csv),
released Dec. 20, 2024, retrieved via the Public Environmental Data Partners mirror (the
official static-data-screeningtool.geoplatform.gov host no longer resolves):
https://dblew8dgr6ajz.cloudfront.net/data-versions/2.0/data/score/downloadable/2.0-communities.csv

Vintage note: CEJST v2.0 uses 2010 Census tract boundaries (Section II.A, p. 4), while the
priority-set rankings this script also checks are keyed to 2020 Census tracts. Only tracts
whose boundaries are unchanged between vintages share a GEOID across the two files, so tract-
level joins here go through the Census Bureau's 2020-to-2010 tract relationship file (area of
overlap; the 2010 tract with the largest overlapping land area is used as the match):
https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_natl.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "beacon-validation"

TRACT_ID_COL = "Census tract 2010 ID"
FINAL_COL = "Identified as disadvantaged"
WITHOUT_NEIGHBORS_COL = "Identified as disadvantaged without considering neighbors"
NEIGHBOR_ONLY_COL = "Identified as disadvantaged based on neighbors and relaxed low income threshold only"
TRIBAL_COL = "Identified as disadvantaged due to tribal overlap"
V1_COL = "Identified as disadvantaged in v1.0"
LOW_INCOME_COL = "Is low income?"

# One published boolean per burden indicator, already combining "at/above the 90th percentile
# for this burden" with the category's associated socioeconomic threshold (Table 1, pp. 4-6).
CATEGORY_BURDEN_COLUMNS = [
    ("climate_change", "Greater than or equal to the 90th percentile for expected agriculture loss rate and is low income?"),
    ("climate_change", "Greater than or equal to the 90th percentile for expected building loss rate and is low income?"),
    ("climate_change", "Greater than or equal to the 90th percentile for expected population loss rate and is low income?"),
    ("climate_change", "Greater than or equal to the 90th percentile for share of properties at risk of flood in 30 years and is low income?"),
    ("climate_change", "Greater than or equal to the 90th percentile for share of properties at risk of fire in 30 years and is low income?"),
    ("energy", "Greater than or equal to the 90th percentile for energy burden and is low income?"),
    ("energy", "Greater than or equal to the 90th percentile for PM2.5 exposure and is low income?"),
    ("health", "Greater than or equal to the 90th percentile for asthma and is low income?"),
    ("health", "Greater than or equal to the 90th percentile for diabetes and is low income?"),
    ("health", "Greater than or equal to the 90th percentile for heart disease and is low income?"),
    ("health", "Greater than or equal to the 90th percentile for low life expectancy and is low income?"),
    ("housing", "Tract experienced historic underinvestment and remains low income"),
    ("housing", "Greater than or equal to the 90th percentile for housing burden and is low income?"),
    ("housing", "Greater than or equal to the 90th percentile for lead paint, the median house value is less than 90th percentile and is low income?"),
    ("housing", "Greater than or equal to the 90th percentile for share of the tract's land area that is covered by impervious surface or cropland as a percent and is low income?"),
    # "lack of indoor plumbing" has no precombined boolean in the file; see below.
    ("legacy_pollution", "There is at least one abandoned mine in this census tract and the tract is low income."),
    ("legacy_pollution", "There is at least one Formerly Used Defense Site (FUDS) in the tract and the tract is low income."),
    ("legacy_pollution", "Greater than or equal to the 90th percentile for proximity to hazardous waste facilities and is low income?"),
    ("legacy_pollution", "Greater than or equal to the 90th percentile for proximity to superfund sites and is low income?"),
    ("legacy_pollution", "Greater than or equal to the 90th percentile for proximity to RMP sites and is low income?"),
    ("transportation", "Greater than or equal to the 90th percentile for diesel particulate matter and is low income?"),
    ("transportation", "Greater than or equal to the 90th percentile for traffic proximity and is low income?"),
    ("transportation", "Greater than or equal to the 90th percentile for DOT transit barriers and is low income?"),
    ("water_wastewater", "Greater than or equal to the 90th percentile for wastewater discharge and is low income?"),
    ("water_wastewater", "Greater than or equal to the 90th percentile for leaky underground storage tanks and is low income?"),
    ("workforce_development", "Greater than or equal to the 90th percentile for low median household income as a percent of area median income and has low HS attainment?"),
    ("workforce_development", "Greater than or equal to the 90th percentile for households in linguistic isolation and has low HS attainment?"),
    ("workforce_development", "Greater than or equal to the 90th percentile for unemployment and has low HS attainment?"),
    ("workforce_development", "Greater than or equal to the 90th percentile for households at or below 100% federal poverty level and has low HS attainment?"),
]

INDOOR_PLUMBING_PERCENTILE_COL = "Share of homes with no kitchen or indoor plumbing (percentile)"
INDOOR_PLUMBING_PERCENTILE_THRESHOLD = 90.0

COUNTIES = {
    "harris_county_tx": "48201",
    "miami_dade_fl": "12086",
}


def to_bool(series: pd.Series) -> pd.Series:
    """Parse the file's 'True'/'False' strings; missing (not applicable) reads as False."""
    return series.astype(str).str.strip().str.lower().eq("true")


def reproduce_disadvantaged(df: pd.DataFrame) -> pd.DataFrame:
    category_or = np.zeros(len(df), dtype=bool)
    for _category, col in CATEGORY_BURDEN_COLUMNS:
        category_or |= to_bool(df[col]).to_numpy()

    plumbing_pctl = pd.to_numeric(df[INDOOR_PLUMBING_PERCENTILE_COL], errors="coerce")
    is_low_income = to_bool(df[LOW_INCOME_COL])
    plumbing_flag = (plumbing_pctl >= INDOOR_PLUMBING_PERCENTILE_THRESHOLD) & is_low_income
    category_or |= plumbing_flag.fillna(False).to_numpy()

    tribal = to_bool(df[TRIBAL_COL]).to_numpy()
    v1 = to_bool(df[V1_COL]).to_numpy()
    neighbor = to_bool(df[NEIGHBOR_ONLY_COL]).to_numpy()

    out = df[[TRACT_ID_COL]].copy()
    out["reproduced_without_neighbors"] = category_or | tribal | v1
    out["reproduced_final"] = out["reproduced_without_neighbors"] | neighbor
    out["published_without_neighbors"] = to_bool(df[WITHOUT_NEIGHBORS_COL]).to_numpy()
    out["published_final"] = to_bool(df[FINAL_COL]).to_numpy()
    out["published_tribal"] = tribal
    out["published_v1"] = v1
    out["published_neighbor_only"] = neighbor
    return out


def county_reproduction_report(rep: pd.DataFrame, county_key: str, prefix: str) -> dict:
    sub = rep[rep[TRACT_ID_COL].str.startswith(prefix)].copy()
    match_final = sub["reproduced_final"] == sub["published_final"]
    match_wo_neighbors = sub["reproduced_without_neighbors"] == sub["published_without_neighbors"]

    mismatches = sub.loc[~match_final].copy()
    over_flagged = mismatches[mismatches["reproduced_final"] & ~mismatches["published_final"]]
    under_flagged = mismatches[~mismatches["reproduced_final"] & mismatches["published_final"]]

    def attribute_under_flagged(rows: pd.DataFrame) -> dict:
        # For rows the reproduction missed, attribute to whichever published OR-term was True
        # but not folded in correctly (diagnostic only -- these are published flags we did use).
        return {
            "published_tribal_true": int(rows["published_tribal"].sum()),
            "published_v1_true": int(rows["published_v1"].sum()),
            "published_neighbor_only_true": int(rows["published_neighbor_only"].sum()),
            "none_of_the_above": int(
                (
                    ~rows["published_tribal"]
                    & ~rows["published_v1"]
                    & ~rows["published_neighbor_only"]
                ).sum()
            ),
        }

    return {
        "county": county_key,
        "tract_prefix": prefix,
        "rows": int(len(sub)),
        "exact_match_rate_final": float(match_final.mean()) if len(sub) else None,
        "exact_match_rate_without_neighbors": float(match_wo_neighbors.mean()) if len(sub) else None,
        "mismatch_count": int((~match_final).sum()),
        "mismatches_by_reason": {
            "reproduced_true_published_false": int(len(over_flagged)),
            "reproduced_false_published_true": int(len(under_flagged)),
            "reproduced_false_published_true_attribution": attribute_under_flagged(under_flagged),
        },
        "published_disadvantaged_count": int(sub["published_final"].sum()),
        "published_disadvantaged_share": float(sub["published_final"].mean()) if len(sub) else None,
    }


def build_2020_to_2010_crosswalk(relationship_path: str, county_prefix: str) -> pd.DataFrame:
    """Best-overlap (largest shared land area) 2010 tract for each 2020 tract in a county."""
    rel = pd.read_csv(relationship_path, sep="|", dtype=str)
    rel["AREALAND_PART"] = pd.to_numeric(rel["AREALAND_PART"], errors="coerce")
    county_rel = rel[rel["GEOID_TRACT_20"].str.startswith(county_prefix)].copy()
    idx = county_rel.groupby("GEOID_TRACT_20")["AREALAND_PART"].idxmax()
    best = county_rel.loc[idx, ["GEOID_TRACT_20", "GEOID_TRACT_10"]].reset_index(drop=True)
    best["exact_geoid_match"] = best["GEOID_TRACT_20"] == best["GEOID_TRACT_10"]
    return best


def priority_set_report(
    ranking_path: str, crosswalk: pd.DataFrame, disadvantaged_by_2010_id: dict
) -> dict:
    ranking = pd.read_csv(ranking_path, dtype={"unit": str})
    ranking["unit"] = ranking["unit"].str.zfill(11)
    ranking = ranking.sort_values("score", ascending=False).reset_index(drop=True)
    top20 = ranking.head(20).copy()

    joined_all = ranking.merge(
        crosswalk, left_on="unit", right_on="GEOID_TRACT_20", how="left"
    )
    joined_all["disadvantaged"] = joined_all["GEOID_TRACT_10"].map(disadvantaged_by_2010_id)

    top20_joined = joined_all.head(20)
    naive_matches_in_top20 = int(top20["unit"].isin(disadvantaged_by_2010_id.keys()).sum())

    return {
        "ranking_file": ranking_path,
        "total_tracts": int(len(ranking)),
        "top20_tract_ids": top20["unit"].tolist(),
        "top20_disadvantaged_count": int(top20_joined["disadvantaged"].sum(skipna=True)),
        "top20_unmatched_count": int(top20_joined["disadvantaged"].isna().sum()),
        "county_wide_disadvantaged_share_crosswalked": float(
            joined_all["disadvantaged"].mean(skipna=True)
        ),
        "county_wide_matched_tracts": int(joined_all["disadvantaged"].notna().sum()),
        "top20_naive_exact_geoid_disadvantaged_count": naive_matches_in_top20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Check the CEJST "Identified as disadvantaged" tract flag against its published rule.'
    )
    parser.add_argument(
        "--ranking",
        action="append",
        required=True,
        metavar="LABEL=RUN_DIR",
        help="Priority-set ranking to check, as LABEL=RUN_DIR; repeatable.",
    )
    parser.add_argument("--cejst-csv", default=None)
    parser.add_argument("--relationship-file", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    args = parser.parse_args()

    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cejst_csv = args.cejst_csv or str(cache_dir / "cejst_2.0-communities.csv")
    relationship_file = args.relationship_file or str(
        cache_dir / "census_tab20_tract20_tract10_natl.txt"
    )

    priority_sets = {}
    run_dirs = []
    for item in args.ranking:
        label, sep, run_dir = item.partition("=")
        if not sep:
            parser.error(f"--ranking must be LABEL=RUN_DIR, got {item!r}")
        priority_sets[label] = str(Path(run_dir) / "ranking.csv")
        run_dirs.append(run_dir)
    output_dir = Path(args.out) if args.out else Path(run_dirs[0])

    df = pd.read_csv(cejst_csv, low_memory=False, dtype=str)
    rep = reproduce_disadvantaged(df)

    results: dict = {
        "source_documentation": {
            "methodology": {
                "title": "Version 2.0 of the CEJST: Technical Support Document",
                "publisher": "White House Council on Environmental Quality",
                "url": (
                    "https://climateprogramportal.org/wp-content/uploads/2025/02/"
                    "cejst-technical-support-document.pdf"
                ),
                "note": "mirrored copy; original screeningtool.geoplatform.gov access ended Jan. 22, 2025",
                "section": "II.A Methodology Overview, Table 1",
                "pages": "4-6",
            },
            "data": {
                "title": "CEJST version 2.0 communities.csv",
                "release_date": "2024-12-20",
                "url": (
                    "https://dblew8dgr6ajz.cloudfront.net/data-versions/2.0/data/score/"
                    "downloadable/2.0-communities.csv"
                ),
                "note": "retrieved via Public Environmental Data Partners mirror",
                "rows": int(len(df)),
                "tract_vintage": "2010 Census tracts",
            },
            "crosswalk": {
                "title": "2020 Census Tract to 2010 Census Tract Relationship File",
                "publisher": "U.S. Census Bureau",
                "url": (
                    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/"
                    "tab20_tract20_tract10_natl.txt"
                ),
            },
        },
        "reproduction_by_county": {},
        "priority_sets": {},
    }

    for county_key, prefix in COUNTIES.items():
        results["reproduction_by_county"][county_key] = county_reproduction_report(
            rep, county_key, prefix
        )

    disadvantaged_by_2010_id = dict(zip(rep[TRACT_ID_COL], rep["published_final"]))
    harris_crosswalk = build_2020_to_2010_crosswalk(relationship_file, COUNTIES["harris_county_tx"])
    results["harris_crosswalk_summary"] = {
        "tracts_2020": int(len(harris_crosswalk)),
        "exact_geoid_match_count": int(harris_crosswalk["exact_geoid_match"].sum()),
        "exact_geoid_match_rate": float(harris_crosswalk["exact_geoid_match"].mean()),
        "note": (
            "exact_geoid_match is the share of 2020 tracts whose GEOID is unchanged from "
            "2010; the rest were split/redrawn and are matched here by largest-area overlap"
        ),
    }

    for set_name, ranking_path in priority_sets.items():
        results["priority_sets"][set_name] = priority_set_report(
            ranking_path, harris_crosswalk, disadvantaged_by_2010_id
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "cejst_designation.json"
    json_path.write_text(json.dumps(results, indent=2))

    detail_path = output_dir / "cejst_designation_detail.csv"
    rep.to_csv(detail_path, index=False)

    crosswalk_path = output_dir / "cejst_harris_2020_to_2010_crosswalk.csv"
    harris_crosswalk.to_csv(crosswalk_path, index=False)

    print(f"wrote {json_path}")
    print(f"wrote {detail_path}")
    print(f"wrote {crosswalk_path}")
    for county_key, res in results["reproduction_by_county"].items():
        print(
            f"{county_key}: rows={res['rows']} exact_match_rate={res['exact_match_rate_final']:.4f} "
            f"mismatches={res['mismatch_count']}"
        )
    for set_name, res in results["priority_sets"].items():
        print(
            f"{set_name}: top20_disadvantaged={res['top20_disadvantaged_count']}/20 "
            f"county_share={res['county_wide_disadvantaged_share_crosswalked']:.4f}"
        )


if __name__ == "__main__":
    main()
