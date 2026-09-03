"""Check FEMA National Risk Index tract Ratings against the published Score->Rating recipe.

Reference: FEMA, "National Risk Index Technical Documentation," December 2025 - v1.20,
Section 3.2 "Values, Scores and Ratings," pp. 3-2 to 3-6.
https://www.fema.gov/sites/default/files/documents/fema_national-risk-index_technical-documentation.pdf

The documentation gives two different rules depending on the measure:

  * Social Vulnerability (SOVI) and Community Resilience (RESL) Ratings are fixed national-
    percentile quintiles of the published Score (p. 3-4): Very Low = 0th-20th percentile,
    Relatively Low = 20th-40th, Relatively Moderate = 40th-60th, Relatively High = 60th-80th,
    Very High = 80th-100th. Because the published Score already *is* the national percentile,
    this rule can be reproduced exactly from a county subset.

  * The composite Risk Index and Expected Annual Loss, and their per-hazard equivalents
    (e.g. Coastal Flooding, Inland Flooding), instead get their Rating from 5-cluster k-means
    clustering run nationally on a cube-root transform of the underlying dollar Value, not on
    the Score: "for Risk and Expected Annual Loss there are no specific numeric Values or
    Scores that determine the Rating" (p. 3-3). Clustering parameters given on p. 3-3 are
    n_clusters=5, max_iter=500, n_init=20, tol=1e-15, random_state=42 (scikit-learn). Because
    this clustering runs over every tract or county in the country, it cannot be reconstructed
    from a single county's rows. For these measures this script instead reports (a) whether
    Rating is monotone in Score within the county (any inversions would indicate the county
    subset is inconsistent with a monotone national clustering) and (b) the observed Score
    range per Rating category. A "No Rating" category is documented separately (p. 3-6,
    Table 2) as applying whenever Expected Annual Loss is zero for that hazard.

Data-vintage note: NRI v1.20.0 (December 2025) renamed "Riverine Flooding" to "Inland
Flooding" (IFLD) to reflect that the hazard model now covers both fluvial and pluvial
flooding. See FEMA, "National Risk Index Data Version and Update Documentation," December
2025, p. 17.
https://www.fema.gov/sites/default/files/documents/fema_national-risk-index_data-version-update-documentation.pdf
The input table has IFLD_RISKS/IFLD_RISKR and no RFLD_* columns, so IFLD is used wherever
"riverine flood" is referenced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT = (
    "/Users/mustafasameen/UF Dropbox/Mustafa Sameen/projects/oasis2026/runs/final/"
    "rank-flood-tract/workspace/nri.parquet"
)
DEFAULT_OUTPUT_DIR = (
    "/Users/mustafasameen/UF Dropbox/Mustafa Sameen/projects/oasis2026/runs/validation"
)

RATING_ORDER = [
    "Very Low",
    "Relatively Low",
    "Relatively Moderate",
    "Relatively High",
    "Very High",
]
RATING_ORDINAL = {name: i for i, name in enumerate(RATING_ORDER)}

# Quintile measures: Score already equals the published national percentile, so the
# documented quintile cut points (p. 3-4) can be applied directly.
QUINTILE_MEASURES = [
    ("SOVI_SCORE", "SOVI_RATNG", "social_vulnerability"),
    ("RESL_SCORE", "RESL_RATNG", "community_resilience"),
]

# K-means measures: Rating comes from national clustering on Value, not from Score, and
# cannot be recomputed from a county subset. Reported via monotonicity + score range instead.
KMEANS_MEASURES = [
    ("RISK_SCORE", "RISK_RATNG", "composite_risk_index"),
    ("EAL_SCORE", "EAL_RATNG", "composite_expected_annual_loss"),
    ("CFLD_RISKS", "CFLD_RISKR", "coastal_flood_risk"),
    ("IFLD_RISKS", "IFLD_RISKR", "inland_flood_risk (renamed from riverine flood, see docstring)"),
]


def quintile_rating(score: pd.Series) -> pd.Series:
    """Apply the published SOVI/RESL quintile rule to a national-percentile Score column."""
    bins = [-np.inf, 20, 40, 60, 80, np.inf]
    return pd.cut(score, bins=bins, labels=RATING_ORDER, right=False, ordered=True).astype(object)


def check_quintile_measure(df: pd.DataFrame, score_col: str, rating_col: str) -> dict:
    sub = df[[score_col, rating_col]].copy()
    predicted = quintile_rating(sub[score_col])
    published = sub[rating_col]
    comparable = published.notna() & predicted.notna()
    match = comparable & (predicted == published)
    mismatches = sub.loc[comparable & ~match].copy()
    mismatches["predicted_rating"] = predicted.loc[mismatches.index]
    return {
        "rule": "fixed national-percentile quintiles of the published Score (p. 3-4)",
        "score_col": score_col,
        "rating_col": rating_col,
        "rows_total": int(len(sub)),
        "rows_comparable": int(comparable.sum()),
        "rows_missing_score_or_rating": int((~comparable).sum()),
        "exact_match_rate": float(match.sum() / comparable.sum()) if comparable.sum() else None,
        "exact_matches": int(match.sum()),
        "mismatch_count": int((comparable & ~match).sum()),
        "mismatch_rows": mismatches[[score_col, rating_col, "predicted_rating"]].to_dict(
            orient="records"
        ),
    }


def check_kmeans_measure(df: pd.DataFrame, score_col: str, rating_col: str) -> dict:
    sub = df[[score_col, rating_col]].copy()
    is_ordinal = sub[rating_col].isin(RATING_ORDER)
    special_counts = (
        sub.loc[~is_ordinal, rating_col].value_counts(dropna=False).to_dict()
    )

    ordinal_sub = sub.loc[is_ordinal].copy()
    ordinal_sub["ordinal"] = ordinal_sub[rating_col].map(RATING_ORDINAL)
    ordinal_sub = ordinal_sub.sort_values(score_col, kind="mergesort").reset_index(drop=True)

    scores = ordinal_sub[score_col].to_numpy(dtype=float)
    ordinals = ordinal_sub["ordinal"].to_numpy(dtype=int)
    n = len(ordinal_sub)

    if n >= 2:
        iu, ju = np.triu_indices(n, k=1)
        si, sj = scores[iu], scores[ju]
        oi, oj = ordinals[iu], ordinals[ju]
        score_increases = sj > si
        comparable_pairs = int(score_increases.sum())
        inversions = int((score_increases & (oj < oi)).sum())
        ties_diff_rating = int(((sj == si) & (oj != oi)).sum())
    else:
        comparable_pairs = inversions = ties_diff_rating = 0

    score_range = (
        ordinal_sub.groupby(rating_col)[score_col]
        .agg(["count", "min", "max"])
        .reindex(RATING_ORDER)
        .dropna(how="all")
    )

    return {
        "rule": (
            "5-cluster k-means on a cube-root transform of the national dollar Value "
            "(p. 3-3); not reconstructible from a county subset"
        ),
        "score_col": score_col,
        "rating_col": rating_col,
        "reproducible_from_county_subset": False,
        "rows_total": int(len(sub)),
        "rows_with_ordinal_rating": int(is_ordinal.sum()),
        "special_category_counts": {str(k): int(v) for k, v in special_counts.items()},
        "monotonicity": {
            "comparable_pairs_with_strictly_higher_score": comparable_pairs,
            "inversions": inversions,
            "inversion_rate": (inversions / comparable_pairs) if comparable_pairs else None,
            "tied_score_different_rating_pairs": ties_diff_rating,
        },
        "observed_score_range_by_rating": {
            rating: {
                "count": int(row["count"]),
                "min_score": float(row["min"]),
                "max_score": float(row["max"]),
            }
            for rating, row in score_range.iterrows()
        },
    }


def build_detail_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["TRACTFIPS"]
    for score_col, rating_col, _ in QUINTILE_MEASURES + KMEANS_MEASURES:
        cols += [score_col, rating_col]
    return df[[c for c in cols if c in df.columns]].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to nri.parquet")
    parser.add_argument(
        "--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to write results into"
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.input)

    results: dict = {
        "source_documentation": {
            "title": "National Risk Index Technical Documentation",
            "version": "December 2025 - v1.20",
            "url": (
                "https://www.fema.gov/sites/default/files/documents/"
                "fema_national-risk-index_technical-documentation.pdf"
            ),
            "section": "3.2 Values, Scores and Ratings",
            "pages": "3-2 to 3-6",
            "data_version_doc": {
                "title": "National Risk Index Data Version and Update Documentation",
                "version": "December 2025",
                "url": (
                    "https://www.fema.gov/sites/default/files/documents/"
                    "fema_national-risk-index_data-version-update-documentation.pdf"
                ),
                "page": "17",
                "note": (
                    'v1.20.0 renamed "Riverine Flooding" to "Inland Flooding" (IFLD); '
                    "this table has no RFLD_* columns"
                ),
            },
        },
        "input_rows": int(len(df)),
        "quintile_rule_measures": {},
        "kmeans_rule_measures": {},
    }

    for score_col, rating_col, key in QUINTILE_MEASURES:
        results["quintile_rule_measures"][key] = check_quintile_measure(
            df, score_col, rating_col
        )

    for score_col, rating_col, key in KMEANS_MEASURES:
        results["kmeans_rule_measures"][key] = check_kmeans_measure(df, score_col, rating_col)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "nri_rating_recipe.json"
    json_path.write_text(json.dumps(results, indent=2))

    detail_path = output_dir / "nri_rating_recipe_detail.csv"
    build_detail_frame(df).to_csv(detail_path, index=False)

    print(f"wrote {json_path}")
    print(f"wrote {detail_path}")
    for key, res in results["quintile_rule_measures"].items():
        print(f"{key}: exact_match_rate={res['exact_match_rate']:.4f} rows={res['rows_comparable']}")
    for key, res in results["kmeans_rule_measures"].items():
        m = res["monotonicity"]
        print(
            f"{key}: not reproducible from subset; inversions={m['inversions']}"
            f"/{m['comparable_pairs_with_strictly_higher_score']}"
        )


if __name__ == "__main__":
    main()
