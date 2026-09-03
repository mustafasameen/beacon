"""Two defensible aggregations of identical inputs, and how far apart they put the same tracts.

Reference: Armaş, I. and Gavriş, A. (2013). "Social vulnerability assessment using spatial
multi-criteria analysis (SEVI model) and the Social Vulnerability Index (SoVI model): A case
study for Bucharest, Romania." Natural Hazards and Earth System Sciences 13(6), 1481-1499.
https://doi.org/10.5194/nhess-13-1481-2013

What that paper establishes, and what this reproduces
-----------------------------------------------------
Armaş and Gavriş build two social-vulnerability surfaces for the same city from the same
census indicators: an expert-weighted multi-criteria model (SEVI) and a principal-components
model in the SoVI tradition. The two agree weakly. The finding is not about Bucharest; it is
that the choice of aggregation, on identical inputs, moves which places are called most
vulnerable.

**This is an analogue, not a reproduction of their models.** Their expert weights and their
Bucharest data are not available here, so nothing below recomputes SEVI. What is reproduced is
the comparison itself, on data one of our runs fetched for itself: take one county's tracts,
build two defensible composites from the same variables, and report how far apart they are.
Any claim from this file is about our county and our two readings, and cites Armaş and Gavriş
only for the question being asked.

The two readings
----------------
**Published composite.** CDC/ATSDR's own overall SVI percentile, ``RPL_THEMES``, which the
agency builds by ranking tracts within each of four themes and summing those ranks. Equal
weight across indicators, and the reading a user of the published product gets.

**Component model.** Principal components of the same ``EP_`` indicator percentages,
standardised, components retained on the Kaiser criterion, each signed so that a higher score
means more vulnerable, then summed with weights proportional to variance explained. This is
the additive SoVI variant. Varimax rotation is not applied: it changes the loadings a person
would interpret and not the additive score's ranking, and leaving it out keeps the recipe
short enough to state in full here.

Usage: python3 scripts/validation/aggregation_disagreement.py RUN_DIR [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

#: The sentinel CDC uses for a tract it could not score.
MISSING = -999

#: Where a higher percentage means less vulnerable, so the component model can be signed. Every
#: other ``EP_`` indicator increases with vulnerability.
PROTECTIVE = ("EP_PCI",)

#: The share of tracts each reading calls most vulnerable, when a single cut is used for both.
#: Set near the flag rates the reference reports (13.6% and 12.9%) so the overlap is comparable.
CUT = 0.15


def _layer_path(run: Path, source: str) -> Path:
    """The staged file for a source, wherever the run now sits."""
    workspace = run / "workspace"
    index = json.loads((workspace / "layers.json").read_text())
    for spec in index.values():
        if spec.get("source") == source:
            recorded = Path(spec["path"])
            for candidate in (recorded, workspace / recorded, workspace / recorded.name):
                if candidate.exists():
                    return candidate
            return recorded
    raise FileNotFoundError(f"no staged layer from source {source!r} in {workspace}")


def published_composite(frame: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(frame["RPL_THEMES"], errors="coerce").replace(MISSING, np.nan)


def component_model(frame: pd.DataFrame, variables: list[str]) -> tuple[pd.Series, dict]:
    """A SoVI-style additive index over the same indicators, with its recipe reported."""
    raw = frame[variables].apply(pd.to_numeric, errors="coerce").replace(MISSING, np.nan)
    usable = raw.dropna()
    standardised = StandardScaler().fit_transform(usable.to_numpy())

    full = PCA().fit(standardised)
    keep = int((full.explained_variance_ >= 1.0).sum()) or 1
    pca = PCA(n_components=keep).fit(standardised)
    scores = pca.transform(standardised)

    # Sign each component so that "more vulnerable" is always the positive direction: compare
    # it against the sum of the indicators, protective ones reversed. Without this the sign of
    # a component is an artefact of the solver and the index would be arbitrary.
    direction = usable.copy()
    for column in direction.columns:
        if column in PROTECTIVE:
            direction[column] = -direction[column]
    reference = StandardScaler().fit_transform(direction.to_numpy()).sum(axis=1)
    signs = np.array([
        1.0 if np.corrcoef(scores[:, i], reference)[0, 1] >= 0 else -1.0 for i in range(keep)
    ])

    weights = pca.explained_variance_ratio_
    index = (scores * signs * weights).sum(axis=1)
    recipe = {
        "indicators": variables,
        "tracts_scored": int(len(usable)),
        "components_retained": keep,
        "retention_rule": "eigenvalue >= 1 (Kaiser)",
        "variance_explained_by_retained": float(weights.sum()),
        "component_signs": [float(s) for s in signs],
        "rotation": "none; see the module docstring",
    }
    return pd.Series(index, index=usable.index), recipe


def compare(run: Path) -> dict:
    frame = pd.read_parquet(_layer_path(run, "cdc_svi_tract"))
    variables = sorted(c for c in frame.columns if c.startswith("EP_"))
    if "RPL_THEMES" not in frame.columns or not variables:
        raise SystemExit(f"{run} has no CDC SVI layer with EP_ indicators and RPL_THEMES")

    published = published_composite(frame)
    component, recipe = component_model(frame, variables)

    both = pd.DataFrame({"published": published, "component": component}).dropna()
    n = len(both)
    pearson = pearsonr(both["published"], both["component"])
    spearman = spearmanr(both["published"], both["component"])

    k = max(1, round(n * CUT))
    top_published = set(both["published"].nlargest(k).index)
    top_component = set(both["component"].nlargest(k).index)
    overlap = top_published & top_component

    return {
        "reference": {
            "citation": "Armaş & Gavriş (2013), Natural Hazards and Earth System Sciences 13(6), "
                        "1481-1499, doi:10.5194/nhess-13-1481-2013",
            "what_it_reports": "two aggregations of identical inputs for one city, agreeing weakly",
            "this_is": "the same comparison on our own county, not a reproduction of their models",
        },
        "run_checked": str(run),
        "readings": {
            "published": "CDC/ATSDR SVI overall percentile (RPL_THEMES)",
            "component": "additive principal-components index over the same EP_ indicators",
        },
        "component_recipe": recipe,
        "tracts_compared": n,
        "correlation": {
            "pearson_r": round(float(pearson[0]), 4),
            "pearson_p": float(pearson[1]),
            "spearman_rho": round(float(spearman[0]), 4),
            "spearman_p": float(spearman[1]),
        },
        "most_vulnerable_set": {
            "cut": CUT,
            "tracts_each": k,
            "in_both": len(overlap),
            "share_of_the_set_shared": round(len(overlap) / k, 4),
            "jaccard": round(len(overlap) / len(top_published | top_component), 4),
            "flagged_by_published_only": k - len(overlap),
            "flagged_by_component_only": k - len(overlap),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, metavar="RUN_DIR")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    result = compare(args.run.resolve())
    out_dir = args.out or args.run.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "aggregation_disagreement.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
