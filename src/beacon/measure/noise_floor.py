"""A run's noise floor: how far its own delivered answer moves when its inputs are resampled within
their published margins of error.

The resampling adapts Saba & Ash (2026, PLOS One 21(8):e0354333), who embed ACS sampling
variability into the CDC SVI by Monte Carlo, drawing each published percentage from a normal
distribution centred on it. It differs from theirs in four ways: the spread is the standard error
the published 90% margin implies, where they widen the margin to a 99% interval; counts are drawn
as well as percentages; ranks move along the county's published national curve instead of being
recomputed over a regional file on every draw; and flags are updated. What is done with it differs
too: the floor is the threshold deciding which analytic choices an agent may settle alone.

**What is measured.** The delivered analysis is replayed, every recorded choice at its delivered
value, on resampled copies of the CDC SVI layer the run staged, and each replay's top-k set is
compared with the delivered one by the Jaccard shift that also measures a choice's movement. The
floor is the mean shift over the draws, reported with its Monte Carlo standard error. Floor and
movement are the same statistic on the same set, so the comparison asks one question: does varying
a choice move the answer further than the data's own sampling error does.

**One draw** (:func:`perturb_svi_layer`). Each published percentage ``EP_`` and each count ``E_``
is drawn within its own published 90% margin (standard error ``MOE / 1.645``). The index chain then
follows CDC's recipe on its national scale: a variable's ``EPL_`` moves by the change of the
national percentile curve between its published and its perturbed percentage, read from the
county's own published pairs; the ``SPL_`` theme sums move with their ranks; the ``RPL_`` ranks and
``F_`` flags follow. Every derived value moves by the change its recipe gives, so a draw with every
margin at zero returns the published layer exactly.

**The validity gate.** Before any draw the staged layer must reproduce the published index: the
sum of ``EPL_`` equals ``SPL_THEMES`` to within floating-point tolerance, and the county-relative
rank of that sum orders tracts as ``RPL_THEMES`` does. The ordering check uses Spearman rank
correlation rather than Pearson: ``RPL_THEMES`` ranks each tract against every US tract, so it
agrees with a county-relative rank in order but not in value. A zero-margin draw must then return
the published layer exactly and its replay the delivered answer. If any check fails no floor is
reported, since the replays would be measuring something other than the input data.

**The floor is a lower bound.** Only the SVI layer publishes margins of error. Expected annual loss
is modelled from FEMA's National Risk Index and ships none; neither do the FEMA flood zones or the
USGS elevation raster. Every draw holds those inputs at their published or modelled values, so the
movement their own uncertainty would add is absent, and the true floor is at least this large. A
run whose delivered analysis reads no layer with published margins has a floor of zero, reported as
exactly that.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from beacon.errors import BeaconError
from beacon.measure.sensitivity import jaccard_shift

#: ACS margins of error are published at 90% confidence; this converts a margin to a standard
#: error under the normal approximation the Census Bureau documents for its own MOE methodology.
_MOE_TO_SE = 1.645

#: The recipe check's tolerance. CDC's own published sums agree with a recomputation from EPL_ to
#: floating-point precision when the recipe is right, so this is deliberately tight rather than a
#: threshold tuned to let a slightly-wrong recipe through.
_RECIPE_TOLERANCE = 1e-6

#: The ordering check's threshold. Spearman correlation of 1.0 is exact rank agreement; this
#: leaves only floating-point slack, not room for a genuinely different ordering.
_ORDERING_MIN_SPEARMAN = 0.9999

_LOWER_BOUND_REASON = (
    "This floor propagates only the margins of error CDC publishes with the SVI layer. Expected "
    "annual loss is modelled and ships no margin of error, and the FEMA flood zones and the USGS "
    "elevation raster ship none either, so none of their contribution to the answer is reflected "
    "here. The true floor, if every input's uncertainty could be propagated, is at least this "
    "large, never smaller."
)


class ValidityGateError(BeaconError):
    """The staged SVI layer, or a replay on it, did not reproduce what was published or delivered.

    A floor is only trustworthy once the layer has been shown to reproduce CDC's own published
    index and a zero-margin replay has been shown to reproduce the delivered answer. A floor built
    on anything less would let the routing gate act on a number nobody verified.
    """


def _percentile_rank(series: pd.Series) -> pd.Series:
    """Ascending percentile ranks that leave missing values missing (``na_option="keep"``)."""
    return series.rank(pct=True, na_option="keep")


def check_published_index(layer: pd.DataFrame) -> dict[str, float]:
    """Verify the staged layer reproduces CDC's published index; raise if it does not.

    Two checks, both load-bearing: the sum of the ``EPL_`` columns reproduces ``SPL_THEMES``, and
    its county-relative rank orders tracts as ``RPL_THEMES`` does. Both fail closed when nothing
    could be compared. Returns the two diagnostics.
    """
    frame = layer.replace(-999, np.nan)
    epl_cols = sorted(c for c in frame.columns if c.startswith("EPL_"))
    if not epl_cols or "SPL_THEMES" not in frame or "RPL_THEMES" not in frame:
        raise ValidityGateError("the staged SVI layer does not carry EPL_, SPL_THEMES and RPL_THEMES")
    spl = frame[epl_cols].sum(axis=1, skipna=False)
    recipe_mask = frame["SPL_THEMES"].notna() & spl.notna()
    recipe_err = (
        float(np.abs(spl[recipe_mask] - frame.loc[recipe_mask, "SPL_THEMES"]).max())
        if recipe_mask.any() else float("nan")
    )
    order_mask = frame["RPL_THEMES"].notna() & spl.notna()
    rho = (
        float(spl[order_mask].rank(pct=True).corr(frame.loc[order_mask, "RPL_THEMES"], method="spearman"))
        if order_mask.any() else float("nan")
    )
    if not (recipe_err <= _RECIPE_TOLERANCE and rho >= _ORDERING_MIN_SPEARMAN):
        raise ValidityGateError(
            "the staged SVI layer does not reproduce the published index: "
            f"sum(EPL_) vs SPL_THEMES max abs diff {recipe_err:.8f} (must be <= {_RECIPE_TOLERANCE}); "
            f"county-relative rank vs RPL_THEMES spearman {rho:.6f} (must be >= {_ORDERING_MIN_SPEARMAN})"
        )
    return {"recipe_max_abs_diff": recipe_err, "ordering_spearman": rho}


# --------------------------------------------------------------------------------------------
# One draw of the staged SVI layer, and the floor from replays of the delivered analysis.
# --------------------------------------------------------------------------------------------

_THEMES: dict[int, tuple[str, ...]] = {
    1: ("POV150", "UNEMP", "HBURD", "NOHSDP", "UNINSUR"),
    2: ("AGE65", "AGE17", "DISABL", "SNGPNT", "LIMENG"),
    3: ("MINRTY",),
    4: ("MUNIT", "MOBILE", "CROWD", "NOVEH", "GROUPQ"),
}
#: CDC flags a variable whose percentile rank is at or above the 90th percentile.
_FLAG_AT = 0.9
#: How the SVI file marks a value it could not publish.
_MISSING = -999.0


def _published_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The county's published points of a monotone CDC curve (a percentage and its national rank,
    or a theme sum and its national rank), one point per distinct x."""
    ok = ~(np.isnan(x) | np.isnan(y))
    xs, first = np.unique(x[ok], return_index=True)
    return xs, y[ok][first]


def _along(curve: tuple[np.ndarray, np.ndarray], x: np.ndarray, decimals: int | None) -> np.ndarray:
    xs, ys = curve
    if len(xs) == 0:
        return np.zeros_like(x)
    points = np.round(x, decimals) if decimals is not None else x
    return np.round(np.interp(np.nan_to_num(points), xs, ys), 4)


def perturb_svi_layer(layer: pd.DataFrame, *, seed: int, draw: int) -> pd.DataFrame:
    """One resampled copy of a staged CDC SVI layer, every published margin applied once.

    Each published percentage ``EP_x`` with a margin ``MP_x`` is drawn from a normal distribution
    centred on it with the standard error its 90% margin implies (``MP_x / 1.645``) and clipped to
    [0, 100]; each count ``E_x`` with a margin ``M_x`` is drawn the same way and clipped at zero. The
    index chain then follows CDC's recipe on its national scale: a variable's ``EPL_`` moves by the
    change of the national percentile curve between its published and perturbed percentage (the
    curve read from the county's own published pairs, interpolated, held beyond its ends), the
    ``SPL_`` theme sums move with their ranks, and the ``RPL_`` ranks and ``F_`` flags follow. Every
    derived value moves by the change its recipe gives, so with every margin at zero the published
    layer comes back exactly. Missing values (-999) stay missing, and the rows are drawn in ``FIPS``
    order, so a draw depends only on the seed, the draw index and the data.
    """
    out = layer.copy()
    n = len(layer)
    order = np.argsort(layer["FIPS"].astype(str).to_numpy(), kind="mergesort")
    rng = np.random.default_rng((seed, draw))

    def value(column: str) -> np.ndarray:
        raw = layer[column].to_numpy(dtype=float)
        return np.where(raw == _MISSING, np.nan, raw)

    def noise(sd: np.ndarray) -> np.ndarray:
        drawn = np.empty(n)
        drawn[order] = rng.normal(0.0, sd[order])
        return drawn

    def put(column: str, new: np.ndarray, missing: np.ndarray) -> None:
        filled = np.where(missing, _MISSING, new)
        if np.issubdtype(layer[column].dtype, np.integer):
            filled = np.round(filled).astype(layer[column].dtype)
        out[column] = filled

    counts = sorted(c for c in layer.columns if c.startswith("E_") and f"M_{c[2:]}" in layer)
    for column in counts:
        e, m = value(column), value(f"M_{column[2:]}")
        sd = np.where(np.isnan(e) | np.isnan(m), 0.0, m / _MOE_TO_SE)
        put(column, np.maximum(np.round(np.nan_to_num(e) + noise(sd)), 0.0), np.isnan(e))

    perturbed: dict[str, np.ndarray] = {}
    for column in sorted(c for c in layer.columns if c.startswith("EP_") and f"MP_{c[3:]}" in layer):
        ep, mp = value(column), value(f"MP_{column[3:]}")
        sd = np.where(np.isnan(ep) | np.isnan(mp), 0.0, mp / _MOE_TO_SE)
        drawn = np.clip(np.nan_to_num(ep) + noise(sd), 0.0, 100.0)
        put(column, drawn, np.isnan(ep))
        perturbed[column[3:]] = np.where(np.isnan(ep), np.nan, drawn)

    ranks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for v in (v for theme in _THEMES.values() for v in theme):
        if f"EPL_{v}" not in layer:
            continue
        epl = value(f"EPL_{v}")
        if v in perturbed and f"EP_{v}" in layer:
            ep = value(f"EP_{v}")
            curve = _published_curve(ep, epl)
            delta = _along(curve, perturbed[v], 1) - _along(curve, ep, 1)
            moved = np.clip(np.round(epl + delta, 4), 0.0, 1.0)
            new = np.where(np.isnan(ep) | (delta == 0), epl, moved)
        else:
            new = epl
        put(f"EPL_{v}", new, np.isnan(epl))
        ranks[v] = (epl, new)
        if f"F_{v}" in layer:
            flag = value(f"F_{v}")
            shift = (new >= _FLAG_AT).astype(float) - (epl >= _FLAG_AT).astype(float)
            put(f"F_{v}", np.clip(flag + np.nan_to_num(shift), 0.0, 1.0), np.isnan(flag) | np.isnan(epl))

    def chain(members: Sequence[str], spl_col: str, rpl_col: str, flag_col: str) -> None:
        present = [v for v in members if v in ranks]
        if not present or spl_col not in layer:
            return
        before = np.sum([ranks[v][0] for v in present], axis=0)
        after = np.sum([ranks[v][1] for v in present], axis=0)
        spl = value(spl_col)
        new_spl = spl + np.nan_to_num(after - before)
        put(spl_col, new_spl, np.isnan(spl))
        if rpl_col in layer:
            rpl = value(rpl_col)
            curve = _published_curve(spl, rpl)
            delta = _along(curve, new_spl, None) - _along(curve, spl, None)
            moved = np.where(delta == 0, rpl, np.clip(np.round(rpl + delta, 4), 0.0, 1.0))
            put(rpl_col, moved, np.isnan(rpl) | np.isnan(spl))
        if flag_col in layer:
            flags = [f"F_{v}" for v in present if f"F_{v}" in layer]
            if flags:
                old_sum = np.sum([value(f) for f in flags], axis=0)
                new_sum = np.sum(
                    [np.where(out[f].to_numpy(dtype=float) == _MISSING, np.nan, out[f].to_numpy(dtype=float)) for f in flags],
                    axis=0,
                )
                total = value(flag_col)
                put(flag_col, total + np.nan_to_num(new_sum - old_sum), np.isnan(total))

    for number, members in _THEMES.items():
        chain(members, f"SPL_THEME{number}", f"RPL_THEME{number}", f"F_THEME{number}")
    chain([v for theme in _THEMES.values() for v in theme], "SPL_THEMES", "RPL_THEMES", "F_TOTAL")
    return out


def floor_from_replays(
    replay: Callable[[pd.DataFrame], Sequence[str] | None],
    layer: pd.DataFrame,
    delivered_top: Sequence[str],
    *,
    draws: int = 200,
    seed: int = 0,
    workers: int = 1,
) -> dict[str, Any]:
    """A run's own noise floor: how far its delivered answer moves when the SVI layer is resampled.

    ``replay`` re-runs the delivered analysis, every recorded choice at its delivered value, on the
    layer it is given, and returns the top-k unit ids it delivers (``None`` if it failed). The
    floor is the mean Jaccard shift of those sets from ``delivered_top`` over ``draws`` resampled
    layers, reported with its Monte Carlo standard error, and every draw's set is kept in
    ``draw_top_k`` so other measurements can use the same draws. The layer must pass
    :func:`check_published_index`, a zero-margin draw must reproduce it exactly, and its replay
    must reproduce the delivered answer; otherwise :class:`ValidityGateError` is raised.

    With ``workers`` above one the draws are replayed that many at a time; ``replay`` must then be
    safe to call from several threads at once. Each draw is a pure function of its index, so the
    result does not depend on the number of workers.
    """
    gate = check_published_index(layer)
    zeroed = layer.copy()
    for column in layer.columns:
        if (column.startswith("M_") or column.startswith("MP_")) and f"E{column[1:]}" in layer:
            zeroed[column] = np.where(layer[column].to_numpy(dtype=float) == _MISSING, layer[column], 0)
    reproduced = perturb_svi_layer(zeroed, seed=seed, draw=0)
    value_columns = [c for c in layer.columns if not (c.startswith("M_") or c.startswith("MP_"))]
    layer_exact = reproduced[value_columns].equals(layer[value_columns])
    baseline = replay(layer)
    answer_exact = baseline is not None and set(baseline) == set(delivered_top)
    if not (layer_exact and answer_exact):
        raise ValidityGateError(
            "run floor not measured: a zero-margin draw must reproduce the published layer "
            f"(exact: {layer_exact}) and the delivered answer (reproduced: {answer_exact})"
        )

    def one(i: int) -> list[str] | None:
        return replay(perturb_svi_layer(layer, seed=seed, draw=i))

    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            answers = list(pool.map(one, range(draws)))
    else:
        answers = [one(i) for i in range(draws)]

    target = set(delivered_top)
    shifts = np.empty(draws, dtype=np.float64)
    tops: list[list[str]] = []
    failures = 0
    for i, top in enumerate(answers):
        if top is None:
            failures += 1
            top = []
        tops.append([str(u) for u in top])
        shifts[i] = jaccard_shift(target, set(top))
    return {
        "floor": float(shifts.mean()),
        "floor_statistic": "mean",
        "standard_error": float(shifts.std(ddof=1) / np.sqrt(draws)) if draws > 1 else float("nan"),
        "p50": float(np.quantile(shifts, 0.50)),
        "p90": float(np.quantile(shifts, 0.90)),
        "max": float(shifts.max()),
        "identical_share": float((shifts == 0).mean()),
        "draws": draws,
        "seed": seed,
        "replay_failures": failures,
        "validity_gate": gate,
        "shifts": shifts.tolist(),
        "draw_top_k": tops,
        "is_lower_bound": True,
        "lower_bound_reason": _LOWER_BOUND_REASON,
    }
