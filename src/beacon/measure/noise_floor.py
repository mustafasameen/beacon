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

**Other layers with margins** (:func:`perturb_estimates`). A staged layer that is not the SVI
layer but carries estimate and margin pairs, such as American Community Survey estimates with
their ``...M`` margins, is resampled in the same draw: each estimate from a normal distribution
with the standard error its 90% margin implies, clipped at zero (and a percentage at 100), with
negative publisher codes, missing values and missing margins left as published. Draws within one
layer are independent per estimate: the covariance between an estimate and its subtotals, such as
a count and the total it is part of, is not modelled, so the floor is an approximation. Every
staged layer with a usable margin moves in every draw (:func:`floor_from_layers`), and the floor
reports which; a layer whose margins are all missing, zero or a code has none
(:func:`usable_margin_count`) and is left out.

**The floor is a lower bound.** Only the layers it perturbs publish margins of error. Expected
annual loss is modelled from FEMA's National Risk Index and ships none; neither do the FEMA flood
zones or the USGS elevation raster. Every draw holds those inputs at their published or modelled
values, so the movement their own uncertainty would add is absent, and the true floor is at least
this large. A run whose delivered analysis reads no layer with published margins has no floor,
and says so.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from beacon.errors import BeaconError
from beacon.measure.sensitivity import jaccard_shift
from beacon.sources.census_acs import acs_margin_of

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
    result does not depend on the number of workers. This is :func:`floor_from_layers` with the
    SVI layer as the only layer.
    """
    return floor_from_layers(
        lambda layers: replay(layers["svi"]),
        {"svi": layer},
        delivered_top,
        svi="svi",
        draws=draws,
        seed=seed,
        workers=workers,
    )


#: One draw of one layer: its name, the frame to draw from and the draw index in, the drawn frame
#: out.
LayerDraw = Callable[[str, pd.DataFrame, int], pd.DataFrame]

#: A draw made in place of the published rule, which it is handed as its last argument.
Redraw = Callable[[str, pd.DataFrame, int, LayerDraw], pd.DataFrame]


def floor_from_layers(
    replay: Callable[[dict[str, pd.DataFrame]], Sequence[str] | None],
    layers: dict[str, pd.DataFrame],
    delivered_top: Sequence[str],
    *,
    svi: str | None = None,
    draws: int = 200,
    seed: int = 0,
    workers: int = 1,
    labels: Mapping[str, Mapping[str, str]] | None = None,
    redraw: Redraw | None = None,
) -> dict[str, Any]:
    """The noise floor with every staged layer that publishes margins resampled in each draw.

    ``layers`` maps a layer's name to its frame, and ``svi`` names the one that is the CDC SVI
    layer, if any: that one is drawn by :func:`perturb_svi_layer`, so its index chain follows, and
    every other is drawn by :func:`perturb_estimates`. ``replay`` is given every layer, drawn, and
    returns the delivered analysis's top-k set on them. ``labels`` optionally maps a layer's name
    to the labels of its columns, which :func:`perturb_estimates` uses to find percentages whose
    codes do not say so.

    The validity gate is the single-layer one, applied to each layer: the SVI layer must reproduce
    its published index, every layer's zero-margin draw must reproduce it exactly, and the replay
    on the published layers must reproduce the delivered answer. ``layers_perturbed`` names every
    layer that moved.

    ``redraw``, when given, makes every draw in place of the rule above, the validity gate's
    zero-margin draw included. It is called with a layer's name, the frame to draw from, the draw
    index and the rule above as a function of those three, so it can change what the rule is
    given or what it returns. Left out, each draw is the rule's own.
    """
    names = sorted(layers)
    gate = check_published_index(layers[svi]) if svi is not None else {}
    streams = {name: index for index, name in enumerate((n for n in names if n != svi), start=1)}

    def published(name: str, frame: pd.DataFrame, draw: int) -> pd.DataFrame:
        if name == svi:
            return perturb_svi_layer(frame, seed=seed, draw=draw)
        return perturb_estimates(
            frame, seed=seed, draw=draw, stream=streams[name], labels=(labels or {}).get(name)
        )

    def drawn(name: str, frame: pd.DataFrame, draw: int) -> pd.DataFrame:
        if redraw is None:
            return published(name, frame, draw)
        return redraw(name, frame, draw, published)

    exact = {
        name: _zero_margin_draw_is_exact(name == svi, layers[name], drawn, name) for name in names
    }
    baseline = replay(dict(layers))
    answer_exact = baseline is not None and set(baseline) == set(delivered_top)
    if not (all(exact.values()) and answer_exact):
        layer_exact = all(exact.values()) if len(names) > 1 else exact[names[0]]
        missed = ", ".join(n for n in names if not exact[n])
        failed = "" if layer_exact else f" (not reproduced: {missed})"
        raise ValidityGateError(
            "run floor not measured: a zero-margin draw must reproduce the published layer "
            f"(exact: {layer_exact}){failed} and the delivered answer (reproduced: {answer_exact})"
        )

    def one(i: int) -> list[str] | None:
        return replay({name: drawn(name, layers[name], i) for name in names})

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
        "layers_perturbed": names,
        "shifts": shifts.tolist(),
        "draw_top_k": tops,
        "is_lower_bound": True,
        "lower_bound_reason": _lower_bound_reason(names, svi),
    }


def _zero_margin_draw_is_exact(
    is_svi: bool, layer: pd.DataFrame, drawn: Callable[..., pd.DataFrame], name: str
) -> bool:
    """Whether this layer, with every margin set to zero, comes back from a draw unchanged."""
    zeroed = layer.copy()
    if is_svi:
        margins = [
            c for c in layer.columns
            if (c.startswith("M_") or c.startswith("MP_")) and f"E{c[1:]}" in layer
        ]
        for column in margins:
            unpublished = layer[column].to_numpy(dtype=float) == _MISSING
            zeroed[column] = np.where(unpublished, layer[column], 0)
    else:
        margins = [margin for _estimate, margin in estimate_margin_pairs(list(layer.columns))]
        for column in margins:
            numeric = pd.to_numeric(layer[column], errors="coerce")
            published = numeric.isna() | (numeric < 0)
            zero: Any = 0 if pd.api.types.is_numeric_dtype(layer[column]) else "0"
            zeroed[column] = layer[column].where(published, zero)
    values = [c for c in layer.columns if c not in margins]
    return drawn(name, zeroed, 0)[values].equals(layer[values])


def _lower_bound_reason(names: list[str], svi: str | None) -> str:
    if names == [svi]:
        return _LOWER_BOUND_REASON
    return (
        "This floor propagates only the margins of error published with the layers it perturbed: "
        f"{', '.join(names)}. Expected annual loss is modelled and ships no margin of error, and "
        "the FEMA flood zones and the USGS elevation raster ship none either, so none of their "
        "contribution to the answer is reflected here. The true floor, if every input's "
        "uncertainty could be propagated, is at least this large, never smaller."
    )


# --------------------------------------------------------------------------------------------
# Any other staged layer that publishes estimates with margins.
# --------------------------------------------------------------------------------------------


def margin_of(column: str) -> str | None:
    """The column holding an estimate column's margin, by the publisher's own naming.

    ACS codes pair ``B01003_001E`` with ``B01003_001M`` and a percentage ``DP05_0001PE`` with
    ``DP05_0001PM``; the SVI's naming pairs ``E_x`` with ``M_x`` and ``EP_x`` with ``MP_x``.
    """
    acs = acs_margin_of(column)
    if acs is not None:
        return acs
    if column.startswith("EP_"):
        return "MP_" + column[3:]
    if column.startswith("E_"):
        return "M_" + column[2:]
    return None


def estimate_margin_pairs(columns: Sequence[str]) -> list[tuple[str, str]]:
    """Every (estimate, margin) column pair present in ``columns``, in a fixed order."""
    present = set(columns)
    return sorted(
        (column, margin)
        for column in present
        if (margin := margin_of(column)) is not None and margin in present
    )


def _usable(estimate: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """Where a margin can move its estimate: a positive margin beside a valid estimate.

    A valid estimate is a number that is not negative. Publishers mark a value they could not
    estimate with a negative code (-666666666 in the ACS, -999 in the SVI), and mark a margin that
    does not apply the same way, so a negative on either side is a code, never a value.
    """
    return ~np.isnan(estimate) & (estimate >= 0) & ~np.isnan(margin) & (margin > 0)


def usable_margin_count(frame: pd.DataFrame) -> int:
    """How many margins in ``frame`` can move an estimate when the layer is resampled.

    Counts, over every (estimate, margin) column pair (:func:`estimate_margin_pairs`, which
    covers ACS codes and the SVI's ``E_``/``M_`` and ``EP_``/``MP_`` pairs alike), each row where
    the margin is a positive number beside a valid estimate. A margin that is missing, zero or a
    negative code counts for nothing, and neither does one beside a missing or negative
    estimate. A layer whose count is zero has nothing to resample.
    """
    total = 0
    for estimate, margin in estimate_margin_pairs(list(frame.columns)):
        e = pd.to_numeric(frame[estimate], errors="coerce").to_numpy(dtype=float)
        m = pd.to_numeric(frame[margin], errors="coerce").to_numpy(dtype=float)
        total += int(_usable(e, m).sum())
    return total


#: A column label that says its estimate is a percentage: the whole word, in any case.
_PERCENT_WORD = re.compile(r"\b(?:percent|percentage)\b", re.IGNORECASE)


def _is_percentage(code: str, labels: Mapping[str, str] | None) -> bool:
    """Whether an estimate column holds a percentage, by its code or by its label.

    The code says so with an ``EP_`` prefix (the SVI's naming) or a ``PE`` suffix (the ACS's).
    A label says so when it holds the whole word "percent" or "percentage" in any case.
    """
    if code.startswith("EP_") or code.endswith("PE"):
        return True
    label = labels.get(code) if labels is not None else None
    return isinstance(label, str) and _PERCENT_WORD.search(label) is not None


def perturb_estimates(
    layer: pd.DataFrame,
    *,
    seed: int,
    draw: int,
    stream: int = 0,
    labels: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """One resampled copy of a staged layer that publishes estimates with 90% margins.

    Each estimate is drawn from a normal distribution centred on it with standard error
    ``margin / 1.645``, and clipped at zero, a percentage also at 100. A percentage is an estimate
    whose code says so (an ``EP_`` prefix or a ``PE`` suffix) or, when ``labels`` maps column
    names to their descriptions, whose label holds the whole word "percent" or "percentage" in
    any case. A percentage whose code does not say so, with no label given, is clipped at zero
    only, so a wide margin can carry it past 100. An estimate is left exactly
    as published when it is missing, when it is negative (a publisher's code for a value it could
    not estimate, such as the ACS's -666666666), or when its margin is missing, negative (a code
    too, such as -555555555 for an estimate controlled to have no sampling error) or zero. So a
    draw with every margin at zero returns the layer exactly. Whole-number estimates stay whole
    numbers. Columns keep their type: an estimate the API delivered as text comes back as text,
    to the places it was written to. Rows are drawn in the order of their tract identifier, so a
    draw depends only on the seed, the draw index, the layer's stream and the data.

    Draws within one layer are independent per estimate. The covariance between an estimate and
    its subtotals, such as a count and the total it is part of, is not modelled, so a draw can
    move a count and its total in ways no real sample would, and the floor is an approximation.
    """
    out = layer.copy()
    order = _row_order(layer)
    rng = np.random.default_rng((seed, draw, stream))
    for estimate, margin in estimate_margin_pairs(list(layer.columns)):
        e = pd.to_numeric(layer[estimate], errors="coerce").to_numpy(dtype=float)
        m = pd.to_numeric(layer[margin], errors="coerce").to_numpy(dtype=float)
        drawable = _usable(e, m)
        sd = np.where(drawable, m / _MOE_TO_SE, 0.0)
        noise = np.zeros(len(layer))
        noise[order] = rng.normal(0.0, sd[order])
        drawn = np.maximum(np.where(drawable, e, 0.0) + noise, 0.0)
        if _is_percentage(estimate, labels):
            drawn = np.minimum(drawn, 100.0)
        valid = e[~np.isnan(e) & (e >= 0)]
        if valid.size and np.all(valid == np.round(valid)):
            drawn = np.round(drawn)
        out[estimate] = _written_like(layer[estimate], drawn, drawable)
    return out


def _row_order(layer: pd.DataFrame) -> np.ndarray:
    for key in ("GEOID", "GEO_ID", "FIPS"):
        if key in layer:
            return np.argsort(layer[key].astype(str).to_numpy(), kind="mergesort")
    if all(part in layer for part in ("state", "county", "tract")):
        joined = (
            layer["state"].astype(str) + layer["county"].astype(str) + layer["tract"].astype(str)
        )
        return np.argsort(joined.to_numpy(), kind="mergesort")
    return np.arange(len(layer))


def _written_like(original: pd.Series, drawn: np.ndarray, drawable: np.ndarray) -> pd.Series:
    """Drawn values where they were drawn and published ones elsewhere, in the column's type."""
    if not drawable.any():
        return original.copy()
    if pd.api.types.is_numeric_dtype(original) and not pd.api.types.is_bool_dtype(original):
        values = original.to_numpy(copy=True)
        if np.issubdtype(values.dtype, np.integer):
            values[drawable] = np.round(drawn[drawable]).astype(values.dtype)
        else:
            values = values.astype(float)
            values[drawable] = drawn[drawable]
        return pd.Series(values, index=original.index, name=original.name)
    texts = original.astype(object).to_numpy(copy=True)
    for i in np.flatnonzero(drawable):
        written = str(texts[i])
        places = len(written.partition(".")[2]) if "." in written else 0
        texts[i] = f"{drawn[i]:.{places}f}"
    return pd.Series(texts, index=original.index, name=original.name).astype(original.dtype)
