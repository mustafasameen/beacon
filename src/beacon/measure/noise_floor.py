"""Noise floor for the CDC/ATSDR Social Vulnerability Index, propagated from published margins.

The approach is not ours: Saba & Ash (2026, PLOS One 21(8):e0354333) embed ACS
sampling variability into the CDC SVI by Monte Carlo across eight states and report
that a third of tracts shift ranking category against the deterministic index. What is
done with it here is different -- the floor is used as the threshold deciding which
analytic choices an agent may settle alone -- but the measurement itself is theirs and
is cited rather than reinvented.

The CDC SVI service exposes the entire index pipeline for the tract-level overall layer: the
``E_`` estimates, their ``M_`` margins of error (27 matched pairs), the ``EP_`` percentages
computed from them, the sixteen ``EPL_`` percentile ranks computed from the percentages, the
``SPL_THEME1``..``SPL_THEME4`` and ``SPL_THEMES`` sums of those ranks, and the final ``RPL_THEMES``
percentile rank of the sum. Because every step is published, the index can be recomputed exactly
rather than approximated, which is what makes it possible to ask a sharper question than "is this
index noisy": how far does perturbing every input within its own published margin move the actual
priority set an operator would act on.

**The method.** Perturb each ``E_`` estimate inside its own margin (a 90% margin of error, so the
standard error is ``MOE / 1.645``), recompute ``EP_`` from it, convert each percentage to ``EPL_`` on
CDC's national scale, sum to ``SPL_THEMES``, rank the sum within the county, and rebuild the top-k
priority set from that ranking. No analytic choice changes between draws; only the input data moves.

The denominator comes from the published pair (``EP = 100 * E / D``, so ``D = 100 * E / EP``). A
published percentage of zero cannot recover a denominator that way, so for those tracts the
denominator is the total CDC computes the percentage over (population, households or housing units,
per the SVI 2022 documentation), which the file publishes as ``E_TOTPOP``, ``E_HH`` or ``E_HU``. A
variable whose total the file does not carry holds that tract's published percentage in every draw.
Either way the tract stays in the ranking: every tract with a valid published index can enter every
draw.

CDC's ``EPL_`` is a percentile rank against every US tract, so a perturbed percentage is converted
through the county's own published (``EP_``, ``EPL_``) pairs, interpolated between neighbouring
published values and held at the end values beyond them, after rounding to one decimal as CDC
publishes it. Ranking the perturbed percentages among the county's tracts instead would measure a
different index from the one the baseline priority set comes from, and would move the set even with
no noise at all. With every margin set to zero each draw reproduces the published sums, so the floor
is exactly zero. Rows are put in ``FIPS`` order before drawing, so a draw depends only on the seed
and the data, never on the order a service returned the rows in.

**The validity gate.** Two checks, both load-bearing, and both must pass before any floor is
reported. First, the recipe: ``sum(EPL_)`` must reproduce the published ``SPL_THEMES`` exactly, to
within floating-point tolerance. Second, the ordering: the county-relative rank of that sum must
order tracts identically to CDC's own published ``RPL_THEMES``. The second check is deliberately
run with Spearman rank correlation and not Pearson. Pearson was tried first and it failed a
reconstruction that the recipe check confirmed was otherwise exact, correlating at r = 0.969: CDC's
``RPL_THEMES`` ranks every tract against the entire United States, while a priority set is chosen
by ranking tracts against the other tracts in one county, so the two quantities are monotonically
related but not numerically equal. Pearson penalises that reshaping as if it were an error in the
recipe; Spearman, which only asks whether the ordering agrees, correctly reports a perfect
reconstruction. The failure was in the choice of comparison, not in the recipe, and the gate is
shaped the way it is because of that failure.

**The floor is a lower bound, not the floor.** Only the SVI vulnerability component publishes
margins of error for the estimates behind it. Expected annual loss is modelled from FEMA's National
Risk Index and ships no margin of error; the FEMA flood zones and the USGS elevation raster ship
none either. Every draw here holds those inputs fixed at their published or modelled value, so any
movement they would contribute under their own (unpublished) uncertainty is entirely absent from
this number. The true floor, if every input's uncertainty could be propagated, is at least this
large, never smaller. :func:`measure_floor` returns this as ``is_lower_bound`` and
``lower_bound_reason`` rather than leaving it implicit: a lower bound read as the whole answer
understates the true uncertainty.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import requests

from beacon.errors import BeaconError
from beacon.manifest import Fetch, Manifest
from beacon.sources.cdc_svi import SocialVulnerabilityIndex
from beacon.measure.sensitivity import jaccard_shift

#: Attempts _get makes before giving up. Chosen against this specific host, which the standalone
#: experiment that preceded this module found intermittently fails DNS resolution outright rather
#: than returning an HTTP error, so only a retry of the connection itself recovers it.
_MAX_ATTEMPTS = 5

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

#: The totals CDC divides by for these variables (SVI 2022 documentation, pp. 10-12: total
#: population, households or occupied housing units, and housing units), which the SVI file itself
#: publishes. Used only for a
#: tract whose published percentage is zero, where ``100 * E / EP`` cannot recover a denominator. On
#: the 2022 release each reproduces the published ``EP_`` to within 0.1 percentage points for every
#: US tract. The six remaining variables (POV150, UNEMP, NOHSDP, UNINSUR, DISABL, LIMENG) divide by
#: ACS universes the file does not carry.
_FILE_DENOMINATORS: dict[str, str] = {
    "AGE17": "E_TOTPOP",
    "AGE65": "E_TOTPOP",
    "GROUPQ": "E_TOTPOP",
    "MINRTY": "E_TOTPOP",
    "SNGPNT": "E_HH",
    "HBURD": "E_HH",
    "NOVEH": "E_HH",
    "CROWD": "E_HH",
    "MUNIT": "E_HU",
    "MOBILE": "E_HU",
}

_LOWER_BOUND_REASON = (
    "This floor only propagates the uncertainty published for the CDC SVI vulnerability "
    "component (27 matched E_/M_ pairs). Expected annual loss is modelled and ships no margin "
    "of error, and the FEMA flood zones and the USGS elevation raster ship none either, so none "
    "of their contribution to the priority set is reflected here. The true floor, if every "
    "input's uncertainty could be propagated, is at least this large, never smaller."
)


class ValidityGateError(BeaconError):
    """A reconstructed SVI frame did not reproduce the published index.

    The perturb-and-rerank recipe is only trustworthy once it has been shown to reproduce CDC's
    own published numbers on the unperturbed data: the theme sum exactly, and the county-relative
    ranking in the same order as the published national rank. A floor computed on a reconstruction
    that failed this check would let the routing gate act on a number nobody verified.
    """


def _percentile_rank(series: pd.Series) -> pd.Series:
    """CDC's ``EPL_`` fields are ascending percentile ranks that leave missing values missing.

    ``na_option="keep"`` matters as much as ``pct=True``: a tract with no estimate for a variable
    must stay out of that variable's ranking rather than silently taking on a rank as if it were
    the lowest value on record, which is what pandas' default ``na_option`` would do.
    """
    return series.rank(pct=True, na_option="keep")


def _national_scale(ep: pd.Series, epl: pd.Series) -> Callable[[np.ndarray], np.ndarray]:
    """Convert percentages to CDC's national ``EPL_`` scale using the county's own published pairs.

    CDC ranks each percentage against every US tract (``EPL_`` is the share of US tracts strictly
    below it), and every tract in the county publishes one point of that curve. Within the county's
    range the curve is interpolated linearly between neighbouring published percentages; beyond it
    the end value is held. Percentages are rounded to one decimal first and ranks to four, as CDC
    publishes them, so a published percentage maps back to exactly its published rank.
    """
    pairs = (
        pd.DataFrame({"ep": ep.to_numpy(dtype=float), "epl": epl.to_numpy(dtype=float)})
        .dropna()
        .drop_duplicates("ep")
        .sort_values("ep")
    )
    xs, ys = pairs["ep"].to_numpy(), pairs["epl"].to_numpy()

    def to_epl(values: np.ndarray) -> np.ndarray:
        x = np.round(np.asarray(values, dtype=float), 1)
        missing = np.isnan(x)
        return np.where(missing, np.nan, np.round(np.interp(np.where(missing, 0.0, x), xs, ys), 4))

    return to_epl


def _resampler_from_frame(
    df: pd.DataFrame,
    epl_cols: Sequence[str],
    var_names: Sequence[str],
    *,
    k: int,
    seed: int,
) -> tuple[Callable[[int], list[str]], dict[str, Any]]:
    """Build the perturb-and-rerank resampler from an already-fetched SVI frame.

    Kept separate from the network fetch in :func:`_fetch_svi_frame` so the validity gate and the
    resampling math can be driven from a synthetic frame in tests, which must never depend on a
    live request to reproduce.

    ``df`` must carry ``FIPS``, ``SPL_THEMES``, ``RPL_THEMES``, every column in ``epl_cols``, and
    whichever ``E_``/``M_``/``EP_`` columns exist for the variables named in ``var_names``; a
    variable missing any one of the three is held fixed at its published ``EPL_`` value in every
    draw rather than perturbed. ``E_TOTPOP``, ``E_HH`` and ``E_HU``, where present, supply the
    denominator for a tract whose published percentage is zero (see ``_FILE_DENOMINATORS``).

    Raises :class:`ValidityGateError` if the frame does not reproduce the published index, per
    the two-part gate described in this module's docstring.
    """
    df = df.sort_values("FIPS", kind="mergesort").reset_index(drop=True)
    fips = df["FIPS"]
    spl = df[list(epl_cols)].sum(axis=1, skipna=False)

    recipe_mask = df["SPL_THEMES"].notna() & spl.notna()
    recipe_err = (
        float(np.abs(spl[recipe_mask] - df.loc[recipe_mask, "SPL_THEMES"]).max())
        if recipe_mask.any()
        else float("nan")
    )

    order_mask = df["RPL_THEMES"].notna() & spl.notna()
    rho = (
        float(
            spl[order_mask].rank(pct=True).corr(df.loc[order_mask, "RPL_THEMES"], method="spearman")
        )
        if order_mask.any()
        else float("nan")
    )

    # Both halves fail closed on NaN, not only on an out-of-tolerance number: an empty mask means
    # nothing was actually compared, and a gate that silently passes when it checked nothing is
    # the same failure as a gate with the tolerance set too loose.
    recipe_ok = recipe_err <= _RECIPE_TOLERANCE
    order_ok = rho >= _ORDERING_MIN_SPEARMAN
    if not (recipe_ok and order_ok):
        raise ValidityGateError(
            "SVI reconstruction does not reproduce the published index: "
            f"sum(EPL_) vs SPL_THEMES max abs diff {recipe_err:.8f} "
            f"(must be <= {_RECIPE_TOLERANCE}); "
            f"county-relative rank vs published RPL_THEMES spearman {rho:.6f} "
            f"(must be >= {_ORDERING_MIN_SPEARMAN}). A floor computed on an unverified "
            "reconstruction is worse than no floor, because the routing gate would then act on "
            "a number nobody checked."
        )

    usable = [
        v
        for v in var_names
        if f"E_{v}" in df and f"M_{v}" in df and f"EP_{v}" in df and f"EPL_{v}" in df
        and (df[f"EP_{v}"].notna() & df[f"EPL_{v}"].notna()).any()
    ]

    denominators: dict[str, pd.Series] = {}
    published: dict[str, pd.Series] = {}
    estimates: dict[str, pd.Series] = {}
    std_errors: dict[str, pd.Series] = {}
    to_national: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    from_file = 0
    held = 0
    for v in usable:
        e, ep = df[f"E_{v}"], df[f"EP_{v}"]
        den = pd.Series(
            np.where((ep > 0) & (e > 0), 100.0 * e / ep.where(ep > 0), np.nan), index=df.index
        )
        total = _FILE_DENOMINATORS.get(v)
        if total is not None and total in df:
            use_total = den.isna() & (ep == 0) & e.notna() & (df[total] > 0)
            den = den.where(~use_total, df[total])
            from_file += int(use_total.sum())
        held += int((den.isna() & ep.notna()).sum())
        denominators[v] = den
        published[v] = ep
        estimates[v] = e
        std_errors[v] = (df[f"M_{v}"] / _MOE_TO_SE).fillna(0.0)
        to_national[v] = _national_scale(ep, df[f"EPL_{v}"])

    baseline_top_index = _percentile_rank(spl).nlargest(k).index
    baseline_top = [str(x) for x in fips.loc[baseline_top_index]]

    def resample(i: int) -> list[str]:
        """Redraw every usable estimate within its own margin and rebuild the top-k priority set.

        Each draw seeds its own generator from ``(seed, i)`` rather than consuming a single
        generator shared across draws, so a draw is a pure function of its index: safe to call
        out of order, more than once, or from more than one place, and reproducible from the seed
        alone rather than from the sequence of calls that happened to precede it.
        """
        rng = np.random.default_rng((seed, i))
        columns: dict[str, pd.Series] = {}
        for v in usable:
            e_star = np.maximum(estimates[v] + rng.normal(0.0, std_errors[v]), 0.0)
            # A tract with no usable denominator keeps its published percentage, so it stays ranked.
            ep_star = (100.0 * e_star / denominators[v]).where(denominators[v].notna(), published[v])
            columns[f"EPL_{v}"] = pd.Series(to_national[v](ep_star.to_numpy()), index=df.index)
        drawn = pd.DataFrame(columns, index=df.index)
        for c in epl_cols:
            if c not in drawn:
                drawn[c] = df[c]  # no published margin for this variable; held at its value
        summed = drawn[list(epl_cols)].sum(axis=1, skipna=False)
        top_index = _percentile_rank(summed).nlargest(k).index
        return [str(x) for x in fips.loc[top_index]]

    meta = {
        "baseline_top": baseline_top,
        "variables_perturbed": len(usable),
        "variables_total": len(var_names),
        "validity_gate": {"recipe_max_abs_diff": recipe_err, "ordering_spearman": rho},
        # Tract-variable pairs whose denominator came from the file's own totals, and pairs whose
        # published percentage is held because no denominator was available.
        "denominators_from_totals": from_file,
        "percentages_held": held,
    }
    return resample, meta


def _get(url: str, **kwargs: Any) -> tuple[requests.Response, int]:
    """GET with exponential backoff, returning the response and the attempt count it took.

    The CDC service this module talks to intermittently fails DNS resolution outright rather than
    answering with an HTTP error, so the only defence available is to retry the connection itself.
    The attempt count is returned so a caller can record it in the run manifest rather than only
    recording whether the call eventually succeeded.
    """
    last: requests.exceptions.RequestException | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return requests.get(url, **kwargs), attempt + 1
        except requests.exceptions.RequestException as exc:
            last = exc
            if attempt + 1 < _MAX_ATTEMPTS:
                time.sleep(2**attempt)
    assert last is not None
    raise last


def _record_fetch(
    manifest: Manifest | None,
    url: str,
    *,
    ok: bool,
    seconds: float,
    attempts: int,
    http_status: int | None = None,
    n_records: int | None = None,
    error: str | None = None,
) -> None:
    """Record one HTTP call against the CDC SVI service, if a manifest was given to record it in.

    Marked ``optional`` because delivery of a priority set does not depend on the
    noise floor being measurable: ``sensitivity.run`` already degrades to a floor of zero with an
    explanatory note when no resampler is available. The routing gate's threshold does depend on
    it, but that is a softer requirement than the ones :meth:`Manifest.require_complete` enforces.
    """
    if manifest is None:
        return
    manifest.record_fetch(
        Fetch(
            source=SocialVulnerabilityIndex.name,
            url=url,
            ok=ok,
            seconds=seconds,
            http_status=http_status,
            body_type="json",
            n_records=n_records,
            attempts=attempts,
            error=error,
            optional=True,
        )
    )


def _fetch_svi_frame(
    region_fips: str, *, manifest: Manifest | None = None
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Pull the tract-level SVI frame for one county from the CDC service.

    Two requests. The first discovers which ``EPL_``/``E_``/``M_``/``EP_`` fields this release of
    the layer actually publishes, because that set has changed across SVI releases and must not be
    hardcoded. The second is the query itself, scoped to one county with a ``STCNTY`` filter, which
    is the join key :class:`~beacon.sources.cdc_svi.SocialVulnerabilityIndex` documents as
    unambiguous (unlike ``COUNTY``, whose values carry a literal "County" suffix). Both requests go
    through :func:`_get`, which retries on this host's intermittent DNS failures.
    """
    service_url = SocialVulnerabilityIndex.service_url
    fields_url = f"{service_url}?f=json"
    query_url = f"{service_url}/query"

    t0 = time.perf_counter()
    try:
        fields_response, fields_attempts = _get(fields_url, timeout=60)
        fields_payload = fields_response.json()
    except requests.exceptions.RequestException as exc:
        _record_fetch(
            manifest,
            fields_url,
            ok=False,
            seconds=time.perf_counter() - t0,
            attempts=_MAX_ATTEMPTS,
            error=str(exc),
        )
        raise
    _record_fetch(
        manifest,
        fields_url,
        ok=True,
        seconds=time.perf_counter() - t0,
        http_status=fields_response.status_code,
        attempts=fields_attempts,
        n_records=len(fields_payload.get("fields", [])),
    )

    flds = [f["name"] for f in fields_payload["fields"]]
    epl_cols = sorted(f for f in flds if f.startswith("EPL_"))
    var_names = [c[4:] for c in epl_cols]
    need = ["FIPS", "RPL_THEMES", "SPL_THEMES", *epl_cols]
    need += [f"EP_{v}" for v in var_names if f"EP_{v}" in flds]
    need += [f"E_{v}" for v in var_names if f"E_{v}" in flds]
    need += [f"M_{v}" for v in var_names if f"M_{v}" in flds]
    need += [t for t in sorted(set(_FILE_DENOMINATORS.values())) if t in flds]

    t1 = time.perf_counter()
    try:
        query_response, query_attempts = _get(
            query_url,
            timeout=120,
            params={
                "f": "json",
                "where": f"STCNTY='{region_fips}'",
                "outFields": ",".join(need),
                "returnGeometry": "false",
            },
        )
        body = query_response.json()
    except requests.exceptions.RequestException as exc:
        _record_fetch(
            manifest,
            query_url,
            ok=False,
            seconds=time.perf_counter() - t1,
            attempts=_MAX_ATTEMPTS,
            error=str(exc),
        )
        raise

    df = pd.DataFrame([a["attributes"] for a in body["features"]]).replace(-999, np.nan)
    _record_fetch(
        manifest,
        query_url,
        ok=True,
        seconds=time.perf_counter() - t1,
        http_status=query_response.status_code,
        attempts=query_attempts,
        n_records=len(df),
    )
    return df, epl_cols, var_names


def _build_resampler_and_meta(
    region_fips: str, *, k: int, seed: int, manifest: Manifest | None
) -> tuple[Callable[[int], list[str]], dict[str, Any], "pd.DataFrame"]:
    """Fetch, validate, and build the resampler once; shared by the public entry points below.

    Also returns the fetched frame itself. The frame carries the published group population
    estimates (``E_TOTPOP``, ``E_MINRTY``, ...) beside the index columns, and a caller measuring
    who the priority set serves needs exactly those counts for exactly these tracts -- refetching
    them would be a second network dependency for data already in hand.
    """
    df, epl_cols, var_names = _fetch_svi_frame(region_fips, manifest=manifest)
    resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=k, seed=seed)
    if manifest is not None:
        gate = meta["validity_gate"]
        manifest.note(
            f"noise_floor: validity gate passed for {region_fips} "
            f"(recipe max abs diff {gate['recipe_max_abs_diff']:.8f}, "
            f"ordering spearman {gate['ordering_spearman']:.6f}); "
            f"{meta['variables_perturbed']}/{meta['variables_total']} variables perturbed"
        )
    return resample, meta, df


def build_resampler(
    region_fips: str, *, k: int = 20, seed: int = 0, manifest: Manifest | None = None
) -> Callable[[int], list[str]]:
    """Fetch and validate the SVI frame for one county once, returning a cheap per-draw resampler.

    The returned callable is exactly what ``sensitivity.run``'s ``resample`` parameter expects:
    given a draw index, it perturbs every ``E_`` estimate within its own published margin,
    recomputes the priority set, and returns the top-``k`` unit ids. Everything expensive (the
    two HTTP calls, the validity gate, recovering each variable's denominator) happens once here;
    each call to the returned function only draws noise, reranks, and slices, which is what makes
    running it a thousand times per county affordable.

    Raises :class:`ValidityGateError` if the fetched frame does not reproduce the published index.
    See this module's docstring for what the gate checks and why. Also see the module docstring
    for why any floor built from this resampler is a lower bound: only the SVI vulnerability
    component has published margins among the run's inputs.
    """
    resample, _meta, _df = _build_resampler_and_meta(region_fips, k=k, seed=seed, manifest=manifest)
    return resample


def _measure_from_resampler(
    baseline: Sequence[str], resample: Callable[[int], list[str]], *, draws: int
) -> dict[str, Any]:
    """Draw ``draws`` resampled priority sets and summarise how far they move from ``baseline``.

    Both the Jaccard-shift distribution and the raw count of places changed come out of the same
    draws, not two independent resamplings, so the two summaries describe the same thousand
    outcomes rather than two different Monte Carlo runs that happen to be reported side by side.
    """
    baseline_set = set(baseline)
    n_base = len(baseline_set)
    shifts = np.empty(draws, dtype=np.float64)
    changed = np.empty(draws, dtype=np.int64)
    for i in range(draws):
        drawn = set(resample(i))
        shifts[i] = jaccard_shift(baseline_set, drawn)
        changed[i] = n_base - len(baseline_set & drawn)

    return {
        "floor": float(np.mean(shifts)),
        "floor_statistic": "mean",
        "mean": float(shifts.mean()),
        "p50": float(np.quantile(shifts, 0.50)),
        "p90": float(np.quantile(shifts, 0.90)),
        "p95": float(np.quantile(shifts, 0.95)),
        "max": float(shifts.max()),
        "identical_share": float((shifts == 0).mean()),
        "places_changed": {
            "mean": float(changed.mean()),
            "median": float(np.median(changed)),
            "p90": float(np.quantile(changed, 0.90)),
            "p95": float(np.quantile(changed, 0.95)),
            "max": int(changed.max()),
        },
    }


def measure_floor(
    region_fips: str,
    *,
    k: int = 20,
    draws: int = 1000,
    seed: int = 0,
    manifest: Manifest | None = None,
) -> dict[str, Any]:
    """Measure the CDC SVI noise floor for one county's top-``k`` priority set.

    Fetches the tract-level SVI frame for ``region_fips``, verifies it against the two-part
    validity gate described in this module's docstring, then draws ``draws`` resamples and
    reports the distribution of how far each one's top-``k`` set moves from the unperturbed
    baseline, measured as the Jaccard shift :func:`beacon.measure.sensitivity.jaccard_shift`
    defines.

    The returned mapping carries the shift distribution (``floor``, the median shift and the
    default point estimate; ``mean``, ``p50``, ``p90``, ``p95``, ``max``; and ``identical_share``,
    the fraction of draws that reproduced the baseline exactly), plus a ``places_changed``
    sub-distribution over the raw count of swapped members; ``variables_perturbed`` and
    ``variables_total``, because that ratio is what makes the floor a lower bound on this
    component alone; the ``validity_gate`` diagnostics the reconstruction was checked against; and
    ``is_lower_bound`` (always ``True``) with a ``lower_bound_reason`` explaining why, since only
    the vulnerability component has published margins among the run's inputs: expected
    annual loss, the flood zones, and the elevation raster ship none.

    Raises :class:`ValidityGateError` if the fetched frame does not reproduce the published index;
    no floor is returned in that case, since an unverified reconstruction is not a trustworthy
    source for one.
    """
    result, _frame, _resample = measurement_for(
        region_fips, k=k, draws=draws, seed=seed, manifest=manifest
    )
    return result


def measurement_for(
    region_fips: str,
    *,
    k: int = 20,
    draws: int = 1000,
    seed: int = 0,
    manifest: Manifest | None = None,
) -> tuple[dict[str, Any], "pd.DataFrame", Callable[[int], list[str]]]:
    """:func:`measure_floor`, plus the frame and resampler the floor was measured with.

    For callers that go on to measure other quantities against the same draws -- who the
    resampled priority sets serve, for one -- so those measurements share this fetch and this
    validated reconstruction instead of building a second one that could silently differ.
    """
    resample, meta, frame = _build_resampler_and_meta(region_fips, k=k, seed=seed, manifest=manifest)
    distribution = _measure_from_resampler(meta["baseline_top"], resample, draws=draws)

    result: dict[str, Any] = {
        "region_fips": region_fips,
        "k": k,
        "draws": draws,
        "seed": seed,
        **distribution,
        "variables_perturbed": meta["variables_perturbed"],
        "variables_total": meta["variables_total"],
        "validity_gate": meta["validity_gate"],
        "is_lower_bound": True,
        "lower_bound_reason": _LOWER_BOUND_REASON,
    }

    if manifest is not None:
        manifest.note(
            f"noise_floor: {region_fips} floor {result['floor']:.3f} over {draws} draws at "
            f"k={k} ({meta['variables_perturbed']}/{meta['variables_total']} variables "
            "perturbed); lower bound only, see lower_bound_reason"
        )
    return result, frame, resample
