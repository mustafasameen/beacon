"""Check a completed run against its own manifest and outputs.

Independence is the point. A critic that shares the producing agent's context inherits its
mistakes, so the critic reads only the manifest and the run's own output objects, never
the reasoning that produced them, and reports what it finds as :class:`Finding` objects
rather than raising.

The failures worth catching all have the same shape: they produce a plausible number rather
than an error. Nothing below calls a model and nothing makes a network request; every check
is a deterministic function of what the run already recorded or produced.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from beacon.manifest import ChoiceKind, Manifest
from beacon.spatial.crs import GEOGRAPHIC_EPSG, MERCATOR_EPSG, describe_crs
from beacon.contracts import Analysis, Finding, Sensitivity, State

#: This stage's name, recorded on every finding it produces.
STAGE = "critic"

#: CDC's SVI, and several other federal sources, ship these in place of a value the source
#: could not compute. Read as an ordinary number, -999 is a legitimate-looking extreme value.
_SENTINELS = (-999, -9999, -99999)

#: Substrings that mark a column as documented, by its own name, to hold a share or a
#: percentile rather than an arbitrary count.
_SHARE_LIKE_KEYWORDS = ("pct", "percentile", "share", "proportion")

#: Sort key for :func:`run`'s output: blocking first, then warning, then note.
_SEVERITY_ORDER = {"blocking": 0, "warning": 1, "note": 2}


def run(
    manifest: Manifest,
    state: State | None = None,
    analysis: Analysis | None = None,
    sensitivity: Sensitivity | None = None,
) -> list[Finding]:
    """Check a completed run against its own manifest and outputs.

    Every argument but ``manifest`` is optional so this stage can run as soon as the
    manifest exists and check progressively more of the run as later stages complete. The
    returned findings are ordered most severe first (blocking, then warning, then note);
    within one severity, findings appear in the order their checks ran below.
    """
    findings: list[Finding] = []

    findings.extend(_check_required_sources(manifest))
    findings.extend(_check_cache(manifest))
    findings.extend(_check_choice_alternatives(manifest))
    findings.extend(_check_defaulted_choices(manifest))
    findings.extend(_check_fast_fetches(manifest))
    findings.extend(_check_retry_storms(manifest))

    if state is not None:
        findings.extend(_check_geographic_crs(state))
        findings.extend(_check_mercator_crs(state))
        findings.extend(_check_layer_crs_agreement(state))
        findings.extend(_check_row_counts(state))
        findings.extend(_check_sentinel_values(state))
        findings.extend(_check_implausible_ranges(state))

    if analysis is not None:
        findings.extend(_check_empty_robust_core(analysis))

    if sensitivity is not None:
        findings.extend(_check_effects_below_floor(sensitivity))
        findings.extend(_check_zero_floor(sensitivity))
        findings.extend(_check_convergence(sensitivity))
        findings.extend(_check_design_completeness(sensitivity))

    findings.sort(key=lambda finding: _SEVERITY_ORDER[finding.severity])
    return findings


# --------------------------------------------------------------------------------------
# Provenance checks: from the manifest alone
# --------------------------------------------------------------------------------------


def _check_required_sources(manifest: Manifest) -> list[Finding]:
    """Flag every required source that did not arrive.

    ``Manifest.require_complete`` already refuses to treat a run with a missing required
    source as whole. This check makes the same refusal visible on the finding list itself,
    before anything downstream reaches the point of calling that method.
    """
    # One finding per source, not per attempt. A source the agent tried four times is one
    # missing source with four errors behind it; reporting it four times reads as four
    # sources and makes a run look worse than its record says.
    by_source: dict[str, list] = {}
    for fetch in manifest.failures:
        by_source.setdefault(fetch.source, []).append(fetch)
    findings = []
    for source, attempts in by_source.items():
        last = attempts[-1]
        tries = f"{len(attempts)} failed fetch(es); " if len(attempts) > 1 else ""
        findings.append(
            Finding(
                severity="blocking",
                stage=STAGE,
                message=(
                    f"required source '{source}' did not arrive "
                    f"({tries}last error: {last.error or 'no error recorded'})"
                ),
                remedy=f"acquire '{source}' successfully, or mark it optional or recovered",
                code=f"required_source_missing:{source}",
            )
        )
    return findings


def _check_cache(manifest: Manifest) -> list[Finding]:
    """Warn when the run's successful fetches rest on cached rather than live data.

    A cached response can lag the source it stands in for. A result built on it is a
    different result from one built on a fresh fetch, even though the two look identical
    from the manifest's ``ok`` field alone.
    """
    cached = sorted(
        {fetch.source for fetch in manifest.fetches if fetch.ok and fetch.from_cache}
    )
    if not cached:
        return []
    return [
        Finding(
            severity="warning",
            stage=STAGE,
            message=f"result rests on cached data for: {', '.join(cached)}",
            remedy="re-run with the cache disabled, or confirm the cached copies are current",
            code="cached_data",
        )
    ]


def _check_choice_alternatives(manifest: Manifest) -> list[Finding]:
    """Flag any recorded choice with no alternatives.

    ``Choice.__post_init__`` already refuses to construct a choice this way, so one that
    reaches the critic with no alternatives was built by another route: direct field
    assignment, deserialisation, or a ``dataclasses.replace`` call. However it got here, its
    alternatives are what the sensitivity stage varies, so a choice with none is invisible
    to it.
    """
    findings = []
    for choice in manifest.choices:
        if choice.alternatives:
            continue
        findings.append(
            Finding(
                severity="blocking",
                stage=STAGE,
                message=f"choice '{choice.stage}.{choice.name}' has no recorded alternatives",
                remedy=(
                    f"record the alternatives considered for '{choice.name}', or remove "
                    "the choice if none were ever real"
                ),
                code=f"choice_without_alternatives:{choice.stage}.{choice.name}",
            )
        )
    return findings


def _check_defaulted_choices(manifest: Manifest) -> list[Finding]:
    """Surface every choice nothing actually settled.

    A default is silent by construction: the run proceeds normally and nothing about its
    output shows that a value was picked rather than decided. That silence is worse for a
    value-laden choice, since this system exists specifically to route those to a person
    rather than settle them by rule or measurement; a value default means that routing did
    not happen.
    """
    defaulted = manifest.defaulted
    value_defaults = [c for c in defaulted if c.kind is ChoiceKind.VALUE]
    other_defaults = [c for c in defaulted if c.kind is not ChoiceKind.VALUE]

    findings = []
    if other_defaults:
        names = ", ".join(f"{c.stage}.{c.name}" for c in other_defaults)
        findings.append(
            Finding(
                severity="note",
                stage=STAGE,
                message=f"choices settled by default: {names}",
                remedy="settle these by rule, measurement, or a person instead of a default",
                code="choices_defaulted",
            )
        )
    if value_defaults:
        names = ", ".join(f"{c.stage}.{c.name}" for c in value_defaults)
        findings.append(
            Finding(
                severity="warning",
                stage=STAGE,
                message=(
                    f"value-laden choices settled by default rather than a person: {names}"
                ),
                remedy=(
                    "route these to a person; a default must not stand in for a value "
                    "judgement"
                ),
                code="value_choices_defaulted",
            )
        )
    return findings


def _check_fast_fetches(manifest: Manifest) -> list[Finding]:
    """Flag a fetch that returned records suspiciously fast.

    A real network fetch that parses and returns a full record set essentially never
    completes in single-digit milliseconds. A fetch reporting exactly that combination is
    almost always a cache hit sitting in front of the real source that was never labelled as
    one, which leaves the manifest's own provenance record wrong about where the data came
    from.
    """
    findings = []
    for fetch in manifest.fetches:
        if not fetch.ok or fetch.seconds >= 0.010:
            continue
        if not fetch.n_records:
            continue
        findings.append(
            Finding(
                severity="note",
                stage=STAGE,
                message=(
                    f"'{fetch.source}' returned {fetch.n_records} record(s) in "
                    f"{fetch.seconds * 1000:.2f} ms, too fast for a real fetch"
                ),
                remedy=(
                    f"confirm whether '{fetch.source}' was served from an unlabelled cache "
                    "and set from_cache accordingly"
                ),
                code=f"implausibly_fast_fetch:{fetch.source}",
            )
        )
    return findings


def _check_retry_storms(manifest: Manifest) -> list[Finding]:
    """Flag a source that needed more than two attempts.

    How often a source had to be retried is itself a measurement of that endpoint's
    reliability. Collapsing it into a single boolean ``ok`` once the retries eventually
    succeed discards information that belongs in the paper.
    """
    # Aggregated per source, not per fetch. A paged layer makes many requests against one
    # endpoint, so a per-fetch finding repeats the same message once per page and buries the
    # findings that need attention. The count is what carries the information anyway.
    by_source: dict[str, list[int]] = {}
    for fetch in manifest.fetches:
        if fetch.attempts > 2:
            by_source.setdefault(fetch.source, []).append(fetch.attempts)
    return [
        Finding(
            severity="note",
            stage=STAGE,
            message=(
                f"'{source}' needed more than two attempts on {len(attempts)} request(s), "
                f"up to {max(attempts)}"
            ),
            remedy=f"report '{source}' endpoint flakiness in the write-up",
            code=f"retry_storm:{source}",
        )
        for source, attempts in sorted(by_source.items())
    ]


# --------------------------------------------------------------------------------------
# Spatial checks: when state is given
# --------------------------------------------------------------------------------------


def _describe(epsg: int) -> str:
    """Describe an EPSG code, falling back to the bare code if pyproj cannot parse it."""
    try:
        return describe_crs(epsg)
    except Exception:  # noqa: BLE001 - cosmetic only, must never break the critic
        return f"EPSG:{epsg}"


def _check_geographic_crs(state: State) -> list[Finding]:
    """Flag analysis units held in a geographic (degree-based) CRS.

    Area, length, distance and buffer are meaningless in a geographic CRS, since a degree of
    longitude is not a fixed distance. Computing them anyway does not raise; it returns a
    number, and every downstream figure built on it looks fine while being wrong.
    """
    if state.epsg is None or state.epsg not in GEOGRAPHIC_EPSG:
        return []
    return [
        Finding(
            severity="blocking",
            stage=STAGE,
            message=f"analysis units are in a geographic CRS ({_describe(state.epsg)})",
            remedy=(
                "reproject the state to a projected CRS (a local UTM zone or an "
                "equal-area system) before any area or distance is computed"
            ),
            code="geographic_crs",
        )
    ]


def _check_mercator_crs(state: State) -> list[Finding]:
    """Flag analysis units held in Web Mercator.

    Web Mercator is conformal, not equal-area: it preserves shape and inflates area by a
    factor that grows with latitude. An area computed in it is wrong but looks entirely
    reasonable, so it is rejected for area work rather than trusted.
    """
    if state.epsg is None or state.epsg not in MERCATOR_EPSG:
        return []
    return [
        Finding(
            severity="blocking",
            stage=STAGE,
            message=f"analysis units are in Web Mercator ({_describe(state.epsg)})",
            remedy="reproject to an equal-area CRS or a local UTM zone before computing area",
            code="mercator_crs",
        )
    ]


def _check_layer_crs_agreement(state: State) -> list[Finding]:
    """Flag any layer whose declared CRS does not match the state's.

    Layers are supposed to reach the state already reprojected into one shared CRS. A layer
    whose declared EPSG disagrees with the state's was never actually aligned, and combining
    mismatched frames does not raise: it silently produces geometry that does not spatially
    correspond to the units it is reported against.
    """
    if state.epsg is None:
        return []
    findings = []
    for layer in state.layers.values():
        if layer.epsg == state.epsg:
            continue
        findings.append(
            Finding(
                severity="blocking",
                stage=STAGE,
                message=(
                    f"layer '{layer.name}' is EPSG:{layer.epsg}, state is EPSG:{state.epsg}"
                ),
                remedy=f"reproject '{layer.name}' into the state's CRS before it is used",
                code=f"layer_crs_mismatch:{layer.name}",
            )
        )
    return findings


def _check_row_counts(state: State) -> list[Finding]:
    """Flag a vector layer whose row count does not match the analysis unit count.

    Every layer is supposed to be reduced onto the analysis units, one row per unit, before
    it reaches the state. A layer still at a different row count was never actually joined
    or aggregated onto those units, so anything read off it by position pairs the wrong row
    with the wrong unit without either side raising an error.
    """
    if state.units is None:
        return []
    unit_count = len(state.units)
    findings = []
    for layer in state.layers.values():
        if layer.kind != "vector":
            continue
        alignment = getattr(layer, "alignment", None)
        if alignment in ("lookup", "units-filtered"):
            # A lookup is read for its values by identifier, not joined by position, and a
            # unit layer the county explains was staged wider than the request and cut to
            # it in the analysis. Neither is a join that paired the wrong rows.
            continue
        row_count = len(layer.data)
        if row_count == unit_count:
            continue
        if alignment == "units" and row_count > unit_count:
            # The layer is at the result's own resolution -- it shares the result's
            # identifiers -- and carries rows the result does not. Those are units the
            # analysis left out, not rows it paired wrongly; what a reader needs is why.
            findings.append(
                Finding(
                    severity="warning",
                    stage=STAGE,
                    message=(
                        f"layer '{layer.name}' has {row_count} row(s) and the analysis "
                        f"delivered {unit_count} unit(s): {row_count - unit_count} unit(s) "
                        "the layer carries are not in the result"
                    ),
                    remedy=(
                        "say which units were left out and why (no data, sentinel values, "
                        "no geometry), or deliver them with an empty score"
                    ),
                    code=f"units_dropped:{layer.name}",
                )
            )
            continue
        # A unit layer wider than the result for a reason the record cannot supply is a
        # filter to read, not a lost unit; it is said so. A layer whose alignment nobody
        # established keeps the strict reading.
        unexplained_width = alignment == "units-wider"
        findings.append(
            Finding(
                severity="warning" if unexplained_width else "blocking",
                stage=STAGE,
                message=(
                    f"layer '{layer.name}' has {row_count} row(s), "
                    f"the analysis has {unit_count} unit(s)"
                    + ("; the analysis filtered it and the record does not say by what, so "
                       "check the filter" if unexplained_width else "")
                ),
                remedy=(
                    f"reduce '{layer.name}' onto the analysis units (zonal statistic, join, "
                    "or areal interpolation) before it enters the state"
                ),
                code=f"layer_row_count_mismatch:{layer.name}",
            )
        )
    return findings


def _is_numeric_column(series: Any) -> bool:
    """True for a plain numeric column; false for geometry, text, and boolean columns."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _geometry_column_names(units: Any) -> set[str]:
    """The active geometry column's name, if ``units`` is a GeoDataFrame; empty otherwise."""
    try:
        return {units.geometry.name}
    except Exception:  # noqa: BLE001 - units may be a plain DataFrame with no geometry
        return set()


def _check_sentinel_values(state: State) -> list[Finding]:
    """Scan the analysis units for CDC-style sentinel values left unhandled.

    CDC ships -999 in its Social Vulnerability Index for a tract it could not compute a
    value for. Left unmasked, -999 reads as a legitimate extreme value and pulls any mean,
    rank, or quantile computed over the column toward a number that was never a measurement.
    """
    findings: list[Finding] = []
    sentinel_list = ", ".join(str(s) for s in _SENTINELS)
    if state.units is not None:
        units = state.units
        geometry_columns = _geometry_column_names(units)
        for column in units.columns:
            if column in geometry_columns:
                continue
            series = units[column]
            if not _is_numeric_column(series):
                continue
            count = int(series.isin(_SENTINELS).sum())
            if not count:
                continue
            findings.append(
                Finding(
                    severity="blocking",
                    stage=STAGE,
                    message=f"column '{column}' has {count} sentinel value(s) ({sentinel_list})",
                    remedy=f"mask or drop the sentinel rows in '{column}' before it is aggregated",
                    code=f"sentinel_values:{column}",
                )
            )
    # A staged input carrying sentinels is not wrong in itself -- CDC ships them -- but it is
    # the thing the analysis has to mask, and a run that did not shows it downstream as a score
    # no index could produce. One finding per layer: the SVI table carries the same -999 rows
    # through ninety columns, and ninety findings say less than one that names the layer, the
    # rows and a few of the columns.
    for name, layer in (state.layers or {}).items():
        frame = getattr(layer, "data", None)
        columns = getattr(frame, "columns", None)
        if columns is None:
            continue
        geometry_columns = _geometry_column_names(frame)
        hit: dict[str, int] = {}
        for column in columns:
            if column in geometry_columns:
                continue
            try:
                series = frame[column]
                if not _is_numeric_column(series):
                    continue
                count = int(series.isin(_SENTINELS).sum())
            except Exception:  # noqa: BLE001 -- an unreadable column is not a finding
                continue
            if count:
                hit[str(column)] = count
        if not hit:
            continue
        worst = max(hit.values())
        shown = ", ".join(f"{col} ({n})" for col, n in list(hit.items())[:4])
        more = f" and {len(hit) - 4} more" if len(hit) > 4 else ""
        findings.append(
            Finding(
                severity="warning",
                stage=STAGE,
                message=(
                    f"staged layer '{name}' carries sentinel values ({sentinel_list}) in "
                    f"{len(hit)} column(s), up to {worst} row(s) each: {shown}{more}; the "
                    "analysis must mask them wherever these columns are read"
                ),
                remedy=f"mask the sentinel rows of '{name}' before any of its columns is read",
                code=f"sentinel_values:{name}",
            )
        )
    return findings


def _check_implausible_ranges(state: State) -> list[Finding]:
    """Flag a share- or percentile-named column holding values outside its plausible range.

    A column named for a share or a percentile is documented, by its own name, to live in
    [0, 1] or [0, 100]. A value outside both usually means a unit mismatch, most often a raw
    count surviving where a rate was expected, and the mismatched column still looks like
    ordinary data because nothing about a large number is invalid on its own.
    """
    if state.units is None:
        return []
    units = state.units
    geometry_columns = _geometry_column_names(units)
    findings = []
    for column in units.columns:
        if column in geometry_columns:
            continue
        name = str(column).lower()
        if not any(keyword in name for keyword in _SHARE_LIKE_KEYWORDS):
            continue
        series = units[column]
        if not _is_numeric_column(series):
            continue
        values = series.dropna()
        if values.empty:
            continue
        col_min, col_max = values.min(), values.max()
        if col_min >= 0 and col_max <= 100:
            continue
        findings.append(
            Finding(
                severity="warning",
                stage=STAGE,
                message=(
                    f"column '{column}' looks like a share or percentile but ranges "
                    f"[{col_min}, {col_max}], outside 0-1 and 0-100"
                ),
                remedy=(
                    f"check the units of '{column}'; it may need rescaling or a sentinel mask"
                ),
                code=f"implausible_range:{column}",
            )
        )
    return findings


# --------------------------------------------------------------------------------------
# Result checks: when analysis or sensitivity is given
# --------------------------------------------------------------------------------------


def _check_empty_robust_core(analysis: Analysis) -> list[Finding]:
    """Note when no unit survives every definition, without treating it as an error.

    An empty robust core is not a bug in whatever called this stage; it is the finding. It
    means the rankings disagree completely across every definition carried forward. Treating
    it as an error rather than a result would suppress that disagreement instead of reporting
    it.
    """
    if analysis.robust_core:
        return []
    return [
        Finding(
            severity="note",
            stage=STAGE,
            message="no unit is in the top-k of every definition; the robust core is empty",
            remedy=(
                "report the per-definition rankings alongside the empty core rather than "
                "treating this as an error"
            ),
            code="empty_robust_core",
        )
    ]


def _check_effects_below_floor(sensitivity: Sensitivity) -> list[Finding]:
    """Note when a reported effect does not clear the run's own noise floor.

    ``noise_floor`` is the movement produced by resampling the input data within its own
    published margin of error, with no analytic choice changed. An effect at or below that
    floor has not been distinguished from noise, so reporting it as a finding about which
    choices matter overstates what the measurement actually showed.
    """
    below = [
        e
        for e in sensitivity.effects
        if e.movement is not None and sensitivity.below_floor(e.movement)
    ]
    if not below:
        return []
    names = ", ".join(effect.choice for effect in below)
    return [
        Finding(
            severity="note",
            stage=STAGE,
            message=(
                f"effects at or below the noise floor ({sensitivity.noise_floor}): {names}"
            ),
            remedy=(
                "report these choices as not distinguishable from resampling noise, rather "
                "than as findings"
            ),
            code="effects_below_floor",
        )
    ]


def _check_zero_floor(sensitivity: Sensitivity) -> list[Finding]:
    """Warn when the noise floor is exactly zero.

    A floor of zero almost always means the resampling used to measure it did not run,
    rather than that the input data carries no uncertainty at all. Reading an unmeasured
    floor as a small one lets every nonzero effect look significant by comparison to a
    number that was never actually computed.
    """
    if sensitivity.noise_floor != 0:
        return []
    return [
        Finding(
            severity="warning",
            stage=STAGE,
            message="noise floor is exactly zero",
            remedy="confirm the resampling that measures the noise floor actually ran",
            code="zero_noise_floor",
        )
    ]


def _check_design_completeness(sensitivity: Sensitivity) -> list[Finding]:
    """Say when the decomposition ran on fewer universes than were enumerated.

    A warning and not a block, because the two failures are different. An unconverged
    decomposition should not be read at all. An incomplete one is a real measurement over a real
    subset -- it is the exactness that is lost, not the meaning -- and refusing the run would
    throw away the only evidence there is about a specification space some of whose corners the
    analysis cannot reach.

    The remedy is deliberately not "increase the sample size", which is what the convergence
    check says and what nothing here can act on. A configuration is missing because running it
    raised, and that is either an alternative the analysis genuinely cannot take or an analysis
    too brittle to take it. Both are worth knowing and neither is fixed by more draws.
    """
    if sensitivity.complete_design:
        return []
    return [
        Finding(
            severity="warning",
            stage=STAGE,
            message=(
                "variance decomposition ran on an incomplete design, so it is not marked converged "
                f"and the effect sizes are unbalanced estimates rather than exact: "
                f"{sensitivity.design_gap}"
            ),
            remedy=(
                "read the failed configurations: each is an alternative the analysis could not "
                "take. Either the alternative does not apply and should not have been recorded, "
                "or the analysis is brittle under it. The factors named above are the ones whose "
                "effects are least trustworthy"
            ),
            code="incomplete_design",
        )
    ]


def _check_convergence(sensitivity: Sensitivity) -> list[Finding]:
    """Block when the variance decomposition did not converge.

    An unconverged decomposition has not finished separating signal from sampling noise.
    Its effect sizes are not yet a measurement of which choices matter, and nothing
    downstream should be allowed to read them as one.
    """
    if sensitivity.converged:
        return []
    if not sensitivity.complete_design:
        # Not marked converged because configurations failed. That is reported by
        # :func:`_check_design_completeness` as a warning, with a remedy that fits; "increase
        # the sample size" would send someone looking for draws in a decomposition that
        # enumerates the whole product.
        return []
    return [
        Finding(
            severity="blocking",
            stage=STAGE,
            message="sensitivity analysis did not converge",
            remedy="increase the sample size or iterations until the decomposition converges",
            code="not_converged",
        )
    ]
