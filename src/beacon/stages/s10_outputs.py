"""Stage 10 · OUTPUTS - Deliver the priority set: one map per definition, plus what survives
all of them.

The deliverable is not a single ranked map. It is a map under each definition, the robust core
common to all of them, the trade-off between competing priorities where one exists, and a plain
statement of which choices the run settled and which it put to a person.

A single map implies a confidence the analysis does not have.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from beacon.analysis.tradeoff import stability, weight_sweep  # noqa: E402
from beacon.stages.contracts import (  # noqa: E402
    PrioritySet,
    Ranking,
    Sensitivity,
    State,
)

__all__ = ["run"]

#: Figures are saved at this size (inches) so they read at single-column width, and at this
#: resolution so they hold up in print, per the house figure standard for this stage.
_FIGSIZE = (3.3, 3.1)
_DPI = 300

#: GeoJSON is specified over WGS84 (RFC 7946); everything written under that extension is
#: reprojected into it regardless of the CRS the analysis itself ran in.
_GEOJSON_EPSG = 4326

_ROUTE_LABELS = (("settle", "Settled"), ("span", "Spanned"), ("ask", "Escalated"))
_SEVERITY_ORDER = {"blocking": 0, "warning": 1, "note": 2}


# --------------------------------------------------------------------------------------
# unit identity and geometry join
# --------------------------------------------------------------------------------------


def _id_column(units: Any) -> str | None:
    """The column that carries the unit identifier used elsewhere in the pipeline, if any.

    ``GEOID`` is the convention the rest of this codebase uses for the tract identifier
    (``s05_state.py`` merges layers on it, ``s06_analyze.py`` keys its rankings on it). When
    it is missing, the caller falls back to the GeoDataFrame's own index, which is the same
    fallback ``s06_analyze._unit_ids`` uses, so a :class:`~beacon.stages.contracts.State`
    built either way still produces a correct join here.
    """
    columns = getattr(units, "columns", None)
    if columns is not None and "GEOID" in columns:
        return "GEOID"
    return None


def _with_unit_id(units: Any) -> Any:
    """A copy of ``units`` with a ``unit_id`` string column added, computed as in `_id_column`."""
    working = units.copy()
    column = _id_column(units)
    if column is not None:
        working["unit_id"] = working[column].astype(str)
    else:
        working["unit_id"] = working.index.astype(str)
    return working


def _select(units: Any, ids: list[str], scores: dict[str, float] | None) -> Any:
    """The rows of ``units`` named in ``ids``, in that order, with a ``score`` column if given.

    An empty ``ids`` returns an empty frame with the same columns rather than raising: an
    empty selection is a legitimate result (the robust core is allowed to be empty) and must
    still produce a writable file, not an error.
    """
    working = _with_unit_id(units)
    wanted = set(ids)
    subset = working[working["unit_id"].isin(wanted)].copy()
    if scores is not None:
        subset["score"] = subset["unit_id"].map(scores)
    order = {unit_id: position for position, unit_id in enumerate(ids)}
    subset["_rank"] = subset["unit_id"].map(order)
    subset = subset.sort_values("_rank").drop(columns=["_rank"])
    return subset.reset_index(drop=True)


def _ensure_crs(gdf: Any, epsg: int | None) -> Any:
    """Stamp ``epsg`` onto ``gdf`` if it carries no CRS of its own yet."""
    if getattr(gdf, "crs", None) is None and epsg is not None:
        gdf = gdf.set_crs(epsg)
    return gdf


def _to_geojson_crs(gdf: Any, epsg: int | None) -> Any:
    """``gdf`` reprojected to WGS84 for GeoJSON, which the format requires regardless of the
    CRS the analysis ran in."""
    gdf = _ensure_crs(gdf, epsg)
    if gdf.crs is not None and gdf.crs.to_epsg() != _GEOJSON_EPSG:
        gdf = gdf.to_crs(_GEOJSON_EPSG)
    return gdf


def _slugify(name: str) -> str:
    """A filesystem- and GeoPackage-layer-safe name derived from a definition's free-text name."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "definition"


# --------------------------------------------------------------------------------------
# spatial writers
# --------------------------------------------------------------------------------------


def _write_geojson(gdf: Any, path: Path, epsg: int | None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _to_geojson_crs(gdf, epsg).to_file(path, driver="GeoJSON")
    return path


def _write_geopackage(
    layers: dict[str, Any], path: Path, epsg: int | None
) -> tuple[Path | None, str | None]:
    """One GeoPackage with one layer per name in ``layers``.

    Returns the path written, or ``None`` alongside a plain-text explanation when the GPKG
    driver is not available in this environment. The caller's job is to put that explanation
    in the report, not to fail the run over an optional output: the per-definition GeoJSON
    files already carry the same information in a format every environment can write.
    """
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for name, gdf in layers.items():
            _ensure_crs(gdf, epsg).to_file(path, layer=name, driver="GPKG")
    except Exception as exc:  # the local GDAL build may lack GPKG support; see docstring above
        if path.exists():
            path.unlink()
        return None, f"{type(exc).__name__}: {exc}"
    return path, None


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------


def _wrap(text: str, width: int = 56) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def _finish_figure(fig: Any, path: Path, caption: str) -> None:
    """Lay a wrapped caption under the axes and save at the house figure standard.

    The caption is written into the image itself, not only into the report text, so the
    figure still reads correctly if it is ever pulled out of the report and shown alone. The
    bottom margin is sized to the caption's actual line count rather than a fixed constant, so
    a short caption does not leave the axes floating over a wide band of empty space and a
    long one is not clipped.
    """
    wrapped = _wrap(caption)
    n_lines = wrapped.count("\n") + 1
    fig_height_in = fig.get_size_inches()[1]
    # Two things share the reserved band below the axes: the x-axis label and its tick
    # labels (which, rotated 35 degrees on the effects figure, need more room than a plain
    # horizontal label), and the caption text below them. Both are sized in inches and then
    # expressed as a fraction of the figure height, rather than sizing the whole band from
    # the caption alone, which previously starved the axis labels of room for a short caption.
    axis_furniture_in = 0.62
    caption_in = n_lines * 0.115 + 0.06
    bottom = min(0.58, (axis_furniture_in + caption_in) / fig_height_in)
    fig.subplots_adjust(bottom=bottom, top=0.90, left=0.22, right=0.96)
    fig.text(0.02, 0.02, wrapped, fontsize=5.3, va="bottom", ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)


def _tradeoff_inputs(
    rankings: list[Ranking],
) -> tuple[dict[str, dict[str, float]], dict[str, str], int, str, str] | None:
    """The candidates, objectives, and budget a weight sweep needs, read off the first two
    definitions that were ranked.

    Returns ``None`` when fewer than two definitions were ranked, or when the two that were
    share no unit: a trade-off between one objective, or between two objectives with nothing
    in common to compare, is not a trade-off :func:`~beacon.analysis.tradeoff.weight_sweep`
    can trace, and the caller reports that plainly rather than drawing an empty curve.
    """
    if len(rankings) < 2:
        return None
    first, second = rankings[0], rankings[1]
    shared = sorted(set(first.scores) & set(second.scores))
    if not shared:
        return None
    candidates = {
        unit: {first.definition: first.scores[unit], second.definition: second.scores[unit]}
        for unit in shared
    }
    objectives = {first.definition: "max", second.definition: "max"}
    budget_k = len(first.top_k) or len(second.top_k) or 1
    budget_k = max(1, min(budget_k, len(candidates)))
    return candidates, objectives, budget_k, first.definition, second.definition


def _plot_tradeoff(rankings: list[Ranking], path: Path) -> tuple[Path | None, str]:
    """The achieved value on each of the first two objectives across a weight sweep between
    them, with any switch points marked.

    When the sweep finds no switch point, because the two definitions never disagree on the
    selected set within the sweep's resolution, no marker is drawn: manufacturing one where
    none exists would misreport an aligned pair of objectives as a contested one.
    """
    inputs = _tradeoff_inputs(rankings)
    if inputs is None:
        reason = (
            "Trade-off figure skipped: fewer than two ranked definitions share a unit in "
            "common, so there is no pair of objectives for a weight sweep to trace."
        )
        return None, reason
    candidates, objectives, budget_k, name_a, name_b = inputs
    sweep = weight_sweep(candidates, objectives, budget_k=budget_k, steps=21)
    stab = stability(sweep)

    weights = [point.weight for point in sweep]
    achieved_a = [point.achieved[name_a] for point in sweep]
    achieved_b = [point.achieved[name_b] for point in sweep]

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.plot(weights, achieved_a, color="#1b6ca8", linewidth=1.5, label=name_a)
    ax.plot(weights, achieved_b, color="#c2542a", linewidth=1.5, label=name_b)
    for switch in stab["switch_points"]:
        ax.axvline(switch["to_weight"], color="#888888", linewidth=0.8, linestyle="--")
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(f"weight on {name_a} (0 to 1; remainder on {name_b})", fontsize=6.5)
    ax.set_ylabel(f"achieved score (sum over top {budget_k})", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="best")

    n_switch = len(stab["switch_points"])
    if n_switch == 0:
        caption = (
            f"No switch point across the sweep: {name_a} and {name_b} select the same "
            f"top-{budget_k} at every weight tried from 0 to 1. Within this sweep's "
            f"resolution these two objectives are aligned, not contested."
        )
    else:
        at = ", ".join(f"{point['to_weight']:.2f}" for point in stab["switch_points"])
        caption = (
            f"Achieved value on {name_a} and {name_b} as the weight between them sweeps "
            f"from 0 to 1. {n_switch} switch point(s) (dashed) at weight(s) {at}, where the "
            f"selected top-{budget_k} actually changed."
        )
    _finish_figure(fig, path, caption)
    return path, caption


def _plot_effects(sensitivity: Sensitivity, path: Path) -> tuple[Path, str]:
    """One bar pair per recorded choice, first-order against total effect, with the measured
    noise floor drawn as a horizontal line."""
    effects = sensitivity.effects
    names = [effect.choice for effect in effects]
    first_order = [effect.first_order for effect in effects]
    total = [effect.total_effect for effect in effects]
    positions = list(range(len(names)))
    width = 0.36

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.bar(
        [p - width / 2 for p in positions], first_order, width,
        label="first-order", color="#1b6ca8",
    )
    ax.bar(
        [p + width / 2 for p in positions], total, width,
        label="total effect", color="#c2542a",
    )
    ax.axhline(sensitivity.noise_floor, color="#333333", linewidth=1.0, linestyle="--")
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(positions)
    ax.set_xticklabels(names, fontsize=6, rotation=35, ha="right")
    ax.set_ylabel("share of variation explained (0 to 1)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="best")

    above = sensitivity.above_floor()
    caption = (
        f"First-order and total-effect share of variation for each recorded choice, against "
        f"the measured noise floor of {sensitivity.noise_floor:.4f} (dashed). "
        f"{len(above)} of {len(effects)} choice(s) cleared the floor on total effect; "
        f"everything below it has not been shown to exceed this run's own resampling noise."
    )
    _finish_figure(fig, path, caption)
    return path, caption


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------


def _sensitivity_block(sensitivity: Sensitivity | None) -> dict[str, Any]:
    """The report's account of the noise floor, honest about the two ways it can be missing.

    A floor that is exactly zero is treated the same as a floor that was never measured: real
    resampling noise essentially never comes out at exactly zero, so a reported zero is far
    more likely to mean the measurement did not run than that the run has no noise at all.
    Reporting it as a small real floor would let every recorded effect look like it cleared
    the bar for free.
    """
    if sensitivity is None:
        return {
            "measured": False,
            "noise_floor": None,
            "converged": None,
            "note": (
                "No sensitivity analysis was attached to this run; the noise floor was not "
                "measured."
            ),
            "above_floor": [],
            "at_or_below_floor": [],
        }

    effects = [
        {"choice": e.choice, "first_order": e.first_order, "total_effect": e.total_effect}
        for e in sensitivity.effects
    ]

    if sensitivity.noise_floor == 0.0:
        return {
            "measured": False,
            "noise_floor": 0.0,
            "converged": sensitivity.converged,
            "note": (
                "The recorded noise floor is exactly zero. This report treats that as not "
                "measured rather than as a genuinely zero floor, since resampling noise on "
                "real data essentially never comes out at exactly zero; no effect below is "
                "reported as having cleared it on that basis."
            ),
            "above_floor": [],
            "at_or_below_floor": effects,
        }

    above_names = {e.choice for e in sensitivity.above_floor()}
    convergence_note = (
        "" if sensitivity.converged
        else " The variance decomposition did not converge; treat these numbers as provisional."
    )
    return {
        "measured": True,
        "noise_floor": sensitivity.noise_floor,
        "converged": sensitivity.converged,
        "note": f"Measured noise floor: {sensitivity.noise_floor:.4f}.{convergence_note}",
        "above_floor": [e for e in effects if e["choice"] in above_names],
        "at_or_below_floor": [e for e in effects if e["choice"] not in above_names],
    }


def _build_report_data(
    priority_set: PrioritySet,
    *,
    artifacts: dict[str, Path],
    gpkg_error: str | None,
    join_notes: list[str],
    tradeoff_caption: str,
    effects_caption: str,
) -> dict[str, Any]:
    request = priority_set.request
    frame = priority_set.frame
    analysis = priority_set.analysis
    manifest = priority_set.manifest

    decisions_by_route: dict[str, list[dict[str, str]]] = {route: [] for route, _ in _ROUTE_LABELS}
    for decision in priority_set.decisions:
        decisions_by_route.setdefault(decision.route, []).append(
            {"choice": decision.choice, "basis": decision.basis}
        )

    if manifest is None:
        defaulted: list[dict[str, Any]] | None = None
        manifest_status: str | None = None
        fetches: list[dict[str, Any]] | None = None
    else:
        defaulted = [
            {"stage": c.stage, "name": c.name, "taken": c.taken, "rationale": c.rationale}
            for c in manifest.defaulted
        ]
        manifest_status = manifest.status
        fetches = [
            {
                "source": f.source,
                "ok": f.ok,
                "from_cache": f.from_cache,
                "recovered": f.recovered,
                "error": f.error,
            }
            for f in manifest.fetches
        ]

    findings_sorted = sorted(
        priority_set.findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 99)
    )

    robust_core = analysis.robust_core
    if robust_core:
        robust_core_note = f"{len(robust_core)} unit(s) appeared in every definition's top-k."
    else:
        robust_core_note = (
            "No unit appeared in every definition's top-k. The robust core is empty. That is "
            "a real result of this run, not a missing file or a failed step."
        )

    if gpkg_error is None:
        spatial_note = "One GeoPackage was written with one layer per definition."
    else:
        spatial_note = (
            "GeoPackage driver unavailable in this environment; per-definition layers were "
            f"still written as individual GeoJSON files. Driver error: {gpkg_error}"
        )
    if join_notes:
        spatial_note += " " + " ".join(join_notes)

    return {
        "request": {
            "prompt": request.prompt,
            "priorities": request.priorities,
            "constraints": request.constraints,
        },
        "frame": {
            "objective": frame.objective,
            "hazard": frame.hazard,
            # Carried through so the scope caveat FRAME recorded (which flood mechanisms are
            # and are not represented, for instance) survives into the deliverable rather than
            # being dropped at the routing token; see Frame.hazard_detail's own docstring.
            "hazard_detail": frame.hazard_detail,
            "region": frame.region,
            "gaps": frame.gaps,
            "conflicts": frame.conflicts,
        },
        "priority_sets": [
            {"definition": r.definition, "top_k": r.top_k, "n_candidates_scored": len(r.scores)}
            for r in analysis.rankings
        ],
        "robust_core": robust_core,
        "robust_core_note": robust_core_note,
        "decisions": decisions_by_route,
        "defaulted_choices": defaulted,
        "sensitivity": _sensitivity_block(priority_set.sensitivity),
        "findings": [
            {"severity": f.severity, "stage": f.stage, "message": f.message, "remedy": f.remedy}
            for f in findings_sorted
        ],
        "provenance": {"fetches": fetches, "manifest_status": manifest_status},
        "spatial_note": spatial_note,
        "figures": {"tradeoff": tradeoff_caption, "effects": effects_caption},
        "artifacts": {name: str(path) for name, path in artifacts.items()},
    }


def _render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = [
        "# BEACON priority-set report",
        "",
        "This report was generated by the OUTPUTS stage from one run's recorded priority set. "
        "It is written for a reader who was not present for the run: every claim below names "
        "where it came from, and every gap is stated rather than left implicit.",
        "",
        "## Request and resolved frame",
        "",
        f"**Prompt as given:** {data['request']['prompt']}",
        "",
    ]

    priorities = data["request"]["priorities"]
    lines.append("**Priorities stated alongside the prompt:**")
    lines.extend([f"- {p}" for p in priorities] or ["- none given"])
    lines.append("")
    constraints = data["request"]["constraints"]
    lines.append("**Constraints stated alongside the prompt:**")
    lines.extend([f"- {c}" for c in constraints] or ["- none given"])
    lines.append("")

    frame = data["frame"]
    lines += [
        f"**Resolved objective:** {frame['objective']}",
        f"**Hazard:** {frame['hazard']}",
    ]
    if frame["hazard_detail"]:
        lines.append(f"**Hazard detail:** {frame['hazard_detail']}")
    lines += [
        f"**Region:** {frame['region']}",
        "",
    ]
    if frame["gaps"]:
        lines.append("**Gaps the prompt left unspecified:**")
        lines.extend(f"- {g}" for g in frame["gaps"])
        lines.append("")
    if frame["conflicts"]:
        lines.append("**Requirements that could not be satisfied together:**")
        lines.extend(f"- {c}" for c in frame["conflicts"])
        lines.append("")

    lines.append("## Priority set")
    lines.append("")
    for ps in data["priority_sets"]:
        lines.append(f"### Definition: {ps['definition']}")
        lines.append(f"Top {len(ps['top_k'])} of {ps['n_candidates_scored']} scored unit(s):")
        lines.append("")
        lines.extend(f"- {uid}" for uid in ps["top_k"])
        lines.append("")
    lines.append("### Robust core")
    lines.append("")
    lines.append(data["robust_core_note"])
    lines.append("")
    lines.extend(f"- {uid}" for uid in data["robust_core"])
    if data["robust_core"]:
        lines.append("")

    lines.append("## Choices: settled, spanned, and escalated")
    lines.append("")
    for route, label in _ROUTE_LABELS:
        entries = data["decisions"].get(route, [])
        lines.append(f"### {label} ({len(entries)})")
        lines.append("")
        if not entries:
            lines.append("None.")
        else:
            lines.extend(f"- **{e['choice']}**: {e['basis']}" for e in entries)
        lines.append("")

    lines.append("## Choices nothing settled (the quiet risk)")
    lines.append("")
    if data["defaulted_choices"] is None:
        lines.append("No manifest was attached to this run; defaulted choices cannot be listed.")
    elif not data["defaulted_choices"]:
        lines.append("None. Every recorded choice was settled by rule, measurement, or a person.")
    else:
        lines.extend(
            f"- **{c['stage']}.{c['name']}** defaulted to `{c['taken']}`: {c['rationale']}"
            for c in data["defaulted_choices"]
        )
    lines.append("")

    # The heading follows the fact rather than asserting it. A section titled "the measured
    # noise floor" above a body explaining that nothing was measured is the small kind of
    # inconsistency that makes a reader stop trusting the rest of the report.
    sens = data["sensitivity"]
    lines.append(
        "## Sensitivity: the measured noise floor"
        if sens["measured"]
        else "## Sensitivity: no noise floor was measured"
    )
    lines.append("")
    lines.append(sens["note"])
    lines.append("")
    if sens["above_floor"]:
        lines.append("**Effects that cleared the floor (total effect):**")
        lines.extend(
            f"- {e['choice']}: first-order {e['first_order']:.4f}, "
            f"total effect {e['total_effect']:.4f}"
            for e in sens["above_floor"]
        )
        lines.append("")
    if sens["at_or_below_floor"]:
        lines.append("**Effects at or below the floor (not shown to exceed run noise):**")
        lines.extend(
            f"- {e['choice']}: first-order {e['first_order']:.4f}, "
            f"total effect {e['total_effect']:.4f}"
            for e in sens["at_or_below_floor"]
        )
        lines.append("")
    lines.append(f"**Trade-off figure:** {data['figures']['tradeoff']}")
    lines.append("")
    lines.append(f"**Effects figure:** {data['figures']['effects']}")
    lines.append("")

    lines.append("## Critic findings (most severe first)")
    lines.append("")
    if not data["findings"]:
        lines.append("None recorded.")
    else:
        for f in data["findings"]:
            remedy = f" Remedy: {f['remedy']}" if f["remedy"] else ""
            lines.append(f"- **[{f['severity']}]** ({f['stage']}) {f['message']}{remedy}")
    lines.append("")

    lines.append("## Provenance")
    lines.append("")
    if data["provenance"]["manifest_status"] is None:
        lines.append("No manifest was attached to this run; provenance cannot be shown.")
    else:
        lines.append(f"**Run status:** {data['provenance']['manifest_status']}")
        lines.append("")
        fetches = data["provenance"]["fetches"] or []
        if not fetches:
            lines.append("No source fetches were recorded.")
        else:
            lines.append("| source | ok | from cache | recovered | error |")
            lines.append("|---|---|---|---|---|")
            lines.extend(
                f"| {f['source']} | {f['ok']} | {f['from_cache']} | {f['recovered']} | "
                f"{f['error'] or ''} |"
                for f in fetches
            )
    lines.append("")

    lines.append("## Spatial outputs")
    lines.append("")
    lines.append(data["spatial_note"])
    lines.append("")

    lines.append("## Artefacts written")
    lines.append("")
    lines.extend(f"- `{name}`: `{path}`" for name, path in data["artifacts"].items())
    lines.append("")

    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------


def run(priority_set: PrioritySet, state: State, out_dir: str | Path) -> dict[str, Path]:
    """Write every artefact this run has to show for itself, and return where each landed.

    This is the only stage that produces something a person can open without also having the
    Python process that ran the pipeline. Everything it writes is derived strictly from
    ``priority_set`` and ``state.units``; it performs no analysis of its own beyond joining
    already-computed rankings onto geometry and re-deriving the trade-off curve from the
    per-definition scores via :func:`~beacon.analysis.tradeoff.weight_sweep`, which is cheap to
    recompute and keeps this stage from having to trust a curve it did not itself produce.

    Writes, keyed as they appear in the returned mapping:

    - ``priority_<definition>``: one GeoJSON per definition in ``priority_set.analysis``,
      the selected top-k joined to geometry from ``state.units``.
    - ``geopackage``: one GeoPackage with one layer per definition, omitted (with the reason
      recorded in the report) when the GPKG driver is unavailable.
    - ``robust_core``: the units in every definition's top-k, as its own GeoJSON, written even
      when that set is empty.
    - ``figure_tradeoff``: always attempted; skipped only when fewer than two definitions were
      ranked or the first two share no unit.
    - ``figure_effects``: written only when ``priority_set.sensitivity`` is not ``None``.
    - ``report_markdown`` and ``report_json``: the same content in a form written for a human
      reader and a form written for a machine to parse.

    ``out_dir`` is created if it does not already exist. If ``priority_set.manifest`` is set,
    this stage marks it delivered before the report is built, so the report's own account of
    ``manifest.status`` reads "delivered" rather than "no priority set was produced": this is
    the stage that makes that statement true.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}
    join_notes: list[str] = []

    units = state.units
    rankings = priority_set.analysis.rankings

    per_definition_raw: dict[str, Any] = {}
    for ranking in rankings:
        gdf = _select(units, ranking.top_k, ranking.scores)
        missing = len(ranking.top_k) - len(gdf)
        if missing > 0:
            join_notes.append(
                f"{ranking.definition}: {missing} of {len(ranking.top_k)} top-k unit id(s) "
                "had no matching geometry in state.units and were omitted."
            )
        slug = _slugify(ranking.definition)
        per_definition_raw[slug] = gdf
        path = _write_geojson(gdf, out_dir / f"priority_{slug}.geojson", state.epsg)
        artifacts[f"priority_{slug}"] = path

    robust_gdf = _select(units, priority_set.analysis.robust_core, None)
    robust_missing = len(priority_set.analysis.robust_core) - len(robust_gdf)
    if robust_missing > 0:
        join_notes.append(
            f"robust core: {robust_missing} of {len(priority_set.analysis.robust_core)} unit "
            "id(s) had no matching geometry and were omitted."
        )
    artifacts["robust_core"] = _write_geojson(
        robust_gdf, out_dir / "robust_core.geojson", state.epsg
    )

    gpkg_path, gpkg_error = _write_geopackage(
        per_definition_raw, out_dir / "priority_sets.gpkg", state.epsg
    )
    if gpkg_path is not None:
        artifacts["geopackage"] = gpkg_path

    tradeoff_path, tradeoff_caption = _plot_tradeoff(rankings, out_dir / "figure_tradeoff.png")
    if tradeoff_path is not None:
        artifacts["figure_tradeoff"] = tradeoff_path

    if priority_set.sensitivity is not None:
        effects_path, effects_caption = _plot_effects(
            priority_set.sensitivity, out_dir / "figure_effects.png"
        )
        artifacts["figure_effects"] = effects_path
    else:
        effects_caption = (
            "Effects figure skipped: no sensitivity analysis was attached to this run, so no "
            "noise floor was measured and there are no effects to plot against it."
        )

    if priority_set.manifest is not None:
        priority_set.manifest.delivered = True

    report_data = _build_report_data(
        priority_set,
        artifacts=artifacts,
        gpkg_error=gpkg_error,
        join_notes=join_notes,
        tradeoff_caption=tradeoff_caption,
        effects_caption=effects_caption,
    )
    report_md_path = out_dir / "report.md"
    report_md_path.write_text(_render_markdown(report_data))
    artifacts["report_markdown"] = report_md_path

    report_json_path = out_dir / "report.json"
    report_json_path.write_text(json.dumps(report_data, indent=2, default=str))
    artifacts["report_json"] = report_json_path

    return artifacts
