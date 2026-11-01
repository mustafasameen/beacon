"""A reliability review of a finished run, written for the person who has to sign it off.

This is a second critic, added beside :mod:`beacon.check.critic` rather than replacing it. The
existing critic answers "what is wrong with this run"; it returns a flat list of
:class:`~beacon.contracts.Finding` objects and says nothing about what was checked and found
*fine*. That is the right shape for a developer reading a log and the wrong shape for an expert
deciding whether a result may be released: silence is ambiguous between "checked, clean" and
"never looked at". Every check below therefore reports a verdict either way, including
``not_checked`` when its inputs were absent, so an empty problem list is a claim about coverage
rather than an absence of evidence.

**This layer never repairs anything.** There is no feedback loop in this architecture: the
critic cannot ask the agent to regenerate part of the analysis, and nothing here re-executes a
run. When a check fails, the only action taken is to route the case to a human, which is why
every check carries an ``expert_action`` rather than a remedy the system could apply itself.
Making that a design property rather than a missing feature matters -- a critic that silently
retried would hide exactly the failures it exists to surface.

**It is deterministic, like the critic it sits beside.** Nothing here calls a model and nothing
makes a network request. That is deliberate and it is also a limit: several task-alignment
checks compare the prompt's own words against what the run recorded, which is string matching,
not comprehension. Those are marked ``basis="heuristic"`` and given lower confidence so a
reader can tell a measured fact from a guess. A heuristic check that quietly presented itself
with the same authority as a row-count check would be worse than not running it.

**Only a deterministic check can hold a run.** A heuristic one is capped at a warning, whatever
its own evidence says, and the cap is applied in :meth:`Check.__post_init__` so it holds for
every check including ones written later. A word match should never be the reason an expert is
told not to release a correct result: see :data:`_MAX_VERDICT_BY_BASIS` for the case that
settled it.

**Findings carry stable identifiers** (``task.region_matches_prompt`` and so on) because the
calibration plan is for several experts to read finished runs and mark agree/disagree on each
finding. That only aggregates into a per-failure-type picture if the same check has the same
name in every run, so the identifier is part of the contract, not a display detail. A finding
inherited from another module is named the same way, from that module's own
:attr:`~beacon.contracts.Finding.code` -- ``critic.required_source_missing:cdc_svi_tract``, not
a position in a list -- and a problem this module checks itself is reported once, under the id
of the check here that covers it (:data:`_SUPERSEDED_BY`).

Two components of the wider design are deliberately absent and are reported as such rather than
omitted. The **feedback loop** is out of scope because the architecture has no repair path. The
**external-evidence triangulation** against FEMA/USGS/NOAA is left as a declared, unimplemented
dimension so that a report never implies a corroboration check happened when it did not.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from beacon.check import critic as legacy_critic
from beacon.contracts import Analysis, Finding, Sensitivity, State
from beacon.manifest import ChoiceKind, Manifest, Settlement

#: This stage's name, recorded on every finding it produces.
STAGE = "review"

Verdict = Literal["pass", "warning", "fail", "not_checked"]
Basis = Literal["deterministic", "heuristic", "deferred"]
Confidence = Literal["high", "medium", "low"]
Release = Literal["release", "release_with_caveats", "hold_for_expert"]

#: The dimensions a run is graded on, in the order an expert reads them: did it answer the
#: question, was the data sound, was the geography handled correctly, was the arithmetic right,
#: how much of the answer is uncertain, and does anything outside this run corroborate it.
DIMENSIONS: tuple[str, ...] = (
    "task_alignment",
    "data_validity",
    "spatial_consistency",
    "computational_correctness",
    "uncertainty",
    "external_evidence",
)

_VERDICT_ORDER = {"fail": 0, "warning": 1, "not_checked": 2, "pass": 3}

#: The worst verdict a check is allowed to reach, by how it reached it. **Only a
#: deterministic check may fail a run.**
#:
#: A heuristic check compares the prompt's words against the words the run recorded, and word
#: matching produces false positives that are indistinguishable, from inside the check, from
#: real ones. One of the twelve evaluation prompts asks about "hurricane flooding", so the
#: hazard check wants evidence for both hurricane and flood; a run that used the FEMA flood
#: zones has evidence for flood and nothing named hurricane, and the run is correct. Under a
#: check that could fail, that run is held for an expert on the strength of a missing word.
#: The cost of the two errors is not symmetric -- a heuristic that holds correct runs teaches
#: the people reading these reports to discount the hold, which is the one signal that has to
#: keep meaning something -- so a heuristic reports a warning an expert can read and dismiss,
#: and a run is only ever held by something that was measured.
#:
#: This is enforced in :meth:`Check.__post_init__` rather than left to each check to observe,
#: because it is a property of the report as a whole: a check added later gets it without
#: anyone remembering the rule.
_MAX_VERDICT_BY_BASIS: dict[Basis, Verdict] = {
    "deterministic": "fail",
    "heuristic": "warning",
    "deferred": "warning",
}

#: Maps a critic severity onto a review verdict. ``blocking`` is a fail because the existing
#: critic only uses it for things that make the result unsafe to read as-is.
_SEVERITY_TO_VERDICT: dict[str, Verdict] = {
    "blocking": "fail",
    "warning": "warning",
    "note": "pass",
}

#: Where an inherited finding belongs, keyed on the check that produced it
#: (:attr:`~beacon.contracts.Finding.code` up to the colon). Keyed on the code rather than on
#: the message text, so rewording a finding somewhere else cannot silently move it into a
#: different dimension of this report.
#:
#: The choice-plumbing findings sit under ``uncertainty`` because that is what they are about:
#: a choice the analysis never reads, or reads and never uses, has an effect of exactly zero
#: for a reason that has nothing to do with the answer being stable. They land beside this
#: module's own checks on the same subject.
_INHERITED_DIMENSIONS: dict[str, str] = {
    # beacon.check.critic
    "required_source_missing": "data_validity",
    "cached_data": "data_validity",
    "implausibly_fast_fetch": "data_validity",
    "retry_storm": "data_validity",
    "sentinel_values": "data_validity",
    "implausible_range": "data_validity",
    "geographic_crs": "spatial_consistency",
    "mercator_crs": "spatial_consistency",
    "layer_crs_mismatch": "spatial_consistency",
    "layer_row_count_mismatch": "spatial_consistency",
    "empty_robust_core": "computational_correctness",
    "choice_without_alternatives": "uncertainty",
    "choices_defaulted": "uncertainty",
    "value_choices_defaulted": "uncertainty",
    "effects_below_floor": "uncertainty",
    "zero_noise_floor": "uncertainty",
    "incomplete_design": "uncertainty",
    "not_converged": "uncertainty",
    # beacon.agent.verify
    "choice_never_bound": "uncertainty",
    "choice_inert": "uncertainty",
    "choice_unread_after_binding": "uncertainty",
    "identical_branches": "uncertainty",
    "low_score_resolution": "computational_correctness",
    "tie_across_top_k_cut": "computational_correctness",
}

#: Inherited findings this module makes itself, mapped to the check that makes them. The
#: inherited copy is dropped **when that check reported the same problem** -- when it came back
#: fail or warning -- so the problem appears once, under the id of the check that reasons about
#: it. A covering check that passed or was not evaluated covers nothing, and the inherited
#: finding is then the only report of that problem there is.
#:
#: Two copies of one problem is not a harmless duplicate here. The calibration pass asks
#: several people to mark agree/disagree per check, and a run where the same defaulted value
#: choice appears twice under two ids collects two verdicts for one judgement and weights it
#: double. It also reads, to someone skimming a report, as two independent checks agreeing.
#:
#: An entry is only added where the covering check reads the same evidence and reports at the
#: same strength or higher, so nothing is downgraded by being folded in. Two near-misses are
#: deliberately left out, and each would lose something real if it were included:
#:
#: * ``not_converged`` blocks, while ``uncertainty.decomposition_quality`` folds convergence
#:   into a warning alongside design completeness. Dropping it would quietly downgrade a
#:   decomposition that should not be read at all.
#: * ``effects_below_floor`` names the choices that did not clear the floor;
#:   ``uncertainty.effects_above_floor`` names the ones that did. They are complements, not
#:   copies.
_SUPERSEDED_BY: dict[str, str] = {
    "value_choices_defaulted": "uncertainty.value_choices_defaulted",
    "incomplete_design": "uncertainty.decomposition_quality",
    # Both read manifest.failures under the same filter; the covering check names every
    # missing source in its own finding text.
    "required_source_missing": "data.fetch_failures",
    # Both fire on a noise floor of exactly zero, and both warn.
    "zero_noise_floor": "uncertainty.floor_measured",
    # These two disagree about where the line is -- the critic warns on any cache hit, this
    # module only once a cached input is a day old -- which is exactly why the drop is
    # conditional. Past a day both warn and the run shows one row; inside the day this module
    # passes, and the critic's finding is the only place the cache hit is mentioned at all.
    "cached_data": "data.cache_freshness",
}

#: Hazard words a request may use, mapped to the token the rest of the system routes on. Used
#: only to check that what was asked for is what was analysed -- nothing branches on it.
_HAZARD_WORDS: dict[str, tuple[str, ...]] = {
    "flood": ("flood", "flooding", "floodplain", "inundation", "storm surge"),
    "hurricane": ("hurricane", "cyclone", "tropical storm"),
    "wildfire": ("wildfire", "fire", "burn"),
    "earthquake": ("earthquake", "seismic", "quake"),
}

#: Column prefixes and source names that evidence each hazard actually reaching the analysis.
#: FEMA's National Risk Index carries one prefix per hazard, which is what makes this checkable
#: without knowing anything about the particular request.
_HAZARD_EVIDENCE: dict[str, tuple[str, ...]] = {
    "flood": ("RFLD", "CFLD", "nfhl", "flood"),
    "hurricane": ("HRCN", "CFLD", "nhc", "hurricane"),
    "wildfire": ("WFIR", "nifc", "wildfire", "fire"),
    "earthquake": ("ERQK", "earthquake", "quake"),
}

#: Unit words a request may use, mapped to the length of the Census GEOID that identifies one.
#: A tract GEOID is 11 characters, a block group 12, a county 5. Comparing the declared unit
#: against the identifiers actually produced catches a run that answered at the wrong
#: resolution -- the failure this dimension exists for.
_UNIT_GEOID_LENGTH: dict[str, int] = {"county": 5, "tract": 11, "block group": 12}

#: Words that mark a quantity as **extensive**: it is a total over an area, so it scales with
#: the area and may be summed but never averaged when moving between geographies.
_EXTENSIVE_KEYWORDS: tuple[str, ...] = (
    "count", "population", "pop", "loss", "eal", "exposure", "expb", "expp",
    "value", "building", "total", "number", "damage", "dollars",
)

#: Words that mark a quantity as **intensive**: it is a rate, share, rank or index, so it does
#: not scale with area and must be re-weighted -- by population or by area -- rather than
#: summed. Summing a percentile is the classic silent error this catches.
_INTENSIVE_KEYWORDS: tuple[str, ...] = (
    "rate", "percent", "pct", "percentile", "rank", "rpl", "epl", "index",
    "score", "density", "share", "proportion", "mean", "median", "ratio",
)

#: The expert-approved aggregation rules. The point of stating them here rather than leaving
#: the transformation to the agent's judgement is reproducibility: two runs of the same request
#: should move a variable between geographies the same way, and a reader should be able to
#: check which rule was meant to apply without re-deriving it.
#:
#: An extensive quantity may be summed or apportioned by area or population. An intensive one
#: may be averaged with a weight, or carried across unchanged when the geographies match, but
#: never summed.
TRANSFORMATION_RULES: dict[str, tuple[str, ...]] = {
    "extensive": ("sum", "areal_interpolation", "area_weighted", "population_weighted", "apportion"),
    "intensive": ("population_weighted", "area_weighted_mean", "zonal_mean", "mean", "none", "identity"),
}

#: Aggregations that are wrong for each class, named so the finding can say what was seen
#: rather than only that something was not on the allow list.
_FORBIDDEN_TRANSFORMATIONS: dict[str, tuple[str, ...]] = {
    "extensive": ("mean", "zonal_mean", "average", "identity", "none"),
    "intensive": ("sum", "total"),
}


@dataclass
class Check:
    """One thing that was looked at, and what was concluded.

    ``id`` is stable across runs so several experts marking agree/disagree on finished runs
    aggregate into a per-failure-type picture rather than a single overall accuracy number.

    ``basis`` and ``confidence`` are separate on purpose. ``basis`` says how the verdict was
    reached -- a row count is ``deterministic``, reading the prompt's words is ``heuristic``.
    ``confidence`` says how much weight to put on this particular verdict. A deterministic
    check can still be low-confidence when its input was partial, and a heuristic one is never
    high, so collapsing the two would lose the distinction an expert needs.

    ``verdict`` as **written by a check** is what that check concluded from its own evidence.
    ``verdict`` as **read by everything else** is what the check's ``basis`` entitles it to
    say: :data:`_MAX_VERDICT_BY_BASIS` caps it on construction, and :attr:`capped_by_basis`
    records that it happened. So a heuristic check is free to state plainly that what it saw
    was a failure, and still cannot hold a run on that alone.
    """

    id: str
    dimension: str
    title: str
    verdict: Verdict
    finding: str
    evidence: str = ""
    remedy: str = ""
    #: What a person should do about this. Empty when nothing is being asked of anyone. This
    #: is deliberately not a remedy the system applies: there is no repair loop here.
    expert_action: str = ""
    confidence: Confidence = "high"
    basis: Basis = "deterministic"
    #: True when :data:`_MAX_VERDICT_BY_BASIS` softened this verdict -- the check's own
    #: evidence was strong enough to fail, and its basis was not strong enough to be allowed
    #: to. Recorded rather than hidden: the difference between a check that saw a small
    #: discrepancy and one that saw a clear one is the difference between a warning worth
    #: skimming and a warning worth acting on, and it is also what says which heuristics are
    #: worth promoting to measurements later.
    capped_by_basis: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        """Hold the verdict to what this check's basis can support.

        A check states what it saw; this decides how loudly it is allowed to say it. Doing it
        here means no check can fail a run on a string match, whoever writes it and whenever
        it is added.
        """
        ceiling = _MAX_VERDICT_BY_BASIS[self.basis]
        if _VERDICT_ORDER[self.verdict] < _VERDICT_ORDER[ceiling]:
            self.verdict = ceiling
            self.capped_by_basis = True

    @property
    def needs_expert(self) -> bool:
        return bool(self.expert_action)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dimension": self.dimension,
            "title": self.title,
            "verdict": self.verdict,
            "finding": self.finding,
            "evidence": self.evidence,
            "remedy": self.remedy,
            "expert_action": self.expert_action,
            "confidence": self.confidence,
            "basis": self.basis,
            "capped_by_basis": self.capped_by_basis,
            # Present so an annotator has somewhere to record a judgement without the schema
            # changing between the run that produced it and the sheet it is reviewed on.
            "expert_agrees": None,
        }


@dataclass
class Review:
    """The whole assessment of one run, and what it recommends be done with it."""

    checks: list[Check] = field(default_factory=list)
    #: What the run itself claims to have produced, echoed here so the assessment and the thing
    #: assessed can be read side by side without opening two files.
    answer: dict[str, Any] = field(default_factory=dict)
    release: Release = "release"
    summary: str = ""
    #: Free-text statement of what is and is not known about how stable the answer is.
    uncertainty_statement: str = ""

    # -- derived views ---------------------------------------------------------------

    @property
    def problems(self) -> list[Check]:
        """Checks that found something, worst first."""
        return sorted(
            (c for c in self.checks if c.verdict in ("fail", "warning")),
            key=lambda c: _VERDICT_ORDER[c.verdict],
        )

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.verdict == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.verdict == "warning"]

    @property
    def unchecked(self) -> list[Check]:
        return [c for c in self.checks if c.verdict == "not_checked"]

    @property
    def expert_actions(self) -> list[Check]:
        return [c for c in self.checks if c.needs_expert]

    def dimension_verdicts(self) -> dict[str, Verdict]:
        """The worst verdict in each dimension, so a reader sees where to look first."""
        out: dict[str, Verdict] = {}
        for dimension in DIMENSIONS:
            in_dim = [c for c in self.checks if c.dimension == dimension]
            if not in_dim:
                out[dimension] = "not_checked"
                continue
            out[dimension] = min(
                (c.verdict for c in in_dim), key=lambda v: _VERDICT_ORDER[v]
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": STAGE,
            "release": self.release,
            "summary": self.summary,
            "uncertainty": self.uncertainty_statement,
            "answer": self.answer,
            "dimension_verdicts": self.dimension_verdicts(),
            "counts": {
                "fail": len(self.failures),
                "warning": len(self.warnings),
                "not_checked": len(self.unchecked),
                "pass": len([c for c in self.checks if c.verdict == "pass"]),
            },
            "needs_expert": [c.id for c in self.expert_actions],
            "checks": [c.to_dict() for c in self.checks],
        }

    def to_findings(self) -> list[Finding]:
        """The problems, in the shape the rest of the pipeline already renders.

        Lets this review be dropped into the places that expect ``critic.run``'s return value
        without those call sites learning a new type.
        """
        severity_of = {"fail": "blocking", "warning": "warning"}
        return [
            Finding(
                severity=severity_of[c.verdict],  # type: ignore[arg-type]
                stage=f"{STAGE}:{c.dimension}",
                message=f"[{c.id}] {c.finding}",
                remedy=c.expert_action or c.remedy,
                # The check's own id is the finding's identity too, so a finding that leaves
                # here and is folded back in somewhere else keeps the name it was reported
                # under rather than picking up a new one.
                code=c.id,
            )
            for c in self.problems
        ]

    def to_markdown(self) -> str:
        """The expert-facing view: the answer, the verdict, the problems, the decisions.

        Ordered by what a person deciding whether to release needs first. The recommendation
        comes before the evidence for it, because a reader who agrees on sight should not have
        to read the whole table, and a reader who does not needs to know what to look for.
        """
        head = {
            "release": "RELEASE -- checks passed",
            "release_with_caveats": "RELEASE WITH CAVEATS -- read the warnings first",
            "hold_for_expert": "HOLD FOR EXPERT REVIEW -- do not release unreviewed",
        }[self.release]

        lines = ["## Reliability review", "", f"**{head}**", ""]
        if self.summary:
            lines += [self.summary, ""]

        unit = self.answer.get("units") or "units"
        what = self.answer.get("what") or self.answer.get("score_column") or "score"
        lines += [
            "### What the analysis produced",
            "",
            f"- **{self.answer.get('n_units', '?')}** {unit} scored by *{what}*",
        ]
        if self.answer.get("top"):
            shown = ", ".join(str(u) for u in self.answer["top"][:5])
            lines.append(f"- Highest-ranked: {shown}")
        lines.append("")

        verdicts = self.dimension_verdicts()
        mark = {"pass": "pass", "warning": "warning", "fail": "FAIL", "not_checked": "not checked"}
        lines += ["### Verdict by dimension", "", "| Dimension | Verdict |", "|---|---|"]
        for dimension in DIMENSIONS:
            lines.append(f"| {dimension.replace('_', ' ')} | {mark[verdicts[dimension]]} |")
        lines.append("")

        if self.uncertainty_statement:
            lines += ["### Uncertainty", "", self.uncertainty_statement, ""]

        if self.problems:
            lines += ["### Issues found", ""]
            for c in self.problems:
                tag = "FAIL" if c.verdict == "fail" else "warning"
                # A capped warning is one whose own evidence read as a failure. Saying so is
                # the difference between a warning worth skimming and one worth acting on,
                # and it keeps the cap visible rather than making the report look as though
                # the check found something mild.
                note = ", would have failed but a heuristic cannot" if c.capped_by_basis else ""
                lines.append(
                    f"**[{tag}] {c.title}** (`{c.id}`, {c.basis}, {c.confidence} confidence{note})"
                )
                lines.append("")
                lines.append(f"- {c.finding}")
                if c.evidence:
                    lines.append(f"- Evidence: {c.evidence}")
                if c.remedy:
                    lines.append(f"- Would clear if: {c.remedy}")
                lines.append("")
        else:
            lines += ["### Issues found", "", "None.", ""]

        if self.expert_actions:
            lines += [
                "### Decisions for a human expert",
                "",
                (
                    "The system does not act on these. It has no repair loop: it cannot revise "
                    "the analysis or re-run it, so each item below is a decision a person makes "
                    "using the analysis output together with this review."
                ),
                "",
            ]
            for c in self.expert_actions:
                lines.append(f"- **{c.title}** (`{c.id}`) -- {c.expert_action}")
            lines.append("")

        if self.unchecked:
            lines += ["### Not checked", ""]
            for c in self.unchecked:
                lines.append(f"- `{c.id}` -- {c.finding}")
            lines.append("")

        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _text(value: Any) -> str:
    return str(value or "").lower()


def _classify_quantity(*names: Any) -> str | None:
    """Extensive, intensive, or unknown, from whatever the run called the quantity.

    Checked intensive-first: a name like ``population_percentile`` contains both a count word
    and a rank word, and it is the rank that decides how it may be moved between geographies.
    """
    blob = " ".join(_text(n) for n in names)
    if not blob.strip():
        return None
    if any(word in blob for word in _INTENSIVE_KEYWORDS):
        return "intensive"
    if any(word in blob for word in _EXTENSIVE_KEYWORDS):
        return "extensive"
    return None


def _region_note(manifest: Manifest) -> tuple[str, str]:
    """The canonical region name and FIPS the run resolved, from its own manifest notes."""
    for note in manifest.notes:
        match = re.search(r"region resolved: (.+?) \(state_fips=(\d+), county_fips=(\d+)", note)
        if match:
            return match.group(1).strip(), f"{match.group(2)}{match.group(3)}"
    for note in manifest.notes:
        match = re.search(r"fips=(\d{5})", note)
        if match:
            return "", match.group(1)
    return "", ""


def _hazards_in(prompt: str) -> list[str]:
    text = prompt.lower()
    return [token for token, words in _HAZARD_WORDS.items() if any(w in text for w in words)]


def _unit_in(prompt: str) -> str | None:
    text = prompt.lower()
    for unit in ("block group", "tract", "county"):
        if unit in text:
            return unit
    return None


def _columns_of(ranking: Any) -> list[str]:
    try:
        return [str(c) for c in ranking.columns]
    except Exception:  # noqa: BLE001 -- a review must never break a finished run
        return []


def _normalise_layers(layers: Any) -> dict[str, dict[str, Any]]:
    """Accept either the workspace's ``StagedLayer`` objects or the plain dicts on disk.

    ``Workspace.layers()`` hands back dataclasses during a run; ``layers.json`` holds the same
    information as dicts afterwards. Reviewing a finished run from disk and reviewing one in
    flight should not be two code paths, so both are flattened here.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, spec in (layers or {}).items():
        if isinstance(spec, dict):
            out[str(name)] = spec
        else:
            out[str(name)] = {
                "rows": getattr(spec, "rows", None),
                "fields": list(getattr(spec, "fields", []) or []),
                "epsg": getattr(spec, "epsg", None),
                "source": getattr(spec, "source", ""),
                "path": str(getattr(spec, "path", "") or ""),
                "format": getattr(spec, "format", ""),
            }
    return out


def _layer_fields(layers: dict[str, Any] | None) -> list[str]:
    if not layers:
        return []
    out: list[str] = []
    for spec in layers.values():
        if isinstance(spec, dict):
            out.extend(str(f) for f in spec.get("fields", []) or [])
    return out


# --------------------------------------------------------------------------------------
# 1 - Task alignment: did it answer the question that was asked
# --------------------------------------------------------------------------------------


def _check_task_alignment(
    manifest: Manifest,
    result_meta: dict[str, Any],
    ranking: Any,
    layers: dict[str, Any] | None,
) -> list[Check]:
    checks: list[Check] = []
    prompt = manifest.prompt or ""
    name, fips = _region_note(manifest)

    # -- region ------------------------------------------------------------------------
    if not fips:
        checks.append(Check(
            id="task.region_resolved",
            dimension="task_alignment",
            title="A geographic region was resolved",
            verdict="fail",
            finding="No region was resolved during the run, so nothing ties the result to the "
                    "place that was asked about.",
            remedy="The run resolves a county through resolve_region and records it.",
            expert_action="Confirm which region this result is for before using it; the run "
                          "does not say.",
            confidence="high",
        ))
    else:
        checks.append(Check(
            id="task.region_resolved",
            dimension="task_alignment",
            title="A geographic region was resolved",
            verdict="pass",
            finding=f"Resolved to {name or 'a county'} (FIPS {fips}).",
            evidence=f"fips={fips}",
        ))
        # Heuristic: the county's own name should appear in the request. Only the part before
        # the comma is compared, because a request says "Sonoma County, California" and the
        # canonical name is "Sonoma County, CA" -- the state is spelled differently and would
        # fail a whole-string comparison for no reason.
        stem = name.split(",")[0].strip().lower()
        if stem:
            checks.append(Check(
                id="task.region_matches_prompt",
                dimension="task_alignment",
                title="The region analysed is the region requested",
                verdict="pass" if stem in prompt.lower() else "warning",
                finding=(
                    f"The request names {stem!r} and the run resolved {name!r}."
                    if stem in prompt.lower() else
                    f"The run resolved {name!r}, which does not appear in the request text."
                ),
                evidence=f"prompt={prompt[:120]!r}",
                remedy="The resolved county name appears in the request.",
                expert_action=(
                    "" if stem in prompt.lower() else
                    "Check the run analysed the county that was asked about."
                ),
                confidence="medium",
                basis="heuristic",
            ))

    # -- hazard ------------------------------------------------------------------------
    wanted = _hazards_in(prompt)
    evidence_blob = " ".join(
        [_text(result_meta.get("what")), _text(result_meta.get("score_column"))]
        + [_text(c) for c in _columns_of(ranking)]
        + [_text(f) for f in _layer_fields(layers)]
        + [_text(f.source) for f in manifest.fetches]
    )
    if not wanted:
        checks.append(Check(
            id="task.hazard_matches_prompt",
            dimension="task_alignment",
            title="The hazard analysed is the hazard requested",
            verdict="not_checked",
            finding="The request names no hazard this check recognises, so there is nothing to "
                    "compare the analysis against.",
            confidence="low",
            basis="heuristic",
        ))
    else:
        seen = [h for h in wanted if any(m.lower() in evidence_blob for m in _HAZARD_EVIDENCE[h])]
        missing = [h for h in wanted if h not in seen]
        # Stated as a failure because that is what the words say, and capped to a warning
        # because words are all this has. A compound request -- "hurricane flooding" -- names
        # two hazards and is often answered correctly from one of them, so the wording below
        # reports the gap without asserting the analysis is of the wrong hazard.
        checks.append(Check(
            id="task.hazard_matches_prompt",
            dimension="task_alignment",
            title="The hazard analysed is the hazard requested",
            verdict="pass" if not missing else "fail",
            finding=(
                f"The request asks about {', '.join(wanted)} and the analysis uses columns or "
                f"sources for {', '.join(seen)}."
                if not missing else
                f"The request names {', '.join(wanted)}; the analysis evidences "
                f"{', '.join(seen) if seen else 'none of them'} and nothing named "
                f"{', '.join(missing)}. That is either an analysis of a different hazard or "
                "only a naming gap -- a compound request such as \"hurricane flooding\" "
                "answered from a flood layer reads exactly like this."
            ),
            evidence=f"score_column={result_meta.get('score_column')!r}, what={result_meta.get('what')!r}",
            remedy="A column or source specific to the requested hazard reaches the result.",
            expert_action=(
                "" if not missing else
                f"Confirm the result measures what was asked for: it shows no column or source "
                f"named for {', '.join(missing)}. A plausible-looking ranking for the wrong "
                "hazard is not detectable from the numbers alone, and a compound request "
                "answered from one hazard's data is not wrong."
            ),
            confidence="medium",
            basis="heuristic",
        ))

    # -- unit of analysis ---------------------------------------------------------------
    requested_unit = _unit_in(prompt)
    declared_units = _text(result_meta.get("units"))
    if requested_unit is None:
        checks.append(Check(
            id="task.unit_matches_prompt",
            dimension="task_alignment",
            title="The unit of analysis is the one requested",
            verdict="not_checked",
            finding="The request names no geographic unit this check recognises.",
            confidence="low",
            basis="heuristic",
        ))
    else:
        expected_len = _UNIT_GEOID_LENGTH[requested_unit]
        ids = _observed_unit_ids(ranking, result_meta)
        digit_ids = [i for i in ids if i.isdigit()]
        observed_len = len(digit_ids[0]) if digit_ids else None
        # The word check and the identifier check are both weak alone: the declared unit word
        # is free text, and a GEOID length is only meaningful for Census identifiers. Together
        # they catch the case worth catching -- an answer delivered at the wrong resolution.
        word_ok = requested_unit.split()[0] in declared_units if declared_units else False
        len_ok = observed_len is None or observed_len == expected_len
        verdict: Verdict = "pass" if (word_ok or not declared_units) and len_ok else "warning"
        if observed_len is not None and observed_len != expected_len:
            # A GEOID length is a fact about the identifiers, but which unit was *asked for*
            # came from reading the prompt, so the check is only as good as that reading and
            # is capped to a warning with the rest of the heuristics.
            verdict = "fail"
        checks.append(Check(
            id="task.unit_matches_prompt",
            dimension="task_alignment",
            title="The unit of analysis is the one requested",
            verdict=verdict,
            finding=(
                f"The request asks for {requested_unit}s; the run declares {declared_units or 'nothing'} "
                f"and its identifiers are {observed_len or 'un'}-character."
            ),
            evidence=f"expected GEOID length {expected_len}, observed {observed_len}",
            remedy=f"Identifiers are {expected_len} characters, as a {requested_unit} GEOID is.",
            expert_action=(
                "" if verdict == "pass" else
                f"Confirm the result is at {requested_unit} resolution; an answer at the wrong "
                "resolution reads exactly like one at the right resolution."
            ),
            confidence="medium",
            basis="heuristic",
        ))

    # -- answer shape --------------------------------------------------------------------
    n_units = _n_units(ranking)
    asks_ranking = any(w in prompt.lower() for w in ("which", "most", "rank", "top", "highest", "worst"))
    if n_units is None:
        checks.append(Check(
            id="task.answer_shape",
            dimension="task_alignment",
            title="The answer has the shape the request asked for",
            verdict="not_checked",
            finding="No ranking was available to this check.",
            confidence="low",
        ))
    else:
        is_single = n_units <= 1
        bad = asks_ranking and is_single
        checks.append(Check(
            id="task.answer_shape",
            dimension="task_alignment",
            title="The answer has the shape the request asked for",
            verdict="warning" if bad else "pass",
            finding=(
                f"The request asks which units rank highest and the result holds {n_units} row(s)."
                if bad else
                f"The result holds {n_units} scored unit(s), consistent with the request."
            ),
            evidence=f"rows={n_units}, request_reads_as_ranking={asks_ranking}",
            remedy="A request for a ranked set produces more than one scored unit.",
            expert_action=(
                "Check whether a single-row answer is what was wanted." if bad else ""
            ),
            confidence="medium",
            basis="heuristic",
        ))

    # -- dropped clauses -----------------------------------------------------------------
    # A request with a second clause ("... and which of those have the least capacity to
    # recover") asks for two things. The failure worth catching is the second one quietly
    # disappearing: the run answers the first clause well and nothing says the rest was
    # dropped. A recorded choice or reading naming the second concept is the evidence that it
    # was at least considered.
    second_clause = re.search(r",\s*and\s+(which|what|how)\b", prompt.lower())
    if not second_clause:
        checks.append(Check(
            id="task.clauses_addressed",
            dimension="task_alignment",
            title="Every clause of the request was addressed",
            verdict="pass",
            finding="The request has a single clause.",
        ))
    else:
        tail = prompt.lower()[second_clause.start():]
        recorded = " ".join(
            _text(c.name) + " " + _text(c.taken) + " " + _text(c.question) for c in manifest.choices
        ) + " " + evidence_blob
        concept_words = [w for w in re.findall(r"[a-z]{5,}", tail) if w not in
                         ("which", "those", "these", "least", "there", "their", "where")]
        hit = [w for w in concept_words if w in recorded]
        checks.append(Check(
            id="task.clauses_addressed",
            dimension="task_alignment",
            title="Every clause of the request was addressed",
            verdict="pass" if hit else "warning",
            finding=(
                f"The request's second clause is reflected in the run's own record ({', '.join(hit[:4])})."
                if hit else
                "The request has a second clause and nothing in the recorded choices, result "
                "columns or sources reflects it. It may have been dropped."
            ),
            evidence=f"second clause: {tail[:110]!r}",
            remedy="A recorded choice, column or source reflects the second clause.",
            expert_action=(
                "" if hit else
                "Check whether the second half of the request was answered. A result that "
                "answers only the first half is still a well-formed ranking and will not look wrong."
            ),
            confidence="low",
            basis="heuristic",
        ))

    return checks


def _observed_unit_ids(ranking: Any, result_meta: dict[str, Any]) -> list[str]:
    column = result_meta.get("unit_column") or "unit"
    try:
        if ranking is None or column not in ranking.columns:
            return []
        return [str(v) for v in ranking[column].dropna().head(50)]
    except Exception:  # noqa: BLE001 -- a review must never break a finished run
        return []


def _n_units(ranking: Any) -> int | None:
    try:
        return len(ranking) if ranking is not None else None
    except Exception:  # noqa: BLE001 -- a review must never break a finished run
        return None


# --------------------------------------------------------------------------------------
# 2 - Data validity
# --------------------------------------------------------------------------------------


def _check_data_validity(
    manifest: Manifest,
    result_meta: dict[str, Any],
    ranking: Any,
    layers: dict[str, Any] | None,
    state: Any = None,
) -> list[Check]:
    checks: list[Check] = []

    failed = [f for f in manifest.fetches if not f.ok and not f.recovered and not f.optional]
    checks.append(Check(
        id="data.fetch_failures",
        dimension="data_validity",
        title="Every required source arrived",
        verdict="pass" if not failed else "fail",
        finding=(
            f"All {len(manifest.fetches)} fetch attempt(s) that mattered succeeded."
            if not failed else
            f"{len({f.source for f in failed})} required source(s) never arrived "
            f"({len(failed)} failed fetch(es)): "
            + ", ".join(sorted({f.source for f in failed}))
        ),
        evidence="; ".join(f"{f.source}: {f.error}" for f in failed[:3]),
        remedy="Every required source returns a payload, or is marked optional.",
        expert_action=(
            "" if not failed else
            "Decide whether the result is usable without these sources; the analysis "
            "proceeded without them."
        ),
    ))

    cached = [f for f in manifest.fetches if f.from_cache and f.ok]
    if cached:
        oldest = max((f.cache_age_seconds or 0) for f in cached)
        checks.append(Check(
            id="data.cache_freshness",
            dimension="data_validity",
            title="Data was fetched live rather than served from cache",
            verdict="warning" if oldest > 86400 else "pass",
            finding=(
                f"{len(cached)} source(s) were served from cache, the oldest "
                f"{oldest / 3600:.1f} hours old."
            ),
            evidence=f"cached={sorted({f.source for f in cached})}",
            remedy="Sources are fetched live, or the cached copies are inside their window.",
            expert_action=(
                "Confirm cached inputs are acceptable for this result."
                if oldest > 86400 else ""
            ),
        ))

    score_column = result_meta.get("score_column")
    missing_share = _missing_share(ranking, score_column)
    if missing_share is None:
        checks.append(Check(
            id="data.score_missingness",
            dimension="data_validity",
            title="The scored quantity is populated",
            verdict="not_checked",
            finding="No ranking or no score column was available to this check.",
            confidence="low",
        ))
    else:
        verdict: Verdict = "pass" if missing_share == 0 else ("warning" if missing_share < 0.2 else "fail")
        checks.append(Check(
            id="data.score_missingness",
            dimension="data_validity",
            title="The scored quantity is populated",
            verdict=verdict,
            finding=f"{missing_share:.1%} of units have no value for {score_column!r}.",
            evidence=f"column={score_column!r}",
            remedy="Every ranked unit has a score, or unscored units are excluded explicitly.",
            expert_action=(
                "" if verdict == "pass" else
                "Check how unscored units were treated; a missing value read as zero ranks a "
                "unit as safe rather than as unknown."
            ),
        ))

    # Join preservation. The largest staged layer is the population of units the analysis had
    # available; the result should not silently hold fewer. This is the deterministic form of
    # "were all units preserved after the join".
    staged, alignment = _unit_layer(state) if state is not None else (None, None)
    if staged is None and alignment is None:
        staged = _largest_layer_rows(layers)
    n = _n_units(ranking)
    if str(result_meta.get("kind", "")) == "number":
        # A quantity has no units to survive a join: the result is one number, and the
        # layers it was computed from are inputs, not a frame it should match row for row.
        checks.append(Check(
            id="data.unit_coverage",
            dimension="data_validity",
            title="Units survived the join",
            verdict="not_checked",
            finding="The result is a single quantity, so there is no unit frame to cover.",
            confidence="low",
        ))
    elif alignment == "units-filtered" and staged is not None and n is not None:
        checks.append(Check(
            id="data.unit_coverage",
            dimension="data_validity",
            title="Units survived the join",
            verdict="pass",
            finding=(
                f"The unit layer was staged with {staged} row(s), wider than the request, and "
                f"the {n} in the result are the rows inside the resolved county."
            ),
            evidence=f"staged={staged}, result={n}, alignment={alignment}",
        ))
    elif alignment == "units-wider" and staged is not None and n is not None:
        checks.append(Check(
            id="data.unit_coverage",
            dimension="data_validity",
            title="Units survived the join",
            verdict="not_checked",
            finding=(
                f"The unit layer was staged with {staged} row(s) and the result has {n}; the "
                "analysis filtered it and nothing in the layer says which rows belong to the "
                "region, so a loss cannot be told from a filter here."
            ),
            evidence=f"staged={staged}, result={n}, alignment={alignment}",
            confidence="low",
            expert_action="Check what the analysis filtered the unit layer by.",
        ))
    elif staged is None or n is None:
        checks.append(Check(
            id="data.unit_coverage",
            dimension="data_validity",
            title="Units survived the join",
            verdict="not_checked",
            finding="Either the staged layers or the ranking were unavailable to this check.",
            confidence="low",
        ))
    else:
        lost = staged - n
        share = lost / staged if staged else 0.0
        # Half the staged units or more "lost" is not a join that dropped them: it is a layer
        # staged wider than the request and filtered in the analysis, which this check cannot
        # tell from a loss and should not call one.
        verdict = "pass" if share <= 0.01 else ("warning" if share <= 0.1 else "fail")
        checks.append(Check(
            id="data.unit_coverage",
            dimension="data_validity",
            title="Units survived the join",
            verdict=verdict,
            finding=(
                f"{staged} unit(s) were staged and {n} appear in the result "
                f"({lost} lost, {share:.1%})."
            ),
            evidence=f"staged={staged}, ranked={n}",
            remedy="The result carries every staged unit, or the drop is explained.",
            expert_action=(
                "" if verdict == "pass" else
                "Check which units were dropped and why. An inner join silently removes units "
                "with no match, and those are often the ones with no data rather than no risk."
            ),
        ))

    return checks


def _missing_share(ranking: Any, column: Any) -> float | None:
    try:
        if ranking is None or not column or column not in ranking.columns:
            return None
        total = len(ranking)
        if total == 0:
            return None
        return float(ranking[column].isna().sum()) / total
    except Exception:  # noqa: BLE001 -- a review must never break a finished run
        return None


def _unit_layer(state: Any) -> tuple[int | None, str | None]:
    """Rows of the staged layer the result's units come from, and how it is aligned."""
    # Several layers can be at the units' resolution; the one that says most is the plain
    # "units" layer that is narrowest or widest against the result, so a dropped unit is seen
    # before a filtered one is explained away.
    found: list[tuple[int, str]] = []
    for layer in (getattr(state, "layers", None) or {}).values():
        alignment = getattr(layer, "alignment", None)
        if alignment in ("units", "units-filtered", "units-wider"):
            try:
                found.append((int(len(layer.data)), alignment))
            except Exception:  # noqa: BLE001
                continue
    if not found:
        return None, None
    plain = [f for f in found if f[1] == "units"]
    if plain:
        return max(plain, key=lambda f: f[0])
    return found[0]


def _largest_layer_rows(layers: dict[str, Any] | None) -> int | None:
    if not layers:
        return None
    counts = [
        int(spec.get("rows", 0))
        for spec in layers.values()
        if isinstance(spec, dict) and isinstance(spec.get("rows"), int)
    ]
    return max(counts) if counts else None


# --------------------------------------------------------------------------------------
# 3 - Spatial consistency
# --------------------------------------------------------------------------------------


def _check_spatial_consistency(
    manifest: Manifest,
    result_meta: dict[str, Any],
    layers: dict[str, Any] | None,
    state: State | None,
) -> list[Check]:
    checks: list[Check] = []

    # -- resolution agreement across staged layers ---------------------------------------
    # Different row counts alone prove nothing (a hazard layer legitimately has a different
    # number of polygons). What matters is joining layers whose identifiers are at different
    # Census resolutions, because that join needs a transformation and usually does not get one.
    resolutions = _layer_resolutions(layers)
    distinct = {r for r in resolutions.values() if r}
    if not resolutions:
        checks.append(Check(
            id="spatial.resolution_agreement",
            dimension="spatial_consistency",
            title="Joined layers share a geographic resolution",
            verdict="not_checked",
            finding="No staged layer metadata was available to this check.",
            confidence="low",
        ))
    else:
        checks.append(Check(
            id="spatial.resolution_agreement",
            dimension="spatial_consistency",
            title="Joined layers share a geographic resolution",
            verdict="pass" if len(distinct) <= 1 else "warning",
            finding=(
                f"All staged layers carry {', '.join(sorted(distinct)) or 'no'} identifiers."
                if len(distinct) <= 1 else
                "Staged layers carry identifiers at more than one resolution: "
                + ", ".join(f"{k}={v}" for k, v in sorted(resolutions.items()) if v)
            ),
            evidence=f"resolutions={resolutions}",
            remedy="Layers are joined at one resolution, or an explicit transformation moves "
                   "between them.",
            expert_action=(
                "" if len(distinct) <= 1 else
                "Check how values were moved between resolutions. A join across resolutions "
                "without an apportionment step silently misallocates the quantity."
            ),
            confidence="medium" if len(distinct) > 1 else "high",
        ))

    # -- expert-approved transformation rule ---------------------------------------------
    quantity_class = _classify_quantity(
        result_meta.get("score_column"), result_meta.get("what")
    )
    alignments = _recorded_alignments(manifest, state)
    if quantity_class is None:
        checks.append(Check(
            id="spatial.transformation_rule",
            dimension="spatial_consistency",
            title="The aggregation follows the approved rule for this quantity",
            verdict="not_checked",
            finding=(
                "The scored quantity could not be classified as extensive (a count or total) "
                "or intensive (a rate, rank or index), so no rule applies."
            ),
            evidence=f"score_column={result_meta.get('score_column')!r}, what={result_meta.get('what')!r}",
            confidence="low",
            basis="heuristic",
        ))
    elif not alignments:
        # No recorded transformation is only a problem when one was needed, which is exactly
        # the multi-resolution case flagged above.
        needed = len(distinct) > 1
        checks.append(Check(
            id="spatial.transformation_rule",
            dimension="spatial_consistency",
            title="The aggregation follows the approved rule for this quantity",
            verdict="warning" if needed else "pass",
            finding=(
                f"The score is {quantity_class}. No aggregation method was recorded"
                + (
                    ", and the staged layers sit at more than one resolution, so one was needed."
                    if needed else
                    ", and none was needed: the layers share a resolution."
                )
            ),
            evidence=f"class={quantity_class}, approved={TRANSFORMATION_RULES[quantity_class]}",
            remedy="An aggregation method is recorded whenever values cross resolutions.",
            expert_action=(
                "Establish how the quantity was aggregated; it is not in the record."
                if needed else ""
            ),
            confidence="medium",
            basis="heuristic",
        ))
    else:
        approved = TRANSFORMATION_RULES[quantity_class]
        forbidden = _FORBIDDEN_TRANSFORMATIONS[quantity_class]
        blob = " ".join(_text(a) for a in alignments)
        violation = [f for f in forbidden if f in blob]
        allowed_hit = [a for a in approved if a in blob]
        # Both halves are word matches -- the quantity's class from its column name, the
        # aggregation from the recorded method's name -- so this is capped to a warning even
        # when it finds a forbidden pairing outright.
        verdict: Verdict = "fail" if violation else ("pass" if allowed_hit else "warning")
        checks.append(Check(
            id="spatial.transformation_rule",
            dimension="spatial_consistency",
            title="The aggregation follows the approved rule for this quantity",
            verdict=verdict,
            finding=(
                f"The score is {quantity_class} and was aggregated by {', '.join(alignments)}, "
                f"which the rules forbid for this class ({', '.join(violation)})."
                if violation else
                f"The score is {quantity_class} and was aggregated by {', '.join(alignments)}."
            ),
            evidence=f"class={quantity_class}, approved={approved}, recorded={alignments}",
            remedy=f"An {quantity_class} quantity is moved by one of: {', '.join(approved)}.",
            expert_action=(
                "Confirm the aggregation is defensible. Summing an intensive quantity, or "
                "averaging an extensive one, produces a number that looks entirely reasonable."
                if verdict != "pass" else ""
            ),
            confidence="medium",
            basis="heuristic",
        ))

    return checks


def _layer_resolutions(layers: dict[str, Any] | None) -> dict[str, str]:
    """What Census resolution each staged layer's identifier field implies."""
    out: dict[str, str] = {}
    if not layers:
        return out
    for name, spec in layers.items():
        if not isinstance(spec, dict):
            continue
        fields = {str(f).upper() for f in spec.get("fields", []) or []}
        if {"BLKGRPCE", "BLOCKGROUP"} & fields:
            out[name] = "block group"
        elif {"TRACT", "TRACTCE", "STCNTY", "STCOFIPS"} & fields or "GEOID" in fields:
            out[name] = "tract"
        elif {"COUNTY", "COUNTYFP"} & fields:
            out[name] = "county"
        else:
            out[name] = ""
    return out


# How a layer relates to the result's identifiers, when that is all the run established.
# None of these is an aggregation method.
_ALIGNMENT_CATEGORIES = frozenset({"units", "lookup", "units-filtered", "units-wider"})
# Words that name a move between resolutions. "weight" alone is not one: a blend weight
# between two objectives is a value choice, not an aggregation.
_TRANSFORMATION_WORDS = ("aggregat", "interpolat", "zonal", "apportion", "areal", "dasymetric", "weighted")


def _recorded_alignments(manifest: Manifest, state: State | None) -> list[str]:
    """Every aggregation the run recorded, from the layers and from the choices."""
    found: list[str] = []
    if state is not None:
        for layer in getattr(state, "layers", {}).values():
            alignment = getattr(layer, "alignment", None)
            if alignment and str(alignment) not in _ALIGNMENT_CATEGORIES:
                found.append(str(alignment))
    for choice in manifest.choices:
        blob = f"{choice.name} {choice.taken}".lower()
        if any(w in blob for w in _TRANSFORMATION_WORDS):
            found.append(f"{choice.name}={choice.taken}")
    return found


# --------------------------------------------------------------------------------------
# 4 - Computational correctness
# --------------------------------------------------------------------------------------


def _check_replay_equality(manifest: Manifest) -> list[Check]:
    """Whether replaying the delivered analysis at its own taken values gave back its answer.

    Read from the manifest, where verification records it. Silent when nothing was recorded: a
    review of a run that was never compared says nothing rather than passing. A mismatch fails,
    because every movement the sweep reports is then a statement about a program that does not
    reproduce the answer it delivered.
    """
    record = getattr(manifest, "replay_equality", None)
    if not record or record.get("verdict") not in ("pass", "fail"):
        return []
    failed = record["verdict"] == "fail"
    detail = ""
    if failed and (record.get("only_delivered") or record.get("only_replayed")):
        detail = (
            f"only delivered: {', '.join(map(str, record.get('only_delivered', [])[:6]))}; "
            f"only replayed: {', '.join(map(str, record.get('only_replayed', [])[:6]))}"
        )
    return [Check(
        id="compute.replay_equality",
        dimension="computational_correctness",
        title="The replay at the taken values reproduces the delivered answer",
        verdict="fail" if failed else "pass",
        finding=str(record.get("reason") or ""),
        evidence=detail,
        remedy="Replaying the analysis with every choice at its taken value gives the delivered set.",
        expert_action=(
            "Do not read the sweep's movements as measurements of the delivered answer: the "
            "analysis does not reproduce it when run again. Find what differs (randomness, a "
            "value the code hard-codes, a choice recorded after the final cell)."
            if failed else ""
        ),
    )]


def _check_computation(result_meta: dict[str, Any], ranking: Any, top_k: list[str] | None) -> list[Check]:
    checks: list[Check] = []
    columns = _columns_of(ranking)
    declared_unit = result_meta.get("unit_column")
    declared_score = result_meta.get("score_column")

    # The declared columns must actually exist. This check was added after a live run declared
    # ``unit_column="TRACTFIPS"`` and shipped a table whose columns were ``unit,score``: every
    # downstream check keyed on the declared name found nothing and reported "not checked",
    # so a result that did not match its own description read as merely unverified rather than
    # as broken. A review that goes quiet on a malformed result is failing at the one job it has.
    missing = [
        name for name in (declared_unit, declared_score)
        if name and columns and name not in columns
    ]
    if columns:
        checks.append(Check(
            id="compute.declared_columns_exist",
            dimension="computational_correctness",
            title="The result matches the columns it declares",
            verdict="pass" if not missing else "fail",
            finding=(
                "The declared unit and score columns are present in the result."
                if not missing else
                f"The run declares {missing} but the result's columns are {columns}. The "
                "delivered table does not match its own description."
            ),
            evidence=f"declared unit={declared_unit!r}, score={declared_score!r}, actual={columns}",
            remedy="save_result names columns that exist in the frame it saves.",
            expert_action=(
                "" if not missing else
                "Do not read the metadata as describing this table; establish what the columns "
                "actually hold before using the ranking."
            ),
        ))

    # Fall back to the real columns so the rest of the checks still run on a mislabelled
    # result. Reporting the mismatch above and then going silent would waste the evidence.
    unit_column = declared_unit if (declared_unit in columns) else _guess_unit_column(columns)
    score_column = declared_score if (declared_score in columns) else _guess_score_column(columns)

    values = _score_values(ranking, score_column)
    if values is None:
        checks.append(Check(
            id="compute.sort_direction",
            dimension="computational_correctness",
            title="The ranking is ordered highest-priority first",
            verdict="not_checked",
            finding="No ranking or no score column was available to this check.",
            confidence="low",
        ))
    else:
        clean = [v for v in values if v is not None and not math.isnan(v)]
        descending = all(a >= b for a, b in pairwise(clean))
        ascending = all(a <= b for a, b in pairwise(clean))
        checks.append(Check(
            id="compute.sort_direction",
            dimension="computational_correctness",
            title="The ranking is ordered highest-priority first",
            verdict="pass" if descending else "fail",
            finding=(
                "Scores decrease down the table, so the first rows are the highest-priority."
                if descending else
                ("Scores *increase* down the table: the ranking is inverted, and the units "
                 "presented as highest priority are the lowest-scoring."
                 if ascending else
                 "Scores are not monotonic down the table, so the result is not sorted.")
            ),
            evidence=f"first={clean[:3]}, last={clean[-3:]}" if clean else "no finite scores",
            remedy="The result is sorted by score, descending.",
            expert_action=(
                "" if descending else
                "Do not read the top of this table as the priority set until the sort "
                "direction is confirmed."
            ),
        ))

        finite = [v for v in values if v is not None and (math.isnan(v) or math.isinf(v))]
        checks.append(Check(
            id="compute.score_finite",
            dimension="computational_correctness",
            title="Every score is a finite number",
            verdict="pass" if not finite else "warning",
            finding=(
                "All scores are finite." if not finite else
                f"{len(finite)} score(s) are NaN or infinite."
            ),
            evidence=f"non_finite={len(finite)} of {len(values)}",
            remedy="No score is NaN or infinite.",
            expert_action=(
                "" if not finite else
                "Check how non-finite scores were ordered; they sort unpredictably."
            ),
        ))

    ids = _observed_unit_ids(ranking, result_meta)
    if not ids:
        checks.append(Check(
            id="compute.duplicate_units",
            dimension="computational_correctness",
            title="Each unit appears once",
            verdict="not_checked",
            finding="No unit identifiers were available to this check.",
            confidence="low",
        ))
    else:
        all_ids = _all_unit_ids(ranking, unit_column)
        duplicates = len(all_ids) - len(set(all_ids)) if all_ids else 0
        checks.append(Check(
            id="compute.duplicate_units",
            dimension="computational_correctness",
            title="Each unit appears once",
            verdict="pass" if duplicates == 0 else "fail",
            finding=(
                "No unit is repeated." if duplicates == 0 else
                f"{duplicates} duplicate unit identifier(s): a one-to-many join was not collapsed."
            ),
            evidence=f"rows={len(all_ids)}, distinct={len(set(all_ids))}",
            remedy="Each unit identifier appears exactly once.",
            expert_action=(
                "" if duplicates == 0 else
                "A duplicated unit is counted more than once in the priority set; re-check the join."
            ),
        ))

    if top_k:
        scored = set(_all_unit_ids(ranking, unit_column))
        stray = [u for u in top_k if scored and str(u) not in scored]
        checks.append(Check(
            id="compute.topk_consistency",
            dimension="computational_correctness",
            title="The priority set is drawn from the scored units",
            verdict="pass" if not stray else "fail",
            finding=(
                f"All {len(top_k)} priority units appear in the scored table."
                if not stray else
                f"{len(stray)} priority unit(s) do not appear in the scored table."
            ),
            evidence=f"top_k={len(top_k)}, stray={stray[:5]}",
            remedy="Every unit in the priority set is one of the scored units.",
            expert_action="" if not stray else "The priority set does not match the ranking it "
                                               "claims to come from.",
        ))

    checks.extend(_check_score_plausibility(score_column, _score_values(ranking, score_column)))
    checks.extend(_check_declared_range(result_meta, score_column, _score_values(ranking, score_column)))
    return checks


def _guess_unit_column(columns: list[str]) -> str | None:
    for candidate in ("unit", "GEOID", "geoid", "TRACTFIPS", "id"):
        if candidate in columns:
            return candidate
    return columns[0] if columns else None


def _guess_score_column(columns: list[str]) -> str | None:
    for candidate in ("score", "value"):
        if candidate in columns:
            return candidate
    return columns[-1] if columns else None


_DECLARED_RANGE = re.compile(
    r"(?<![\d.])(?P<lo>-?\d+(?:\.\d+)?)\s*(?:-|\u2013|to)\s*(?P<hi>-?\d+(?:\.\d+)?)(?![\d.])"
)


def _declared_range(text: Any) -> tuple[float, float] | None:
    """The numeric range a result's own description promises, if it states one.

    "priority score (0-1, higher = higher priority)" declares [0, 1]; "share of population
    (0 to 100)" declares [0, 100]. Only a plain low-to-high pair is read, so a year range or a
    dollar figure with a hyphen does not get taken for a bound: the pair has to be short
    numbers with the low one first, which is how a range is written and a date is not.
    """
    if not text:
        return None
    for match in _DECLARED_RANGE.finditer(str(text)):
        lo, hi = float(match.group("lo")), float(match.group("hi"))
        if lo < hi and abs(lo) <= 100 and abs(hi) <= 100 and (hi - lo) <= 100:
            return lo, hi
    return None


def _check_declared_range(
    result_meta: dict[str, Any], column: Any, values: list[float] | None
) -> list[Check]:
    """A score that leaves the range its description declares is not the score described.

    The case that decided it: a run described its score as "(0-1, higher = higher priority)"
    and delivered five tracts at -699, because a -999 sentinel in the vulnerability index was
    never masked and the blend carried it through. Every downstream reader took the column as
    the index it claimed to be. The description is the analysis's own promise, so holding the
    numbers to it is deterministic: either they are inside it or they are not.
    """
    declared = _declared_range(result_meta.get("what"))
    clean = [v for v in (values or []) if v is not None and not math.isnan(v) and not math.isinf(v)]
    if declared is None or not clean:
        return [Check(
            id="compute.score_within_declared_range",
            dimension="computational_correctness",
            title="The scores stay inside the range their description declares",
            verdict="not_checked",
            finding=(
                "The result's description states no numeric range for the score."
                if declared is None else "No finite scores were available to this check."
            ),
            confidence="low",
        )]
    lo, hi = declared
    outside = [v for v in clean if v < lo or v > hi]
    return [Check(
        id="compute.score_within_declared_range",
        dimension="computational_correctness",
        title="The scores stay inside the range their description declares",
        verdict="pass" if not outside else "fail",
        finding=(
            f"All {len(clean)} scores in {column!r} lie within the declared {lo:g} to {hi:g}."
            if not outside else
            f"{len(outside)} of {len(clean)} scores in {column!r} fall outside the declared "
            f"{lo:g} to {hi:g} (observed {min(clean):g} to {max(clean):g}). A value no index "
            "can produce usually means a sentinel or a unit mismatch was carried into the "
            "score, and every unit ranked near it is misplaced."
        ),
        evidence=f"declared=({lo:g}, {hi:g}), observed=({min(clean):g}, {max(clean):g}), outside={len(outside)}",
        remedy="Mask sentinel values and check units before the score is computed, or describe the score as what it is.",
        expert_action=(
            "" if not outside else
            "Treat the ranking as unreliable until the out-of-range units are explained; do not "
            "read positions near them."
        ),
    )]


def _check_score_plausibility(column: Any, values: list[float] | None) -> list[Check]:
    """Whether the scores look measured or invented.

    Real expected-annual-loss figures over a county's tracts are irregular: they span orders of
    magnitude and almost never land on round numbers. A short, perfectly even sequence of round
    values is the signature of a model writing plausible-looking numbers instead of computing
    them, and it is invisible downstream because every later stage treats the column as data.

    This is a plausibility heuristic, not a proof. A genuine index can legitimately be evenly
    spaced -- a rank, a decile -- so it is reported as a warning that a person should confirm,
    never as a determination that the numbers are fake.
    """
    clean = [v for v in (values or []) if v is not None and not math.isnan(v) and not math.isinf(v)]
    if len(clean) < 3:
        return [Check(
            id="compute.score_plausibility",
            dimension="computational_correctness",
            title="The scores look computed rather than invented",
            verdict="not_checked",
            finding="Fewer than three finite scores were available to this check.",
            confidence="low",
            basis="heuristic",
        )]

    gaps = [round(a - b, 9) for a, b in pairwise(clean)]
    even = len(set(gaps)) == 1 and gaps[0] != 0
    roundish = all(abs(v) >= 1 and float(v).is_integer() and int(v) % 10 == 0 for v in clean)
    suspicious = even and roundish

    return [Check(
        id="compute.score_plausibility",
        dimension="computational_correctness",
        title="The scores look computed rather than invented",
        verdict="warning" if suspicious else "pass",
        finding=(
            f"The {len(clean)} scores in {column!r} are round numbers in a perfectly even "
            f"sequence (constant step of {gaps[0]:g}). Measured quantities over real geography "
            "are almost never regular like this; the column may hold placeholder values rather "
            "than anything the analysis computed."
            if suspicious else
            f"The scores in {column!r} vary irregularly, as measured values do."
        ),
        evidence=f"first={clean[:5]}, distinct_gaps={len(set(gaps))}",
        remedy="Scores come from the data rather than from constants written into the code.",
        expert_action=(
            "Confirm these numbers were computed. Check the analysis code and the source "
            "column they claim to come from before releasing the ranking."
            if suspicious else ""
        ),
        confidence="medium",
        basis="heuristic",
    )]


def _score_values(ranking: Any, column: Any) -> list[float] | None:
    try:
        if ranking is None or not column or column not in ranking.columns:
            return None
        return [float(v) if v is not None else float("nan") for v in ranking[column].tolist()]
    except Exception:  # noqa: BLE001 -- a review must never break a finished run
        return None


def _all_unit_ids(ranking: Any, column: Any) -> list[str]:
    try:
        if ranking is None or not column or column not in ranking.columns:
            return []
        return [str(v) for v in ranking[column].tolist()]
    except Exception:  # noqa: BLE001 -- a review must never break a finished run
        return []


# --------------------------------------------------------------------------------------
# 5 - Uncertainty
# --------------------------------------------------------------------------------------


def _check_uncertainty(manifest: Manifest, sensitivity: Sensitivity | None) -> list[Check]:
    checks: list[Check] = []

    if sensitivity is None:
        checks.append(Check(
            id="uncertainty.floor_measured",
            dimension="uncertainty",
            title="An effect threshold was measured for this run",
            verdict="not_checked",
            finding="No sensitivity decomposition reached this review.",
            confidence="low",
        ))
    elif not sensitivity.noise_floor_measured:
        moved = [e for e in sensitivity.effects if e.movement]
        checks.append(Check(
            id="uncertainty.floor_measured",
            dimension="uncertainty",
            title="An effect threshold was measured for this run",
            verdict="warning",
            finding=(
                "No noise floor was measured for this run, so effects are not compared with one: a "
                "technical choice that moved the priority set is put to a person. "
                "Nothing has been shown to exceed the data's own uncertainty."
            ),
            evidence="noise_floor=not measured",
            remedy="A floor is measured by resampling inputs within their published margins.",
            expert_action=(
                "Treat effect sizes as uncalibrated: there is no measured threshold to read "
                "them against."
            ),
        ))
        checks.append(Check(
            id="uncertainty.effects_above_floor",
            dimension="uncertainty",
            title="Choices that move the answer more than noise does",
            verdict="not_checked",
            finding=(
                f"No floor to compare with; {len(moved)} of {len(sensitivity.effects)} recorded "
                "choice(s) moved the priority set at all."
            ),
            evidence="; ".join(f"{e.choice}: movement={e.movement}" for e in moved[:4]),
            confidence="low",
        ))
    else:
        floor = sensitivity.noise_floor
        checks.append(Check(
            id="uncertainty.floor_measured",
            dimension="uncertainty",
            title="An effect threshold was measured for this run",
            verdict="pass" if floor > 0 else "warning",
            finding=(
                f"The noise floor is {floor:.4f}: movement below this is indistinguishable "
                "from the input data's own margins."
                if floor > 0 else
                "The noise floor is zero, so every effect clears it by construction. Nothing "
                "has been shown to exceed the data's own uncertainty."
            ),
            evidence=f"noise_floor={floor}",
            remedy="A floor is measured by resampling inputs within their published margins.",
            expert_action=(
                "" if floor > 0 else
                "Treat effect sizes as uncalibrated: there is no measured threshold to read "
                "them against."
            ),
        ))

        above = sensitivity.above_floor()
        checks.append(Check(
            id="uncertainty.effects_above_floor",
            dimension="uncertainty",
            title="Choices that move the answer more than noise does",
            verdict="pass",
            finding=(
                f"{len(above)} of {len(sensitivity.effects)} recorded choice(s) move the "
                "priority set by more than the noise floor."
            ),
            evidence="; ".join(f"{e.choice}: movement={e.movement}" for e in above[:4]),
            expert_action=(
                "Read the answer as one position among several: these choices change it by "
                "more than the data's own uncertainty."
                if above else ""
            ),
        ))

    # Whether a floor was measured or not, the decomposition itself is still read.
    if sensitivity is not None:
        checks.append(Check(
            id="uncertainty.decomposition_quality",
            dimension="uncertainty",
            title="The variance decomposition is readable",
            verdict="pass" if (sensitivity.converged and sensitivity.complete_design) else "warning",
            finding=(
                "The decomposition converged over the complete product of alternatives."
                if sensitivity.converged and sensitivity.complete_design else
                f"converged={sensitivity.converged}, complete_design={sensitivity.complete_design}"
                + (f"; {sensitivity.design_gap}" if sensitivity.design_gap else "")
            ),
            evidence=f"converged={sensitivity.converged}, complete={sensitivity.complete_design}",
            remedy="The sweep covers the complete product and the indices converge.",
            expert_action=(
                "" if sensitivity.converged and sensitivity.complete_design else
                "Effect sizes are estimates over a partial design; do not read small "
                "differences between them."
            ),
        ))

    # The escalation that matters most: a value-laden choice nobody was asked about. This is the
    # single strongest reason to hold a result, because no measurement can settle it and the run
    # settled it anyway.
    defaulted = [
        c for c in manifest.choices
        if c.kind is ChoiceKind.VALUE and c.settled_by is Settlement.DEFAULT
    ]
    checks.append(Check(
        id="uncertainty.value_choices_defaulted",
        dimension="uncertainty",
        title="Value-laden choices were put to a person",
        verdict="pass" if not defaulted else "fail",
        finding=(
            "No value-laden choice was left to a default."
            if not defaulted else
            f"{len(defaulted)} value-laden choice(s) were settled by default, not by a person: "
            + ", ".join(c.name for c in defaulted)
        ),
        evidence="; ".join(f"{c.name}={c.taken!r}" for c in defaulted[:4]),
        remedy="Every value-laden choice is answered by a person.",
        expert_action=(
            "" if not defaulted else
            "Decide these yourself before the result is used. They encode what the analysis "
            "is trying to protect, and no measurement settles them."
        ),
    ))

    return checks


# --------------------------------------------------------------------------------------
# 6 - External evidence: declared, not implemented
# --------------------------------------------------------------------------------------


def _check_unrecorded_data_handling(analysis_code: str | None) -> list[Check]:
    """Missing-data and filtering values the delivered code holds as literals.

    The run notes each one when the cell that saves the answer runs, and asks for it to be
    recorded as a choice or marked structural. Whatever is still a literal in the delivered code
    was never varied by the sweep, so the reported robustness says nothing about it.
    """
    check_id = "uncertainty.unrecorded_data_handling"
    title = "Missing-data and filtering decisions are recorded choices"
    if not analysis_code:
        return [Check(
            id=check_id, dimension="uncertainty", title=title, verdict="not_checked",
            finding="The delivered analysis code did not reach this review.", confidence="low",
        )]
    from beacon.agent.data_handling import scan

    found = scan(analysis_code)
    if not found.flagged:
        marked = len(found.structural)
        return [Check(
            id=check_id, dimension="uncertainty", title=title, verdict="pass",
            finding=(
                "Every missing-data or filtering value in the delivered code is read through a "
                "recorded choice"
                + (f" or marked structural ({marked} marked)." if marked else ".")
            ),
        )]
    return [Check(
        id=check_id,
        dimension="uncertainty",
        title=title,
        verdict="warning",
        finding=(
            f"{len(found.flagged)} missing-data or filtering decision(s) in the delivered code "
            "are literals that are neither recorded choices nor marked structural, so the sweep "
            "never varied them and the reported robustness does not cover them."
        ),
        evidence="; ".join(flag.describe() for flag in found.flagged[:10]),
        remedy=(
            "Record each as a choice with its alternatives and read it through "
            "beacon_ws.choice, or mark the line `# structural: <reason>`."
        ),
        expert_action=(
            "Judge whether each listed value could reasonably have been set differently; if it "
            "could, treat the answer's stability as unmeasured along it."
        ),
        confidence="medium",
    )]


#: Values publishers write in place of a number they could not report: the SVI's -999 and its
#: wider variants, and the American Community Survey's negative annotation codes.
PUBLISHER_SENTINELS = frozenset({
    -999.0, -9999.0, -99999.0, -111111111.0, -222222222.0, -333333333.0, -555555555.0,
    -666666666.0, -888888888.0, -999999999.0,
})

#: Calls that, applied to a column, remove or replace a code before it is used.
_MASKING_CALLS = frozenset({
    "replace", "where", "mask", "isin", "clip", "between", "gt", "ge", "lt", "le", "eq", "ne",
})


def _check_sentinel_propagation(
    analysis_code: str | None, layers: dict[str, Any] | None, ranking: Any, meta: dict[str, Any]
) -> list[Check]:
    """Units scored from a publisher's missing-value code in a column the analysis reads.

    A code such as -999 is not a value, and arithmetic on it produces a score that looks like
    any other. For each staged layer, the columns the code reads by name are searched for the
    codes; a unit carrying one in a column the code never masks, and still holding a finite
    score in the delivered ranking, is reported by its id. A column counts as masked when the
    code compares it, replaces values in it or bounds it, or replaces codes across a whole table.
    """
    check_id = "data.sentinel_propagation"
    title = "Publisher missing-value codes do not reach the answer"

    def not_checked(why: str) -> list[Check]:
        return [Check(
            id=check_id, dimension="data_validity", title=title, verdict="not_checked",
            finding=why, confidence="low",
        )]

    if not analysis_code or ranking is None or not layers:
        return not_checked("The analysis code, the ranking or the staged layers did not reach "
                           "this review.")
    import ast

    try:
        tree = ast.parse(analysis_code)
    except SyntaxError:
        return not_checked("The delivered analysis code does not parse.")
    read, masked, masks_all = _columns_read_and_masked(tree)
    if masks_all or not read:
        return [Check(
            id=check_id, dimension="data_validity", title=title, verdict="pass",
            finding=(
                "The code replaces codes across whole tables."
                if masks_all
                else "The code reads no column by name."
            ),
        )]

    scored = _finite_scores(ranking, meta)
    if not scored:
        return not_checked("The delivered ranking holds no finite scores to compare.")
    carrying: dict[str, set[str]] = {}
    looked = 0
    for name, spec in layers.items():
        fields = {str(f) for f in spec.get("fields") or []}
        path = Path(str(spec.get("path") or ""))
        id_column = next(
            (c for c in (meta.get("source_unit_column"), "GEOID", "FIPS", "GEO_ID")
             if c and c in fields),
            None,
        )
        if id_column is None or not (read & fields):
            continue
        # the id column is read alongside, and a code that also subscripts it would ask for it twice
        columns = sorted(((read - masked) & fields) - {id_column})
        if not columns:
            looked += 1
            continue
        if not path.is_file() or spec.get("format") not in ("parquet", "geoparquet"):
            continue
        import pandas as pd

        try:
            frame = pd.read_parquet(path, columns=[id_column, *columns])
        except Exception:  # noqa: BLE001 -- an unreadable layer is not checked, not a crash
            continue
        looked += 1
        for column in columns:
            codes = pd.to_numeric(frame[column], errors="coerce").isin(PUBLISHER_SENTINELS)
            for unit in frame.loc[codes, id_column].astype(str):
                carrying.setdefault(unit, set()).add(f"{name}.{column}")
    if not looked:
        return not_checked("No staged layer could be matched to the ranked units by an id column.")
    hits = sorted(unit for unit in carrying if unit in scored)
    if not hits:
        return [Check(
            id=check_id, dimension="data_validity", title=title, verdict="pass",
            finding="No ranked unit carries a publisher code in a column the code reads unmasked.",
        )]
    return [Check(
        id=check_id,
        dimension="data_validity",
        title=title,
        verdict="fail",
        finding=(
            f"{len(hits)} ranked unit(s) carry a publisher missing-value code in a column the "
            "analysis reads and never masks, and still received a finite score."
        ),
        evidence="; ".join(f"{u}: {', '.join(sorted(carrying[u]))}" for u in hits[:10]),
        remedy=(
            "Mask the codes before computing the score (replace them with a missing value, or "
            "keep only values the quantity can take), through a recorded choice."
        ),
        expert_action="Check the listed units' scores; each was computed from a code, not data.",
    )]


def _columns_read_and_masked(tree: Any) -> tuple[set[str], set[str], bool]:
    """Columns the code reads by name, those it masks, and whether it masks whole tables."""
    import ast

    def names_in(node: Any) -> set[str]:
        found: set[str] = set()
        for child in ast.walk(node):
            if not isinstance(child, ast.Subscript):
                continue
            index = child.slice
            items = index.elts if isinstance(index, (ast.Tuple, ast.List)) else [index]
            found |= {
                i.value for i in items if isinstance(i, ast.Constant) and isinstance(i.value, str)
            }
        return found

    read = names_in(tree)
    masked: set[str] = set()
    masks_all = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            masked |= names_in(node)
        elif isinstance(node, ast.Call):
            if any(k.arg == "na_values" for k in node.keywords):
                masks_all = True
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr not in _MASKING_CALLS:
                continue
            if func.attr == "replace" and not (
                isinstance(func.value, ast.Subscript) and names_in(func.value)
            ):
                masks_all = True
            masked |= names_in(func.value) | {
                n for arg in [*node.args, *(k.value for k in node.keywords)] for n in names_in(arg)
            }
    return read, masked, masks_all


def _finite_scores(ranking: Any, meta: dict[str, Any]) -> set[str]:
    """The ranked units whose score is a finite number."""
    columns = list(getattr(ranking, "columns", []))
    unit = "unit" if "unit" in columns else meta.get("unit_column")
    score = "score" if "score" in columns else meta.get("score_column")
    if unit not in columns or score not in columns:
        return set()
    import pandas as pd

    values = pd.to_numeric(ranking[score], errors="coerce")
    finite = values.notna() & values.abs().ne(float("inf"))
    return {str(u) for u in ranking.loc[finite, unit]}


def _check_external_evidence() -> list[Check]:
    """Reported as unimplemented rather than omitted.

    Triangulating a ranking against FEMA NRI, USGS, NOAA or state assessments is in the design
    and is not built. Leaving the dimension out entirely would let a review read as though
    corroboration had been considered; saying "not checked" costs one line and keeps the
    coverage claim honest. When it is built, the interesting output is not agreement but
    explained disagreement -- a different definition, scale or period is a reason, and only an
    unexplained difference is a problem.
    """
    return [Check(
        id="external.triangulation",
        dimension="external_evidence",
        title="The result was compared against published assessments",
        verdict="not_checked",
        finding="No external corroboration was attempted. Nothing here compares this ranking "
                "against FEMA NRI, USGS, NOAA, CDC or state emergency-management assessments.",
        remedy="Implemented as future work; see this module's docstring.",
        expert_action="If corroboration matters for this decision, check the top-ranked units "
                      "against a published assessment yourself.",
        confidence="high",
        basis="deferred",
    )]


# --------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------


def run(
    manifest: Manifest,
    *,
    state: State | None = None,
    analysis: Analysis | None = None,
    sensitivity: Sensitivity | None = None,
    ranking: Any = None,
    result_meta: dict[str, Any] | None = None,
    layers: dict[str, Any] | None = None,
    top_k: list[str] | None = None,
    extra_findings: list[Finding] | None = None,
    analysis_code: str | None = None,
) -> Review:
    """Review one finished run and recommend what should happen to it.

    Every argument but ``manifest`` is optional, and a check whose inputs are missing reports
    ``not_checked`` rather than passing. So does a check that raises, with the exception as its
    finding; the other checks still run. That is the difference between this and a check that
    simply does not run: an expert can see the gap.

    ``extra_findings`` folds in problems found elsewhere -- the existing critic's output, and
    the code-level checks in :mod:`beacon.agent.verify` -- so one review covers the run rather
    than a reader assembling three lists. ``analysis_code`` is the delivered analysis, the cell
    the sweep replayed; the checks that read code report ``not_checked`` without it.
    """
    meta = dict(result_meta or {})
    layers = _normalise_layers(layers)
    checks: list[Check] = []
    checks += _guarded(
        "task.raised", "task_alignment",
        lambda: _check_task_alignment(manifest, meta, ranking, layers),
    )
    checks += _guarded(
        "data.raised", "data_validity",
        lambda: _check_data_validity(manifest, meta, ranking, layers, state=state),
    )
    checks += _guarded(
        "data.sentinel_propagation", "data_validity",
        lambda: _check_sentinel_propagation(analysis_code, layers, ranking, meta),
    )
    checks += _guarded(
        "spatial.raised", "spatial_consistency",
        lambda: _check_spatial_consistency(manifest, meta, layers, state),
    )
    checks += _guarded(
        "compute.raised", "computational_correctness",
        lambda: _check_computation(meta, ranking, top_k),
    )
    checks += _guarded(
        "compute.replay_equality_raised", "computational_correctness",
        lambda: _check_replay_equality(manifest),
    )
    checks += _guarded(
        "uncertainty.raised", "uncertainty", lambda: _check_uncertainty(manifest, sensitivity)
    )
    checks += _guarded(
        "uncertainty.unrecorded_data_handling", "uncertainty",
        lambda: _check_unrecorded_data_handling(analysis_code),
    )
    checks += _guarded(
        "external.triangulation", "external_evidence", _check_external_evidence
    )

    # The existing critic keeps running. It is deterministic, already trusted, and covers
    # provenance and CRS ground this module does not duplicate; its findings arrive here as
    # checks so an expert reads one list.
    taken = {c.id for c in checks}
    # Only a check that reported a problem covers one. A check that passed, or that looked at
    # nothing, leaves an inherited finding on the same subject as the only report there is.
    reported = {c.id for c in checks if c.verdict in ("fail", "warning")}
    try:
        inherited = legacy_critic.run(manifest, state, analysis, sensitivity)
    except Exception as exc:  # noqa: BLE001 -- one broken check must not end the review
        inherited = []
        checks += [_raised("critic.raised", "data_validity", exc)]
    checks += _inherit(inherited, "critic", taken, reported)
    checks += _inherit(list(extra_findings or []), "verify", taken, reported)

    review = Review(checks=checks, answer=_describe_answer(meta, ranking, top_k))
    review.release = _recommend(review)
    review.summary = _summarise(review)
    review.uncertainty_statement = _uncertainty_statement(sensitivity, review)
    return review


def _guarded(identifier: str, dimension: str, check: Any) -> list[Check]:
    """Run one check, and report it as not checked if it raises.

    A check is code reading a run it has never seen, and the first real run of a new check is
    where it meets the input its author did not picture. One that raises leaves its subject
    unexamined, which is what ``not_checked`` says, and every other check still runs. Without
    this a single exception ended the review, and the run had no review at all.
    """
    try:
        return check()
    except Exception as exc:  # noqa: BLE001 -- one broken check must not end the review
        return [_raised(identifier, dimension, exc)]


def _raised(identifier: str, dimension: str, exc: Exception) -> Check:
    return Check(
        id=identifier,
        dimension=dimension,
        title="A check raised an error, so its subject was not examined",
        verdict="not_checked",
        finding=f"{type(exc).__name__}: {exc}"[:500],
        expert_action="Treat this subject as unexamined for this run.",
        confidence="low",
    )


def _inherit(
    findings: list[Finding], prefix: str, taken: set[str], reported: set[str]
) -> list[Check]:
    """Fold findings from another module in, under ids named for what they are.

    The identifier is ``<prefix>.<check name>``, taken from the finding's own
    :attr:`~beacon.contracts.Finding.code`, so the same problem carries the same id in every
    run. It used to be ``critic.00``, ``critic.01`` -- numbered by position in the list, which
    means a run where one earlier finding happens not to fire renames every finding after it.
    Nobody can aggregate agree/disagree across runs against that.

    ``taken`` is the set of ids already used in this review, updated here so no two rows can
    collide. ``reported`` is the subset of those that came back fail or warning, and is what a
    finding is dropped against: see :data:`_SUPERSEDED_BY`.
    """
    out: list[Check] = []
    for index, finding in enumerate(findings):
        code = str(getattr(finding, "code", "") or "")
        name = code.split(":", 1)[0]
        if _SUPERSEDED_BY.get(name) in reported:
            continue
        # A finding from a producer that has no codes yet falls back to its position, and the
        # id says so rather than looking stable. Silently numbering it ``critic.07`` is the
        # failure this function exists to remove.
        identifier = f"{prefix}.{code}" if code else f"{prefix}.uncoded.{index:02d}"
        # One check can fire more than once on a subject its code does not distinguish. The
        # suffix keeps the rows apart; everything before the "#" is still the failure type.
        base, bump = identifier, 2
        while identifier in taken:
            identifier = f"{base}#{bump}"
            bump += 1
        taken.add(identifier)
        out.append(_from_finding(finding, identifier))
    return out


def _from_finding(finding: Finding, identifier: str) -> Check:
    """Carry a :class:`~beacon.contracts.Finding` in as a check, without re-judging it."""
    verdict = _SEVERITY_TO_VERDICT.get(getattr(finding, "severity", "note"), "warning")
    stage = str(getattr(finding, "stage", "?"))
    name = str(getattr(finding, "code", "") or "").split(":", 1)[0]
    return Check(
        id=identifier,
        dimension=_dimension_for(finding),
        title=f"{stage}: {name.replace('_', ' ')}" if name else f"{stage} check",
        verdict=verdict,
        finding=str(getattr(finding, "message", finding)),
        remedy=str(getattr(finding, "remedy", "") or ""),
        expert_action=(
            str(getattr(finding, "remedy", "") or "Review this finding.")
            if verdict == "fail" else ""
        ),
    )


def _dimension_for(finding: Finding) -> str:
    """Where an inherited finding belongs: from its code, or failing that from its words.

    The word matching is the fallback for a finding whose producer has no codes yet. It is
    crude, and the reason it is not the primary path is that it is keyed on another module's
    message text, which breaks silently the first time that text is reworded.
    """
    name = str(getattr(finding, "code", "") or "").split(":", 1)[0]
    if name in _INHERITED_DIMENSIONS:
        return _INHERITED_DIMENSIONS[name]

    blob = f"{getattr(finding, 'stage', '')} {getattr(finding, 'message', '')}".lower()
    if any(w in blob for w in ("crs", "projection", "mercator", "geographic", "overlap")):
        return "spatial_consistency"
    if any(w in blob for w in ("source", "cache", "fetch", "sentinel", "range", "row count")):
        return "data_validity"
    if any(w in blob for w in ("floor", "effect", "converge", "design", "sensitivity", "robust")):
        return "uncertainty"
    if any(w in blob for w in ("choice", "alternative", "default", "inert", "unread", "binding")):
        return "task_alignment"
    return "computational_correctness"


def _describe_answer(meta: dict[str, Any], ranking: Any, top_k: list[str] | None) -> dict[str, Any]:
    return {
        "units": meta.get("units"),
        "unit_column": meta.get("unit_column"),
        "score_column": meta.get("score_column"),
        "what": meta.get("what"),
        "n_units": _n_units(ranking),
        "top": list(top_k or [])[:10],
    }


def _recommend(review: Review) -> Release:
    """Hold on any failure, caveat on any warning, otherwise release.

    Deliberately not weighted or scored. A single wrong geographic unit invalidates a result
    that is otherwise perfect, so an aggregate that could average that away would be the wrong
    instrument. The expert decides; this only decides whether they are asked.

    Only a deterministic check can produce a failure (:data:`_MAX_VERDICT_BY_BASIS`), so a
    hold always rests on something measured: a source that did not arrive, units lost in a
    join, a table that does not match its own metadata, a value-laden choice nobody was asked
    about. A heuristic can add a caveat and never a hold.

    A batch run answered by the agent's own defaults will hold, every time, on
    ``uncertainty.value_choices_defaulted``. That is the intended reading rather than a
    threshold to tune: those runs exist to be read and marked by a person, and the value
    questions in them are the ones no measurement settles. A demo run where somebody answered
    the same questions releases.
    """
    if review.failures:
        return "hold_for_expert"
    if review.warnings:
        return "release_with_caveats"
    return "release"


def _summarise(review: Review) -> str:
    counts = (len(review.failures), len(review.warnings), len(review.unchecked))
    parts = [f"{len(review.checks)} checks ran"]
    parts.append(f"{counts[0]} failed" if counts[0] else "none failed")
    if counts[1]:
        parts.append(f"{counts[1]} raised a warning")
    if counts[2]:
        parts.append(f"{counts[2]} could not be evaluated")
    tail = (
        " A human expert should review before this result is used."
        if review.release == "hold_for_expert" else
        " Release is recommended with the warnings below noted."
        if review.release == "release_with_caveats" else
        " No issues were found."
    )
    return ", ".join(parts) + "." + tail


def _uncertainty_statement(sensitivity: Sensitivity | None, review: Review) -> str:
    if sensitivity is None:
        return (
            "No sensitivity measurement reached this review, so nothing here says how far the "
            "answer moves under the choices the run made. Treat the ranking as one "
            "configuration, not as a stable result."
        )
    above = sensitivity.above_floor()
    if not sensitivity.noise_floor_measured:
        moved = [e.choice for e in sensitivity.effects if e.movement]
        bits = [
            "No noise floor was measured for this run, so no movement has been compared with the "
            "input data's own margins of error."
        ]
        if moved:
            bits.append(
                f"{len(moved)} choice(s) moved the priority set: {', '.join(moved[:5])}. "
                "The answer is one position among several until a floor says how much of that "
                "is noise."
            )
        if not sensitivity.complete_design:
            bits.append(
                "The design was incomplete, so effect sizes are estimates over fewer "
                "configurations than were enumerated."
            )
        return " ".join(bits)
    bits = [
        (
            f"The measured noise floor is {sensitivity.noise_floor:.4f}; movement smaller "
            "than that is indistinguishable from the input data's own margins of error."
        )
    ]
    if above:
        names = ", ".join(e.choice for e in above[:5])
        bits.append(
            f"{len(above)} choice(s) move the priority set by more than that: {names}. "
            "The answer is one position among several defensible ones."
        )
    else:
        bits.append(
            "No recorded choice moved the priority set by more than the floor, so the ranking "
            "is stable across the alternatives that were varied."
        )
    if not sensitivity.complete_design:
        bits.append(
            "The design was incomplete, so effect sizes are estimates over fewer "
            "configurations than were enumerated."
        )
    return " ".join(bits)


def findings_for(
    manifest: Manifest,
    state: State | None = None,
    analysis: Analysis | None = None,
    sensitivity: Sensitivity | None = None,
) -> list[Finding]:
    """Drop-in replacement for ``critic.run`` returning the review's problems as findings.

    Same positional signature as :func:`beacon.check.critic.run` so the existing call sites
    change by one name. They get the legacy critic's findings plus this module's, which is why
    the substitution is safe: no problem that was reported before stops being reported. Two of
    the critic's findings are dropped as findings (:data:`_SUPERSEDED_BY`) and the problem each
    described is reported by the check here that covers it, under an id that says what it is.
    """
    return run(
        manifest, state=state, analysis=analysis, sensitivity=sensitivity
    ).to_findings()
