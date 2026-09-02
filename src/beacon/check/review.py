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

**Findings carry stable identifiers** (``task.region_matches_prompt`` and so on) because the
calibration plan is for several experts to read finished runs and mark agree/disagree on each
finding. That only aggregates into a per-failure-type picture if the same check has the same
name in every run, so the identifier is part of the contract, not a display detail.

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

#: Maps a critic severity onto a review verdict. ``blocking`` is a fail because the existing
#: critic only uses it for things that make the result unsafe to read as-is.
_SEVERITY_TO_VERDICT: dict[str, Verdict] = {
    "blocking": "fail",
    "warning": "warning",
    "note": "pass",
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
                lines.append(f"**[{tag}] {c.title}** (`{c.id}`, {c.basis}, {c.confidence} confidence)")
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
        checks.append(Check(
            id="task.hazard_matches_prompt",
            dimension="task_alignment",
            title="The hazard analysed is the hazard requested",
            verdict="pass" if not missing else "fail",
            finding=(
                f"The request asks about {', '.join(wanted)} and the analysis uses columns or "
                f"sources for {', '.join(seen)}."
                if not missing else
                f"The request asks about {', '.join(missing)}, but nothing in the result "
                f"columns, staged layers or fetched sources evidences that hazard."
            ),
            evidence=f"score_column={result_meta.get('score_column')!r}, what={result_meta.get('what')!r}",
            remedy="A column or source specific to the requested hazard reaches the result.",
            expert_action=(
                "" if not missing else
                f"Verify the result actually measures {', '.join(missing)} and not a different "
                "hazard; a plausible-looking ranking for the wrong hazard is not detectable "
                "from the numbers alone."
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
            f"{len(failed)} required source(s) never arrived: "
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
    staged = _largest_layer_rows(layers)
    n = _n_units(ranking)
    if staged is None or n is None:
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


def _recorded_alignments(manifest: Manifest, state: State | None) -> list[str]:
    """Every aggregation the run recorded, from the layers and from the choices."""
    found: list[str] = []
    if state is not None:
        for layer in getattr(state, "layers", {}).values():
            alignment = getattr(layer, "alignment", None)
            if alignment:
                found.append(str(alignment))
    for choice in manifest.choices:
        blob = f"{choice.name} {choice.taken}".lower()
        if any(w in blob for w in ("aggregat", "weight", "interpolat", "zonal", "join", "reduce", "apportion")):
            found.append(f"{choice.name}={choice.taken}")
    return found


# --------------------------------------------------------------------------------------
# 4 - Computational correctness
# --------------------------------------------------------------------------------------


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
) -> Review:
    """Review one finished run and recommend what should happen to it.

    Every argument but ``manifest`` is optional, and a check whose inputs are missing reports
    ``not_checked`` rather than passing. That is the difference between this and a check that
    simply does not run: an expert can see the gap.

    ``extra_findings`` folds in problems found elsewhere -- the existing critic's output, and
    the code-level checks in :mod:`beacon.agent.verify` -- so one review covers the run rather
    than a reader assembling three lists.
    """
    meta = dict(result_meta or {})
    layers = _normalise_layers(layers)
    checks: list[Check] = []
    checks += _check_task_alignment(manifest, meta, ranking, layers)
    checks += _check_data_validity(manifest, meta, ranking, layers)
    checks += _check_spatial_consistency(manifest, meta, layers, state)
    checks += _check_computation(meta, ranking, top_k)
    checks += _check_uncertainty(manifest, sensitivity)
    checks += _check_external_evidence()

    # The existing critic keeps running. It is deterministic, already trusted, and covers
    # provenance and CRS ground this module does not duplicate; its findings arrive here as
    # checks so an expert reads one list.
    for index, finding in enumerate(legacy_critic.run(manifest, state, analysis, sensitivity)):
        checks.append(_from_finding(finding, f"critic.{index:02d}"))
    for index, finding in enumerate(extra_findings or []):
        checks.append(_from_finding(finding, f"verify.{index:02d}"))

    review = Review(checks=checks, answer=_describe_answer(meta, ranking, top_k))
    review.release = _recommend(review)
    review.summary = _summarise(review)
    review.uncertainty_statement = _uncertainty_statement(sensitivity, review)
    return review


def _from_finding(finding: Finding, identifier: str) -> Check:
    """Carry a :class:`~beacon.contracts.Finding` in as a check, without re-judging it."""
    verdict = _SEVERITY_TO_VERDICT.get(getattr(finding, "severity", "note"), "warning")
    return Check(
        id=identifier,
        dimension=_dimension_for(finding),
        title=f"{getattr(finding, 'stage', '?')} check",
        verdict=verdict,
        finding=str(getattr(finding, "message", finding)),
        remedy=str(getattr(finding, "remedy", "") or ""),
        expert_action=(
            str(getattr(finding, "remedy", "") or "Review this finding.")
            if verdict == "fail" else ""
        ),
    )


def _dimension_for(finding: Finding) -> str:
    """Where an inherited finding belongs, from the words it uses.

    Crude on purpose. The alternative is a lookup table keyed on the other module's message
    text, which breaks silently the first time that text is reworded.
    """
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
    the substitution is safe: nothing that was reported before stops being reported.
    """
    return run(
        manifest, state=state, analysis=analysis, sensitivity=sensitivity
    ).to_findings()
