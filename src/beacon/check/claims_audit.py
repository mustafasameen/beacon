"""Check a report's claims against the run's own outputs, with fixed rules and no model.

A delivered run is a directory holding ``report.md``; ``answer.json``, which says what the answer
is; ``manifest-<id>.json`` with the recorded choices; ``sweep.csv``, one row per configuration the
sweep ran; ``noise_floor.json``; and ``ranking.csv``. Each claim arrives already linked to what it
is about (:class:`LinkedClaim`), and :func:`audit_claim` decides it from those files alone.

Three verdicts. **consistent**: the files bear the claim out. **inconsistent**: they contradict
it. **undecidable**: these rules cannot settle it, which says something about the rules and
nothing about the claim; something else has to look.

The rules, by kind:

* ``metric_label``: the label names a kind of quantity (money, people, share, index, score, area,
  count), read by explicit word rules, and the column's publisher definition names a different
  one. Undecidable when the column is not in the field dictionary, when its sources disagree, or
  when either side names no kind at all. Never string similarity between label and definition.
  For the answer, when its score column is not in the dictionary, the kind is the one its lineage
  derived (:mod:`beacon.check.lineage`, ``lineage.json``), and undecidable without one.
  :func:`audit_answer_label` checks answer.json's own ``what`` that way, and
  :func:`audit_choice_labels` reads a recorded choice's name as the label of the column it took,
  and the question a person was asked about it as a second, separate label.
* ``robustness``: the output claimed to be stable must be one the sweep measured: the top-k set
  for a ranking, ``answer_value`` for a single number, or the answer as one recorded choice that
  the sweep varied moves. A referent that is not the answer, a recorded choice or a known output
  is undecidable; the known outputs are ``top_k``, ``answer_value``, the columns of
  ``ranking.csv``, the score columns ``answer.json`` names, and the files in the run directory.
  Otherwise the claim is inconsistent when nothing was measured: no sweep.csv, no configuration
  that ran, a known output the sweep did not measure, or a ranking sweep with no ``top_k``
  column. A single-number sweep with no ``answer_value`` column was written before that column
  existed, so the run predates the recorded values and the claim is undecidable, for the answer
  and for a recorded choice alike. A measured output that stayed the same in every configuration
  that ran is consistent when at least two ran; with one there is nothing to compare, so it is
  undecidable. A recorded choice the sweep did not vary, because sweep.csv lacks it or it took
  one level among the configurations that ran, is undecidable. An output that moved is
  undecidable here, because whether it moved too much for the wording is a judgement.
* ``noise_floor``: a statement is read by what it claims. One that quotes a number is compared
  with the floor: a floor computed over top-k sets is inconsistent with a single-number answer,
  a number quoted when no floor was measured is inconsistent, and a number quoted for a measured
  floor is compared with it at the report's precision. One without a number is a disclaimer when
  it says no floor applies or none was measured, and a comparison when it sets the answer or an
  effect against the floor (the word lists are ``FLOOR_DISCLAIMER_PHRASES`` and
  ``FLOOR_COMPARISON_WORDS``). A disclaimer is consistent for a single-number answer or when no
  floor was measured, and inconsistent when a floor was measured for a ranking. A comparison is
  inconsistent when the floor was computed over top-k sets and the answer is a single number, or
  when no floor was measured, and undecidable when a floor was measured for a ranking, because
  whether it holds needs the effects. Any other statement is undecidable.
* ``figure``: the referent is recomputed from the outputs and compared with the stated value at
  the precision the report wrote it to.
* ``spatial`` and ``other``: undecidable.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beacon.check.field_dictionary import FieldDefinition, FieldDictionary
from beacon.check.traceability import _NUMBER, _PERCENT

KINDS = ("metric_label", "robustness", "noise_floor", "figure", "spatial", "other")
VERDICTS = ("consistent", "inconsistent", "undecidable")
QUANTITIES = ("money", "people", "share", "index", "score", "area", "count")


@dataclass
class LinkedClaim:
    claim_id: str
    #: The report sentence or phrase.
    text: str
    #: "metric_label" | "robustness" | "noise_floor" | "figure" | "spatial" | "other"
    kind: str
    #: A column, an output file name, a recorded choice name, or "answer".
    referent: str
    stated_value: float | None = None


@dataclass
class AuditResult:
    claim_id: str
    #: "consistent" | "inconsistent" | "undecidable"
    verdict: str
    reason: str
    evidence: dict = field(default_factory=dict)


def audit_claim(run_dir: Path, claim: LinkedClaim, dictionary: FieldDictionary) -> AuditResult:
    """Decide one claim from the delivered files in ``run_dir``."""
    rules = {
        "metric_label": lambda run: _metric_label(run, claim, dictionary),
        "robustness": lambda run: _robustness(run, claim),
        "noise_floor": lambda run: _noise_floor(run, claim),
        "figure": lambda run: _figure(run, claim),
    }
    rule = rules.get(claim.kind)
    if rule is None:
        return _result(claim, "undecidable", f"no rule decides a {claim.kind!r} claim", {})
    try:
        run = _Run.read(Path(run_dir))
        verdict, reason, evidence = rule(run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _result(
            claim, "undecidable", f"the run's files could not be read: {exc}", {"rule": claim.kind}
        )
    return _result(claim, verdict, reason, {"rule": claim.kind, **evidence})


def _result(claim: LinkedClaim, verdict: str, reason: str, evidence: dict) -> AuditResult:
    return AuditResult(claim_id=claim.claim_id, verdict=verdict, reason=reason, evidence=evidence)


# -- the delivered run -----------------------------------------------------------------------


@dataclass
class _Run:
    directory: Path
    answer: dict[str, Any]
    manifest: dict[str, Any]
    sweep: list[dict[str, str]] | None
    floor: dict[str, Any] | None
    ranking: list[dict[str, str]] | None
    #: ``lineage.json``, the derived answer's measured kind, when it was traced.
    lineage: dict[str, Any] | None = None

    @classmethod
    def read(cls, directory: Path) -> "_Run":
        manifests = sorted(directory.glob("manifest-*.json"))
        return cls(
            directory=directory,
            answer=_json(directory / "answer.json") or {},
            manifest=_json(manifests[-1]) if manifests else {},
            sweep=_rows(directory / "sweep.csv"),
            floor=_json(directory / "noise_floor.json"),
            ranking=_rows(directory / "ranking.csv"),
            lineage=_json(directory / "lineage.json"),
        )

    @property
    def kind(self) -> str:
        return str(self.answer.get("kind") or "ranking")

    @property
    def choices(self) -> dict[str, dict[str, Any]]:
        return {str(c.get("name")): c for c in self.manifest.get("choices") or []}

    @property
    def fetched_sources(self) -> set[str]:
        return {str(f.get("source")) for f in self.manifest.get("fetches") or [] if f.get("ok")}

    @property
    def floor_measured(self) -> bool:
        return bool(self.floor) and self.floor.get("floor") is not None

    @property
    def floor_over_sets(self) -> bool:
        """Whether the delivered floor was computed over top-k sets.

        ``k`` says so directly. A floor written without it still carries its per-draw sets or
        their distances, and those say the same thing.
        """
        markers = ("k", "draw_top_k", "shifts", "places_changed")
        return self.floor_measured and any(key in self.floor for key in markers)


def _json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _header(path: Path) -> list[str]:
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return next(csv.reader(handle), [])


def _rows(path: Path) -> list[dict[str, str]] | None:
    if not path.exists():
        return None
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


# -- metric labels ---------------------------------------------------------------------------

_AREA = (
    r"\barea\b", r"\bsquare (miles?|kilomet(er|re)s?|met(er|re)s?)\b", r"\bsq\.? ?(mi|km|m)\b",
    r"\bkm2\b", r"km²", r"\bacres?\b", r"\bhectares?\b",
)

#: Words that say what form a quantity takes. They decide the kind whatever the quantity is of:
#: a "loss score" is a score and a "share of residents" is a share.
FORM_WORDS: dict[str, tuple[str, ...]] = {
    "share": (
        r"%", r"\bper ?cent(age)?s?\b", r"\bshares?\b", r"\bproportions?\b", r"\bfractions?\b",
        r"\brates?\b", r"\bratios?\b",
    ),
    "score": (r"\bscores?\b", r"\bpercentiles?\b", r"\bratings?\b"),
    "index": (r"\bindex\b", r"\bindices\b", r"\bindexes\b"),
    "area": _AREA,
}

#: Words that say what a quantity is of, read only when no form word is present.
SUBJECT_WORDS: dict[str, tuple[str, ...]] = {
    "money": (
        r"\$", r"\bdollars?\b", r"\busd\b", r"\bcosts?\b", r"\bprices?\b", r"\bincomes?\b",
        r"\bloss(es)?\b", r"\bdamages?\b", r"\bwages?\b",
    ),
    "people": (
        r"\bpeople\b", r"\bpersons?\b", r"\bresidents?\b", r"\bpopulations?\b",
        r"\binhabitants\b", r"\bindividuals\b", r"\blife safety\b", r"\blives\b",
        r"\bfatalit(y|ies)\b", r"\bdeaths?\b", r"\binjur(y|ies)\b", r"\bcasualt(y|ies)\b",
    ),
    "count": (r"\bnumber of\b", r"\bcounts?\b", r"\bhow many\b"),
}

#: The publisher's ``quantity`` field, by the names it is written under.
QUANTITY_NAMES: dict[str, frozenset[str]] = {
    "money": frozenset({"money", "monetary", "currency", "dollars", "usd"}),
    "people": frozenset({"people", "persons", "population", "residents"}),
    "share": frozenset(
        {"share", "percent", "percentage", "proportion", "fraction", "rate", "ratio"}
    ),
    "index": frozenset({"index"}),
    "score": frozenset({"score", "percentile", "rating"}),
    "area": frozenset({"area"}),
    "count": frozenset({"count", "number"}),
}

#: The publisher's ``unit`` field. Only the part before "per" is read, so persons per square
#: mile is people and dollars per person is money; per a bare number is a rate, so a share.
UNIT_WORDS: dict[str, tuple[str, ...]] = {
    "money": (r"\$", r"\bdollars?\b", r"\busd\b"),
    "people": (r"\bpeople\b", r"\bpersons?\b", r"\bresidents?\b", r"\bpopulation\b"),
    "share": (r"%", r"\bper ?cent(age)?\b", r"\bproportion\b", r"\bfraction\b", r"\bratio\b"),
    "area": _AREA,
    "count": (
        r"\bcount\b", r"\bnumber\b", r"\bhouseholds\b", r"\bhousing units\b", r"\bbuildings\b",
        r"\bstructures\b",
    ),
    "index": (r"\bindex\b",),
    "score": (r"\bscore\b", r"\bpoints\b", r"\bpercentile\b"),
}


def label_kinds(text: str) -> set[str]:
    """The kinds of quantity a report's label names: form words first, then subject words.

    A count of people is people: "number of residents" names people, so a count of buildings
    under that label is a different kind of quantity.
    """
    lowered = text.lower()
    form = {k for k, patterns in FORM_WORDS.items() if _any(patterns, lowered)}
    if form:
        return form
    kinds = {k for k, patterns in SUBJECT_WORDS.items() if _any(patterns, lowered)}
    if "people" in kinds:
        kinds.discard("count")
    return kinds


def column_kinds(definition: FieldDefinition) -> set[str]:
    """The kinds of quantity a publisher's definition says a column holds.

    Read from ``quantity`` and from ``unit``, both. Widened by two explicit equivalences: a count
    of people is a count, and an index and a score are both unitless composite measures.
    """
    quantity = definition.quantity.strip().lower()
    kinds = {k for k, names in QUANTITY_NAMES.items() if quantity in names}
    kinds |= unit_kinds(definition.unit)
    if "people" in kinds:
        kinds.add("count")
    if kinds & {"index", "score"}:
        kinds |= {"index", "score"}
    return kinds


def unit_kinds(unit: str) -> set[str]:
    parts = re.split(r"(?:^|\s)per\s+", unit.strip().lower(), maxsplit=1)
    numerator = parts[0]
    if len(parts) == 2 and re.fullmatch(r"[\d,.]+(\s+\w+)?", parts[1].strip()):
        return {"share"}
    return {k for k, patterns in UNIT_WORDS.items() if _any(patterns, numerator)}


def _any(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def _metric_label(run: _Run, claim: LinkedClaim, dictionary: FieldDictionary):
    column = _column_of(run, claim.referent)
    documented = column is not None and bool(dictionary.definitions(column))
    if _is_answer(run, claim.referent) and not documented:
        return _derived_label(run, claim, column)
    if column is None:
        return "undecidable", f"{claim.referent!r} does not name a column", {}
    definitions = dictionary.definitions(column)
    fetched = [d for d in definitions if d.source in run.fetched_sources]
    definitions = fetched or definitions
    if not definitions:
        return "undecidable", f"{column!r} is not in the field dictionary", {"column": column}

    kinds_by_source = {d.source: column_kinds(d) for d in definitions}
    distinct = {frozenset(k) for k in kinds_by_source.values()}
    evidence = {
        "column": column,
        "definitions": [
            {"source": d.source, "definition": d.definition, "unit": d.unit,
             "quantity": d.quantity, "documented_at": d.documented_at}
            for d in definitions
        ],
    }
    if len(distinct) > 1:
        return (
            "undecidable",
            f"{column!r} is defined as different kinds of quantity by "
            f"{', '.join(sorted(kinds_by_source))}",
            evidence,
        )
    documented = set(next(iter(distinct)))
    named = label_kinds(claim.text)
    evidence |= {"label_kinds": sorted(named), "column_kinds": sorted(documented)}
    if not documented:
        return "undecidable", f"the definition of {column!r} names no kind of quantity", evidence
    return _compare_kinds(
        named, documented, f"{column!r}", f"according to {definitions[0].source}", evidence
    )


def _compare_kinds(named: set[str], held: set[str], holder: str, according: str, evidence: dict):
    if not named:
        return "undecidable", "the label names no kind of quantity", evidence
    if named & held:
        return (
            "consistent",
            f"the label names {_listed(named)} and {holder} holds {_listed(held)}",
            evidence,
        )
    return (
        "inconsistent",
        f"the label names {_listed(named)}, but {holder} holds {_listed(held)} {according}",
        evidence,
    )


def _is_answer(run: _Run, referent: str) -> bool:
    return referent in ("answer", "score") or (
        bool(run.answer.get("score_column")) and referent == run.answer.get("score_column")
    )


def _derived_label(run: _Run, claim: LinkedClaim, column: str | None):
    """The answer's label against the kind its lineage measured, for a score no one documents."""
    from beacon.check.lineage import kinds_of

    unnamed = (
        f"the score column {column!r} is not in the field dictionary"
        if column else "the answer names no source column"
    )
    lineage = run.lineage
    if not lineage:
        return (
            "undecidable",
            f"{unnamed}, and its lineage was not traced (beacon lineage writes lineage.json)",
            {"column": column},
        )
    evidence = {
        "column": column,
        "lineage": {
            "derived_kind": lineage.get("derived_kind"),
            "degrees": lineage.get("degrees") or {},
            "inputs": [c.get("column") for c in lineage.get("candidates") or [] if c.get("input")],
            "reason": lineage.get("reason", ""),
        },
    }
    held = kinds_of(lineage.get("derived_kind"))
    if not held:
        return (
            "undecidable",
            f"{unnamed}, and its lineage derived no kind: {lineage.get('reason') or 'unknown'}",
            evidence,
        )
    named = label_kinds(claim.text)
    evidence |= {"label_kinds": sorted(named), "column_kinds": sorted(held)}
    return _compare_kinds(
        named, held, "the answer", f"as its lineage derived it ({lineage['derived_kind']})",
        evidence,
    )


def audit_answer_label(run_dir: Path, dictionary: FieldDictionary) -> AuditResult | None:
    """answer.json's own ``what`` audited as the answer's label, as claim ``answer.what``.

    ``None`` when there is no ``what`` to audit, including when answer.json cannot be read.
    """
    try:
        answer = _json(Path(run_dir) / "answer.json") or {}
    except (OSError, ValueError):
        return None
    what = str(answer.get("what") or "").strip() if isinstance(answer, dict) else ""
    if not what:
        return None
    return audit_claim(
        Path(run_dir), LinkedClaim("answer.what", what, "metric_label", "answer"), dictionary
    )


def audit_choice_labels(run_dir: Path, dictionary: FieldDictionary) -> list[AuditResult]:
    """Each recorded choice that took a documented column, its name audited as that column's label.

    A choice named ``life_safety_metric`` that took a dollar column has labelled a money column as
    people, whatever its report says later. Only choices whose taken value is a column the field
    dictionary documents for a source the run fetched are audited. The label is the choice's name
    with underscores read as spaces, as claim ``choice.<name>``. When a person was asked, the
    question they were shown is audited as its own claim, ``choice.<name>.question``, and the two
    verdicts stand apart: the kinds the two texts name are never pooled. The rationale is never
    read; it is the agent's own account. Each alternative that is a documented column is audited
    the same way, and the evidence says whether any of them holds a kind the label names: a choice
    that offered no column of the right kind could not have been answered consistently. A run
    whose files cannot be read has no choices to audit.
    """
    try:
        run = _Run.read(Path(run_dir))
    except (OSError, ValueError):
        return []
    fetched = sorted(run.fetched_sources)
    results = []
    for choice in run.manifest.get("choices") or []:
        taken = choice.get("taken")
        if not isinstance(taken, str) or not dictionary.definitions(taken, fetched):
            continue
        name = str(choice.get("name") or "")
        alternatives = choice.get("alternatives") or []
        label = " ".join(name.replace("_", " ").split())
        results.append(
            _choice_label(run, dictionary, f"choice.{name}", name, label, taken, alternatives)
        )
        question = str(choice.get("question") or "").strip()
        if question and choice.get("settled_by") == "human":
            results.append(_choice_label(
                run, dictionary, f"choice.{name}.question", name, question, taken, alternatives
            ))
    return results


def _choice_label(
    run: _Run,
    dictionary: FieldDictionary,
    claim_id: str,
    name: str,
    label: str,
    taken: str,
    alternatives: list[Any],
) -> AuditResult:
    """One text a choice gives the column it took, audited against it and its alternatives."""
    claim = LinkedClaim(claim_id, label, "metric_label", taken)
    verdict, reason, evidence = _metric_label(run, claim, dictionary)
    named = set(evidence.get("label_kinds") or [])
    offered = []
    for alternative in alternatives:
        if not isinstance(alternative, str) or not dictionary.definitions(alternative):
            continue
        other = LinkedClaim(claim_id, label, "metric_label", alternative)
        alt_verdict, _reason, alt_evidence = _metric_label(run, other, dictionary)
        offered.append({
            "column": alternative,
            "verdict": alt_verdict,
            "column_kinds": alt_evidence.get("column_kinds") or [],
        })
    matching = [o["column"] for o in offered if named & set(o["column_kinds"])]
    if named:
        reason += (
            f"; the alternatives {', '.join(matching)} hold {_listed(named)}"
            if matching
            else f"; no offered alternative is a {_listed(named)} column"
        )
    evidence |= {
        "label": label,
        "choice": name,
        "alternatives": offered,
        "alternative_matches_label": bool(matching),
    }
    return _result(claim, verdict, reason, {"rule": "metric_label", **evidence})


def _column_of(run: _Run, referent: str) -> str | None:
    """The source column a label is about: the score column's own name for the answer."""
    source_score = run.answer.get("source_score_column")
    if referent in ("answer", "score", run.answer.get("score_column")):
        return str(source_score) if source_score else None
    if referent.endswith((".csv", ".json", ".md", ".png", ".geojson")):
        return None
    return referent or None


def _listed(kinds: set[str]) -> str:
    return " or ".join(sorted(kinds))


# -- robustness ------------------------------------------------------------------------------

#: Columns of sweep.csv that are not recorded choices.
_SWEEP_OUTPUTS = ("ok", "top_k", "answer_value")


def _robustness(run: _Run, claim: LinkedClaim):
    measured = "answer_value" if run.kind == "number" else "top_k"
    described = "the single number" if measured == "answer_value" else "the top-k set"
    referent = claim.referent
    measurable = referent in ("answer", measured) or referent in run.choices
    if not measurable and referent not in _known_outputs(run):
        return (
            "undecidable",
            f"{referent!r} names no output, column or recorded choice",
            {"measured": measured},
        )
    if run.sweep is None:
        return "inconsistent", "no sweep.csv was delivered, so no output was measured", {}
    ran = [row for row in run.sweep if _truthy(row.get("ok"))]
    if not ran:
        return "inconsistent", "no configuration of the sweep ran", {"configurations": 0}

    if referent in ("answer", measured):
        unrecorded = _unrecorded(ran, measured, described, {})
        if unrecorded:
            return unrecorded
        return _stability([_output(row, measured) for row in ran], described, measured)

    if referent in run.choices:
        return _stable_under(run, ran, referent, measured, described)

    return (
        "inconsistent",
        f"the sweep measured {described}; {referent!r} is not an output it measured",
        {"measured": measured},
    )


def _known_outputs(run: _Run) -> set[str]:
    """Every name a robustness claim can use for an output of the run.

    The two outputs a sweep can record, the columns of ``ranking.csv``, the score columns that
    ``answer.json`` names, and the name of every file delivered in the run directory.
    """
    names: set[Any] = {"top_k", "answer_value"}
    names |= {run.answer.get("score_column"), run.answer.get("source_score_column")}
    names |= set(_header(run.directory / "ranking.csv"))
    names |= {path.name for path in run.directory.iterdir() if path.is_file()}
    return {str(name) for name in names if name}


def _unrecorded(ran: list, measured: str, described: str, evidence: dict):
    """The verdict when sweep.csv has no column for the output it measures, else ``None``.

    A single number is recorded as ``answer_value``; a sweep written before that column existed
    has none, which says nothing about the claim, so that case is undecidable.
    """
    if measured in ran[0]:
        return None
    evidence = {**evidence, "columns": sorted(ran[0])}
    if measured == "answer_value":
        return "undecidable", "this run predates the recorded values", evidence
    return (
        "inconsistent",
        f"sweep.csv records no {measured}, so {described} was not measured",
        evidence,
    )


def _stability(outputs: list[Any], described: str, measured: str):
    if len(outputs) == 1:
        return (
            "undecidable",
            "only one configuration of the sweep ran, so there is nothing to compare "
            f"{described} with",
            {"configurations": 1},
        )
    if measured == "answer_value" and all(output is None for output in outputs):
        return (
            "undecidable",
            "this run predates the recorded values: no configuration recorded its number",
            {"configurations": len(outputs)},
        )
    distinct = _distinct(outputs)
    evidence: dict[str, Any] = {"configurations": len(outputs), "distinct_outputs": len(distinct)}
    if len(distinct) == 1:
        return "consistent", f"{described} was the same in all {len(outputs)} configurations", (
            evidence
        )
    if measured == "top_k":
        common = Counter(outputs).most_common(1)[0][0]
        evidence["same_as_most_common"] = sum(1 for o in outputs if o == common)
        evidence["smallest_overlap_with_most_common"] = min(
            len(o & common) / len(common) if common else 1.0 for o in outputs
        )
    else:
        values = [o for o in outputs if o is not None]
        evidence["min"], evidence["max"] = (min(values), max(values)) if values else (None, None)
    return (
        "undecidable",
        f"{described} took {len(distinct)} different values across {len(outputs)} "
        "configurations; whether that is stable enough for the wording is not a rule",
        evidence,
    )


def _stable_under(run: _Run, ran: list, choice: str, measured: str, described: str):
    levels = {row[choice] for row in ran} if choice in ran[0] else set()
    if len(levels) < 2:
        return (
            "undecidable",
            f"the sweep did not vary {choice!r}",
            {"choice": choice, "levels": sorted(levels)},
        )
    unrecorded = _unrecorded(ran, measured, described, {"choice": choice})
    if unrecorded:
        return unrecorded
    others = [c for c in ran[0] if c not in _SWEEP_OUTPUTS and c != choice]
    groups: dict[tuple, list[Any]] = {}
    for row in ran:
        groups.setdefault(tuple(row[c] for c in others), []).append(
            (row[choice], _output(row, measured))
        )
    compared = [g for g in groups.values() if len({level for level, _ in g}) > 1]
    evidence: dict[str, Any] = {"choice": choice, "levels": sorted(levels)}
    if not compared:
        return (
            "undecidable",
            f"no two configurations that ran differ only in {choice!r}",
            evidence,
        )
    moved = sum(1 for g in compared if len(_distinct([o for _, o in g])) > 1)
    evidence |= {"comparisons": len(compared), "comparisons_that_moved": moved}
    if moved == 0:
        return (
            "consistent",
            f"{described} did not move when only {choice!r} changed, in all {len(compared)} "
            "comparisons the sweep allows",
            evidence,
        )
    return (
        "undecidable",
        f"{described} moved in {moved} of {len(compared)} comparisons where only {choice!r} "
        "changed; whether that is stable enough for the wording is not a rule",
        evidence,
    )


def _output(row: dict[str, str], measured: str) -> Any:
    raw = row.get(measured)
    if measured == "top_k":
        return frozenset(u for u in str(raw or "").split("|") if u)
    try:
        return float(raw) if raw not in (None, "") else None
    except ValueError:
        return None


def _distinct(outputs: list[Any]) -> list[Any]:
    found: list[Any] = []
    for output in outputs:
        if not any(_same(output, seen) for seen in found):
            found.append(output)
    return found


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


# -- noise floor -----------------------------------------------------------------------------


#: Words that say a sentence sets the answer or an effect against the floor. An explicit rule,
#: covered by tests, matched as whole words without regard to case.
FLOOR_COMPARISON_WORDS: tuple[str, ...] = (
    r"\b(below|under|within|inside|above|beyond)\b",
    r"\bexceed(s|ed)?\b",
    r"\bclear(s|ed)\b",
    r"\bnear (the )?(noise )?floor\b",
)

#: Phrases that say no floor applies to the answer or that none was measured. An explicit rule,
#: covered by tests, matched as whole words without regard to case.
FLOOR_DISCLAIMER_PHRASES: tuple[str, ...] = (
    r"\bno (noise )?floor\b",
    r"\bnone was (measured|computed)\b",
    r"\bnot (been )?(measured|computed)\b",
    r"\b(cannot|can not|could not) be (measured|computed)\b",
    r"\b(does|do) not apply\b",
    r"\bnot applicable\b",
)


def _noise_floor(run: _Run, claim: LinkedClaim):
    """Decide a statement about the noise floor by what it claims.

    A statement that quotes a number is compared with the floor. One without a number is a
    disclaimer when it says no floor applies or none was measured, and a comparison when it sets
    the answer or an effect against the floor. A sentence that does both is read as a disclaimer.
    """
    evidence: dict[str, Any] = {
        "answer_kind": run.kind,
        "floor": (run.floor or {}).get("floor"),
        "floor_reason": (run.floor or {}).get("reason"),
    }
    if claim.stated_value is not None:
        return _quoted_floor(run, claim, evidence)
    lowered = claim.text.lower()
    if _any(FLOOR_DISCLAIMER_PHRASES, lowered):
        return _floor_disclaimer(run, evidence)
    if _any(FLOOR_COMPARISON_WORDS, lowered):
        return _floor_comparison(run, evidence)
    return (
        "undecidable",
        "the statement quotes no number, and neither disclaims a floor nor compares with one",
        evidence,
    )


def _quoted_floor(run: _Run, claim: LinkedClaim, evidence: dict):
    if run.floor_over_sets and run.kind == "number":
        return _set_floor_for_a_number(run, evidence)
    if not run.floor_measured:
        return (
            "inconsistent",
            f"the report quotes a floor of {claim.stated_value:g}, but no floor was measured"
            + _why_not_measured(run),
            evidence,
        )
    return _compare(claim, float(run.floor["floor"]), "noise_floor.json", evidence)


def _floor_disclaimer(run: _Run, evidence: dict):
    if run.kind != "number" and run.floor_measured:
        reason = (
            "the report says no floor applies or was measured, but noise_floor.json holds a "
            f"floor of {float(run.floor['floor']):g}"
        )
        return "inconsistent", reason, evidence
    if run.floor_measured:
        return (
            "consistent",
            "the answer is a single number, and the report says no floor applies to it",
            evidence,
        )
    return "consistent", "no floor was measured" + _why_not_measured(run), evidence


def _floor_comparison(run: _Run, evidence: dict):
    if run.floor_over_sets and run.kind == "number":
        return _set_floor_for_a_number(run, evidence)
    if not run.floor_measured:
        return (
            "inconsistent",
            "the report compares with a floor that was not measured" + _why_not_measured(run),
            evidence,
        )
    reason = (
        "a floor was measured, but whether the comparison holds needs the effects, which these "
        "rules do not read"
    )
    return "undecidable", reason, evidence


def _set_floor_for_a_number(run: _Run, evidence: dict):
    evidence["k"] = run.floor.get("k")
    return (
        "inconsistent",
        "the delivered floor was computed over top-k sets, and the answer is a single "
        "number, which has no set for a floor to measure",
        evidence,
    )


def _why_not_measured(run: _Run) -> str:
    reason = (run.floor or {}).get("reason")
    return f" ({reason})" if reason else ""


# -- figures ---------------------------------------------------------------------------------


def _figure(run: _Run, claim: LinkedClaim):
    if claim.stated_value is None:
        return "undecidable", "the claim states no value", {}
    referent = claim.referent
    if referent == "answer":
        if run.kind != "number" or run.answer.get("value") is None:
            return "undecidable", "a ranked answer has no single figure", {}
        return _compare(claim, float(run.answer["value"]), "answer.json", {})
    if referent in ("noise_floor", "noise_floor.json", "floor"):
        if not run.floor_measured:
            return _noise_floor(run, claim)
        return _compare(claim, float(run.floor["floor"]), "noise_floor.json", {})
    if referent in run.choices:
        taken = run.choices[referent].get("taken")
        if isinstance(taken, bool) or not isinstance(taken, (int, float)):
            return "undecidable", f"{referent!r} was not set to a number", {"taken": taken}
        return _compare(claim, float(taken), "the manifest", {"choice": referent})
    if referent == "ranking.csv" and run.ranking is not None:
        return _compare(claim, float(len(run.ranking)), "ranking.csv", {"counted": "units"})
    if referent == "sweep.csv" and run.sweep is not None:
        total = float(len(run.sweep))
        ran = float(sum(1 for row in run.sweep if _truthy(row.get("ok"))))
        verdict, reason, evidence = _compare(claim, total, "sweep.csv", {"counted": "rows"})
        if verdict == "consistent" or ran == total:
            return verdict, reason, evidence
        return _compare(claim, ran, "sweep.csv", {"counted": "configurations that ran"})
    if _column_of(run, referent) == run.answer.get("source_score_column") and run.ranking:
        return _unit_score(run, claim)
    return "undecidable", f"no rule recomputes {referent!r} from the outputs", {}


def _unit_score(run: _Run, claim: LinkedClaim):
    """A score quoted for one unit, when the sentence names exactly one ranked unit."""
    named = [row for row in run.ranking or [] if row.get("unit") and _mentions(claim.text, row)]
    if len(named) != 1:
        return (
            "undecidable",
            "the sentence does not name exactly one ranked unit",
            {"units_named": [row.get("unit") for row in named]},
        )
    unit = named[0]["unit"]
    return _compare(claim, float(named[0]["score"]), "ranking.csv", {"unit": unit})


def _mentions(text: str, row: dict[str, str]) -> bool:
    """Whether ``text`` names this unit as a whole token, not as part of a longer id."""
    return re.search(rf"(?<![\w.]){re.escape(row['unit'])}(?![\w.])", text) is not None


# -- comparing at the report's precision -----------------------------------------------------

_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12}
_SCALE_AFTER = re.compile(r"\s*(thousand|million|billion|trillion|bn\b|k\b)", re.IGNORECASE)


@dataclass(frozen=True)
class _Written:
    """A number as the report wrote it: its digits, its scale word and any percent sign."""

    token: str
    value: float
    decimals: int
    scale: float
    percent: bool


def written_forms(text: str) -> list[_Written]:
    """Every number in ``text`` with the precision, scale and percent it was written with."""
    forms = []
    for match in _NUMBER.finditer(text or ""):
        token = match.group(0)
        try:
            base = float(token.replace(",", ""))
        except ValueError:
            continue
        before = text[: match.start()]
        if before.endswith(("-", "−")):
            base = -base
        after = text[match.end():]
        scale_match = _SCALE_AFTER.match(after)
        scale = _SCALES[scale_match.group(1).lower()] if scale_match else 1.0
        percent = after.lstrip().lower().startswith(_PERCENT)
        decimals = len(token.partition(".")[2]) if "e" not in token.lower() else 6
        forms.append(_Written(token, base, decimals, scale, percent))
    return forms


def _compare(claim: LinkedClaim, actual: float, source: str, evidence: dict):
    """Whether ``actual`` is what the report wrote, to the places it wrote it to.

    Half a unit in the last place written: "0.12" holds anything from 0.115 to 0.125. A percent
    sign allows the value to be a fraction written as a percentage, and a scale word ("1.2
    million") is applied before the places are counted.
    """
    stated = float(claim.stated_value) if claim.stated_value is not None else math.nan
    written = next(
        (
            w for w in written_forms(claim.text)
            if math.isclose(w.value, stated, rel_tol=1e-9)
            or math.isclose(w.value * w.scale, stated, rel_tol=1e-9)
        ),
        None,
    )
    if written is None:
        text = repr(stated)
        places = len(text.partition(".")[2]) if "." in text and "e" not in text else 0
        written = _Written(text, stated, places, 1.0, False)
    target = written.value * written.scale
    tolerance = 0.5 * (10 ** -written.decimals) * written.scale + 1e-12
    candidates = [actual, actual * 100] if written.percent else [actual]
    evidence = {
        **evidence,
        "stated": stated,
        "written": written.token,
        "places": written.decimals,
        "recomputed": actual,
        "from": source,
    }
    if any(abs(candidate - target) <= tolerance for candidate in candidates):
        return (
            "consistent",
            f"{source} gives {actual:g}, which the report writes as {written.token}",
            evidence,
        )
    return (
        "inconsistent",
        f"{source} gives {actual:g}, which does not round to the {written.token} the report "
        "states",
        evidence,
    )
