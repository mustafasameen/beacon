"""Held-out evidence about the analyst's judgement calls, handed to a run as a file.

The evidence is computed offline, by a tool that is not in this repository, from other counties'
earlier floods: for each family of decisions (which exposure measure, how to put measures on a
common scale, and so on) it scores every alternative by how well the ranking it gives would have
picked the tracts that were hit later. A request carries the path of that file; this module
checks the file, renders it as one block of text for the system prompt, and checks the tags a
BEACON-arm run puts on its recorded choices to say which family each belongs to.

Nothing here touches the network or a model. The block is a pure function of the file, so the
two arms that show it show the same words, and ``evidence_block.txt`` in a run directory is
exactly what the run was shown.

The file::

    {"version": 1, "as_of": "YYYY-MM-DD", "county": "<5-digit FIPS>",
     "outcome": "<text>", "metric": "<text>", "n_events": int, "n_counties": int,
     "families": {"<family key>": {"question": "<text>",
         "alternatives": {"<alt key>": {"label": "<text>", "mean": float, "lo": float,
                                        "hi": float}},
         "not_beaten": ["<alt key>", ...]}}}

See ``docs/evidence_arm.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FIPS = re.compile(r"\d{5}")

#: Appended after the evidence block in the BEACON arm and nowhere else.
CHECKLIST = (
    "Before you write the analysis code, record each of these decisions with record_choice, "
    "with its alternatives, wherever your analysis makes it: which exposure measure; which "
    "flood components (riverine or inland, coastal, or both); how measures are put on a "
    "common scale before they are combined (percentile rank, min-max, z-score, log then "
    "min-max); the weights of any combination; how missing values are handled; which tracts "
    "are excluded; and, when the request asks about people, which vulnerability or capacity "
    "measure. The request fixes what is to be predicted, so a choice among measures of it is "
    "technical, not a value choice. When a decision belongs to a family in the evidence "
    "above, set evidence_family and map every value you list to the library's name for it in "
    "library_alternatives."
)


class EvidenceError(ValueError):
    """The evidence file is not what the schema says, or a tag does not fit it."""


# -- reading and checking the file -------------------------------------------------------------


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceError(f"{where} must be non-empty text; got {value!r}")
    return value


def _count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EvidenceError(f"{where} must be a whole number of at least 1; got {value!r}")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{where} must be a number; got {value!r}")
    if not math.isfinite(value):
        raise EvidenceError(f"{where} must be finite; got {value!r}")
    return float(value)


def _object(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{where} must be an object; got {type(value).__name__}")
    return value


def validate_evidence(ev: Any, *, source: str = "evidence") -> dict[str, Any]:
    """Return ``ev`` if it fits the schema; raise :class:`EvidenceError` naming the first misfit.

    Keys the schema does not name are allowed and ignored. Counts must be whole numbers of at
    least 1, an interval needs ``lo <= hi``, and every ``not_beaten`` entry must be an
    alternative of its own family.
    """
    ev = _object(ev, source)
    for key in ("version", "as_of", "county", "outcome", "metric", "n_events", "n_counties",
                "families"):
        if key not in ev:
            raise EvidenceError(f"{source}: missing {key!r}")
    if isinstance(ev["version"], bool) or ev["version"] != SCHEMA_VERSION:
        raise EvidenceError(f"{source}: version must be {SCHEMA_VERSION}; got {ev['version']!r}")
    as_of = ev["as_of"]
    if not (isinstance(as_of, str) and _ISO_DATE.fullmatch(as_of)):
        raise EvidenceError(f"{source}: as_of must be an ISO date such as 2024-09-20; got {as_of!r}")
    try:
        date.fromisoformat(as_of)
    except ValueError as exc:
        raise EvidenceError(f"{source}: as_of is not a calendar date ({as_of!r})") from exc
    county = ev["county"]
    if not (isinstance(county, str) and _FIPS.fullmatch(county)):
        raise EvidenceError(f"{source}: county must be a 5-digit FIPS code; got {county!r}")
    _text(ev["outcome"], f"{source}: outcome")
    _text(ev["metric"], f"{source}: metric")
    _count(ev["n_events"], f"{source}: n_events")
    _count(ev["n_counties"], f"{source}: n_counties")

    families = _object(ev["families"], f"{source}: families")
    if not families:
        raise EvidenceError(f"{source}: families is empty")
    for family_key, family in families.items():
        where = f"{source}: families.{family_key}"
        if not family_key.strip():
            raise EvidenceError(f"{source}: a family key is empty")
        family = _object(family, where)
        for key in ("question", "alternatives", "not_beaten"):
            if key not in family:
                raise EvidenceError(f"{where}: missing {key!r}")
        _text(family["question"], f"{where}.question")
        alternatives = _object(family["alternatives"], f"{where}.alternatives")
        if not alternatives:
            raise EvidenceError(f"{where}.alternatives is empty")
        for alt_key, alt in alternatives.items():
            here = f"{where}.alternatives.{alt_key}"
            if not alt_key.strip():
                raise EvidenceError(f"{where}: an alternative key is empty")
            alt = _object(alt, here)
            for key in ("label", "mean", "lo", "hi"):
                if key not in alt:
                    raise EvidenceError(f"{here}: missing {key!r}")
            _text(alt["label"], f"{here}.label")
            _number(alt["mean"], f"{here}.mean")
            lo = _number(alt["lo"], f"{here}.lo")
            hi = _number(alt["hi"], f"{here}.hi")
            if lo > hi:
                raise EvidenceError(f"{here}: lo ({lo}) is above hi ({hi})")
        not_beaten = family["not_beaten"]
        if not isinstance(not_beaten, list):
            raise EvidenceError(f"{where}.not_beaten must be a list; got {not_beaten!r}")
        for entry in not_beaten:
            if not isinstance(entry, str) or entry not in alternatives:
                raise EvidenceError(
                    f"{where}.not_beaten names {entry!r}, which is not one of its alternatives "
                    f"({', '.join(alternatives)})"
                )
    return ev


def read_evidence(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read the evidence file at ``path`` once; return it checked, with the MD5 of the bytes read.

    The checked content and the hash come from the same read, so the hash names exactly what was
    parsed. Raises :class:`EvidenceError` if the file cannot be read or does not fit the schema.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise EvidenceError(f"{path}: cannot be read ({exc})") from exc
    try:
        ev = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"{path}: not valid JSON ({exc})") from exc
    return validate_evidence(ev, source=str(path)), hashlib.md5(raw).hexdigest()  # noqa: S324


def load_evidence(path: str | Path) -> dict[str, Any]:
    """Read and check the evidence file at ``path``; raise :class:`EvidenceError` if it misfits."""
    return read_evidence(path)[0]


def evidence_md5(path: str | Path) -> str:
    """The MD5 of the evidence file's bytes, so a run records which file it was shown."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()  # noqa: S324 -- an id, not security


# -- the block ---------------------------------------------------------------------------------


def _two(value: float) -> str:
    shown = f"{value:.2f}"
    return "0.00" if shown == "-0.00" else shown


def render_evidence(ev: dict[str, Any]) -> str:
    """The block of text a run is shown. Deterministic: the same file gives the same words.

    Families in file order; within a family, alternatives by mean (highest first), ties by key;
    numbers to two decimals. No trailing newline.
    """
    validate_evidence(ev)
    lines = [
        "Evidence from earlier floods in other counties",
        (
            f"This was computed before this request from {ev['n_events']} past flood events in "
            f"{ev['n_counties']} other counties; none is about this county. Each alternative is "
            f"scored by how much of the later {ev['outcome']} fell in the tracts it ranks "
            f"highest ({ev['metric']}: higher is better, about 0.5 is a random order), averaged "
            "over the events, with a 95% interval. \"Not beaten\" marks the alternatives that "
            "no other alternative beats with an interval excluding zero. Whether this evidence "
            "applies here is your judgement."
        ),
    ]
    for family in ev["families"].values():
        lines.append("")
        lines.append(family["question"])
        not_beaten = set(family["not_beaten"])
        ordered = sorted(family["alternatives"].items(), key=lambda kv: (-kv[1]["mean"], kv[0]))
        for key, alt in ordered:
            lines.append(
                f"- {alt['label']}: {_two(alt['mean'])} [{_two(alt['lo'])}, {_two(alt['hi'])}]"
                + ("  not beaten" if key in not_beaten else "")
            )
    return "\n".join(lines)


def compose_system(system: str, block: str, *, checklist: bool = False) -> str:
    """``system`` with the evidence block after a blank line, and the checklist after that.

    The checklist is for the BEACON arm. The plain arm sees the block and nothing else.
    """
    parts = [system.rstrip("\n"), block]
    if checklist:
        parts.append(CHECKLIST)
    return "\n\n".join(parts) + "\n"


# -- the tags ----------------------------------------------------------------------------------


def family_keys(ev: dict[str, Any]) -> list[str]:
    return list(ev["families"])


def alternative_keys(ev: dict[str, Any], family: str) -> list[str]:
    """A family's alternative keys, sorted. Sorted, not in the file's order or by mean: what the
    agent is told of the keys carries no ordering beyond what the shared block shows."""
    return sorted(ev["families"][family]["alternatives"])


def spell(value: Any) -> str:
    """How a recorded value is written as a key of ``library_alternatives``.

    Text as it is; anything else as its JSON (``0.5``, ``true``, ``null``, ``{"a": 1}``).
    """
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def _spellings(value: Any) -> set[str]:
    """Every spelling accepted for one value: its own, and Python's ``str`` of it."""
    return {spell(value), str(value)}


def check_tags(
    ev: dict[str, Any], *, family: Any, library_alternatives: Any, values: list[Any]
) -> tuple[str, dict[str, str | None]]:
    """Check a choice's evidence tags; return the family and the mapping keyed by :func:`spell`.

    ``values`` is the value taken followed by every alternative. Raises :class:`EvidenceError`,
    with the valid keys in the message, when the family or an alternative key is unknown, when a
    recorded value is missing from the mapping, or when the mapping names something that was not
    recorded. The two fields go together: one without the other is refused.
    """
    families = family_keys(ev)
    if family is None:
        raise EvidenceError(
            "library_alternatives needs evidence_family: say which family of the evidence it "
            f"maps into. Families in this run's evidence: {', '.join(families)}."
        )
    if not isinstance(family, str) or family not in ev["families"]:
        raise EvidenceError(
            f"evidence_family {family!r} is not a family in this run's evidence file. "
            f"Valid families: {', '.join(families)}."
        )
    valid = alternative_keys(ev, family)
    if library_alternatives is None:
        raise EvidenceError(
            f"evidence_family {family!r} needs library_alternatives: an object with one entry "
            f"for each value you recorded ({', '.join(spell(v) for v in values)}), each mapped "
            f"to the library's name for it or to null. Valid names for {family!r}: "
            f"{', '.join(valid)}."
        )
    if not isinstance(library_alternatives, dict):
        raise EvidenceError(
            "library_alternatives must be an object mapping each recorded value to a library "
            f"name or null; got {type(library_alternatives).__name__}. Valid names for "
            f"{family!r}: {', '.join(valid)}."
        )

    # One entry per recorded value. Distinct values are told apart by how they are written; two
    # that are written alike (1 and "1", or "None" and null) cannot be mapped by separate
    # entries, and two entries that name one value are refused whatever their targets, so that the
    # order of the keys never decides which target a value gets.
    distinct: dict[str, Any] = {}
    for value in values:
        distinct.setdefault(spell(value), value)
    written = {name: _spellings(value) for name, value in distinct.items()}
    names = list(written)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if written[first] & written[second]:
                raise EvidenceError(
                    f"the values {first!r} and {second!r} are written the same way as keys of "
                    "library_alternatives, so no two entries can tell them apart. Record them "
                    "as values that differ in their text."
                )

    mapping: dict[str, str | None] = {}
    missing: list[str] = []
    for name in names:
        found = sorted(k for k in library_alternatives if k in written[name])
        if len(found) > 1:
            raise EvidenceError(
                f"library_alternatives has {', '.join(repr(k) for k in found)}, which are all "
                f"the one recorded value {name!r}. Give each recorded value exactly one entry."
            )
        if not found:
            missing.append(name)
            continue
        mapping[name] = library_alternatives[found[0]]
    if missing:
        raise EvidenceError(
            f"library_alternatives is missing {', '.join(repr(m) for m in missing)}: every value "
            f"you recorded, the one taken and each alternative, needs an entry (the library's "
            f"name for it, or null when it has none). Recorded values: "
            f"{', '.join(spell(v) for v in values)}. Valid names for {family!r}: "
            f"{', '.join(valid)}."
        )
    accepted = set().union(*written.values()) if written else set()
    stray = [k for k in library_alternatives if k not in accepted]
    if stray:
        raise EvidenceError(
            f"library_alternatives names {', '.join(repr(k) for k in stray)}, which "
            "you did not record for this choice. Its entries are exactly the value taken and "
            f"each alternative: {', '.join(spell(v) for v in values)}."
        )
    for value, target in mapping.items():
        if target is not None and (not isinstance(target, str) or target not in valid):
            raise EvidenceError(
                f"library_alternatives maps {value!r} to {target!r}, which is not an "
                f"alternative of {family!r}. Valid names: {', '.join(valid)} (or null for none)."
            )
    return family, mapping


def untagged_families(ev: dict[str, Any], choices: list[Any]) -> list[str]:
    """The families of ``ev`` that no recorded choice is tagged with, in file order."""
    tagged = {getattr(c, "evidence_family", None) for c in choices}
    return [key for key in ev["families"] if key not in tagged]


def reminder_text(ev: dict[str, Any], missing: list[str]) -> str:
    """What the agent is told, once, when it is about to finish with families left untagged."""
    listed = "\n".join(f"- {key}: {ev['families'][key]['question']}" for key in missing)
    return (
        "None of the choices you recorded is tagged with these families of the evidence "
        f"above:\n\n{listed}\n\n"
        "If your analysis made any of these decisions, record it now with record_choice, set "
        "evidence_family and library_alternatives, read it in the code that saves the answer "
        "through beacon_ws.choice, and run that code again. If it did not make a decision, "
        "there is nothing to record: finish as you would have."
    )


def tag_schema(ev: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The two extra properties of ``record_choice`` for a run that has an evidence file.

    The descriptions carry the valid keys, because the block the agent reads shows labels and
    not keys.
    """
    families = family_keys(ev)
    by_family = "; ".join(
        f"{key} ({ev['families'][key]['question']})" for key in families
    )
    # Alternatives by key, so the schema says nothing about their order or their scores; the
    # block they were given is the only place that does.
    names = "; ".join(
        f"{key}: "
        + ", ".join(
            f"{alt} ({ev['families'][key]['alternatives'][alt]['label']})"
            for alt in alternative_keys(ev, key)
        )
        for key in families
    )
    return {
        "evidence_family": {
            "type": "string",
            "enum": families,
            "description": (
                "Set this when the decision belongs to one of the families in the evidence "
                "block of your instructions: the family's key. Leave it out otherwise. When "
                f"set, library_alternatives is required. Families: {by_family}."
            ),
        },
        "library_alternatives": {
            "type": "object",
            "additionalProperties": {"type": ["string", "null"]},
            "description": (
                "Required with evidence_family. One entry for every value recorded for this "
                "choice, the one in 'taken' and each of 'alternatives', written as text (a "
                "number as 0.5, a boolean as true). Each entry maps the value to the library's "
                "name for that option within the family, or to null when the library has no "
                f"counterpart for it. Library names by family: {names}."
            ),
        },
    }
