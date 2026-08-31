"""The competing readings of a contested word, written down by the people who know them.

A request asking which places are most vulnerable does not name a quantity. It names an argument:
vulnerability can be read as an index percentile, as a set of themes kept separate, or as the raw
counts underneath. Each reading is defensible, each ranks places differently, and an analysis that
picks one silently has answered a question nobody agreed on.

An agent left to invent a reading will invent a plausible one. What it cannot do is know which
readings a field actually recognises, which one an agency uses, or which one a reviewer would
expect to see defended. That knowledge belongs to a domain expert, so this module reads it from
files a domain expert can edit without touching Python, and hands it to the agent when it asks.

**The files hold readings, never answers.** A reading states what a word will be taken to mean and
which columns carry it. It does not say which reading is correct, does not carry a computed
figure, and does not tell the analysis what it will find. The choice between readings stays open
until the run records it, and stays visible afterwards because the replay varies it like any other
recorded choice.

**A term with one reading is rejected.** A single reading is a definition handed down, not a
choice, and it would enter the record with no alternatives, which is the shape the verification
layer already refuses. Two readings are the minimum for a term to be worth recording at all.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import tomllib

from beacon.errors import BeaconError

#: Where the readings live. One file per contested term, named for the term, so adding a term is
#: adding a file rather than editing a registry.
DEFINITIONS_DIR = Path(__file__).resolve().parent / "definitions"

#: Below this a term is not offering a choice. See the module docstring.
MINIMUM_READINGS = 2

#: Requests use surface words ("vulnerable", "fair", "recover") while the files use stable
#: construct names.  Normalising them here keeps a model from missing written readings merely
#: because it passed the adjective or verb that appeared in the request.
TERM_ALIASES: dict[str, str] = {
    "best": "optimality",
    "capacity_to_recover": "recovery",
    "equitable": "equity",
    "fair": "equity",
    "fairness": "equity",
    "optimal": "optimality",
    "recover": "recovery",
    "recovery_capacity": "recovery",
    "vulnerable": "vulnerability",
}


class DefinitionError(BeaconError):
    """A readings file is malformed, or a term does not offer a real choice."""


@dataclass(frozen=True)
class Reading:
    """One defensible way to read a contested word.

    ``id`` is what the run records, so it doubles as the value the analysis branches on and the
    label a report shows.

    A reading has to be actionable, and there are two ways to be. Most readings name the
    ``columns`` they are computed from: two readings of "vulnerable" differ by reading a
    percentile, four theme ranks, or the raw counts underneath. Some name an ``operation``
    instead, because they say how to combine goals the analysis has already chosen rather than
    what to measure: "best" reads as non-domination, a weighted blend, or the strongest weakest
    standing, over whatever objectives were declared. A reading with neither is an opinion, and
    nothing can run it.
    """

    term: str
    id: str
    statement: str
    columns: tuple[str, ...] = ()
    operation: str = ""
    source: str = ""
    note: str = ""
    citations: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"id": self.id, "statement": self.statement}
        if self.columns:
            payload["columns"] = list(self.columns)
        if self.operation:
            payload["operation"] = self.operation
        if self.source:
            payload["source"] = self.source
        if self.note:
            payload["note"] = self.note
        if self.citations:
            payload["citations"] = list(self.citations)
        return payload


def canonical_term(term: str) -> str:
    """The stable file name for a contested word, accepting its common surface forms."""
    normalised = "_".join(str(term).strip().lower().replace("-", " ").split())
    return TERM_ALIASES.get(normalised, normalised)


def surface_terms(term: str) -> set[str]:
    """Names a request may use for one canonical term, normalised like choice identifiers."""
    canonical = canonical_term(term)
    return {canonical, *(alias for alias, target in TERM_ALIASES.items() if target == canonical)}


def _readings_from(term: str, raw: dict) -> list[Reading]:
    """Validate one file's contents and build its readings.

    Every failure names the term, the offending reading, and what a correct entry looks like,
    because the person fixing it is a domain expert reading an error rather than a traceback.
    """
    entries = raw.get("reading")
    if not isinstance(entries, list) or not entries:
        raise DefinitionError(
            f"{term}: the file defines no readings. Each reading is a [[reading]] block with "
            f"an id, a statement, and the columns it is computed from."
        )

    readings, seen = [], set()
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise DefinitionError(f"{term}: reading {position} is not a [[reading]] block.")

        identifier = str(entry.get("id", "")).strip()
        statement = str(entry.get("statement", "")).strip()
        columns = entry.get("columns", [])
        operation = str(entry.get("operation", "")).strip()
        citations = entry.get("citations", [])

        if not identifier:
            raise DefinitionError(f"{term}: reading {position} has no id.")
        if not identifier.replace("_", "").isalnum():
            raise DefinitionError(
                f"{term}: reading id {identifier!r} must be letters, digits and underscores, "
                f"because a run records it as a value and re-runs the analysis under it."
            )
        if identifier in seen:
            raise DefinitionError(
                f"{term}: two readings share the id {identifier!r}; a recorded choice could not "
                f"say which one it took."
            )
        if not statement:
            raise DefinitionError(
                f"{term}: reading {identifier!r} has no statement. One sentence saying what the "
                f"word is taken to mean under this reading."
            )
        if not isinstance(columns, list) or not all(
            isinstance(c, str) and c.strip() for c in columns
        ):
            raise DefinitionError(
                f"{term}: reading {identifier!r} has a malformed columns list; it must be a "
                f"list of column names."
            )
        if not columns and not operation:
            raise DefinitionError(
                f"{term}: reading {identifier!r} names neither columns nor an operation. A "
                f"reading says either what data it is computed from or how it combines goals "
                f"already chosen, or nothing can run it."
            )
        if not isinstance(citations, list) or not all(
            isinstance(citation, str) and citation.strip() for citation in citations
        ):
            raise DefinitionError(
                f"{term}: reading {identifier!r} has a malformed citations list; it must be a "
                f"list of non-empty citation strings."
            )

        seen.add(identifier)
        readings.append(
            Reading(
                term=term,
                id=identifier,
                statement=statement,
                columns=tuple(str(c).strip() for c in columns),
                operation=operation,
                source=str(entry.get("source", "")).strip(),
                note=str(entry.get("note", "")).strip(),
                citations=tuple(str(citation).strip() for citation in citations),
            )
        )

    if len(readings) < MINIMUM_READINGS:
        raise DefinitionError(
            f"{term}: only {len(readings)} reading. A term with one reading is a definition "
            f"handed down rather than a choice, and it would be recorded with no alternatives. "
            f"Add a second defensible reading or remove the file."
        )
    return readings


def load(directory: Path | str | None = None) -> dict[str, list[Reading]]:
    """Every term that has readings written down, keyed by term.

    A missing directory yields nothing rather than raising: a deployment that has not written any
    definitions down is a deployment where the agent states its own reading, which is the
    behaviour without this module at all.
    """
    root = Path(directory) if directory is not None else DEFINITIONS_DIR
    if not root.is_dir():
        return {}

    found: dict[str, list[Reading]] = {}
    for path in sorted(root.glob("*.toml")):
        term = path.stem
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise DefinitionError(f"{path.name} is not valid TOML: {exc}") from exc
        found[term] = _readings_from(term, raw)
    return found


def terms(directory: Path | str | None = None) -> list[str]:
    """The contested words that have readings written down."""
    return sorted(load(directory))


def readings_for(term: str, directory: Path | str | None = None) -> list[Reading]:
    """Every written reading of one term, or an empty list when none is written down."""
    return load(directory).get(canonical_term(term), [])


def alternatives(readings: Iterable[Reading], taken: str) -> list[str]:
    """The ids a run records as the alternatives it did not take."""
    return [r.id for r in readings if r.id != taken]
