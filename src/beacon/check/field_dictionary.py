"""What each publisher says a column means, read from a file.

A column name does not say what kind of quantity it holds. The same three letters can be a dollar
figure in one release and a percentile in the next, and a report that labels a column has made a
claim about it that only the publisher's documentation can settle. This module holds that
documentation as data:

    {source: {column: {"definition": ..., "unit": ..., "quantity": ..., "documented_at": ...}}}

``definition`` is the publisher's own wording, ``unit`` what the values are measured in,
``quantity`` what kind of thing they are, and ``documented_at`` where the definition was read.
The file is generated from the publishers' documentation elsewhere; nothing here names a column.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

#: Every entry carries these, as strings. ``unit`` may be empty for a unitless column.
FIELDS = ("definition", "unit", "quantity", "documented_at")


@dataclass(frozen=True)
class FieldDefinition:
    """One column as its publisher documents it."""

    source: str
    column: str
    definition: str
    unit: str
    quantity: str
    documented_at: str


class FieldDictionary:
    """Column definitions by source, looked up by column name."""

    def __init__(self, fields: Mapping[str, Mapping[str, FieldDefinition]]) -> None:
        self._fields = {source: dict(columns) for source, columns in fields.items()}

    @classmethod
    def load(cls, path: str | Path) -> "FieldDictionary":
        return cls.from_mapping(json.loads(Path(path).read_text()), origin=str(path))

    @classmethod
    def from_mapping(cls, data: Any, *, origin: str = "field dictionary") -> "FieldDictionary":
        """Build from the parsed JSON, refusing an entry that lacks any of :data:`FIELDS`."""
        if not isinstance(data, dict):
            raise ValueError(f"{origin}: expected an object keyed by source")
        fields: dict[str, dict[str, FieldDefinition]] = {}
        for source, columns in data.items():
            if not isinstance(columns, dict):
                raise ValueError(f"{origin}: {source!r} must map column names to definitions")
            for column, entry in columns.items():
                if not isinstance(entry, dict):
                    raise ValueError(f"{origin}: {source}.{column} is not an object")
                missing = [f for f in FIELDS if not isinstance(entry.get(f), str)]
                if missing:
                    raise ValueError(
                        f"{origin}: {source}.{column} needs string {', '.join(missing)}"
                    )
                fields.setdefault(str(source), {})[str(column)] = FieldDefinition(
                    source=str(source), column=str(column),
                    **{f: entry[f].strip() for f in FIELDS},
                )
        return cls(fields)

    @property
    def sources(self) -> list[str]:
        return sorted(self._fields)

    def get(self, source: str, column: str) -> FieldDefinition | None:
        return self._fields.get(source, {}).get(column)

    def definitions(self, column: str, sources: list[str] | None = None) -> list[FieldDefinition]:
        """Every source's definition of ``column``, optionally only from ``sources``.

        An exact name first. Failing that, a match that ignores case, since publishers and
        analyses disagree about capitals and nothing else about the name is loosened.
        """
        wanted = [s for s in self.sources if sources is None or s in sources]
        exact = [self._fields[s][column] for s in wanted if column in self._fields[s]]
        if exact:
            return exact
        folded = column.casefold()
        return [
            definition
            for s in wanted
            for name, definition in self._fields[s].items()
            if name.casefold() == folded
        ]

    def __contains__(self, column: object) -> bool:
        return isinstance(column, str) and bool(self.definitions(column))
