"""The as-of date: a run that answers about a past date must not see the event that followed.

The benchmark poses past county events as requests answerable from data published before the
event. One source would hand the agent the event itself, a hurricane's advisories, so a request
can carry an ``as_of`` date and that source drops every record that was issued on or after it.
(The fire-perimeter source cannot be made safe by a date filter, since it holds only each fire's
current perimeter, and is refused in as-of mode; the data releases of three other sources are
chosen by the date in ``beacon.sources.vintages``.) This module is the part the filter shares:
reading the date, reading a record's own date whatever form the service wrote it in, and counting
what was removed.

**Strictly before.** A record is kept when its instant is earlier than 00:00 UTC on the as-of
day. Everything dated on the as-of day itself, at any hour, is removed. A date with no time is
read as 00:00 UTC, and a time with no zone as UTC.

**No usable date, no record.** A record whose date fields are all missing or unreadable cannot be
shown to predate the cutoff, so it is removed and counted apart from the ones removed for being
late. Without an as-of date nothing here runs.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

#: Epoch values at or above this are milliseconds (1e11 ms is 1973; 1e11 s is the year 5138).
#: ArcGIS writes its date fields as epoch milliseconds, including in GeoJSON.
_MILLISECONDS_FROM = 1e11

#: A number below this (before 1973 as seconds) is not read as a date: it is an unset field (0),
#: or something that was never an epoch, such as 20240920. Reading it would put the record before
#: any cutoff, and a record of unknown date must not be kept by accident.
_EPOCH_FLOOR = 1e8


def parse_as_of(value: Any) -> date | None:
    """The as-of date from a request, or ``None`` when there is none.

    Only an ISO calendar date (``2024-09-20``) is accepted. Anything else raises rather than
    being read loosely, because a cutoff that was guessed at is a cutoff the record cannot vouch
    for.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        raise ValueError(f"as_of must be an ISO date such as 2024-09-20, not a time: {value!r}")
    if isinstance(value, date):
        return value
    if isinstance(value, str) and _ISO_DATE.fullmatch(value.strip()):
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            pass
    raise ValueError(f"as_of must be an ISO date such as 2024-09-20; got {value!r}")


def cutoff_instant(as_of: date) -> datetime:
    """00:00 UTC on the as-of day: a record must be earlier than this to be kept."""
    return datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc)


def to_instant(value: Any) -> datetime | None:
    """A record's date as a UTC instant, or ``None`` when it is missing or unreadable.

    Reads epoch milliseconds and seconds (numbers, or numeric text), ISO 8601 text with or
    without a time and a zone, and ``date`` and ``datetime`` objects. A number too small to be an
    epoch is treated as unset: services write 0 for a field nobody filled in.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                return None
            return to_instant(parsed)
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number < _EPOCH_FLOOR:
            return None
        seconds = number / 1000.0 if number >= _MILLISECONDS_FROM else number
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return None


def first_instant(candidates: Iterable[Any]) -> datetime | None:
    """The first candidate that reads as a date: the preferred field, then its fallbacks."""
    for candidate in candidates:
        instant = to_instant(candidate)
        if instant is not None:
            return instant
    return None


def filter_records(
    records: list[Any],
    dates_of: Callable[[Any], Iterable[Any]],
    as_of: date,
    *,
    fields: Iterable[str],
) -> tuple[list[Any], dict[str, Any]]:
    """The records that predate ``as_of``, and a count of what was removed and why.

    ``dates_of(record)`` yields the record's candidate dates in order of preference; the first
    one that reads as a date is the record's date. The counts are plain data, for the manifest.
    """
    cutoff = cutoff_instant(as_of)
    kept: list[Any] = []
    late = undated = 0
    for record in records:
        instant = first_instant(dates_of(record))
        if instant is None:
            undated += 1
        elif instant < cutoff:
            kept.append(record)
        else:
            late += 1
    return kept, {
        "as_of": as_of.isoformat(),
        "fields": list(fields),
        "seen": len(records),
        "kept": len(kept),
        "removed": late + undated,
        "removed_after": late,
        "removed_undated": undated,
    }


def combine(first: dict[str, Any] | None, second: dict[str, Any] | None) -> dict[str, Any] | None:
    """The counts of two pages of one fetch, added."""
    if first is None or second is None:
        return first or second
    return {
        **first,
        **{
            key: first[key] + second[key]
            for key in ("seen", "kept", "removed", "removed_after", "removed_undated")
        },
    }


def describe(source: str, counts: dict[str, Any]) -> str:
    """The sentence for the run's record: that the filter ran, and what it took out."""
    return (
        f"{source}: as-of filter applied (as_of {counts['as_of']}, records kept only if dated "
        f"strictly before it, by {' then '.join(counts['fields'])}): kept {counts['kept']} of "
        f"{counts['seen']} records, removed {counts['removed']} "
        f"({counts['removed_after']} dated on or after it, {counts['removed_undated']} with no "
        "usable date)"
    )
