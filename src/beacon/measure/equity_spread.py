"""How far who-gets-served moves when the analysis is run the other defensible ways.

Reporting which groups a priority set reaches describes one answer. It says nothing about
whether that reach was a finding or an artefact of a decision nobody was asked about, and those
two cases look identical in a single run: a table of shares, a paragraph interpreting them.

Every configuration of a sweep is the same request answered under a different defensible
assumption, so each one is a different allocation of the same finite attention. Measuring a
group's reach in *each* of them turns a description into a measurement -- of whether equity is
stable under the analysis's own discretion.

**Exclusion rather than representation.** A group's share of a priority set moves with the set's
size, so shares across configurations of different sizes are not comparable. The share of a
group that the set fails to reach is comparable, and it is the quantity that allocation research
reports: how much of the population needing help a targeting rule misses. A group whose
exclusion is 0.62 under one defensible reading and 0.15 under another is not being described by
the delivered answer; it is being decided by it.

**The spread is the finding, not the level.** A high exclusion that holds steady across every
configuration is a property of the hazard and the geography. A moderate exclusion that swings
is a property of the analyst. Only the second is something the run had a choice about, and only
the second is something a person should be shown before the answer is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import pandas as pd


@dataclass(frozen=True)
class GroupSpread:
    """One group's exclusion across every configuration that ran."""

    group: str
    lowest: float
    highest: float
    #: Exclusion under the answer the run actually delivered, when it is known.
    delivered: float | None = None

    @property
    def spread(self) -> float:
        """How much of this group's exclusion was decided by the analysis rather than the data."""
        return self.highest - self.lowest

    @property
    def delivered_is_favourable(self) -> bool | None:
        """Whether the delivered answer sits in the better half of the range it could have taken.

        Not a verdict on the run. A favourable position is worth knowing precisely because it is
        the position a reader would assume without asking, and an unfavourable one is worth
        knowing because the alternative was available and defensible.
        """
        if self.delivered is None or self.spread == 0:
            return None
        return self.delivered < (self.lowest + self.highest) / 2


@dataclass
class EquitySpread:
    """Every group's exclusion range across the sweep."""

    groups: list[GroupSpread] = field(default_factory=list)
    configurations: int = 0
    #: Groups whose population is zero across the whole region; no exclusion is defined for them
    #: and reporting one would divide by nothing. Named rather than dropped silently.
    undefined: list[str] = field(default_factory=list)

    @property
    def widest(self) -> GroupSpread | None:
        return max(self.groups, key=lambda g: g.spread, default=None)

    def exceeding(self, margin: float) -> list[GroupSpread]:
        """Groups whose exclusion moves further than ``margin`` across the configurations.

        The margin must be in this measure's own units -- a share of the group's population --
        and the defensible source for one is the same group's exclusion spread under input
        resampling with no choice changed. The run's Jaccard noise floor is NOT that number:
        it is a set distance, and a share compared against a distance reads plausibly and
        means nothing. A swing smaller than the group's own noise spread is not evidence that
        the analysis decided anything.
        """
        return sorted(
            (g for g in self.groups if g.spread > margin),
            key=lambda g: g.spread,
            reverse=True,
        )


def _exclusion(units: pd.DataFrame, selected: Iterable[str], unit_column: str,
               group_column: str) -> float | None:
    """The share of one group living outside a selected set of units."""
    chosen = set(str(u) for u in selected)
    total = pd.to_numeric(units[group_column], errors="coerce").fillna(0)
    if total.sum() <= 0:
        return None
    inside = total[units[unit_column].astype(str).isin(chosen)].sum()
    return float(1 - inside / total.sum())


def measure(
    units: pd.DataFrame,
    selections: Sequence[Sequence[str]],
    *,
    unit_column: str,
    group_columns: Sequence[str],
    delivered: Sequence[str] | None = None,
) -> EquitySpread:
    """Measure each group's exclusion across every configuration the sweep executed.

    ``selections`` is one list of unit identifiers per configuration -- the same lists the
    variance decomposition consumes, so this measures the multiverse that was actually run
    rather than a second one built for the purpose.

    ``group_columns`` name population counts, not shares: exclusion is a share *of a group*, and
    computing it from shares would weight a tract of ten people the same as a tract of ten
    thousand.
    """
    missing = [c for c in [unit_column, *group_columns] if c not in units.columns]
    if missing:
        raise ValueError(
            f"exclusion spread needs column(s) {missing!r}; the frame has "
            f"{list(units.columns)!r}. Pass the units frame the analysis ranked, carrying "
            f"population counts per group."
        )

    usable = [s for s in selections if len(s) > 0]
    result = EquitySpread(configurations=len(usable))

    for group in group_columns:
        values = [
            value
            for selection in usable
            if (value := _exclusion(units, selection, unit_column, group)) is not None
        ]
        if not values:
            result.undefined.append(group)
            continue
        result.groups.append(
            GroupSpread(
                group=group,
                lowest=min(values),
                highest=max(values),
                delivered=(
                    _exclusion(units, delivered, unit_column, group)
                    if delivered is not None
                    else None
                ),
            )
        )

    result.groups.sort(key=lambda g: g.spread, reverse=True)
    return result


def report(spread: EquitySpread, margin: float | None = None) -> str:
    """A plain-text account of which groups the analysis's own discretion moved."""
    if not spread.groups and not spread.undefined:
        return "No groups measured."

    lines = [
        f"Exclusion across {spread.configurations} configuration(s), by group:",
        f"  {'group':<28}{'lowest':>9}{'highest':>9}{'spread':>9}{'delivered':>11}",
    ]
    for group in spread.groups:
        delivered = "--" if group.delivered is None else f"{group.delivered:.3f}"
        lines.append(
            f"  {group.group:<28}{group.lowest:>9.3f}{group.highest:>9.3f}"
            f"{group.spread:>9.3f}{delivered:>11}"
        )

    if margin is not None:
        moved = spread.exceeding(margin)
        lines.append("")
        if moved:
            lines.append(
                f"Moved further than the measured floor of {margin:.3f}, so how much of this "
                f"group the answer reaches was decided by the analysis:"
            )
            for group in moved:
                lines.append(f"  {group.group} ({group.spread:.3f})")
        else:
            lines.append(
                f"No group's exclusion moved further than the measured floor of {margin:.3f}."
            )

    if spread.undefined:
        lines.append("")
        lines.append(
            "No population in the region, so exclusion is undefined: "
            + ", ".join(spread.undefined)
        )
    return "\n".join(lines)
