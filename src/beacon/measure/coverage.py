"""How much of a run's variability its own recorded choices account for.

A sweep varies the decisions the analysis wrote down, and reports how far the answer moves. That
number is only worth what the record is worth. If the analysis made a decision without recording
it -- a column read one way rather than another, a filter applied before a join rather than
after -- then the sweep varies a proper subset of what actually moved the answer, and reports a
stability the run does not have.

Nothing inside a single run can detect that, because the unrecorded decision is fixed for the
whole sweep. It becomes visible only by running the same request again from scratch and watching
what changes that the record does not explain.

So two dispersions, measured the same way:

**across runs** -- the same request answered independently several times, compared pairwise.
Everything that varies between two runs of one request is a degree of freedom the analysis had.

**within a run** -- the configurations of one run's own sweep, compared pairwise. This is the
part of that freedom the analysis declared.

Their ratio is the **coverage**: the share of the run's own variability that its record explains.
The remainder is not noise and not error. It is discretion the analysis exercised without saying
so, and it is the quantity that decides whether a sensitivity analysis over recorded choices is
evidence about the answer or only evidence about the record.

**Coverage near one is the claim worth making.** It says the decisions the analysis wrote down
are the decisions that mattered, which is what any reader of a sensitivity analysis is already
assuming. Coverage well below one is not a failure of the run; it is a measurement telling the
next version of the system which decisions to start recording.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from statistics import mean
from typing import Sequence

from beacon.measure.sensitivity import jaccard_shift


def dispersion(sets: Sequence[Sequence[str]]) -> float:
    """Mean pairwise Jaccard shift over a collection of priority sets.

    The same distance the noise floor and the variance decomposition use, so a dispersion here
    is on the scale those numbers are already reported on and can be read beside them. Fewer
    than two sets have nothing to compare and give zero rather than an error: one run that
    produced one answer varied by nothing.
    """
    usable = [list(s) for s in sets if len(s) > 0]
    if len(usable) < 2:
        return 0.0
    return float(mean(jaccard_shift(a, b) for a, b in combinations(usable, 2)))


@dataclass(frozen=True)
class RunSpread:
    """One run's delivered answer and the spread of its own declared alternatives."""

    run: str
    delivered: list[str]
    within: float
    configurations: int


@dataclass
class Coverage:
    """What several runs of one request revealed about the completeness of the record."""

    runs: list[RunSpread] = field(default_factory=list)
    across: float = 0.0

    @property
    def within(self) -> float:
        """The declared spread, pooled over runs.

        Averaged across runs rather than taken from one, because a single run's sweep can be
        unusually narrow or wide for reasons -- a screened-out choice, a capped configuration
        count -- that say nothing about the record in general.
        """
        return float(mean(r.within for r in self.runs)) if self.runs else 0.0

    @property
    def coverage(self) -> float | None:
        """Share of the observed variability the recorded choices reproduce.

        ``None`` when the runs agreed exactly: there was no variability to account for, so the
        record cannot be credited or faulted. Reported rather than shown as 1.0, which would
        claim a completeness nothing tested.
        """
        if self.across <= 0:
            return None
        return min(1.0, self.within / self.across)

    @property
    def undeclared(self) -> float | None:
        """The share of the variability the record does not explain."""
        covered = self.coverage
        return None if covered is None else 1.0 - covered


def measure(
    answers: Sequence[tuple[str, Sequence[str], Sequence[Sequence[str]]]],
) -> Coverage:
    """Compare the spread between runs of one request against the spread each run declared.

    Each entry is one run: its identifier, the priority set it delivered, and the priority sets
    its own sweep configurations produced. Every set should be the same ``k``; comparing a top-10
    against a top-20 would report a difference in how much was asked for as a difference in what
    was found.
    """
    result = Coverage(
        runs=[
            RunSpread(
                run=name,
                delivered=list(delivered),
                within=dispersion(configurations),
                configurations=len([c for c in configurations if len(c) > 0]),
            )
            for name, delivered, configurations in answers
        ]
    )
    result.across = dispersion([r.delivered for r in result.runs])
    return result


def report(result: Coverage) -> str:
    """A plain-text account of what the record does and does not explain."""
    if not result.runs:
        return "No runs to compare."
    if len(result.runs) < 2:
        return (
            f"One run ({result.runs[0].run}); coverage needs the same request answered at least "
            f"twice, since a single run cannot vary what it did not record."
        )

    lines = [
        f"{len(result.runs)} run(s) of one request.",
        f"  spread between runs      {result.across:.3f}",
        f"  spread declared within   {result.within:.3f}",
    ]
    covered = result.coverage
    if covered is None:
        lines.append(
            "  Every run delivered the same answer, so no variability was available to explain."
        )
    else:
        lines.append(f"  coverage                 {covered:.1%}")
        lines.append(
            f"  undeclared               {result.undeclared:.1%} of the variability between "
            f"runs is not reproduced by the choices the runs recorded"
        )

    lines.append("")
    lines.append("Per run:")
    for run in result.runs:
        lines.append(
            f"  {run.run:<24}{run.configurations:>4} configuration(s), "
            f"declared spread {run.within:.3f}"
        )
    return "\n".join(lines)
