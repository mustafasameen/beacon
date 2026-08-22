"""Re-run the agent's own analysis under different values for the choices it recorded.

Nothing downstream of the agent works without this. The sensitivity decomposition needs the
ranking recomputed under every combination of the alternatives the agent named; the gate needs
those effect sizes to decide what a person should be asked; the human-in-the-loop questions need
to say which units enter and leave under each option. All of it reduces to one capability: run
the analysis again, changed in exactly one respect, and see what moved.

The mechanism is deliberately not "ask the model to do it again". A second model call would vary
in ways nobody asked about, and a difference between two rankings would no longer be attributable
to the choice under test. Instead the agent's *code* is kept and re-executed unchanged, with the
values it reads through ``beacon_ws.choice`` rewritten between runs. The only thing that differs
between two replays is the one value being varied, which is what makes the attribution sound.

This is also why the system prompt insists the agent read discretionary values through
``beacon_ws.choice`` rather than writing them as literals: a literal cannot be varied, so the
choice it represents silently drops out of the analysis and is reported as having no effect --
the same failure mode as recording a choice with no alternatives.

Design lineage: Makes designed stage 7 (Measure) possible against generated code. The design assumed
the analysis was written in advance and could simply be re-run; this re-runs one the agent wrote.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Sequence

import pandas as pd

from beacon.agent.workspace import Workspace
from beacon.errors import BeaconError
from beacon.manifest import Choice, Manifest
from beacon.sandbox import ExecutionSandbox

#: Configurations a single sweep will execute before refusing. The product grows multiplicatively
#: and the agent is thorough: two live runs produced designs of 2,000 and 2,160 configurations
#: from five and six choices respectively, because each carried four or five alternatives.
#:
#: The bound is set where it is because one replay costs roughly half a second and six choices
#: with two alternatives each -- what the system prompt now asks for -- is 729 executions, a few
#: minutes. Anything materially larger is a design nobody chose deliberately, and refusing
#: loudly beats discovering the cost after an hour of sandbox time.
MAX_CONFIGURATIONS = 1_000


class ReplayError(BeaconError):
    """A replay could not be executed, or produced no ranking."""


@dataclass
class ReplayResult:
    """One execution of the agent's analysis under one assignment of its choices."""

    assignment: dict[str, Any]
    ranking: pd.DataFrame | None
    ok: bool
    stderr: str = ""
    seconds: float = 0.0
    #: Set when the analysis answered with a single number rather than a ranked set. The
    #: replay is identical either way; what differs is how far apart two answers are, which
    #: has no meaning across kinds and so is dispatched on this.
    value: float | None = None

    def top_k(self, k: int) -> list[str]:
        """The k highest-scoring unit identifiers, or an empty list for a failed replay."""
        if self.ranking is None or self.ranking.empty:
            return []
        column = "unit" if "unit" in self.ranking.columns else self.ranking.columns[0]
        return [str(g) for g in self.ranking[column].head(k)]


@dataclass
class Sweep:
    """Every configuration executed, and the design that produced them."""

    factor_names: list[str]
    design: list[list[Any]]
    results: list[ReplayResult] = field(default_factory=list)
    #: Factors a screening pass pinned to their agent-chosen value because varying them one at a
    #: time did not move the ranking. They remain in ``factor_names`` with a single level, so the
    #: design stays a complete product and they are reported as having no effect -- which is what
    #: the screen measured. Empty when the complete product was executed directly.
    screened_out: list[str] = field(default_factory=list)
    #: Alternatives dropped to fit the configuration cap, as "choice (dropped 'value')". The
    #: multiverse actually executed is narrower than the one recorded, and a report that does
    #: not say so overstates what was examined.
    narrowed: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[ReplayResult]:
        return [r for r in self.results if not r.ok]

    def selections(self, k: int) -> list[list[str]]:
        return [r.top_k(k) for r in self.results]


def levels_for(choice: Choice) -> list[Any]:
    """Every value one recorded choice could take: what was taken, then its alternatives.

    ``taken`` comes first so the agent's own configuration is the design's first cell, which
    makes it the natural reference to measure the others against.
    """
    levels = [choice.taken]
    for alternative in choice.alternatives:
        if alternative not in levels:
            levels.append(alternative)
    return levels


def replay_once(
    *,
    sandbox: ExecutionSandbox,
    workspace: Workspace,
    code: str,
    assignment: dict[str, Any],
) -> ReplayResult:
    """Execute ``code`` once with ``assignment`` in force, and read back what it produced.

    A replay that raises, or that exits cleanly without writing a ranking, is returned as a
    failed :class:`ReplayResult` rather than raising. One configuration failing is a finding
    about that configuration -- an alternative that turns out not to be computable is worth
    reporting -- and aborting the sweep on it would discard every other configuration's result.
    """
    workspace.write_choices(assignment)
    workspace.clear_result()
    result = sandbox.run(code)
    if not result.ok:
        return ReplayResult(
            assignment=assignment,
            ranking=None,
            ok=False,
            stderr=result.stderr[-2000:],
            seconds=result.seconds,
        )
    try:
        ranking = workspace.read_result()
        answer_value = workspace.result_meta().get("value")
    except (FileNotFoundError, ValueError) as exc:
        return ReplayResult(
            assignment=assignment,
            ranking=None,
            ok=False,
            stderr=f"executed cleanly but produced no usable ranking: {exc}",
            seconds=result.seconds,
        )
    return ReplayResult(
        assignment=assignment, ranking=ranking, ok=True, seconds=result.seconds,
        value=None if answer_value is None else float(answer_value),
    )


def _ranking_order(result: ReplayResult) -> tuple[str, ...]:
    """The full ordered list of units a replay produced, as a comparable signature.

    The whole order rather than a top-k, because the screen has no k to be told and a choice
    that only reorders positions 21 and 22 has still moved the ranking. A choice that changes
    scores without changing any position has not moved it, which is the right answer for a
    ranking.
    """
    if result.ranking is None or result.ranking.empty:
        return ()
    column = "unit" if "unit" in result.ranking.columns else result.ranking.columns[0]
    return tuple(str(unit) for unit in result.ranking[column])


def _screen(
    *,
    factor_names: Sequence[str],
    level_sets: Sequence[Sequence[Any]],
    run: Any,
) -> tuple[list[list[Any]], list[str]]:
    """Find which choices move the ranking, one at a time, before the full product is built.

    The complete product over every recorded choice is what makes the decomposition exact, and
    it is also what makes it unaffordable: eight choices at three levels is 6,561 executions of
    the whole analysis, which on a real run is about ninety minutes of a person watching nothing
    happen. Almost all of that is spent on choices that turn out not to matter.

    So: vary each choice alone against the agent's own value for everything else -- one run per
    extra level, plus the baseline -- and keep only the choices whose ranking differs from the
    baseline's. Screening then analysing is standard practice (Morris before Sobol); what is
    specific here is that the survivors get the **complete** product rather than a sample, so
    the decomposition over them is still exact.

    A screened-out choice is **pinned to its baseline value rather than dropped**: it keeps its
    place in ``factor_names`` with a single level, so the design remains a complete product and
    the decomposition reports it as having no effect. That is precisely what the screen measured,
    and it keeps the choice visible in the report instead of quietly disappearing.

    **The limitation, stated because it is real.** A one-at-a-time screen cannot see a pair of
    choices that each do nothing alone and something together. ``test_measure_sobol`` validates
    the decomposition against exactly that case -- XOR, first-order 0.000 and total effect 1.000
    -- and this screen would drop both of its factors. Interactions of that shape are rare in a
    weighted composite, where the parts mostly add, but "rare" is not "impossible" and a run
    that screened is a run whose interaction structure was not examined. ``Sweep.screened_out``
    records which choices were pinned so a report can say so rather than implying the product
    was complete.
    """
    baseline = [levels[0] for levels in level_sets]
    baseline_result = run(baseline)
    if not baseline_result.ok:
        # Without this, a broken analysis screens every choice out: the baseline order is empty,
        # every probe is equally empty, nothing "moves", and the run reports that no choice
        # matters. That is the most confident possible statement of nothing.
        raise ReplayError(
            "the analysis does not run at the agent's own values, so there is no baseline to "
            "screen choices against. Every alternative would appear to change nothing, and the "
            f"run would report that no choice matters.\n\n{baseline_result.stderr[-800:]}"
        )
    reference = _ranking_order(baseline_result)

    kept: list[list[Any]] = []
    screened_out: list[str] = []
    for position, levels in enumerate(level_sets):
        moved = False
        for level in levels[1:]:
            probe = list(baseline)
            probe[position] = level
            probed = run(probe)
            # A crashing alternative is kept, not screened out: "this option cannot be computed"
            # is a consequence a person is entitled to see, and Consequence.uncomputable exists
            # downstream to render exactly that.
            if not probed.ok or _ranking_order(probed) != reference:
                moved = True
                break
        if moved:
            kept.append(list(levels))
        else:
            kept.append([baseline[position]])
            screened_out.append(factor_names[position])
    return kept, screened_out


def sweep(
    *,
    sandbox: ExecutionSandbox,
    workspace: Workspace,
    code: str,
    choices: Sequence[Choice],
    max_configurations: int = MAX_CONFIGURATIONS,
    on_progress: Any = None,
) -> Sweep:
    """Execute the agent's analysis over the complete product of its recorded alternatives.

    Complete rather than sampled, because the factors are categorical and few: enumerating the
    product makes the variance decomposition exact rather than estimated, with no convergence
    question to argue about (see :func:`beacon.measure.sensitivity.exact_sobol_indices`). A
    choice recorded with no alternatives contributes one level and therefore no variance, which
    is the correct treatment of something that was never actually in question.
    """
    varying = [c for c in choices if levels_for(c)]
    if not varying:
        raise ReplayError(
            "no recorded choices to vary, so there is nothing to measure. The agent records "
            "choices through record_choice; a run that recorded none has nothing whose effect "
            "on the ranking can be reported."
        )

    factor_names = [c.name for c in varying]
    level_sets = [levels_for(c) for c in varying]
    total = 1
    for levels in level_sets:
        total *= len(levels)
    def _run(combo: Sequence[Any]) -> ReplayResult:
        return replay_once(
            sandbox=sandbox,
            workspace=workspace,
            code=code,
            assignment=dict(zip(factor_names, combo)),
        )

    screened_out: list[str] = []
    narrowed: list[str] = []
    if total > max_configurations:
        level_sets, screened_out = _screen(
            factor_names=factor_names, level_sets=level_sets, run=_run
        )
        total = 1
        for levels in level_sets:
            total *= len(levels)
        # Still too large: narrow the widest factors rather than refuse. Refusing produced no
        # sensitivity analysis at all, which is worse than one that says what it left out --
        # and the choices reaching this point are exactly the ones the screen showed DO move
        # the ranking, so throwing the whole design away discards the finding. Alternatives
        # are dropped from the end, never the value the analysis actually took, and every drop
        # is recorded so the report can say the multiverse was narrowed and by how much.
        while total > max_configurations:
            widest = max(range(len(level_sets)), key=lambda i: len(level_sets[i]))
            if len(level_sets[widest]) <= 2:
                break
            dropped = level_sets[widest][-1]
            level_sets[widest] = level_sets[widest][:-1]
            narrowed.append(f"{factor_names[widest]} (dropped {dropped!r})")
            total = 1
            for levels in level_sets:
                total *= len(levels)

        if total > max_configurations:
            sizes = ", ".join(
                f"{n} x{len(v)}" for n, v in zip(factor_names, level_sets) if len(v) > 1
            )
            raise ReplayError(
                f"even after screening and narrowing every choice to two alternatives, the "
                f"design is {total:,} configurations ({sizes}), above the "
                f"{max_configurations:,} this sweep will execute. Each configuration re-runs "
                "the whole analysis, so the cost is real rather than notional. Raise "
                "max_configurations deliberately, or record fewer choices."
            )

    design = [list(combo) for combo in itertools.product(*level_sets)]
    # Report as it goes. The sweep makes no tool calls, so a progress feed that hooks tool calls
    # shows nothing for its whole duration -- three and a half minutes of a finished-looking
    # screen on one run, ninety on a large design. A person watching cannot tell that from a
    # hang.
    results = []
    for index, combo in enumerate(design, start=1):
        results.append(_run(combo))
        if on_progress is not None:
            on_progress(index, len(design))
    return Sweep(
        factor_names=factor_names,
        design=design,
        results=results,
        screened_out=screened_out,
        narrowed=narrowed,
    )


def choices_from(manifest: Manifest, *, stage: str | None = None) -> list[Choice]:
    """The recorded choices a sweep should vary, optionally limited to one stage."""
    return [c for c in manifest.choices if stage is None or c.stage == stage]
