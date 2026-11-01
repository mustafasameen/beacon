"""Grade what the agent produced, using machinery the agent cannot reach.

The analyst loop generates; this verifies. Keeping the two apart is the whole reason an agent
writing its own analysis code is defensible here: a generator that scores its own work is not an
independent check, and none of the functions below are exposed as tools.

What verification means, precisely, is not "is the ranking correct". There is no ground truth for
which census tracts most deserve flood mitigation, which is exactly why the challenge sets no
accuracy leaderboard. It means: **how much of this ranking is a consequence of decisions that
could reasonably have gone the other way, and which of those decisions is a person, not a
measurement, obliged to settle.**

Three numbers come out of that. The **noise floor** is how far the priority set moves when the
input data is resampled within its own published margins and no decision is changed at all; an
effect smaller than that has not been shown to be an effect. The **variance decomposition** is
how much each recorded choice moved the set, computed exactly over the complete product of its
alternatives rather than estimated. The **robust core** is the units that stay in the priority
set under every configuration, which is the part of the answer no contested decision is holding
up.

Design lineage: Realises designed stages 7 (Measure), 8 (Critic) and 9 (Decision Gate), run together
and deliberately out of the agent's reach.
"""

from __future__ import annotations

import ast
import json
import re

import numpy as np

from dataclasses import dataclass, field
from typing import Any

from beacon.agent.replay import ReplayEquality, Sweep, check_replay_equality
from beacon.hitl.model import Consequence, option_key
from beacon.manifest import Choice, ChoiceKind, Manifest
from beacon.contracts import Finding
from beacon.check import gate, review
from beacon.measure.sensitivity import (
    design_is_complete,
    exact_sobol_indices,
    membership_matrix,
    per_choice_movement,
)
from beacon.contracts import Decision, Sensitivity

#: Used when no measured floor is supplied. Zero means every non-zero effect clears it, which
#: overstates what has been shown; callers that can measure a floor should. It is not silently
#: substituted -- :attr:`VerifiedRun.floor_measured` records which was used, so a report cannot
#: present an assumed threshold as a measured one.
ASSUMED_FLOOR = 0.0


@dataclass
class VerifiedRun:
    """Everything the deterministic layer concluded about one agent-produced ranking."""

    sensitivity: Sensitivity
    decisions: list[Decision]
    consequences: dict[str, Consequence]
    robust_core: list[str]
    contested: list[str]
    k: int
    floor_measured: bool
    failed_configurations: int = 0
    units_seen: list[str] = field(default_factory=list)
    findings: list[Any] = field(default_factory=list)
    #: Choices a screening pass pinned to the agent's own value because varying them
    #: alone did not move the ranking. Their reported effect of zero is what the
    #: screen measured, not a decomposition over the complete product.
    screened_out: list[str] = field(default_factory=list)
    #: Alternatives dropped to fit the configuration cap. The multiverse executed is narrower
    #: than the one recorded, and a report that omits this overstates what was examined.
    narrowed: list[str] = field(default_factory=list)
    #: Unit identifier to the share of successful configurations that selected it, descending.
    selection_frequency: dict[str, float] = field(default_factory=dict)
    configurations: int = 0
    #: Whether the replay at the taken configuration reproduced the delivered answer (condition B2).
    #: ``None`` only for a record built by hand; :func:`verify` always sets it, to "not checked"
    #: when it was given no delivered ranking to compare with.
    replay_equality: ReplayEquality | None = None

    def selected_at_least(self, share: float) -> list[str]:
        """Units selected in at least ``share`` of configurations.

        The honest replacement for a binary robust core once a sweep has many configurations.
        An intersection over a hundred-odd configurations is close to certain to be empty even
        when the answer is stable, because it takes one configuration excluding a unit to drop
        it; reporting that emptiness as "nothing is robust" would be a statement about the size
        of the design rather than about the analysis. A frequency threshold says what a planner
        actually wants to know: how often does this tract come up whatever we assume.
        """
        return [u for u, f in self.selection_frequency.items() if f >= share]

    @property
    def escalations(self) -> list[Decision]:
        return [d for d in self.decisions if d.route == "ask"]


def _key(value: Any) -> Any:
    """A hashable identity for a sweep level; the same one a question uses to look it up."""
    return option_key(value)


def one_at_a_time_slice(
    sweep: Sweep, factor: str, k: int
) -> tuple[dict[Any, list[str]], list[Any]]:
    """The priority set under each level of ``factor``, with every other factor held put.

    Held at the agent's own value, which :func:`beacon.agent.replay.levels_for` places first in
    each factor's levels. This is the slice a person is actually being asked about: "if you
    change this one thing, what happens", not "what happens across every combination at once".
    The full product still drives the variance decomposition, where interactions are the point;
    here they would make the answer unreadable.

    Returns the computable slice and, separately, the levels whose configuration failed. A
    failed replay has no priority set, and returning it as an empty one would render a crash
    as the option that removes everything -- the most dramatic entry in the panel, describing
    something that never happened.
    """
    if factor not in sweep.factor_names:
        return {}, []
    position = sweep.factor_names.index(factor)
    baseline = [levels[0] for levels in _levels_by_factor(sweep)]

    out: dict[Any, list[str]] = {}
    failed: list[Any] = []
    for combo, result in zip(sweep.design, sweep.results):
        others_at_baseline = all(
            value == baseline[i] for i, value in enumerate(combo) if i != position
        )
        if not others_at_baseline:
            continue
        if result.ok:
            out[_key(combo[position])] = result.top_k(k)
        else:
            failed.append(_key(combo[position]))
    return out, failed


def _levels_of(design: list[list[Any]]) -> list[list[Any]]:
    """The levels each column of ``design`` takes, in order of first appearance."""
    levels: list[list[Any]] = [[] for _ in (design[0] if design else [])]
    for combo in design:
        for i, value in enumerate(combo):
            if value not in levels[i]:
                levels[i].append(value)
    return levels


def _levels_by_factor(sweep: Sweep) -> list[list[Any]]:
    """Recover each factor's level list, in order, from the enumerated design."""
    levels: list[list[Any]] = [[] for _ in sweep.factor_names]
    for combo in sweep.design:
        for i, value in enumerate(combo):
            if value not in levels[i]:
                levels[i].append(value)
    return levels



_BOUND_CHOICE = re.compile(r"""choice\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']""")


def inert_choices(
    sweep: Sweep,
    manifest: Manifest,
    analysis_code: str | None,
    k: int = 20,
) -> list[Finding]:
    """Findings for recorded choices that could not have changed the answer.

    A decomposition reporting 0.0000 for every factor reads as an unusually robust result. It is
    more often a disconnected one, and the numbers alone cannot tell the two apart: "20 units in
    every one of 243 configurations" is exactly what both look like.

    Two distinct ways it happens, both observed on one live run:

    *Never bound.* A choice is recorded in the manifest -- by ``record_choice``, or by
    ``ask_person`` when a person settles it -- but the analysis code never reads it through
    ``beacon_ws.choice``. The sweep varies a manifest entry no code consults. Three of five
    choices on that run were in this state, including both answers a person had given: the agent
    honoured those by hard-coding them, which keeps the answer right and makes the alternative
    unreplayable, so the consequence panel can no longer say what a different answer would have
    done. This is decidable from the code alone, so it is reported as ``blocking``.

    *Bound but inert.* The choice is read and every branch does the same thing -- on that run one
    ``if/elif/else`` had three identical bodies, one commented "not implemented". Reported as a
    ``warning`` against the one-at-a-time slice, because a choice that genuinely does not move
    the answer is a legitimate finding and cannot be told from a degenerate branch without
    reading what the branches do. The slice holds every other factor at the agent's own value,
    so a choice that is inert there but active in combination is not caught; that is the same
    scope the consequence panel already has, and widening it would flag interactions as defects.
    """
    findings: list[Finding] = []
    bound = set(_BOUND_CHOICE.findall(analysis_code)) if analysis_code else set()
    # A choice the screening pass pinned is still a recorded choice. Skipping it here left
    # both checks silent on exactly the choices most likely to be disconnected: a person's
    # answer the code never read moved nothing when varied alone, was pinned for that reason,
    # and then escaped the check that would have said why. Observed on two live runs.
    screened = {str(n) for n in (getattr(sweep, "screened_out", []) or [])}
    alternatives = {c.name: len(c.alternatives) + 1 for c in manifest.choices}

    for name in sweep.factor_names:
        levels = levels_for_name(sweep, name)
        if len(levels) < 2 and name not in screened:
            continue
        n_values = max(len(levels), alternatives.get(name, 0))

        if analysis_code is not None and name not in bound:
            findings.append(
                Finding(
                    severity="blocking",
                    stage="verify",
                    message=(
                        f"choice {name!r} was recorded with {n_values} value(s)"
                        + (", pinned by the screening pass," if name in screened else ", varied,")
                        + f" and the analysis code never reads it -- there is no "
                        f"beacon_ws.choice({name!r}, ...) binding it. Its reported effect of "
                        f"zero measures nothing."
                    ),
                    remedy=(
                        f"Bind it in the analysis: {name} = beacon_ws.choice({name!r}, "
                        "<default>), and use the value. A choice the code does not read cannot "
                        "be varied, so it drops out of the reported uncertainty silently."
                    ),
                    code=f"choice_never_bound:{name}",
                )
            )
            continue

        if len(levels) < 2:
            # Pinned by the screen: varying it alone moved nothing, which is the one-at-a-time
            # finding below, established one step earlier and reported under the same name.
            findings.append(
                Finding(
                    severity="warning",
                    stage="verify",
                    message=(
                        f"choice {name!r} was pinned by the screening pass: varied alone across "
                        f"{n_values} values, with every other choice held at the value the "
                        "analysis took, every one produced an identical answer, so it was left "
                        "out of the sweep. This is a one-at-a-time result and does not mean the "
                        "choice does not matter."
                    ),
                    remedy=(
                        "Check that the branches on this choice actually differ. If they do, "
                        "this is a real robustness finding and worth saying so explicitly."
                    ),
                    code=f"choice_inert:{name}",
                )
            )
            continue

        slice_, _failed = one_at_a_time_slice(sweep, name, k)
        outcomes = {tuple(units) for units in slice_.values()}
        if len(slice_) > 1 and len(outcomes) == 1:
            findings.append(
                Finding(
                    severity="warning",
                    stage="verify",
                    message=(
                        f"choice {name!r} was varied across {len(slice_)} values and every one "
                        "produced an identical answer, with every other choice held at the "
                        "value the analysis took. This is a one-at-a-time result and does not "
                        "mean the choice does not matter: check its total effect in the table "
                        "above, which counts what it does in combination with the others."
                    ),
                    remedy=(
                        "Check that the branches on this choice actually differ. If they do, "
                        "this is a real robustness finding and worth saying so explicitly -- "
                        "and if its total effect is large while this says it changed nothing "
                        "alone, that is the more interesting finding: the choice matters only "
                        "together with another one, which a one-at-a-time analysis would report "
                        "as harmless."
                    ),
                    code=f"choice_inert:{name}",
                )
            )
    return findings


def unread_after_binding(analysis_code: str | None) -> list[Finding]:
    """Findings for a choice the code reads and then never uses.

    Between the two checks either side of this one there was a gap wide enough for a whole run to
    fall through. :func:`inert_choices` asks whether the analysis read the choice, and it did.
    :func:`identical_branches` asks whether the branches on it do the same thing, and there were
    no branches. A value bound from ``beacon_ws.choice`` and then mentioned nowhere else passes
    both, so the sweep varies it, every configuration computes the same answer, and the
    decomposition reports an effect of exactly zero.

    Zero is what a choice that does not matter looks like. It is also what a choice nobody wired
    up looks like, and the difference is the whole point of recording choices, so the two must
    not be reported the same way. Observed on a live run whose three recorded choices all read
    back cleanly, none of which reached the computation: every effect came out 0.000 and the
    report presented that as an answer robust to its own assumptions.

    Detected structurally: the name is bound from a choice and then appears nowhere else in the
    module. A name used anywhere at all is left alone, since whether a use is meaningful is not
    something a checker can decide.
    """
    if not analysis_code:
        return []
    try:
        tree = ast.parse(analysis_code)
    except SyntaxError:
        return []

    bound: dict[str, str] = {}
    binding_nodes: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if not (isinstance(func, ast.Attribute) and func.attr == "choice"):
            continue
        args = node.value.args
        if not args or not isinstance(args[0], ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                bound[target.id] = str(args[0].value)
                binding_nodes.add(id(target))

    if not bound:
        return []

    used = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and id(node) not in binding_nodes
    }

    findings = []
    for name, choice in sorted(bound.items()):
        if name in used:
            continue
        findings.append(
            Finding(
                severity="blocking",
                stage="verify",
                message=(
                    f"choice {choice!r} is read into {name!r} and then never used, so every "
                    f"alternative computes the same answer and its effect comes back as exactly "
                    f"zero. That zero means the choice was not wired up, not that it does not "
                    f"matter."
                ),
                remedy=(
                    f"Use {name!r} in the analysis -- branch on it, or read the column it names "
                    f"-- or stop recording it. A choice that reaches no computation cannot be "
                    f"measured, and reporting its effect as zero presents an untested assumption "
                    f"as a robust one."
                ),
                code=f"choice_unread_after_binding:{choice}",
            )
        )
    return findings


def identical_branches(analysis_code: str | None) -> list[Finding]:
    """Findings for a choice the code branches on where the branches do the same thing.

    :func:`inert_choices` can see that a choice was read and that varying it changed nothing,
    and cannot tell a choice that genuinely does not matter from one whose branches are
    decoration. That distinction needs reading what the branches do, which is what this does.

    Observed on a live run: an ``if/elif/else`` on a recorded choice with three identical
    bodies, one of them commented "not implemented". The sweep dutifully ran all three levels,
    the decomposition reported no effect, and the run presented that as robustness.

    Compared structurally, not textually, so different spacing or a renamed local does not hide
    a duplicate and a comment does not manufacture one -- comments are absent from the tree.
    Only *exact* structural repeats are reported. Two branches that differ anywhere are left
    alone, because deciding whether two different computations mean the same thing is not
    something a checker can do, and a false accusation here would send someone rewriting
    correct code.
    """
    if not analysis_code:
        return []
    try:
        tree = ast.parse(analysis_code)
    except SyntaxError:
        return []

    # Locals bound from a recorded choice: `cut = beacon_ws.choice("threshold", 0.5)`.
    from_choice: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if not (isinstance(func, ast.Attribute) and func.attr == "choice"):
            continue
        args = node.value.args
        if not args or not isinstance(args[0], ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                from_choice[target.id] = str(args[0].value)

    if not from_choice:
        return []

    findings: list[Finding] = []
    seen_tests: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or id(node) in seen_tests:
            continue
        mentioned = {
            sub.id for sub in ast.walk(node.test)
            if isinstance(sub, ast.Name) and sub.id in from_choice
        }
        if not mentioned:
            continue

        # Flatten the elif chain: `if/elif/else` nests each elif inside the previous orelse.
        bodies: list[list[ast.stmt]] = []
        current: ast.If | None = node
        while current is not None:
            seen_tests.add(id(current))
            bodies.append(current.body)
            orelse = current.orelse
            if len(orelse) == 1 and isinstance(orelse[0], ast.If):
                current = orelse[0]
            else:
                if orelse:
                    bodies.append(orelse)
                current = None

        if len(bodies) < 2:
            continue
        shapes = [
            "\n".join(ast.dump(statement) for statement in body) for body in bodies
        ]
        duplicates = len(shapes) - len(set(shapes))
        if duplicates:
            names = ", ".join(sorted(from_choice[m] for m in mentioned))
            findings.append(
                Finding(
                    severity="blocking",
                    stage="verify",
                    message=(
                        f"the analysis branches on {names} at line {node.lineno}, and "
                        f"{duplicates + 1} of its {len(bodies)} branches do exactly the same "
                        "thing. The choice is recorded and varied, so the sweep reports it as "
                        "having no effect -- which is indistinguishable from a decision that "
                        "genuinely does not matter. Either make the branches differ or stop "
                        "recording it as a choice."
                    ),
                    code=f"identical_branches:{names}",
                )
            )
    return findings


def levels_for_name(sweep: Sweep, name: str) -> list[Any]:
    """Every distinct value ``name`` took across the executed design."""
    if name not in sweep.factor_names:
        return []
    position = sweep.factor_names.index(name)
    seen: list[Any] = []
    for combo in sweep.design:
        value = combo[position]
        if value not in seen:
            seen.append(value)
    return seen


def resolution_findings(ranking: Any, k: int, unit_word: str = "units") -> list[Finding]:
    """Findings about how much the score actually distinguishes the things it ranks.

    A ranking can be arithmetically correct and still carry far less information than its length
    implies. Scoring facilities against a hazard surface published per tract gives every facility
    in a tract the same value, so the result is a tract ranking with duplicates wearing facility
    names. On a Butte County schools run, 115 schools carried **36 distinct scores**.

    Two things are reported, and the second is the one that changes an answer:

    *Resolution.* How many distinct scores there are against how many units. Low resolution is
    not automatically wrong -- it is the honest consequence of the data available -- but a reader
    comparing rank 40 with rank 41 deserves to know they may be the same number.

    *A tie across the cut.* When the unit at rank ``k`` and the unit at rank ``k+1`` hold the same
    score, membership of the priority set was decided by sort order rather than by anything about
    the units. On that same run, ranks 19 to 22 were four schools tied to the sixteenth decimal
    place in one tract; two were inside the top twenty and two were not. Everything downstream --
    the robust core, every selection frequency, the maps -- inherits that arbitrariness.
    """
    if ranking is None or len(ranking) == 0 or "score" not in getattr(ranking, "columns", []):
        return []

    findings: list[Finding] = []
    scores = ranking["score"].dropna()
    distinct, total = int(scores.nunique()), int(len(scores))

    if total > distinct > 0 and distinct < total / 2:
        findings.append(
            Finding(
                severity="warning",
                stage="verify",
                message=(
                    f"{total} {unit_word} share only {distinct} distinct scores, so the ranking "
                    f"separates them into {distinct} groups rather than {total} places."
                ),
                remedy=(
                    "Usually this means the score comes from a coarser geography than the thing "
                    "being ranked -- a per-tract hazard value inherited by every facility in the "
                    "tract. Either say so beside the ranking, or add a discriminator measured on "
                    "the units themselves."
                ),
                code="low_score_resolution",
            )
        )

    if total > k:
        ordered = scores.sort_values(ascending=False).tolist()
        if ordered[k - 1] == ordered[k]:
            tied = sum(1 for value in ordered if value == ordered[k - 1])
            findings.append(
                Finding(
                    severity="blocking",
                    stage="verify",
                    message=(
                        f"the top-{k} cut falls inside a tie: {tied} {unit_word} share the score "
                        f"at rank {k}, so which of them are in the priority set was decided by "
                        "sort order, not by the data."
                    ),
                    remedy=(
                        f"Report all {tied} tied {unit_word} together, or widen k past the tie, "
                        "or rank them on something that actually differs. The robust core and "
                        "every selection frequency inherit this."
                    ),
                    code="tie_across_top_k_cut",
                )
            )
    return findings


def verify(
    *,
    sweep: Sweep,
    manifest: Manifest,
    k: int = 20,
    noise_floor: float | None = None,
    noise_floor_se: float = 0.0,
    analysis_code: str | None = None,
    ranking: Any = None,
    unit_word: str = "units",
    state: Any = None,
    delivered_ranking: Any = None,
) -> VerifiedRun:
    """Decompose the sweep, route every choice, and build the consequence of each question.

    ``noise_floor`` should be a measured value (see :mod:`beacon.measure.noise_floor`). When it
    is ``None`` the decomposition still runs and the routing still happens, but with no floor to
    compare against a technical choice settles only if it did not move the priority set at all
    and is otherwise asked, and :attr:`VerifiedRun.floor_measured` is ``False`` so a report can
    say so rather than implying a threshold it does not have.

    ``delivered_ranking`` is the ranking the run delivered. With it the replay at the taken
    configuration is compared with that answer (:func:`~beacon.agent.replay.check_replay_equality`)
    and the verdict is recorded on the manifest and in :attr:`VerifiedRun.replay_equality`; a
    mismatch is also a failed check in the review. Without it the verdict is "not checked".

    Failed configurations are counted and excluded rather than silently treated as empty
    priority sets. An empty set is a real answer -- it means the analysis selected nothing --
    and scoring a crashed replay as one would make a broken alternative look like a dramatic
    effect, which is the opposite of what happened.
    """
    usable = [(combo, r) for combo, r in zip(sweep.design, sweep.results) if r.ok]
    failed = len(sweep.results) - len(usable)
    if not usable:
        # Carry the actual failure, not a pointer to it. Saying "the stderr is the place to
        # start" leaves whoever reads this to go and find a temporary directory that may already
        # have been cleaned up, which is exactly what happened the first time this fired.
        first = sweep.results[0] if sweep.results else None
        detail = (first.stderr or "no output").strip()[-1200:] if first else "no results at all"
        assignment = dict(first.assignment) if first else {}
        raise ValueError(
            f"every one of the {len(sweep.results)} configurations failed, so there is nothing "
            f"to decompose. The first was {assignment} and it failed with:\n\n{detail}"
        )

    design = [combo for combo, _ in usable]
    selections = [r.top_k(k) for _, r in usable]
    # What "the answer moved" means depends on what kind of answer it is. For a ranked set it
    # is which units are in the priority set; for a single number it is the number itself. Both
    # go through the same exact decomposition -- it takes a universes-by-columns matrix and does
    # not care what the columns represent -- but building the matrix from set membership when
    # the answer is one number gives a column that never varies, and every choice would be
    # reported as having had no effect. A silent zero is indistinguishable from robustness.
    values = [r.value for _, r in usable]
    if values and all(v is not None for v in values):
        matrix = np.asarray(values, dtype=float).reshape(-1, 1)
        units = ["(the answer)"]
    else:
        matrix, units = membership_matrix(selections)
    effects = exact_sobol_indices(design, matrix, sweep.factor_names)
    # Movement is the quantity the floor is a threshold for, and it is only defined when the
    # answer is a set of units. A scalar answer has no Jaccard distance to the floor's own
    # measurement, so it is left unset and the gate escalates rather than comparing a share
    # against a distance and calling the result settled.
    if units != ["(the answer)"]:
        movements = per_choice_movement(design, selections, sweep.factor_names)
        for effect in effects:
            effect.movement = movements.get(effect.choice)

    # The decomposition is exact over a complete product and an unbalanced estimate over
    # anything less, and the exclusion above is exactly what makes it less. Without this a run
    # that lost an eighth of its product would report its indices exactly as one that lost none,
    # and the factors that lose cells are the ones whose alternatives break the analysis, which
    # are rarely the inert ones.
    #
    # This records the gap rather than routing on it. Whether an unbalanced index should still
    # be allowed to settle a technical choice is a question about autonomy, not about
    # arithmetic, and it is not a checker's to answer.
    complete, imbalance = design_is_complete(design, sweep.factor_names)
    if failed and complete:
        # Every cell of one level failed, so what ran is a complete product of the levels that
        # remain and ``design_is_complete`` sees nothing missing. The product that was enumerated
        # is still not the one decomposed.
        lost = [
            f"{name} = {value!r}"
            for name, recorded, ran in zip(
                sweep.factor_names, _levels_by_factor(sweep), _levels_of(design)
            )
            for value in recorded
            if value not in ran
        ]
        complete = False
        imbalance = (
            f"{failed} of {len(sweep.results)} configurations failed and were excluded"
            + (f", losing every configuration with {'; '.join(lost[:4])}" if lost else "")
        )
    if not complete:
        manifest.note(
            f"variance decomposition ran on an incomplete design: {imbalance}. The indices are "
            f"unbalanced estimates rather than exact, because {failed} configuration(s) could "
            f"not be computed and were excluded, so it is not marked converged."[:400]
        )

    floor = ASSUMED_FLOOR if noise_floor is None else noise_floor
    # Converged only over a design in which nothing failed or is missing. ``complete_design`` is
    # the distinct flag (``Sensitivity.incomplete_design`` reads it the other way round) and it
    # is what says why: the critic warns about an incomplete design rather than blocking on it.
    sensitivity = Sensitivity(noise_floor=floor, effects=effects, converged=complete,
                              complete_design=complete, design_gap=imbalance,
                              noise_floor_se=noise_floor_se if noise_floor is not None else 0.0,
                              noise_floor_measured=noise_floor is not None)
    decisions = gate.run(manifest, sensitivity)

    by_name: dict[str, Choice] = {c.name: c for c in manifest.choices}
    consequences: dict[str, Consequence] = {}
    for decision in decisions:
        if decision.route != "ask":
            continue
        choice = by_name.get(decision.choice)
        if choice is None:
            continue
        per_alternative, uncomputable = one_at_a_time_slice(sweep, decision.choice, k)
        if _changes_nothing(per_alternative, uncomputable):
            # The slice holds every other choice at the agent's own value, so it cannot see a
            # choice that matters only together with another one: with ``i`` mattering only when
            # ``j`` takes its other value, the slice at the agent's ``j`` is identical and ``i``
            # still moves the set across the replayed configurations. A question is therefore
            # dropped only when the choice's movement over the whole replayed set is exactly
            # zero -- every pair of configurations differing in it alone selects the same units.
            movement = gate.effect_for(choice, sensitivity)
            if choice.kind is ChoiceKind.VALUE and movement == 0:
                # Every alternative selects the same units, so there is nothing here for a person
                # to decide about *this* run. Asking anyway spends the attention we need for the
                # choices that do move the answer -- and the panel would print its own table
                # showing 0 new and 0 dropped on every row, directly beside the question.
                # Observed live.
                decision.route = "settle"
                decision.basis = (
                    f"value-laden, and on this data it changes nothing: across all "
                    f"{len(usable)} replayed configurations, every pair that differs in this "
                    f"choice alone selects the same units (movement exactly 0; "
                    f"{len(next(iter(per_alternative.values())))} units at the delivered "
                    f"configuration). Taken as {choice.taken!r}. Worth revisiting on data where "
                    "it does move the answer"
                )
                continue
            if movement:
                # Kept, and said why the panel's table will show no change: at the agent's own
                # values the alternatives agree, and the choice moves the set in combination.
                decision.basis += (
                    f"; at the agent's own values every alternative selects the same units, but "
                    f"the choice moves the priority set by {movement:.3f} across the replayed "
                    "configurations (it matters in combination with another choice), so it is "
                    "still asked"
                )
        if _covers_every_option(choice, per_alternative, uncomputable):
            consequences[decision.choice] = Consequence(
                per_alternative=per_alternative, uncomputable=uncomputable
            )

    # Condition B2: the replay is evidence about the delivered program only if the program, run
    # again with every choice at the value it took, gives back the answer delivered. The sweep
    # ran it at that configuration already, so this is a comparison and costs no execution. It is
    # put on the manifest before the review below runs, because the review reads it from there; a
    # mismatch leaves the routes as they are and is a failed check in the review, so it cannot
    # be passed over without being read.
    if delivered_ranking is None:
        equality = ReplayEquality(
            "not checked", k, "no delivered ranking was supplied to compare the replay with"
        )
    else:
        equality = check_replay_equality(
            sweep,
            {c.name: c.taken for c in manifest.choices if c.name in sweep.factor_names},
            delivered_ranking,
            k,
        )
        if equality.verdict != "not checked":
            manifest.replay_equality = equality.to_dict()
        if equality.failed:
            manifest.note(f"replay equality: FAILED -- {equality.reason}"[:400])

    # The reliability review supersedes a bare critic call here. It runs the existing
    # critic internally, so every finding reported before is still reported, and adds
    # the task-alignment, spatial-rule and computational checks on top.
    findings = review.findings_for(manifest, state=state, sensitivity=sensitivity)
    findings = findings + inert_choices(sweep, manifest, analysis_code, k)
    findings = findings + identical_branches(analysis_code)
    findings = findings + unread_after_binding(analysis_code)
    findings = findings + resolution_findings(ranking, k, unit_word)

    sets = [set(s) for s in selections]
    core = sorted(set.intersection(*sets)) if sets else []
    seen = sorted(set.union(*sets)) if sets else []
    contested = sorted(u for u in seen if u not in set(core))

    counts: dict[str, int] = {}
    for selection in sets:
        for unit in selection:
            counts[unit] = counts.get(unit, 0) + 1
    total = len(sets) or 1
    frequency = {
        unit: count / total
        for unit, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    return VerifiedRun(
        sensitivity=sensitivity,
        decisions=decisions,
        consequences=consequences,
        robust_core=core,
        contested=contested,
        findings=findings,
        k=k,
        floor_measured=noise_floor is not None,
        failed_configurations=failed,
        screened_out=list(getattr(sweep, "screened_out", [])),
        narrowed=list(getattr(sweep, "narrowed", [])),
        units_seen=seen,
        selection_frequency=frequency,
        configurations=len(sets),
        replay_equality=equality,
    )


def _changes_nothing(per_alternative: dict[Any, list[str]], uncomputable: list[Any]) -> bool:
    """Whether every computable alternative selects exactly the same units.

    An alternative that could not be computed is a real difference -- "this option cannot be
    produced" is something a person should hear -- so a choice with any uncomputable level is
    never silently settled by this.
    """
    if uncomputable or len(per_alternative) < 2:
        return False
    outcomes = {tuple(units) for units in per_alternative.values()}
    return len(outcomes) == 1


def _covers_every_option(
    choice: Choice, per_alternative: dict[Any, list[str]], uncomputable: list[Any]
) -> bool:
    """Whether a consequence covers every option its question will list.

    A partial consequence is refused rather than shown. The panel states what enters and leaves
    relative to the agent's recommendation, so an option missing from the mapping has no defined
    comparison; rendering the rest would produce a panel that quietly says less than it appears
    to, which is worse for a person deciding than showing no consequence at all.
    """
    options = [_key(option) for option in (choice.taken, *choice.alternatives)]
    covered = {_key(k) for k in per_alternative} | {_key(u) for u in uncomputable}
    return all(option in covered for option in options)


def summarise(run: VerifiedRun) -> str:
    """A short human-readable account of what verification concluded."""
    lines = [
        f"noise floor {run.sensitivity.noise_floor:.4f} "
        f"({'measured' if run.floor_measured else 'ASSUMED, not measured'})",
        f"top-{run.k} over {run.configurations} configuration(s): "
        f"{len(run.robust_core)} in every one, "
        f"{len(run.selected_at_least(0.9))} in at least 90%, "
        f"{len(run.selected_at_least(0.5))} in at least half, "
        f"{len(run.units_seen)} seen at all",
    ]
    if run.failed_configurations:
        lines.append(f"{run.failed_configurations} configuration(s) failed and were excluded")
    if run.sensitivity.incomplete_design:
        lines.append(
            "incomplete design, so the decomposition is NOT marked converged and its indices are "
            f"estimates, not exact: {run.sensitivity.design_gap}"
        )
    equality = run.replay_equality
    if equality is not None and equality.failed:
        lines.append(f"REPLAY EQUALITY FAILED: {equality.reason}")
    if run.screened_out:
        lines.append(
            f"{len(run.screened_out)} choice(s) were screened out before the product was built "
            f"({', '.join(run.screened_out)}): varying each one alone did not move the ranking, "
            "so they are held at the agent's value and reported as having no effect. An "
            "interaction between two of them would not have been seen."
        )
    if getattr(run, "narrowed", None):
        lines.append(
            f"{len(run.narrowed)} alternative(s) were dropped to fit the configuration cap "
            f"({', '.join(run.narrowed)}): the value the analysis took was kept and the "
            "furthest alternative removed, so the effects below are measured over a narrower "
            "range than was recorded and are, if anything, understated."
        )
    lines.append("")
    lines.append(
        f"{'choice':32} {'moved':>8} {'first-order':>12} {'total-effect':>13}  clears floor?"
    )
    for effect in sorted(
        run.sensitivity.effects, key=lambda e: -(e.movement if e.movement is not None else -1)
    ):
        moved = "     --" if effect.movement is None else f"{effect.movement:8.4f}"
        clears = (
            "not measured"
            if effect.movement is None
            else {"above": "YES", "at the floor": "at floor", "below": "no",
                  "no floor": "no floor"}[run.sensitivity.floor_verdict(effect.movement)]
        )
        lines.append(
            f"  {effect.choice:30} {moved} {effect.first_order:12.4f} "
            f"{effect.total_effect:13.4f}  {clears}"
        )
    routed: dict[str, int] = {}
    for decision in run.decisions:
        routed[decision.route] = routed.get(decision.route, 0) + 1
    lines.append("")
    lines.append(f"gate routed: {routed}")

    if run.findings:
        by_severity: dict[str, int] = {}
        for finding in run.findings:
            key = str(getattr(finding, "severity", "?"))
            by_severity[key] = by_severity.get(key, 0) + 1
        lines.append(f"critic: {len(run.findings)} finding(s) {by_severity}")
        for finding in run.findings[:5]:
            lines.append(f"  [{getattr(finding, 'severity', '?')}] {getattr(finding, 'message', finding)}")
    else:
        lines.append("critic: no findings")
    return "\n".join(lines)
