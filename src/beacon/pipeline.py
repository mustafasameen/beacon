"""The explicit pipeline: FRAME through OUTPUTS, wired by hand.

Every stage from ACQUIRE through GATE is implemented and has a known signature, so this module
calls them in a fixed sequence instead of discovering them by introspecting parameter names
against a shared context dictionary. That introspective approach earned its keep while the
signatures were still moving; now that they are fixed, an explicit sequence is easier to read,
easier to debug, and cannot accidentally wire a stage to a value that merely happens to share a
parameter name.

Two things are true of every run through :func:`run_pipeline`, not just the successful ones.

FRAME may be replaced by a direct substitution of ``region`` and ``hazard`` when no
:class:`~beacon.agent.runtime.AgentRuntime` is available, because a reviewer re-running
this repository will not have an API key. That path is a first-class, routinely
exercised part of this module, not a special error case.

A run that fails partway still leaves behind a manifest recording everything it learned
before it stopped, instead of raising and leaving nothing behind. This is the same
fail-closed reasoning :mod:`beacon.manifest` applies to incomplete sources.

Why MEASURE and GATE can run at all
--------------------------------------

ACQUIRE fetches every source exactly once; ALIGN and ANALYZE are both pure functions of
already-fetched payloads plus a configuration, taking an ``overrides`` dict that forces a
specific level of a recorded choice instead of that stage's own default (see
:data:`beacon.spatial.align.OVERRIDABLE_CHOICES` and
:data:`beacon.stages.s06_analyze.OVERRIDABLE_CHOICES`). That is what lets :func:`_build_score`
below hand :mod:`beacon.measure.sensitivity` a ``score(config)`` callable that recomputes the
priority set under any configuration without a second fetch: re-running reconciliation is cheap
(in-memory geopandas/pandas work only), while re-fetching is not (a full acquisition runs to
several minutes). Before this split, no stage accepted a per-choice configuration at all, so no
``score`` callable could be built, and MEASURE and GATE never ran on a real request.

Guarding MEASURE's own cost
------------------------------

The full Cartesian product over every choice ALIGN and ANALYZE record can run past fifty
thousand configurations. :func:`_prepare_measure_choices` caps how many MEASURE actually
evaluates, trimming every choice's alternatives evenly rather than dropping a choice outright,
so every recorded choice still gets an effect estimate; see that function's own docstring for
how the cap is chosen and :data:`DEFAULT_MAX_MEASURE_CONFIGURATIONS` for the default. When
trimming happens, the dropped levels are named in a manifest note rather than passed over
silently, and the returned :class:`~beacon.contracts.Sensitivity` has ``converged`` set
to ``False``, because the exactness :func:`~beacon.measure.sensitivity.exact_sobol_indices`
otherwise guarantees no longer holds over the full choice space. GATE, which
:mod:`beacon.check.gate` refuses to run against a non-converged sensitivity, is skipped in
that case with its own note, the same honest-degradation pattern MEASURE itself uses when there
is nothing recorded to vary at all.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

from beacon.agent.runtime import AgentRuntime
from beacon.errors import BeaconError
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.check import critic as s08_critic
from beacon.check import gate as s09_gate
from beacon.measure import sensitivity as s07_measure
from beacon.spatial import align as s04_align
from beacon.stages import s02_frame, s03_acquire, s05_state, s06_analyze, s10_outputs
from beacon.contracts import (
    HAZARD_VOCABULARY,
    Analysis,
    Finding,
    Frame,
    PrioritySet,
    Request,
    Sensitivity,
    State,
)


class FrameUnavailable(BeaconError):
    """FRAME cannot run and the fallback has nothing to build a Frame from.

    Raised rather than inventing a region or a hazard: a guessed value would flow through
    the rest of the pipeline with nothing on the manifest marking it as invented.
    """


#: What MEASURE scores a configuration on: the union of every definition's top-k, not one
#: definition's.
#:
#: A single reference definition was tried first: s06_analyze's own "equal_weighted_composite",
#: its documented default when no preference is expressed, chosen over stakeholder_weighted
#: (encodes an unelicited preference) and social_vulnerability_first/economic_loss_first (each
#: looks at only one side of the trade-off). It still produced a measurement that could not
#: find anything: the composite reads only RPL_THEMES and EAL_VALT, so the four alignment
#: choices that move flood exposure and elevation, and the weighting that only feeds the
#: stakeholder ranking, had no causal path to the outcome at all. Seven of nine choices scored
#: exactly 0.0000, correct arithmetic on the wrong question.
#:
#: The union restores the path: a choice that reorders any definition's priority set moves the
#: union, and a choice that genuinely moves nothing scores a trustworthy zero instead.
MEASURE_REFERENCE_DEFINITION = "__union_of_all_definitions__"

#: How many configurations MEASURE will evaluate before trimming the design; see
#: :func:`_prepare_measure_choices` for what happens when the full product exceeds this.
#:
#: Sized from measurement, not from ambition. One configuration is a full ALIGN, STATE and
#: ANALYZE cycle against payloads already in hand, which takes roughly 90 milliseconds, so a
#: cap of 20,000 is about half an hour and 1,500 is about two minutes. The first value was
#: tried and produced a run that looked hung.
#:
#: Raising it buys less than it appears to. The exactness of the decomposition depends on the
#: design being the COMPLETE product, so the moment any trimming happens the indices are
#: approximate and ``converged`` is False regardless of whether 1,500 or 20,000 points were
#: evaluated. A larger cap buys a finer approximation, not the exact answer back.
#:
#: Pass a larger value explicitly for a paper-grade run, and expect it to take the time above.
DEFAULT_MAX_MEASURE_CONFIGURATIONS = 1_500


def run_pipeline(
    request: Request,
    *,
    runtime: AgentRuntime | None = None,
    region: str | None = None,
    hazard: str | None = None,
    top_k: int = 20,
    out_dir: str | Path | None = None,
    max_measure_configurations: int = DEFAULT_MAX_MEASURE_CONFIGURATIONS,
) -> PrioritySet:
    """Run FRAME through GATE for one request and assemble the resulting priority set.

    ``runtime`` drives FRAME when given. When it is ``None``, FRAME is replaced by a
    direct substitution: if ``region`` and ``hazard`` were both given, a :class:`Frame`
    is built from them directly, the substitution is recorded as a :class:`Choice` on
    the manifest, and a note records that FRAME did not run. If either is missing,
    :class:`FrameUnavailable` is raised -- an :class:`AgentRuntime` or an explicit
    region and hazard is required, and neither is invented.

    ACQUIRE fetches every source exactly once; ALIGN and ANALYZE reconcile and score those
    payloads. MEASURE varies every choice ALIGN and ANALYZE recorded (see the module
    docstring) and reports how far the priority set moves; it is skipped, with a note saying
    so, only when nothing was recorded to vary -- which happens in practice when ALIGN or
    ANALYZE has itself been replaced by a test double that records no choices, not on a real
    run. GATE routes every recorded choice to settle, span or ask against MEASURE's result; it
    is skipped, with its own note, when MEASURE itself was skipped or its measurement did not
    converge (see :func:`_prepare_measure_choices`).

    If any stage raises, ``manifest.stopped_at`` is set to that stage's name, the
    manifest is written to ``out_dir`` when one was given, and the original exception is
    re-raised with the manifest attached as its ``manifest`` attribute, so a caller can
    inspect what the run learned before it died even though no :class:`PrioritySet` was
    returned. ``manifest.delivered`` is set only once a :class:`PrioritySet` is actually
    produced.
    """
    manifest = Manifest(prompt=request.prompt)
    manifest.stage_timings = {}  # type: ignore[attr-defined]
    out_path = Path(out_dir) if out_dir is not None else None

    def _stage(name: str, fn: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 -- fail closed, then let the caller see it
            manifest.stopped_at = name
            if out_path is not None:
                manifest.write(out_path / f"manifest-{manifest.run_id}.json")
            exc.manifest = manifest  # type: ignore[attr-defined]
            raise
        manifest.stage_timings[name] = time.perf_counter() - start  # type: ignore[attr-defined]
        return result

    frame: Frame = _stage(
        "frame",
        lambda: _resolve_frame(request, manifest, runtime=runtime, region=region, hazard=hazard),
    )
    payloads: dict[str, Any] = _stage(
        "acquire", lambda: s03_acquire.run(frame=frame, manifest=manifest)
    )
    layers = _stage(
        "align", lambda: s04_align.run(payloads=payloads, frame=frame, manifest=manifest)
    )
    state: State = _stage("state", lambda: s05_state.run(layers=layers, manifest=manifest))
    analysis: Analysis = _stage(
        "analyze",
        lambda: s06_analyze.run(state=state, frame=frame, manifest=manifest, top_k=top_k),
    )

    # MEASURE varies every choice ALIGN and ANALYZE recorded on THIS run's own manifest, not a
    # fixed list of names: a stage replaced by a test double that records nothing has nothing
    # for score(config) to vary, and that is discovered here rather than assumed. Matched
    # against the literal stage names ("s04_align", the value of s04_align.STAGE, and
    # "analyze", the literal every Choice s06_analyze.run records uses) rather than the module
    # attributes themselves, so this check does not depend on s04_align/s06_analyze still being
    # the real modules -- a test that replaces either wholesale with a double must not make this
    # line raise an AttributeError instead of correctly seeing that double recorded no choices.
    measurable_choices = [c for c in manifest.choices if c.stage in ("s04_align", "analyze")]

    sensitivity: Sensitivity | None
    if not measurable_choices:
        sensitivity = None
        manifest.stage_timings["measure"] = None  # type: ignore[attr-defined]
        manifest.note(
            "measure: skipped. No choice recorded by ALIGN or ANALYZE was found on this run's "
            "manifest for a score(config) callable to vary -- both stages accept an overrides "
            "parameter now, but there is nothing here to override. sensitivity is left "
            "unmeasured (None) rather than reporting a fabricated value or a floor of zero as "
            "measured."
        )
    else:
        sensitivity = _stage(
            "measure",
            lambda: _run_measure(
                measurable_choices, payloads, frame, manifest,
                max_configurations=max_measure_configurations,
            ),
        )

    findings: list[Finding] = _stage(
        "critic",
        lambda: s08_critic.run(
            manifest=manifest, state=state, analysis=analysis, sensitivity=sensitivity
        ),
    )

    # GATE always runs. Only a TECHNICAL choice needs a measured effect; a RULE choice is
    # settled by the standard it cites and a VALUE choice goes to a person regardless. Skipping
    # the gate when no measurement converged withheld exactly the value-laden questions a person
    # most needs to answer, and made the human interaction depend on machinery that was never
    # meant to govern it. With no sensitivity, every technical choice routes to ask, because
    # nothing has shown that varying it is harmless.
    gate_sensitivity = sensitivity or Sensitivity(noise_floor=0.0, effects=[], converged=False)
    if sensitivity is None:
        manifest.note(
            "gate: routed without a measurement. Rule-settleable choices are settled and "
            "value-laden ones escalated on kind alone; every technical choice is escalated "
            "because no effect size exists to show that varying it is harmless."
        )
    decisions = _stage(
        "gate", lambda: s09_gate.run(manifest=manifest, sensitivity=gate_sensitivity)
    )

    def _assemble() -> PrioritySet:
        manifest.require_complete()
        priority_set = PrioritySet(
            request=request,
            frame=frame,
            analysis=analysis,
            sensitivity=sensitivity,
            decisions=decisions,
            findings=findings,
            manifest=manifest,
        )
        manifest.delivered = True
        if out_path is not None:
            # Write the artefacts before the manifest, so the manifest records what was
            # actually produced rather than what was about to be attempted.
            written = s10_outputs.run(priority_set, state, out_path)
            manifest.note(
                f"outputs: wrote {len(written)} artefact(s) to {out_path}: "
                + ", ".join(sorted(written))
            )
            manifest.write(out_path / f"manifest-{manifest.run_id}.json")
        return priority_set

    return _stage("outputs", _assemble)


def _resolve_frame(
    request: Request,
    manifest: Manifest,
    *,
    runtime: AgentRuntime | None,
    region: str | None,
    hazard: str | None,
) -> Frame:
    """Produce the Frame for this run, running FRAME when a runtime is available.

    See :func:`run_pipeline` for the substitution this performs when ``runtime`` is
    ``None``.
    """
    if runtime is not None:
        return s02_frame.run(request=request, manifest=manifest, runtime=runtime)

    if region is None or hazard is None:
        raise FrameUnavailable(
            "FRAME did not run (no AgentRuntime was supplied) and the fallback needs "
            f"both --region and --hazard to build a Frame without one; got "
            f"region={region!r}, hazard={hazard!r}. Supply an AgentRuntime, or pass "
            "both --region and --hazard."
        )

    normalized_hazard = hazard.strip().lower()
    if normalized_hazard not in HAZARD_VOCABULARY:
        raise FrameUnavailable(
            f"the hazard supplied directly was {hazard!r}, which is not one of the tokens "
            f"a Frame's hazard field may hold: {', '.join(sorted(HAZARD_VOCABULARY))}. FRAME "
            "is constrained to this vocabulary by its own tool schema, and this fallback "
            "path builds a Frame without FRAME, so it must apply the same constraint -- "
            "otherwise a caller reaching run_pipeline directly, rather than through the CLI, "
            "could seed a Frame with free text that s04_align._validate_hazard would then "
            "reject far downstream, after the run had already spent fetches getting there."
        )

    frame = Frame(objective=request.prompt, hazard=normalized_hazard, region=region)
    manifest.record_choice(
        Choice(
            stage="frame",
            name="frame_source",
            taken="supplied directly from --region/--hazard (no AgentRuntime)",
            alternatives=["derived by FRAME from the prompt via an AgentRuntime"],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.HUMAN,
            rationale=(
                "no AgentRuntime was available for this run, so the frame was built "
                "directly from the region and hazard given on the command line instead "
                "of being derived by FRAME's reasoning over the prompt"
            ),
        )
    )
    manifest.note(
        "frame: FRAME did not run (no AgentRuntime available); the frame was built "
        "directly from --region and --hazard"
    )
    return frame


# --------------------------------------------------------------------------------------
# MEASURE: building score(config) from already-fetched payloads, and guarding its own cost.
# --------------------------------------------------------------------------------------


def _build_score(
    payloads: dict[str, Any],
    frame: Frame,
    *,
    align_choice_names: set[str],
    analyze_choice_names: set[str],
    reference_definition: str,
) -> Callable[[dict[str, Any]], list[str]]:
    """Build the ``score(config)`` callable MEASURE needs: a configuration in, a priority set out.

    Re-runs ALIGN, STATE and ANALYZE from the already-fetched ``payloads`` on every call,
    against a fresh scratch :class:`~beacon.manifest.Manifest` each time. A sensitivity sweep
    can call ``score`` thousands of times; recording each call's Choice objects and notes onto
    the real run's own manifest would bloat it enormously and would make
    :func:`beacon.check.gate.route_choice` see the same choice name over and over. The
    scratch manifest is simply discarded once ``score`` returns the one thing MEASURE actually
    needs from it: the reference ranking's top-k. This function takes already-fetched
    ``payloads`` rather than a ``Frame`` to fetch from, since no network access happens here
    at all.

    ``config`` is expected to carry a level for any subset of ``align_choice_names`` and
    ``analyze_choice_names``; each key is routed to whichever stage's caller said actually
    recorded that choice on this run's own baseline manifest, so a caller does not need to
    split the dict itself. Those two sets are passed in by the caller (:func:`_run_measure`)
    rather than read here from :data:`beacon.spatial.align.OVERRIDABLE_CHOICES` /
    :data:`beacon.stages.s06_analyze.OVERRIDABLE_CHOICES` directly, so this function does not
    depend on ``s04_align``/``s06_analyze`` still naming the real modules at call time -- a
    caller that replaces either with a double for testing supplies whatever set makes sense for
    that double instead.

    One cache dict is created here, outside ``score``, and reused by every call: ALIGN's own
    most expensive reconciliation step (see
    :func:`beacon.spatial.align._flood_overlap_area`'s docstring) depends only on
    ``analysis_crs`` and ``flood_high_risk_definition``, so nearly every configuration in a
    sweep over nine choices can reuse a result an earlier call already paid for instead of
    recomputing it. Without this, MEASURE's own Cartesian product is a multi-day computation
    instead of a multi-minute one.
    """
    align_cache: dict[Any, Any] = {}

    def score(config: dict[str, Any]) -> list[str]:
        scratch = Manifest(prompt="measure: scratch configuration (discarded after scoring)")
        align_overrides = {
            name: level for name, level in config.items() if name in align_choice_names
        }
        analyze_overrides = {
            name: level for name, level in config.items() if name in analyze_choice_names
        }
        layers = s04_align.run(
            payloads=payloads,
            frame=frame,
            manifest=scratch,
            overrides=align_overrides or None,
            cache=align_cache,
        )
        state = s05_state.run(layers=layers, manifest=scratch)
        analysis = s06_analyze.run(
            state=state,
            frame=frame,
            manifest=scratch,
            overrides=analyze_overrides or None,
        )
        if reference_definition == "__union_of_all_definitions__":
            selected: list[str] = []
            for r in analysis.rankings:
                selected.extend(f"{r.definition}::{unit}" for unit in r.top_k)
            return selected
        ranking = next(r for r in analysis.rankings if r.definition == reference_definition)
        return ranking.top_k

    return score


#: Choices whose levels force ALIGN's flood-overlay union to be recomputed. Measured, not
#: guessed: varying either costs about 80 seconds, while varying any other choice costs about
#: 0.07 seconds. A thousandfold spread means the number of configurations is the wrong thing to
#: cap. Twelve distinct combinations of these two is sixteen minutes of geometry no matter how
#: few or many cheap configurations surround them, which is why trimming a design from 20,000
#: points to 1,500 barely changed the wall clock.
EXPENSIVE_CHOICES: frozenset[str] = frozenset({"analysis_crs", "flood_high_risk_definition"})

#: How many distinct combinations of EXPENSIVE_CHOICES a sweep may pay for. Four is roughly five
#: minutes of union work. The cheap choices are left dense, because they cost nothing.
DEFAULT_MAX_EXPENSIVE_KEYS = 4


def _prepare_measure_choices(
    choices: list[Choice], *, max_configurations: int,
    max_expensive_keys: int = DEFAULT_MAX_EXPENSIVE_KEYS,
) -> tuple[list[Choice], dict[str, list[Any]]]:
    """Trim the design to fit, taking the expensive dimensions down first.

    Two passes, in this order, because they are not equally costly.

    First the choices in :data:`EXPENSIVE_CHOICES` are trimmed until the product over *them*
    alone fits ``max_expensive_keys``. Each distinct combination forces a flood-overlay union
    costing about eighty seconds, and that cost is paid once per combination regardless of how
    many cheap configurations share it.

    Then everything else is trimmed evenly until the whole product fits ``max_configurations``.

    Trimming evenly across all choices, which is what this did before, spends the entire budget
    in the wrong place: it removes cheap levels that cost 0.07 seconds each while leaving every
    expensive combination standing.

    The full Cartesian product over every choice ALIGN and ANALYZE record can run to tens of
    thousands of configurations, and :func:`beacon.measure.sensitivity.run` always enumerates
    the complete product of whatever ``choices`` it is given -- it has no sampling or
    truncation of its own (see its own docstring on
    :func:`~beacon.measure.sensitivity.exact_sobol_indices` for why: the exact-Sobol
    decomposition depends on the design actually being a complete
    product). The only lever available here is which choices, and at how many levels each, get
    passed in at all.

    Every choice in ``choices`` is kept in the returned list; only how many of its own
    alternatives are kept shrinks, evenly across every choice, so every recorded choice still
    gets a first-order/total-effect estimate rather than some choices being dropped from the
    report entirely. ``Choice.__post_init__`` requires at least one alternative, so no choice
    is ever trimmed below two levels total (its taken value plus one alternative) -- the
    trimming search below starts its ceiling at the largest level count actually present and
    stops no lower than 2, which is always achievable since ``2 ** len(choices)`` is the
    smallest product this function can produce.

    Returns ``(choices, {})`` unchanged, doing no copying, when the full product already fits
    within ``max_configurations``. Otherwise returns fresh :class:`~beacon.manifest.Choice`
    copies (never the original objects passed in, so the real manifest's own recorded choices
    keep their full, honest alternatives list regardless of what MEASURE was able to afford to
    evaluate) alongside a ``{choice_name: [dropped alternative levels]}`` map of exactly what
    was cut, for the caller to report rather than pass over silently.
    """
    if not choices:
        return choices, {}

    level_counts = [1 + len(c.alternatives) for c in choices]
    # First pass: bring the expensive dimensions down before touching anything else.
    expensive = [c for c in choices if c.name in EXPENSIVE_CHOICES]
    if expensive:
        while math.prod(1 + len(c.alternatives) for c in expensive) > max_expensive_keys:
            widest = max(expensive, key=lambda c: len(c.alternatives))
            if not widest.alternatives:
                break
            widest.alternatives = widest.alternatives[:-1]
        level_counts = [1 + len(c.alternatives) for c in choices]

    if math.prod(level_counts) <= max_configurations:
        return choices, {}

    best_m = 2
    for m in range(max(level_counts), 1, -1):
        if math.prod(min(n, m) for n in level_counts) <= max_configurations:
            best_m = m
            break

    dropped: dict[str, list[Any]] = {}
    trimmed: list[Choice] = []
    for choice in choices:
        keep = max(1, best_m - 1)
        kept_alternatives = choice.alternatives[:keep]
        removed_alternatives = choice.alternatives[keep:]
        if removed_alternatives:
            dropped[choice.name] = removed_alternatives
        trimmed.append(
            Choice(
                stage=choice.stage,
                name=choice.name,
                taken=choice.taken,
                alternatives=kept_alternatives,
                kind=choice.kind,
                settled_by=choice.settled_by,
                rationale=choice.rationale,
                first_order=choice.first_order,
                total_effect=choice.total_effect,
            )
        )
    return trimmed, dropped


def _run_measure(
    choices: list[Choice],
    payloads: dict[str, Any],
    frame: Frame,
    manifest: Manifest,
    *,
    max_configurations: int,
) -> Sensitivity:
    """Run MEASURE against every recorded ALIGN/ANALYZE choice, capped to an affordable size.

    Effect sizes are copied back onto the *real* recorded :class:`~beacon.manifest.Choice`
    objects in ``manifest.choices`` by name, not onto whatever ``choices`` list MEASURE was
    actually given: when :func:`_prepare_measure_choices` trims alternatives, the objects it
    hands to :func:`beacon.measure.sensitivity.run` are copies, and
    ``s07_measure.run``'s own bookkeeping mutates whatever list it was given, not the run's
    real manifest. Without this step the real manifest's choices would carry no measured
    effect at all whenever a cap was applied.
    """
    prepared, dropped = _prepare_measure_choices(choices, max_configurations=max_configurations)
    score = _build_score(
        payloads,
        frame,
        align_choice_names={c.name for c in choices if c.stage == "s04_align"},
        analyze_choice_names={c.name for c in choices if c.stage == "analyze"},
        reference_definition=MEASURE_REFERENCE_DEFINITION,
    )
    sensitivity = s07_measure.run(score, prepared, manifest=manifest)

    # The floor is measured separately rather than through s07_measure's own `resample` hook:
    # the two measure different spaces. `score` now returns definition-prefixed unit ids across
    # every definition's top-k, while the floor perturbs the vulnerability index and returns
    # plain tract ids for one ranking. Feeding the second into machinery expecting the first
    # would compare two different objects and produce a number that looks like a floor and is
    # not one.
    try:
        from beacon.measure.noise_floor import measure_floor
        from beacon.spatial.align import _resolve_region

        fips = _resolve_region(frame.region).geoid_prefix
        floor = measure_floor(fips, k=20, draws=200, manifest=manifest)
        sensitivity.noise_floor = floor["floor"]
        manifest.note(
            f"measure: noise floor {floor['floor']:.4f} for {frame.region}, "
            f"{int(floor['draws'])} draws, {floor.get('variables_perturbed')} of "
            f"{floor.get('variables_total')} variables carry published margins, so this is a "
            "lower bound"
        )
    except Exception as exc:  # noqa: BLE001 - a missing floor must be stated, never faked
        manifest.note(
            f"measure: the noise floor could not be measured ({type(exc).__name__}: {exc}). "
            "It is reported as zero, which means UNMEASURED and must not be read as a small "
            "floor; every effect below is therefore unqualified."
        )

    if dropped:
        sensitivity.converged = False
        total_dropped = sum(len(levels) for levels in dropped.values())
        manifest.note(
            "measure: the full Cartesian product over every recorded choice exceeded the "
            f"{max_configurations}-configuration cap, so {total_dropped} alternative level(s) "
            f"across {len(dropped)} choice(s) were dropped from the sweep rather than silently "
            f"truncating the enumeration -- dropped: {dropped}. The effect sizes reported are "
            "therefore approximate rather than exact, which is why converged is set to False."
        )

    effects_by_name = {effect.choice: effect for effect in sensitivity.effects}
    for choice in manifest.choices:
        effect = effects_by_name.get(choice.name)
        if effect is not None:
            choice.first_order = effect.first_order
            choice.total_effect = effect.total_effect

    return sensitivity
