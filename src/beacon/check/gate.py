"""Decide what the run settles, what it spans, and what it asks.

This is where the system differs from an agent that simply produces an answer. Every choice
recorded during the run arrives here with two things attached: what kind of choice it is,
and how far the priority set moves when it is varied. The gate turns those into one of three
routes.

**settle**: the run resolves it and moves on.
**span**: the answer is reported as a range across the alternatives, because they disagree
materially and no rule picks between them.
**ask**: it goes to a person.

Two properties matter for the routing to mean anything.

*The threshold is measured, not chosen.* An effect is only an effect if it exceeds what the
input data's own uncertainty produces. The noise floor is obtained by resampling the inputs
within their published margins of error with no analytic choice changed, and it is computed
per run because it depends on the region, the variables and the size of the priority set. A
fixed threshold picked in advance will sit below the floor in some regions and above it in
others, and in the first case the run reports noise as signal.

*Size is not the only axis.* A large effect that a published standard settles should be
settled, not escalated; a value-laden choice should be escalated even when its measured
effect is small, because measurement is not the kind of thing that can resolve it. So the
route depends on the kind of choice as well as its magnitude.
"""

from __future__ import annotations

from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.contracts import Decision, Sensitivity


def route_choice(choice: Choice, sensitivity: Sensitivity) -> Decision:
    """Route a single choice.

    The order of the checks encodes the priority: what a rule settles is settled regardless
    of size; what only a person can settle is escalated regardless of size; and only in the
    remaining, technically contested case does the measured magnitude decide.
    """
    effect = effect_for(choice, sensitivity)
    floor = sensitivity.noise_floor

    if choice.kind is ChoiceKind.RULE:
        return Decision(
            choice=choice.name,
            route="settle",
            basis=(
                f"a published standard or specification settles this ({choice.rationale}); "
                "its measured effect is not relevant to the routing"
            ),
        )

    if choice.kind is ChoiceKind.VALUE and choice.settled_by is Settlement.HUMAN:
        # Already put to a person and answered. Escalating it again asks them to decide something
        # they have decided, in the same run, and lands the same decision in the record twice --
        # once human-settled and once defaulted. Observed live: one hospitals run asked the same
        # question three times, and the report then warned that a choice was "settled by default
        # rather than a person" for a question the person had answered.
        return Decision(
            choice=choice.name,
            route="settle",
            basis=(
                f"a person answered this during the run: {choice.taken!r}"
                + (f" (measured total effect {effect:.3f})" if effect is not None else "")
            ),
        )

    if choice.kind is ChoiceKind.VALUE:
        return Decision(
            choice=choice.name,
            route="ask",
            basis=(
                "value-laden: the alternatives encode different positions about what matters, "
                "so no measurement settles it"
                + (f" (measured total effect {effect:.3f})" if effect is not None else "")
            ),
        )

    # Technically contested. Magnitude decides, against the measured floor -- when there is one.
    if effect is None:
        return Decision(
            choice=choice.name,
            route="ask",
            basis=(
                "technically contested and its effect was never measured, so the run cannot "
                "show that varying it is harmless"
            ),
        )

    if not sensitivity.noise_floor_measured:
        # No floor was measured, so ``floor`` is a placeholder zero and not a threshold the data
        # set. Comparing against it called every movement "above the measured floor" and spanned
        # it, which says a floor was measured. Without one, magnitude cannot decide: a choice
        # that did not move the priority set at all is inert on this data, whatever the floor
        # would have been, and one that moved it is asked, because nothing shows the movement
        # is distinguishable from the data's own uncertainty.
        if effect == 0:
            return Decision(
                choice=choice.name,
                route="settle",
                basis=(
                    "inert on this data, no floor measured: every pair of replayed "
                    "configurations that differs in this choice alone selects the same units "
                    "(movement exactly 0), so there is nothing to compare with a floor. This "
                    "says nothing about data where it does move the answer"
                ),
            )
        return Decision(
            choice=choice.name,
            route="ask",
            basis=(
                f"no floor measured: varying it moved the priority set by {effect:.3f}, and "
                "with no noise floor for this run that cannot be told apart from the input "
                "data's own uncertainty, so it is put to a person rather than settled or spanned"
            ),
        )

    if sensitivity.below_floor(effect):
        return Decision(
            choice=choice.name,
            route="settle",
            basis=(
                f"total effect {effect:.3f} does not exceed the run's measured noise floor "
                f"{floor:.3f}, so varying it moves the priority set no more than resampling "
                "the input data within its own margins of error does"
            ),
        )

    if not sensitivity.clears_floor(effect):
        return Decision(
            choice=choice.name,
            route="span",
            basis=(
                f"total effect {effect:.3f} is within the measured noise floor's own uncertainty "
                f"({floor:.3f}, standard error {sensitivity.noise_floor_se:.3f}): the data cannot "
                "show that varying it is harmless, so the result is reported across its "
                "alternatives"
            ),
        )

    return Decision(
        choice=choice.name,
        route="span",
        basis=(
            f"total effect {effect:.3f} exceeds the measured noise floor {floor:.3f}: the "
            "alternatives disagree by more than the data's own uncertainty, so the result is "
            "reported across them rather than under one of them"
        ),
    )


def run(manifest: Manifest, sensitivity: Sensitivity) -> list[Decision]:
    """Route every recorded choice.

    A choice that was never recorded cannot appear here, which is why the acquisition and
    alignment stages record theirs even when the answer seemed obvious at the time.

    Convergence is not required to route. Only a TECHNICAL choice needs a measured effect; a
    RULE choice is settled by the standard and a VALUE choice goes to a person whatever the
    measurement says. Requiring convergence for all three meant an unconverged sweep blocked the
    value-laden questions entirely, which are the ones a person most needs to see.

    An unconverged run therefore still routes. TECHNICAL choices whose effect was not measured
    route to ask, because nothing has shown that varying them is harmless.
    """
    if not sensitivity.converged:
        for choice in manifest.choices:
            if choice.kind is ChoiceKind.TECHNICAL:
                choice.first_order = None
                choice.total_effect = None
                choice.movement = None
    return [route_choice(choice, sensitivity) for choice in manifest.choices]


def effect_for(choice: Choice, sensitivity: Sensitivity) -> float | None:
    """This choice's movement, in the floor's own units, or ``None`` if it was never measured.

    Deliberately not ``total_effect``. That is a Sobol index: a share of this sweep's variance,
    normalised by how much everything else moved. The floor is a distance. A choice that
    dominates a quiet sweep has a large share and may have moved the answer barely at all, and
    the reverse holds in a loud one, so routing on the share settles and spans the wrong choices
    while printing a basis line that only a distance could support.
    """
    for effect in sensitivity.effects:
        if effect.choice == choice.name:
            return effect.movement
    return choice.movement
