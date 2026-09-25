"""The data a question is built from, and what a session leaves behind.

Nothing here does I/O. Building a :class:`Question` and describing its cost are pure
functions of a :class:`~beacon.manifest.Choice`, a
:class:`~beacon.contracts.Decision`, and an optional
:class:`~beacon.contracts.Sensitivity`, so they can be tested without a console or
a terminal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from beacon.analysis.tradeoff import SweepPoint
from beacon.manifest import Choice, ChoiceKind, Settlement
from beacon.contracts import Decision, Sensitivity

_KIND_LABEL: dict[ChoiceKind, str] = {
    ChoiceKind.VALUE: "value-laden",
    ChoiceKind.TECHNICAL: "technical",
    ChoiceKind.RULE: "rule",
}

_KIND_EXPLANATION: dict[ChoiceKind, str] = {
    ChoiceKind.VALUE: (
        "A judgement no measurement settles. The alternatives encode different positions "
        "about what matters, not different estimates of the same fact."
    ),
    ChoiceKind.TECHNICAL: (
        "Contested, but evidence could in principle decide it. It reached a person because "
        "its effect was never measured, not because it cannot be measured."
    ),
    ChoiceKind.RULE: (
        "Ordinarily a published standard settles this without a person. Seeing one routed "
        "to ask is unusual; read the basis below for why."
    ),
}


@dataclass(frozen=True)
class Consequence:
    """The priority set each alternative to a question produces.

    ``per_alternative`` maps a value from :attr:`Question.options` (the recommendation
    included) to the list of unit identifiers its priority set contains. This is supplied
    by a caller that already has it, typically from
    :func:`beacon.analysis.tradeoff.weight_sweep` by way of
    :func:`consequence_from_weight_sweep`, or from a re-scoring pass. The HITL layer never
    computes a priority set itself; it only reads what it is given here.
    """

    per_alternative: dict[Any, list[str]]
    #: Options whose priority set could not be computed, because the analysis failed under
    #: them. Kept distinct from an option that produced an empty set: an empty set is a real
    #: answer meaning the analysis selected nothing, whereas this means nothing was learned.
    #: Conflating them renders a crash as the most dramatic option in the panel, which is the
    #: opposite of what happened and the most misleading thing a question can say.
    uncomputable: list[Any] = field(default_factory=list)


def option_key(value: Any) -> Any:
    """The hashable identity of an option, for looking it up in a consequence.

    A choice's value can be a list -- which NRI loss columns count as flood exposure, say --
    and a list cannot key a dict or sit in a set. The sweep and the consequence it produces
    key their alternatives by this same function, so a question built from a choice's raw
    values and a consequence built from the sweep agree on which option is which. The raw
    value is what gets shown and bound; this is only ever used to look it up.
    """
    if isinstance(value, (list, tuple)):
        return tuple(option_key(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), option_key(v)) for k, v in value.items()))
    if isinstance(value, set):
        return tuple(sorted(option_key(v) for v in value))
    return value


@dataclass(frozen=True)
class Question:
    """Everything a person needs to answer one escalated choice.

    ``options`` always lists the agent's recommendation first, followed by the recorded
    alternatives it did not take, with any duplicate dropped. Index 0 is therefore always
    the recommendation, whatever order the alternatives were originally recorded in.

    ``consequence`` is optional. When present, it lets a panel show what picking a given
    alternative would do to the priority set; when absent, the question renders exactly as
    it would have before that block existed.
    """

    decision: Decision
    choice: Choice
    options: list[Any]
    kind_label: str
    kind_explanation: str
    cost_text: str
    consequence: Consequence | None = None
    #: Set when the analysis code never reads this choice, so whatever the person picks, the
    #: delivered answer is the one the agent already computed. Said before they answer rather
    #: than discovered afterwards: a question that cannot change anything is still worth
    #: recording, and is not worth anyone believing they have just changed something.
    inert_warning: str = ""

    @property
    def recommended(self) -> Any:
        return self.options[0]


def build_question(
    decision: Decision,
    choice: Choice,
    sensitivity: Sensitivity | None,
    consequence: Consequence | None = None,
    *,
    acts_on_answer: bool = True,
) -> Question:
    """Assemble a Question from a routed decision and the Choice it refers to.

    ``consequence`` is optional and, when supplied, must cover every option this question
    lists: the recommendation and each alternative. The comparison a consequence block
    shows is relative to the recommendation's own priority set, so an option missing from
    ``consequence.per_alternative`` leaves that comparison undefined rather than merely
    incomplete, and this raises rather than rendering a panel that quietly says less than
    it appears to.
    """
    options: list[Any] = [choice.taken]
    for alternative in choice.alternatives:
        if alternative not in options:
            options.append(alternative)
    if consequence is not None:
        covered = {option_key(k) for k in consequence.per_alternative} | {
            option_key(u) for u in consequence.uncomputable
        }
        missing = [option for option in options if option_key(option) not in covered]
        if missing:
            raise ValueError(
                f"consequence is missing the priority set for option(s) {missing!r}; every "
                "option a question lists must be covered to show what picking it changes"
            )
    return Question(
        decision=decision,
        choice=choice,
        options=options,
        kind_label=_KIND_LABEL.get(choice.kind, str(choice.kind.value)),
        kind_explanation=_KIND_EXPLANATION.get(choice.kind, ""),
        cost_text=describe_cost(choice, sensitivity),
        consequence=consequence,
        inert_warning=(
            "" if acts_on_answer else
            "The analysis code never reads this choice, so your answer will be recorded and "
            "the delivered answer will not change. It is still worth answering: the record is "
            "what says the question was put to a person and what they said."
        ),
    )


def describe_cost(choice: Choice, sensitivity: Sensitivity | None) -> str:
    """State what varying this choice is measured to cost, in plain language.

    Absence of a measurement is reported rather than hidden. A missing effect is not the
    same thing as a small one, and collapsing the two would understate the run's own
    uncertainty about a choice nothing has shown to be safe to leave alone.

    The effect is taken from ``choice.total_effect`` when the gate attached one, and from
    ``sensitivity`` by name otherwise. That fallback exists because the gate only attaches an
    effect to a TECHNICAL choice -- a VALUE choice is escalated on its kind, whatever the
    measurement says, so nothing writes the number onto it. Without the fallback the questions
    that carry the most weight, the value-laden ones a person is least able to delegate, were
    the only ones that never showed what varying them costs, while the panel's own "why you are
    being asked" line quoted the very number the cost line claimed was missing.
    """
    effect = choice.total_effect
    if effect is None and sensitivity is not None:
        effect = next(
            (e.movement for e in sensitivity.effects if e.choice == choice.name), None
        )
    if effect is None:
        return "Cost: not measured. The run has not shown that varying this choice is harmless."
    if sensitivity is None or sensitivity.noise_floor is None:
        return f"Cost: total effect {effect:.3f}. This run's noise floor was not supplied here."

    floor = sensitivity.noise_floor
    if floor <= 0:
        return f"Cost: total effect {effect:.3f}. This run's measured noise floor was {floor:.3f}."
    if sensitivity.below_floor(effect):
        return (
            f"Cost: total effect {effect:.3f}, at or below this run's noise floor "
            f"({floor:.3f}). Measurement alone would call varying it harmless."
        )
    if not sensitivity.clears_floor(effect):
        return (
            f"Cost: total effect {effect:.3f}, within the uncertainty of this run's noise floor "
            f"({floor:.3f}). Measurement cannot tell varying it apart from resampling the data."
        )
    ratio = effect / floor
    return f"Cost: total effect {effect:.3f}, {ratio:.1f}x this run's noise floor ({floor:.3f})."


# -- what a consequence block shows -----------------------------------------------------

#: How many changed-unit identifiers a consequence block prints per list before it stops
#: and reports a remainder count instead. A panel exists to be read; a list long enough to
#: swamp the rest of it stops helping the person it was built for.
MAX_LISTED_UNITS = 10


@dataclass(frozen=True)
class AlternativeImpact:
    """What one alternative's priority set does relative to the recommendation's.

    ``entering`` and ``leaving`` list unit identifiers, capped at :data:`MAX_LISTED_UNITS`;
    ``entering_omitted`` and ``leaving_omitted`` count what the cap left off each list, so
    a long change is shortened without being hidden.
    """

    alternative: Any
    entering: list[str]
    entering_omitted: int
    leaving: list[str]
    leaving_omitted: int

    @property
    def entering_total(self) -> int:
        return len(self.entering) + self.entering_omitted

    @property
    def leaving_total(self) -> int:
        return len(self.leaving) + self.leaving_omitted

    @property
    def changed(self) -> bool:
        return self.entering_total > 0 or self.leaving_total > 0


def consequence_impacts(question: Question) -> list[AlternativeImpact] | None:
    """What each alternative other than the recommendation would do to the priority set.

    Returns None when ``question`` carries no :class:`Consequence`. Otherwise one entry
    per alternative in ``question.options[1:]``, in that order, each measured against the
    recommendation's own priority set -- the same option :attr:`Question.recommended`
    names. :func:`build_question` already guarantees every option is covered, so this does
    no computation :mod:`beacon.analysis.tradeoff` has not already done; it only takes the
    set difference between two sets it was given.
    """
    consequence = question.consequence
    if consequence is None:
        return None
    per_alternative = {option_key(k): v for k, v in consequence.per_alternative.items()}
    rec_set = per_alternative[option_key(question.recommended)]
    rec_lookup = set(rec_set)

    impacts = []
    for option in question.options[1:]:
        if option_key(option) not in per_alternative:
            continue
        alt_set = per_alternative[option_key(option)]
        alt_lookup = set(alt_set)
        entering_all = [unit for unit in alt_set if unit not in rec_lookup]
        leaving_all = [unit for unit in rec_set if unit not in alt_lookup]
        impacts.append(
            AlternativeImpact(
                alternative=option,
                entering=entering_all[:MAX_LISTED_UNITS],
                entering_omitted=max(0, len(entering_all) - MAX_LISTED_UNITS),
                leaving=leaving_all[:MAX_LISTED_UNITS],
                leaving_omitted=max(0, len(leaving_all) - MAX_LISTED_UNITS),
            )
        )
    return impacts


def consequence_always_in_count(question: Question) -> int | None:
    """How many units sit in the priority set under every option this question lists.

    Returns None when ``question`` carries no :class:`Consequence`. The count is taken
    over every option, the recommendation included, since it names what a person is not
    actually deciding: these units are in the priority set whichever way this goes.
    """
    consequence = question.consequence
    if consequence is None:
        return None
    keyed = {option_key(k): v for k, v in consequence.per_alternative.items()}
    sets = [
        set(keyed[option_key(option)])
        for option in question.options
        if option_key(option) in keyed
    ]
    if not sets:
        return 0
    return len(set.intersection(*sets))


def describe_consequence_change(impact: AlternativeImpact) -> str:
    """One plain sentence naming the size of what this alternative would change."""
    if not impact.changed:
        return "This alternative would not change the priority set at all."
    return (
        f"This alternative would remove {impact.leaving_total} unit(s) from the priority "
        f"set and add {impact.entering_total} different unit(s)."
    )


def consequence_from_weight_sweep(sweep: list[SweepPoint]) -> Consequence:
    """Build a Consequence for a weighting choice from a weight sweep.

    ``sweep`` is what :func:`beacon.analysis.tradeoff.weight_sweep` returns: one
    :class:`~beacon.analysis.tradeoff.SweepPoint` per weight tried, each already carrying
    the top-k set that weight selects. This only reshapes that trace into the mapping a
    question's consequence block reads, keyed by the same weight values
    :func:`~beacon.analysis.tradeoff.record_operating_weight` records as the choice's
    ``taken`` value and its alternatives, so it does not recompute a selection the sweep
    already made.
    """
    return Consequence(per_alternative={point.weight: list(point.selected) for point in sweep})


@dataclass(frozen=True)
class HitlRecord:
    """What happened to one escalated choice, including what the agent proposed first.

    Both the proposal and the final answer are kept. Storing only the corrected answer
    would make the agent's own accuracy unrecoverable, and how often its proposal matches
    a person's answer is a result this project wants.
    """

    stage: str
    choice: str
    kind: ChoiceKind
    basis: str
    recommended: Any
    selected: Any
    settlement: Settlement

    @property
    def matched(self) -> bool:
        return self.selected == self.recommended


@dataclass(frozen=True)
class HitlSummary:
    """What a session did to every ask decision it was given."""

    records: list[HitlRecord]
    interactive: bool

    @property
    def answered_by_human(self) -> list[HitlRecord]:
        return [r for r in self.records if r.settlement is Settlement.HUMAN]

    @property
    def defaulted(self) -> list[HitlRecord]:
        return [r for r in self.records if r.settlement is Settlement.DEFAULT]

    @property
    def agreement_count(self) -> int:
        """How many human-answered questions kept the agent's proposal.

        Scoped to :attr:`answered_by_human` on purpose. A defaulted choice always
        "matches" its own recommendation, since nobody chose anything else; folding those
        in would let unattended defaults inflate a number this project wants to mean
        something specific -- how often a person who actually looked agreed with the
        agent.
        """
        return sum(1 for r in self.answered_by_human if r.matched)

    @property
    def agreement_rate(self) -> float | None:
        """Share of human-answered questions that agreed, or None if nobody answered any."""
        human = self.answered_by_human
        if not human:
            return None
        return self.agreement_count / len(human)
