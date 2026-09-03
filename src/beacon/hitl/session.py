"""GATE's missing half: put every ``ask`` decision to a person, and record what happened.

GATE (:mod:`beacon.check.gate`) already decides what to ask; this module is what
asks it. Without it, a value-laden or unmeasured choice is decided by whatever the agent
had already written into ``taken``, and no one ever sees that it was a question at all.

Three ways to answer, checked in this order for each question:

1. An entry in ``answers`` keyed by the choice's name. Meant for a scripted caller.
2. A live prompt, when the input stream is a TTY, or ``interactive=True`` was forced.
3. The agent's own recommendation, recorded as a default, when neither applies.

The third path is not a failure. A test suite or an unattended batch has nobody to ask,
and the run must not block on a read that will never come. What matters is that the
manifest says so, plainly, rather than the record looking like a person quietly agreed.
"""

from __future__ import annotations

from beacon.hitl.model import consequence_impacts

import sys
from typing import Any, Mapping, Sequence, TextIO

from rich.console import Console

from beacon.hitl.exceptions import HitlAnswerError, HitlError
from beacon.hitl.model import (
    Consequence,
    HitlRecord,
    HitlSummary,
    Question,
    build_question,
)
from beacon.hitl.present import print_question, print_summary
from beacon.manifest import Choice, Manifest, Settlement
from beacon.contracts import Decision, PrioritySet, Sensitivity

__all__ = ["run_hitl", "run_hitl_on_priority_set"]


def run_hitl(
    manifest: Manifest,
    decisions: Sequence[Decision],
    *,
    sensitivity: Sensitivity | None = None,
    consequences: Mapping[str, Consequence] | None = None,
    answers: Mapping[str, Any] | None = None,
    defaults: bool = False,
    answerer: Any = None,
    analysis_code: str | None = None,
    commit_first: bool = False,
    interactive: bool | None = None,
    console: Console | None = None,
    input_stream: TextIO | None = None,
    announce_summary: bool = True,
) -> HitlSummary:
    """Put every ``ask``-routed decision to a person, and record what happened.

    ``decisions`` may be a full routing list or a pre-filtered one; only entries with
    ``route == "ask"`` are acted on, so a caller can pass either ``priority_set.decisions``
    or ``priority_set.escalations`` directly.

    ``consequences`` maps a choice's name to what each of its alternatives would do to the
    priority set (see :func:`beacon.agent.verify.verify`, which builds them from the replay
    sweep). Supplying them is what turns a question from a list of options into one a planner
    can act on: without them a person is asked to choose between values with nothing said about
    which units move. It is optional because a caller with no sweep behind it has nothing to
    supply, and a question with no consequence renders exactly as it did before this existed.

    ``answers`` maps a choice's name to either one of its recorded options or a 1-based
    index into the numbered list its panel shows (recommendation first, then its
    alternatives in recorded order). It is meant for a scripted caller, such as a demo or
    a test, and is checked before any prompting.

    ``defaults`` forces every remaining question to accept the agent's recommendation,
    recorded as :attr:`~beacon.manifest.Settlement.DEFAULT`. This is what a ``--defaults``
    CLI flag should set.

    ``answerer`` is a callable taking one question as a plain dict and returning the chosen
    option, for a caller that has a person to ask but no terminal to ask them on -- a
    scripted run relaying its questions through files (:mod:`beacon.agent.asking`). It is
    consulted after ``answers`` and before any prompt. What comes back is matched to the
    options the way a mid-run ``ask_person`` answer is, and recorded as
    :attr:`~beacon.manifest.Settlement.HUMAN`; ``None``, or an answer that matches none of
    them, leaves the recommendation standing as a default and keeps what was said as a note.

    ``interactive`` overrides TTY detection. Leave it unset to auto-detect from
    ``input_stream`` (or ``sys.stdin`` if that is not given); a missing TTY then falls
    back to the same default path as ``defaults``, rather than blocking on a read that
    will never come. Force it ``True`` to drive the real prompt loop from a script.

    Returns a :class:`~beacon.hitl.model.HitlSummary`, and prints it unless
    ``announce_summary`` is False.
    """
    console = console if console is not None else Console()
    stream: TextIO = input_stream if input_stream is not None else sys.stdin
    supplied = dict(answers) if answers else {}

    if defaults:
        is_interactive = False
    elif interactive is not None:
        is_interactive = interactive
    else:
        is_interactive = _is_tty(stream)

    ask_decisions = [d for d in decisions if d.route == "ask"]
    records: list[HitlRecord] = []
    used_choices: set[int] = set()
    defaulted_count = 0
    # Which choices the analysis can actually act on. A question asked after the analysis has
    # run may name a choice the code never bound, and answering it then changes nothing --
    # observed on two live runs, where a person picked a threshold and the delivered number
    # was the agent's own to the last digit. Said in the question rather than found later.
    bound_names: set[str] = set()
    if analysis_code is not None:
        from beacon.agent.verify import _BOUND_CHOICE

        bound_names = set(_BOUND_CHOICE.findall(analysis_code))

    for position, decision in enumerate(ask_decisions, start=1):
        choice = _match_choice(manifest, decision, used_choices)
        used_choices.add(id(choice))
        question = build_question(
            decision, choice, sensitivity, consequences.get(choice.name) if consequences else None,
            acts_on_answer=choice.name in bound_names if analysis_code is not None else True,
        )
        # Under commit_first the panel is drawn twice: once without the agent's pick, and again
        # with it after the person has answered, so they can see whether they agreed. What is
        # recorded is the uninfluenced answer.
        reveal = not commit_first
        recommended = question.recommended

        if decision.choice in supplied:
            print_question(
                question, position, len(ask_decisions), console, reveal_recommendation=reveal
            )
            selected = _resolve_supplied_answer(supplied[decision.choice], question.options)
            settlement = Settlement.HUMAN
            console.print(f"  answered: {selected!r}\n")
            _reveal_after_commit(question, recommended, selected, console, revealed=reveal)
        elif answerer is not None:
            print_question(
                question, position, len(ask_decisions), console, reveal_recommendation=reveal
            )
            given = _ask_through(answerer, manifest, question, position, len(ask_decisions))
            resolved = _resolve_loosely(given, question.options)
            if resolved is not None:
                selected, settlement = resolved, Settlement.HUMAN
                console.print(f"  answered: {selected!r}\n")
                _reveal_after_commit(question, recommended, selected, console, revealed=reveal)
            else:
                selected, settlement = recommended, Settlement.DEFAULT
                defaulted_count += 1
                said = str(given).strip() if given is not None else ""
                if said:
                    manifest.note(
                        f"hitl: {choice.stage}.{choice.name}: a person answered {said!r}, which "
                        "is not one of the options offered, so the agent's proposal stands"
                    )
                console.print(
                    f"[{position}/{len(ask_decisions)}] {choice.stage}.{choice.name}: "
                    f"no usable answer arrived, kept the agent's proposal {recommended!r}"
                )
        elif is_interactive:
            print_question(
                question, position, len(ask_decisions), console, reveal_recommendation=reveal
            )
            selected = _prompt_for_answer(question.options, stream, console)
            settlement = Settlement.HUMAN
            console.print()
            _reveal_after_commit(question, recommended, selected, console, revealed=reveal)
        else:
            selected = recommended
            settlement = Settlement.DEFAULT
            defaulted_count += 1
            console.print(
                f"[{position}/{len(ask_decisions)}] {choice.stage}.{choice.name}: "
                f"nobody asked, kept the agent's proposal {recommended!r}"
            )

        _apply_answer(manifest, choice, recommended, selected, settlement)
        records.append(
            HitlRecord(
                stage=choice.stage,
                choice=choice.name,
                kind=choice.kind,
                basis=decision.basis,
                recommended=recommended,
                selected=selected,
                settlement=settlement,
            )
        )

    if defaulted_count:
        manifest.note(
            "hitl: session ran non-interactively; "
            f"{defaulted_count} question(s) left at the agent's proposal "
            "(Settlement.DEFAULT)."
        )

    summary = HitlSummary(records=records, interactive=is_interactive)
    if announce_summary:
        print_summary(summary, console)
    return summary


def run_hitl_on_priority_set(priority_set: PrioritySet, **kwargs: Any) -> HitlSummary:
    """Convenience entry point: pull the manifest, decisions and sensitivity off a
    PrioritySet and call :func:`run_hitl`. Keyword arguments pass straight through."""
    if priority_set.manifest is None:
        raise HitlError("priority_set.manifest is None; there is nowhere to record an answer")
    kwargs.setdefault("sensitivity", priority_set.sensitivity)
    return run_hitl(priority_set.manifest, priority_set.decisions, **kwargs)


# -- applying and matching -------------------------------------------------------------


def _reveal_after_commit(
    question: Question,
    recommended: Any,
    selected: Any,
    console: Console,
    *,
    revealed: bool,
) -> None:
    """After a commit-first answer, say what the agent would have picked.

    Withholding the recommendation is only half of commit-first questioning. If the person
    never learns what the agent proposed, they cannot tell whether they were confirming it or
    overriding it, and the run records an agreement they were never shown. This closes that:
    the answer is already fixed by the time the pick appears, so it informs without anchoring.

    A no-op when ``revealed`` is true, since the panel already carried the recommendation.
    """
    if revealed:
        return
    verdict = "matches your answer" if selected == recommended else "differs from your answer"
    console.print(f"  the agent would have picked {recommended!r} -- {verdict}\n")


def _apply_answer(
    manifest: Manifest,
    choice: Choice,
    recommended: Any,
    selected: Any,
    settlement: Settlement,
) -> None:
    """Update the Choice, and preserve the agent's original proposal on the manifest.

    ``manifest.py`` carries no dedicated field for a superseded proposal, so it is kept as
    a note. Without this, the agent's own accuracy could never be computed after the fact.
    """
    choice.taken = selected
    choice.settled_by = settlement
    manifest.note(
        f"hitl: {choice.stage}.{choice.name}: agent proposed {recommended!r}; "
        f"settled_by={settlement.value}, selected {selected!r}, "
        f"matched={selected == recommended}"
    )


def _ask_through(
    answerer: Any, manifest: Manifest, question: Question, position: int, total: int
) -> Any:
    """Put one question to ``answerer`` as a plain payload and return what came back.

    The payload carries what the panel shows: the wording, the options with the
    recommendation first, why it is being asked, the agent's reasoning, and what each
    alternative would do to the priority set when that is known. An answerer that raises is
    treated as nobody having answered, and the failure is kept on the record.
    """
    choice = question.choice
    impacts = consequence_impacts(question)
    payload = {
        "stage": choice.stage,
        "choice": choice.name,
        "position": position,
        "total": total,
        "question": getattr(choice, "question", "")
        or f'Which alternative should settle "{choice.name}"?',
        "options": list(question.options),
        "recommended": question.recommended,
        "why_asked": question.decision.basis,
        "kind": question.kind_label,
        "rationale": getattr(choice, "rationale", ""),
        "cost": question.cost_text,
        "acts_on_answer": not question.inert_warning,
        "note": question.inert_warning or None,
        "consequences": [
            {"alternative": i.alternative, "enters": i.entering_total, "leaves": i.leaving_total}
            for i in impacts
        ]
        if impacts
        else None,
    }
    try:
        return answerer(payload)
    except Exception as exc:  # noqa: BLE001 -- an unreachable person is not a crash
        manifest.note(f"hitl: could not reach a person for {choice.stage}.{choice.name}: {exc}"[:300])
        return None


def _resolve_loosely(given: Any, options: list[Any]) -> Any | None:
    """Map an answer onto one of ``options`` by the rules a mid-run answer gets, or None."""
    from beacon.agent.toolbelt import resolve_answer

    return resolve_answer(given, options)


def _match_choice(manifest: Manifest, decision: Decision, used: set[int]) -> Choice:
    """Find the Choice an ask Decision refers to, skipping ones already answered.

    Matching is by name, the only thing a Decision carries back to its Choice. A missing
    match is a data-integrity failure, not a question with no answer, so it raises rather
    than being silently skipped.
    """
    for choice in manifest.choices:
        if choice.name == decision.choice and id(choice) not in used:
            return choice
    raise HitlError(
        f"no unmatched Choice named {decision.choice!r} on the manifest for a decision "
        "routed 'ask'"
    )


def _resolve_supplied_answer(value: Any, options: list[Any]) -> Any:
    """Resolve a programmatically supplied answer against a question's option list.

    Accepts either the literal option value or a 1-based index into ``options``. Anything
    else is a caller error and raises rather than guessing.
    """
    for option in options:
        if option == value:
            return option
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= len(options):
        return options[value - 1]
    raise HitlAnswerError(
        f"supplied answer {value!r} matches none of {options!r} and is not a valid "
        "1-based index into them"
    )


def _prompt_for_answer(options: list[Any], stream: TextIO, console: Console) -> Any:
    """Read a 1-based selection from ``stream``, re-prompting on anything invalid.

    An exhausted stream (EOF) falls back to the recommendation rather than looping
    forever on a read that will never come again.
    """
    while True:
        console.print(f"  answer [1-{len(options)}]: ", end="")
        console.file.flush()
        line = stream.readline()
        if line == "":
            console.print("\n  no more input; keeping the agent's recommendation.")
            return options[0]
        text = line.strip()
        try:
            number = int(text)
        except ValueError:
            console.print(f"  {text!r} is not a number. Enter 1-{len(options)}.")
            continue
        if not 1 <= number <= len(options):
            console.print(f"  {number} is out of range. Enter 1-{len(options)}.")
            continue
        return options[number - 1]


def _is_tty(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    if isatty is None:
        return False
    try:
        return bool(isatty())
    except Exception:  # noqa: BLE001 -- a misbehaving stream must not crash the session
        return False
