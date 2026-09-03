"""Rendering an ask decision as a question, and a session's outcome as a summary.

Layout only. Nothing here mutates a Choice or a Manifest; :mod:`beacon.hitl.session` owns
that. Marking is always textual as well as styled, since this output is as often piped or
logged as it is read on a live terminal.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from beacon.hitl.model import (
    HitlSummary,
    Question,
    consequence_always_in_count,
    consequence_impacts,
    describe_consequence_change,
)


def render_question(
    question: Question, position: int, total: int, *, reveal_recommendation: bool = True
) -> Panel:
    """Build the panel for one question: alternatives, recommendation, basis, cost, kind.

    ``reveal_recommendation=False`` withholds which option the agent would pick, and reorders
    nothing else. Showing it first anchors the answer: Echterhoff et al. (CHI 2022) measure
    exactly this effect in sequential decision tasks, and an agreement rate collected from an
    anchored panel measures compliance rather than agreement. The same asymmetry is documented
    on the machine side -- a judge shown a candidate scores its plausibility, and only a judge
    that commits its own answer first discriminates (false-positive rate 0.719 against 0.012,
    Zhou arXiv:2607.05904). Withholding the recommendation until a person has committed is the
    human-side form of the same fix.
    """
    choice = question.choice
    body = Text()
    asked = getattr(choice, "question", "") or f'Which alternative should settle "{choice.name}"?'
    body.append(f"{asked}\n\n", style="bold")
    for index, option in enumerate(question.options, start=1):
        body.append(f"  {index}. {option!r}", style="bold" if index == 1 else "")
        if index == 1:
            if reveal_recommendation:
                body.append("   <- the agent recommends this")
        body.append("\n")
    body.append("\n")
    body.append("Why you are being asked: ", style="bold")
    body.append(f"{question.decision.basis}\n\n")
    body.append("Kind of question: ", style="bold")
    body.append(f"{question.kind_label}. {question.kind_explanation}\n\n")
    body.append("The agent's reasoning: ", style="bold")
    body.append(f"{choice.rationale}\n\n")
    body.append(question.cost_text)
    if question.inert_warning:
        body.append("\n\nBefore you answer: ", style="bold yellow")
        body.append(question.inert_warning, style="yellow")
    _append_consequence(body, question)

    title = f"question {position}/{total}  --  {choice.stage}.{choice.name}"
    return Panel(body, title=title, title_align="left", border_style="cyan")


def _append_consequence(body: Text, question: Question) -> None:
    """Append what each alternative would do to the priority set, if the question has it.

    Appends nothing when ``question.consequence`` is None: a question carrying no consequence
    renders as itself, without an empty section standing in for one.
    """
    if question.consequence is None:
        return
    always_in = consequence_always_in_count(question)
    impacts = consequence_impacts(question)

    body.append("\n\n")
    body.append("What changes: ", style="bold")
    body.append(
        f"{always_in} unit(s) are in the priority set under every alternative shown here, "
        "unaffected either way.\n"
    )
    for index, impact in enumerate(impacts, start=2):
        body.append(f"\n  {index}. {impact.alternative!r}\n", style="bold")
        body.append(f"     enters ({impact.entering_total}): ")
        body.append(_format_unit_list(impact.entering, impact.entering_omitted))
        body.append("\n")
        body.append(f"     leaves ({impact.leaving_total}): ")
        body.append(_format_unit_list(impact.leaving, impact.leaving_omitted))
        body.append("\n")
        body.append(f"     {describe_consequence_change(impact)}\n")

    for option in question.consequence.uncomputable:
        body.append(f"\n  {option!r}\n", style="bold")
        body.append(
            "     could not be computed: the analysis failed under this alternative, so "
            "nothing is known about what it would change.\n"
        )


def _format_unit_list(listed: list[str], omitted: int) -> str:
    """Render a capped list of unit identifiers, naming what the cap left out.

    Never truncates silently: an omitted remainder is always stated as a count, not
    dropped along with the identifiers past the cap.
    """
    if not listed and not omitted:
        return "none"
    text = ", ".join(listed)
    if omitted:
        text = f"{text}, and {omitted} more" if text else f"{omitted} more"
    return text


def print_question(
    question: Question,
    position: int,
    total: int,
    console: Console,
    *,
    reveal_recommendation: bool = True,
) -> None:
    """Draw one question. ``reveal_recommendation=False`` withholds the agent's pick.

    The keyword is forwarded rather than defaulted away: ``render_question`` grew the parameter
    to implement commit-first questioning, and for a while this wrapper did not pass it, so
    every caller silently got the anchored panel no matter what it asked for.
    """
    console.print(
        render_question(question, position, total, reveal_recommendation=reveal_recommendation)
    )


def render_summary(summary: HitlSummary) -> Table:
    """Build the table of what changed: every escalated choice, before and after."""
    # overflow="fold" wraps a long value instead of truncating it with an ellipsis. A row
    # in this table exists to say what changed; silently cutting off the changed value
    # would work against the one thing the row is for.
    table = Table(title="hitl: what changed", show_lines=True)
    table.add_column("choice", overflow="fold")
    table.add_column("settled by")
    table.add_column("agent proposed", overflow="fold")
    table.add_column("final answer", overflow="fold")
    table.add_column("agreed")
    for record in summary.records:
        table.add_row(
            f"{record.stage}.{record.choice}",
            record.settlement.value,
            repr(record.recommended),
            repr(record.selected),
            "yes" if record.matched else "no",
        )
    return table


def print_summary(summary: HitlSummary, console: Console) -> None:
    """Print what changed: who settled what, and how often the agent's proposal held.

    The agreement count is printed last and named explicitly. It is the number this
    project measures a result from, not an incidental detail of the table above it.
    """
    if not summary.records:
        console.print("hitl: no decisions were routed to ask; nothing to do.")
        return

    console.print(render_summary(summary))

    human = summary.answered_by_human
    defaulted = summary.defaulted
    if human:
        names = ", ".join(f"{r.stage}.{r.choice}" for r in human)
        console.print(f"settled by a person ({len(human)}): {names}")
    if defaulted:
        names = ", ".join(f"{r.stage}.{r.choice}" for r in defaulted)
        console.print(f"nobody asked, left at the agent's proposal ({len(defaulted)}): {names}")

    rate = summary.agreement_rate
    if rate is not None:
        console.print(
            f"of the {len(human)} question(s) a person actually answered, the agent's "
            f"proposal matched {summary.agreement_count} ({rate:.0%})."
        )
    elif defaulted:
        console.print("no question was answered by a person, so there is no agreement rate.")
