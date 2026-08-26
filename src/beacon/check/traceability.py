"""Check that every number in a write-up came from something that ran.

An analysis that computes its answer and then describes it in prose has two halves, and only
one of them is checked by executing code. The prose can assert a quantity the code never
produced, and it will read exactly like a quantity the code did produce -- same formatting, same
units, same confident tone. Nothing downstream distinguishes them.

**Appearing in the output is not the test.** A number printed by the analysis is in the output
whether it was computed or typed, because ``print("the sites average 21.1 km apart")`` and
``print(f"the sites average {gap:.1f} km apart")`` produce identical text. The first asserts a
distance nothing measured. So the check compares the write-up against both halves of each cell:
the output it produced *and* the source that produced it.

Three verdicts follow, and the middle one is the one worth having:

**computed** -- the number is in a cell's output and is not a literal anywhere in that cell's
source. Something evaluated to it.

**typed** -- the number is in the output, and also appears in the source as a numeric constant
or inside a string. It may still be correct: a threshold the analysis chose and then reported is
typed and legitimate, and so is a year. But a *measurement* that is typed was not measured, and
that distinction is invisible in the output alone.

**rounded** -- no cell printed the number, but one printed a value it is a rounding of. Prose
rounds: an analysis that computes 1.603 writes "1.6x overrepresented", and demanding the full
precision in a sentence would be asking for a worse report. The rounding is recorded rather than
waved through, because the same test cannot tell a rounding from a coincidence and a reader may
want to check which it was.

**restated** -- no cell printed the number, but one printed the same measurement in a different
form, and the prose says which form. Two are recognised, and both need a marker in the sentence
rather than being inferred:

* a proportion written as a percentage. A cell prints ``0.5845`` and the sentence says ``58%``.
  The percent sign is the marker; without it the two are unrelated numbers.
* a value written as a bound. A cell prints ``619957.2`` and the sentence says "over $600,000".
  The bounding word is the marker, and the claim is backed when it agrees with the printed value
  on every digit it states -- which is what dropping the trailing digits means.

A bound is weaker backing than a computation: it says a printed value satisfies the claim, not
that anything evaluated to the claim. That is why it is its own verdict and not folded into
``computed``.

**absent** -- the number appears in no output from any cell, and is not a rounding of one.
Nothing that ran produced it.

Years, thresholds and small counts are routinely typed for good reasons, so a raw ``typed``
count is not a defect count. Read the contexts: the question each row asks is whether *this*
sentence claims a measurement, and a measurement that is typed is a claim about data that the
data never made.

**What this does not check is which quantity a number is.** A cell that prints 619957 backs a
claim of 619957 wherever it appears, so a write-up that attaches a real figure to the wrong unit
passes. That limit is shared by every verdict here, ``computed`` included; it is a provenance
audit, not a reading.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Iterable

#: A number as it appears in prose or in output: optional thousands separators, optional decimal
#: part, optional exponent. Leading signs are excluded because a hyphen in prose is far more often
#: a dash than a minus. The exponent is what a printed dataframe uses for anything large -- a
#: column of dollar losses prints as ``6.199572e+05`` -- so a pattern without it reads that cell
#: as the two unrelated numbers 6.199572 and 5, and the value it actually printed is invisible.
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")

#: How much of the sentence around a number to carry into the report. Wide enough to reach the
#: clause the number is used to justify: an unbacked quantity matters most when a recommendation
#: has been built on it, and a window that stops at the number hides exactly that.
CONTEXT_CHARS = 160

#: How far back from a number to look for the word that marks it as a bound. Wide enough for one
#: preposition to govern two figures, as in "over $280,000 and $600,000 a year respectively".
BOUND_CHARS = 48

#: Words that say a number is a floor rather than a measurement. Only lower bounds: the relation
#: this backs is the claim agreeing with a printed value on the digits it states, which always
#: leaves the claim at or below what was printed. "nearly" and "under" assert the other side and
#: would need the opposite test, so they are not read as markers here.
_LOWER_BOUNDS = ("over", "more than", "at least", "upwards of", "in excess of", "north of")

#: What a percentage looks like straight after the digits.
_PERCENT = ("%", "percent", "per cent")


def _rounds_to(printed: str, claimed: str) -> bool:
    """Whether ``claimed`` is what ``printed`` becomes when written to fewer decimal places."""
    try:
        source, target = float(printed), float(claimed)
    except ValueError:
        return False
    if source == target:
        return False
    # Half a unit in the last place written, rather than round(): a value like 1.115 sits
    # fractionally below 1.115 in binary, so round(1.115, 2) gives 1.11 while any reader and any
    # model writes 1.12. The tolerance is what "rounds to" actually means.
    places = len(claimed.partition(".")[2])
    return abs(source - target) <= 0.5 * (10 ** -places) + 1e-12


def _truncates_to(printed: str, claimed: str) -> bool:
    """Whether ``claimed`` is ``printed`` with its trailing digits dropped.

    This is what a bound in prose means. "Over $600,000" against a printed 619957.2 agrees on
    the one digit it states and says nothing about the rest, so the printed value satisfies it.
    A claim carrying a decimal part is not a bound in round figures and is not read as one.
    """
    try:
        source, target = float(printed), float(claimed)
    except ValueError:
        return False
    if "." in claimed or target <= 0 or target > source:
        return False
    whole, wanted = int(source), int(target)
    for k in range(1, len(str(whole)) + 1):
        step = 10 ** k
        if whole // step * step == wanted:
            return True
    return False


def _restates(printed: str, claimed: str, before: str, after: str) -> str:
    """How the prose restated a printed value, if it did. Empty when it did not.

    Both forms need their marker in the sentence. Without one, a proportion and a percentage are
    simply two different numbers, and a rounder figure is not a bound -- it is a claim that the
    analysis produced something it did not.
    """
    if after.lstrip().lower().startswith(_PERCENT):
        try:
            as_percent = float(printed) * 100
        except ValueError:
            return ""
        if _rounds_to(f"{as_percent:.6f}", claimed) or _normalise(f"{as_percent:.6f}") == claimed:
            return "a proportion written as a percentage"
    if any(word in before.lower() for word in _LOWER_BOUNDS) and _truncates_to(printed, claimed):
        return "a bound the printed value satisfies"
    return ""


def _normalise(token: str) -> str:
    """One written form per value: no separators, no exponent, no meaningless trailing zeros."""
    text = token.replace(",", "")
    if "e" in text or "E" in text:
        try:
            value = float(text)
        except ValueError:
            return text
        text = f"{value:.6f}" if abs(value) < 1e15 else f"{value:.0f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _scan(text: str):
    """Every number in a piece of text, normalised, paired with where it was found."""
    for match in _NUMBER.finditer(text or ""):
        yield _normalise(match.group(0)), match


def numbers_in(text: str) -> list[tuple[str, int]]:
    """Every number in a piece of prose, normalised, with the offset it was found at."""
    return [(token, match.start()) for token, match in _scan(text)]


def typed_numbers(code: str) -> set[str]:
    """Every number a reader could find by looking at the source rather than running it.

    Two sources count. A numeric constant is one. The other is any number sitting inside a
    string -- including the literal segments of an f-string, which is where a fabricated
    measurement hides most comfortably, since the rest of the same line is usually real
    interpolation.

    Unparseable source contributes nothing rather than raising: a cell that did not compile
    produced no output either, so it cannot be the origin of a claimed number.
    """
    found: set[str] = set()
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return found

    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            found.add(_normalise(f"{value}"))
        elif isinstance(value, str):
            found.update(token for token, _ in numbers_in(value))
    return found


#: Every verdict, strongest backing first. Declared once so the summary, the report and any
#: caller counting them cannot drift apart.
VERDICTS = ("computed", "rounded", "restated", "typed", "absent")


@dataclass(frozen=True)
class Cell:
    """One executed piece of code, paired with what it printed."""

    index: int
    code: str
    stdout: str

    @property
    def printed(self) -> set[str]:
        return {token for token, _ in numbers_in(self.stdout)}

    @property
    def typed(self) -> set[str]:
        return typed_numbers(self.code)


@dataclass(frozen=True)
class Claim:
    """One number in the write-up, and what backs it."""

    number: str
    verdict: str
    context: str
    cell: int | None = None
    note: str = ""


@dataclass
class Audit:
    """Every number in one run's write-up, classified."""

    claims: list[Claim] = field(default_factory=list)
    cells: int = 0

    def of(self, verdict: str) -> list[Claim]:
        return [c for c in self.claims if c.verdict == verdict]

    @property
    def unbacked(self) -> list[Claim]:
        """Claims no execution produced. These need no interpretation: nothing ran that made
        them, so any one of them asserting a measurement is asserting it from nowhere."""
        return self.of("absent")

    @property
    def summary(self) -> dict[str, int]:
        return {v: len(self.of(v)) for v in VERDICTS}


def cells_from(events: Iterable[dict[str, Any]]) -> list[Cell]:
    """Every code cell that ran, from a transcript's tool calls.

    Failed calls are skipped: a cell that raised printed nothing a write-up could be quoting,
    and counting its source as a place a number could have come from would let a claim be
    backed by code that did not finish.
    """
    cells = []
    for event in events:
        if event.get("event") != "tool_call" or event.get("name") != "run_code":
            continue
        if event.get("is_error"):
            continue
        payload = event.get("input")
        result = event.get("output")
        if not isinstance(payload, dict) or not isinstance(result, dict):
            continue
        if result.get("ok") is False:
            continue
        cells.append(
            Cell(
                index=int(event.get("index") or 0),
                code=_text_of(payload.get("code")),
                stdout=_text_of(result.get("stdout")),
            )
        )
    return cells


def _text_of(value: Any) -> str:
    """Recover a string from a transcript field, which may have been shortened when written.

    A clipped field keeps its head and its tail. Both halves are kept here: a number quoted in
    the write-up may have been printed at either end of a long output, and dropping the tail
    would report it absent when it is merely far down.
    """
    if isinstance(value, dict):
        if "head" in value or "tail" in value:
            return f"{value.get('head', '')}\n{value.get('tail', '')}"
        return ""
    return value if isinstance(value, str) else ""


def write_up_of(events: Iterable[dict[str, Any]], run_dir: Any = None) -> str:
    """The agent's own prose about what it found.

    Its closing account, plus the headline and sections it wrote for the report when those are
    available. All three are the agent describing its own results, which is what this audit is
    about.

    **The rendered report is deliberately not the unit.** Most of its numbers come from the
    deterministic layer -- effect sizes, the noise floor, configuration counts -- and are computed
    outside the sandbox by design, so no cell ever printed them. Auditing those against the
    agent's own cells reports twenty findings and means nothing: the question this asks is whether
    the *agent* stated a quantity its code did not produce.
    """
    parts = []
    for event in events:
        if event.get("event") == "final_text":
            parts.append(_text_of(event.get("text")))
            break

    if run_dir is not None:
        # The run directory's own copy, never the workspace's: the sweep overwrites the
        # workspace files, so those describe the last configuration rather than the answer.
        meta_path = Path(run_dir) / "answer.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except (OSError, json.JSONDecodeError):
                meta = {}
            if isinstance(meta.get("headline"), str):
                parts.append(meta["headline"])
            for section in meta.get("sections") or []:
                if isinstance(section, dict):
                    parts.append(str(section.get("heading", "")))
                    parts.append(str(section.get("body", "")))
    return "\n\n".join(p for p in parts if p)


def audit(events: Iterable[dict[str, Any]], write_up: str | None = None,
          run_dir: Any = None) -> Audit:
    """Classify every number in the write-up against the cells that ran.

    ``write_up`` defaults to the agent's closing account of the run. Pass a rendered report to
    audit that instead; the classification does not depend on where the prose came from.
    """
    events = list(events)
    cells = cells_from(events)
    text = write_up if write_up is not None else write_up_of(events, run_dir)

    result = Audit(cells=len(cells))
    for token, match in _scan(text):
        offset = match.start()
        start = max(0, offset - CONTEXT_CHARS // 2)
        context = " ".join(text[start : offset + CONTEXT_CHARS // 2].split())

        # Prefer a cell that computed it. A number typed in one cell and computed in another is
        # backed by the computation: the write-up is entitled to the stronger of the two.
        computed_in = next((c.index for c in cells if token in c.printed and token not in c.typed), None)
        if computed_in is not None:
            result.claims.append(Claim(token, "computed", context, computed_in))
            continue

        printed_in = next((c.index for c in cells if token in c.printed), None)
        if printed_in is not None:
            result.claims.append(Claim(token, "typed", context, printed_in))
            continue

        rounded_from = next(
            (c.index for c in cells
             if any(_rounds_to(p, token) for p in c.printed if p not in c.typed)),
            None,
        )
        if rounded_from is not None:
            result.claims.append(Claim(token, "rounded", context, rounded_from))
            continue

        # The prose around the number decides this one, so it is read from the text rather than
        # from the token: a percent sign straight after it, or a bounding word before it.
        before = text[max(0, offset - BOUND_CHARS) : offset]
        after = text[match.end() : match.end() + 12]
        restated = None
        for cell in cells:
            for printed in cell.printed - cell.typed:
                how = _restates(printed, token, before, after)
                if how:
                    restated = Claim(token, "restated", context, cell.index, how)
                    break
            if restated:
                break
        if restated:
            result.claims.append(restated)
            continue

        result.claims.append(Claim(token, "absent", context, None))
    return result


def report(result: Audit) -> str:
    """A plain-text account of what the write-up's numbers rest on."""
    counts = result.summary
    total = sum(counts.values())
    if not total:
        return f"No numbers in the write-up; {result.cells} cell(s) ran."

    lines = [
        f"{total} number(s) in the write-up across {result.cells} executed cell(s): "
        f"{counts['computed']} computed, {counts['rounded']} rounded from a computed value, "
        f"{counts['restated']} restated from one, {counts['typed']} typed, "
        f"{counts['absent']} absent.",
    ]
    for verdict, heading in (
        ("absent", "Claimed, but produced by nothing that ran:"),
        ("typed", "Present in the output and also written into the source:"),
        ("restated", "A computed value in the form the sentence asked for:"),
    ):
        rows = result.of(verdict)
        if not rows:
            continue
        lines.append("")
        lines.append(heading)
        for claim in rows:
            where = f"cell {claim.cell}" if claim.cell is not None else "--"
            detail = f"{claim.note} -- " if claim.note else ""
            lines.append(f"  {claim.number:>12}  {where:>7}  {detail}{claim.context}")
    return "\n".join(lines)
