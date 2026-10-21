"""Turn a report and its answer metadata into atomic claims, in one model call.

The model is given ``report.md`` with line numbers and ``answer.json``, and returns each claim
with its line, kind, referent, any stated value, and the quoted line or field that ties it to
the referent. What comes back is checked before it is used: an unknown kind becomes ``other``,
and the line is moved to the one that actually holds the quoted support when the model's
number points elsewhere, so a finding is located where the reader will find it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from beacon.check.claims_audit import KINDS, LinkedClaim
from beacon.verify.parsing import parse_object
from beacon.verify.prompts import EXTRACT_SYSTEM, EXTRACT_USER


@dataclass
class Claim:
    claim_id: str
    text: str
    #: The report line the claim comes from, 1-based, or ``None`` when it cannot be placed.
    line: int | None
    kind: str
    referent: str
    stated_value: float | None
    #: The report line or answer.json field, quoted, that ties the claim to its referent.
    support: str

    def linked(self) -> LinkedClaim:
        return LinkedClaim(
            claim_id=self.claim_id,
            text=self.text,
            kind=self.kind,
            referent=self.referent,
            stated_value=self.stated_value,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def numbered(text: str) -> str:
    return "\n".join(f"{n}: {line}" for n, line in enumerate(text.splitlines(), start=1))


def extract_claims(report: str, answer: Any, runtime: Any) -> tuple[list[Claim], Any]:
    """Ask once for every checkable claim in the report. Returns the claims and the result."""
    prompt = EXTRACT_USER.format(
        report=numbered(report), answer=json.dumps(answer, indent=2, default=str)
    )
    result = runtime.run(EXTRACT_SYSTEM, prompt, [])
    parsed = parse_object(getattr(result, "text", "") or "") or {}
    items = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []
    lines = report.splitlines()
    claims: list[Claim] = []
    for index, item in enumerate(items, start=1):
        claim = _claim(item, index, lines)
        if claim is not None:
            claims.append(claim)
    return claims, result


def _claim(item: Any, index: int, lines: list[str]) -> Claim | None:
    if not isinstance(item, dict):
        return None
    text = str(item.get("text") or "").strip()
    if not text:
        return None
    kind = str(item.get("kind") or "other").strip()
    support = str(item.get("support") or "").strip()
    return Claim(
        claim_id=str(item.get("id") or f"c{index}"),
        text=text,
        line=locate(lines, item.get("line"), support, text),
        kind=kind if kind in KINDS else "other",
        referent=str(item.get("referent") or "answer").strip(),
        stated_value=_number(item.get("stated_value")),
        support=support,
    )


def locate(lines: list[str], given: Any, support: str, text: str) -> int | None:
    """The report line a claim comes from: the given one if it holds the quote, else where it is.

    The quote is looked for first, then the claim's own words. A line number the model gave
    that holds neither is kept only when nothing better is found and it exists at all.
    """
    number = given if isinstance(given, int) and not isinstance(given, bool) else None
    for quote in (support, text):
        wanted = _squash(quote)
        if not wanted:
            continue
        given_line = lines[number - 1] if number is not None and 1 <= number <= len(lines) else ""
        if wanted in _squash(given_line):
            return number
        for position, line in enumerate(lines, start=1):
            if wanted in _squash(line):
                return position
    if number is not None and 1 <= number <= len(lines):
        return number
    return None


def _squash(text: str) -> str:
    return " ".join(str(text).split()).lower()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None
