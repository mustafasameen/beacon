"""Stage 8a · REPAIR - Attempt to fix what the critic found blocking, then re-enter the pipeline.

Bounded. A repair that fails twice escalates rather than looping, because an agent that retries
indefinitely on a structural problem consumes the whole run budget and still fails.

This stage is handed only the critic's findings and the run's manifest, not the state, layers,
or source registry an earlier stage worked from. It has no callback here that reaches back and
changes what produced a problem; that remedy, when one exists, lives with the stage that owns
the data it would touch. What this stage can honestly do on the contract it is given is decide
which findings are even worth an attempt, make a bounded number of attempts, and record every
one of them on the manifest so the run's record shows what repair actually tried rather than
just what it concluded. It must never report a finding fixed that it cannot verify was fixed.
"""

from __future__ import annotations

from beacon.manifest import Manifest
from beacon.stages.contracts import Finding

__all__ = ["run"]

#: Substrings looked for, case-insensitively, in a finding's remedy. A match marks the finding
#: as needing a person: only a human can supply a decision, a value judgement, or an external
#: sign-off. Attempting one mechanically here would fabricate a repair and report it silently.
_HUMAN_MARKERS = (
    "human",
    "operator",
    "decide",
    "decision",
    "choose",
    "choice of",
    "confirm",
    "approve",
    "review",
    "judgement",
    "judgment",
    "value judg",
    "priorit",
    "select a",
    "which of",
    "ask the",
    "sign off",
    "sign-off",
)


def _needs_human(finding: Finding) -> bool:
    """True when nothing about this finding is safe to attempt mechanically.

    A finding with no stated remedy at all is treated the same as one that names a person: an
    empty remedy describes no concrete mechanical step, so there is nothing to attempt.
    Inventing one would be a guess this stage has no basis to make.
    """
    remedy = finding.remedy.strip().lower()
    if not remedy:
        return True
    return any(marker in remedy for marker in _HUMAN_MARKERS)


def _attempt_mechanical_repair(finding: Finding) -> bool:  # noqa: ARG001
    """Make one attempt at the mechanical remedy described on ``finding``.

    Returns whether the attempt resolved the finding. This function is the seam a real,
    finding-specific fixer plugs into; none is wired up on the narrow contract this stage is
    given here (findings and a manifest, nothing that names the state or source registry a fix
    would have to act on), so the honest default is to attempt and report failure rather than
    fabricate a success this stage has no way to verify. A future caller that gains a real
    fixer for a specific finding shape should special-case it here, ahead of this default.
    """
    return False


def run(
    findings: list[Finding],
    manifest: Manifest,
    *,
    max_attempts: int = 2,
) -> list[Finding]:
    """Attempt to resolve mechanically repairable findings and return what is still open.

    Every finding is classified once, before any attempt is made. One whose remedy is blank
    or names a human decision is returned unresolved without spending an attempt on it,
    because attempting it would either do nothing safe or would have to guess at a judgement
    that is not this stage's to make. Every other finding gets up to ``max_attempts``
    attempts; the loop stops the moment an attempt succeeds, and stops unconditionally after
    ``max_attempts`` whether or not it did, so a structural problem that cannot be fixed
    mechanically costs a bounded amount of run budget rather than looping forever. Every
    attempt, and every finding skipped without one, is recorded on ``manifest`` so the run's
    record shows what repair actually tried, not just what it concluded.

    Returning a finding unresolved is always safe: the finding simply proceeds to whatever the
    rest of the pipeline does with an unresolved finding, typically escalation. A false
    positive here is not, so nothing here ever removes a finding from the result unless
    :func:`_attempt_mechanical_repair` actually reported success.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")

    unresolved: list[Finding] = []
    for finding in findings:
        tag = f"[{finding.stage}] {finding.message!r}"

        if _needs_human(finding):
            manifest.note(
                f"repair: skipped {tag}; remedy needs a human decision "
                f"({finding.remedy!r}); returned unresolved rather than guessed at"
            )
            unresolved.append(finding)
            continue

        resolved = False
        for attempt in range(1, max_attempts + 1):
            resolved = _attempt_mechanical_repair(finding)
            manifest.note(
                f"repair: attempt {attempt}/{max_attempts} on {tag}; "
                f"remedy {finding.remedy!r}; "
                f"{'resolved' if resolved else 'not resolved'}"
            )
            if resolved:
                break

        if not resolved:
            plural = "s" if max_attempts != 1 else ""
            manifest.note(f"repair: {tag} escalated after {max_attempts} failed attempt{plural}")
            unresolved.append(finding)

    return unresolved
