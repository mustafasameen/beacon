"""Stage 1 · INPUTS - Take the written request and carry it forward unchanged.

The run begins at a prompt, not at a dataset. This stage does no interpretation: it separates
the request from any priorities and constraints stated alongside it, and hands all three on.
Interpretation belongs in FRAME, where it can be recorded as a choice.
"""

from __future__ import annotations

from beacon.stages.contracts import Request

__all__ = ["run"]


def run(
    prompt: str,
    priorities: list[str] | None,
    constraints: list[str] | None,
) -> Request:
    """Build a :class:`Request` from the raw call, without interpreting any of it.

    ``priorities`` and ``constraints`` are carried through exactly as given. ``None`` and an
    empty list are treated the same way, becoming an empty list on the result, because
    "nothing was stated" and "an empty list was stated" are not a distinction this stage is
    in a position to draw from a bare argument list.

    Nothing here reads a priority out of ``prompt``, reclassifies a stated priority as a
    constraint or the reverse, deduplicates, or drops anything for looking redundant. All of
    that is interpretation. It belongs in FRAME, where the result can be recorded as a choice
    an operator can see and, if it matters, contest, rather than being folded silently into
    INPUTS where no such record is kept.
    """
    return Request(
        prompt=prompt,
        priorities=list(priorities or []),
        constraints=list(constraints or []),
    )
