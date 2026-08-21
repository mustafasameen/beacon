"""Stage 11 · FEEDBACK: Re-enter the pipeline when an answer or a priority changes.

A changed answer to an escalated question, or a changed priority from the user, re-runs from the
earliest stage that depended on it rather than from the beginning. This is also what serves a
live parameter change during a demonstration.
"""

from __future__ import annotations


def run(*args, **kwargs):  # noqa: ANN002, ANN003, ARG001
    """Not yet implemented. The stage contract is fixed in ``beacon.stages.contracts``."""
    raise NotImplementedError("stage s11_feedback is not implemented yet")
