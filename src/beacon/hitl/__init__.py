"""Human-in-the-loop: put GATE's ``ask`` decisions to a person, and record what happened.

GATE (:mod:`beacon.stages.s09_gate`) already decides what to ask; this package is what
asks it. :func:`run_hitl` is the whole public surface most callers need -- give it a
manifest and the decisions GATE routed, and it presents every ``ask`` as a question,
resolves an answer for it (supplied, prompted, or defaulted), and records who or what
settled it.
"""

from __future__ import annotations

from beacon.hitl.exceptions import HitlAnswerError, HitlError
from beacon.hitl.model import (
    MAX_LISTED_UNITS,
    AlternativeImpact,
    Consequence,
    HitlRecord,
    HitlSummary,
    Question,
    build_question,
    consequence_always_in_count,
    consequence_from_weight_sweep,
    consequence_impacts,
    describe_consequence_change,
    describe_cost,
)
from beacon.hitl.present import print_question, print_summary, render_question, render_summary
from beacon.hitl.session import run_hitl, run_hitl_on_priority_set

__all__ = [
    "MAX_LISTED_UNITS",
    "AlternativeImpact",
    "Consequence",
    "HitlAnswerError",
    "HitlError",
    "HitlRecord",
    "HitlSummary",
    "Question",
    "build_question",
    "consequence_always_in_count",
    "consequence_from_weight_sweep",
    "consequence_impacts",
    "describe_consequence_change",
    "describe_cost",
    "print_question",
    "print_summary",
    "render_question",
    "render_summary",
    "run_hitl",
    "run_hitl_on_priority_set",
]
