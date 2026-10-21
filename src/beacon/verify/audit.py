"""The deterministic audit goes first, and what it decides stands.

Every claim of a kind the audit has rules for is put to
:func:`~beacon.check.claims_audit.audit_claim`. A consistent or inconsistent verdict is final:
the model never sees those claims, so it cannot overrule them. Only an undecidable verdict, or a
kind with no rules at all, is passed on to the checker.

The run's own labels are audited the same way, with no claim extracted: answer.json's ``what``
as the answer's label, and the name of each recorded choice that took a documented column as
that column's label (:func:`audit_labels`).
"""

from __future__ import annotations

from pathlib import Path

from beacon.check.claims_audit import (
    AuditResult,
    audit_answer_label,
    audit_choice_labels,
    audit_claim,
)
from beacon.check.field_dictionary import FieldDictionary
from beacon.verify.claims import Claim

#: The kinds :func:`audit_claim` has rules for.
AUDITED_KINDS = frozenset({"metric_label", "robustness", "noise_floor", "figure"})

#: The verdicts that end a claim's verification at the audit.
FINAL = frozenset({"consistent", "inconsistent"})


def audit_claims(
    copy_dir: Path, claims: list[Claim], dictionary: FieldDictionary
) -> dict[str, AuditResult]:
    """The audit's verdict on every claim of an audited kind, by claim id."""
    return {
        claim.claim_id: audit_claim(copy_dir, claim.linked(), dictionary)
        for claim in claims
        if claim.kind in AUDITED_KINDS
    }


def needs_checker(claim: Claim, audited: AuditResult | None) -> bool:
    return audited is None or audited.verdict not in FINAL


def audit_labels(copy_dir: Path, dictionary: FieldDictionary) -> list[AuditResult]:
    """The labels the run gives its answer and the columns its choices took, audited."""
    results = [audit_answer_label(copy_dir, dictionary)]
    results += audit_choice_labels(copy_dir, dictionary)
    return [result for result in results if result is not None]
