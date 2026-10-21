"""Verify a delivered run: extract its claims, audit them, check the rest, confirm, repeat.

One pass is: copy the run through the allow-list; one model call turns ``report.md`` and
``answer.json`` into claims; the deterministic audit decides every claim it has rules for; each
claim left undecided gets a fresh checker context; and each contradiction is re-run by
deterministic code before it counts. A finding is an audit inconsistency or a confirmed
contradiction.

Passes are independent, because the model's part varies from one call to the next: a claim one
pass misses another may extract. The findings of all passes are united, and each says how many
passes found it, so a finding every pass agrees on reads differently from one only a single pass
raised; single-pass findings are kept, not dropped. Two passes' findings are the same finding
when they sit on the same report line, are of the same kind and have the same referent.

Everything is written to ``verification.json``: the united findings, every pass's claims with
what the audit, the checker and the confirmation said about each, and the tokens of every model
call by pass and role.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from beacon.agent.runtime import AgentRuntime
from beacon.check.field_dictionary import FieldDictionary
from beacon.verify.audit import audit_claims, needs_checker
from beacon.verify.checker import CALL_BUDGET, check_claim
from beacon.verify.claims import Claim, extract_claims
from beacon.verify.confirm import confirm
from beacon.verify.routing import ROLES, make_client, model_for, route_for
from beacon.verify.run_copy import allowed_files, copy_run

OUTPUT_NAME = "verification.json"

#: The token counts a model call can report.
TOKEN_KEYS = (
    "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
)


def verify_run(
    run_dir: str | Path,
    *,
    passes: int = 3,
    model: str | None = None,
    models: dict[str, str] | None = None,
    dictionary: FieldDictionary | None = None,
    client_factory: Callable[[Any], Any] = make_client,
    budget: int = CALL_BUDGET,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Verify ``run_dir`` ``passes`` times and write ``verification.json``.

    ``model`` applies to both roles; ``models`` sets one role's model by name (``claims`` or
    ``checker``). Unset, each role uses ``BEACON_VERIFIER_MODEL``, else the analyst's model.
    ``dictionary`` defaults to the file named by ``BEACON_FIELD_DICTIONARY``, or to an empty
    one, in which case every metric label is left to the checker.
    """
    if passes < 1:
        raise ValueError("passes must be at least 1")
    run_dir = Path(run_dir).resolve()
    chosen = {role: (models or {}).get(role) or model for role in ROLES}
    roles = {role: model_for(role, run_dir, chosen[role]) for role in ROLES}
    clients = {role: client_factory(route_for(roles[role])) for role in ROLES}
    dictionary = dictionary if dictionary is not None else _dictionary_from_environment()

    usage: list[dict[str, Any]] = []
    results = [
        _one_pass(number, run_dir, roles, clients, dictionary, budget, usage)
        for number in range(1, passes + 1)
    ]
    record = {
        "run_dir": str(run_dir),
        "passes": passes,
        "models": roles,
        "budget_per_claim": budget,
        "files_seen": [str(p) for p in allowed_files(run_dir)],
        "findings": united(results),
        "pass_results": results,
        "usage": usage,
        "tokens": _totals(usage),
    }
    target = Path(output) if output is not None else run_dir / OUTPUT_NAME
    target.write_text(json.dumps(record, indent=2, default=str))
    return record


def _one_pass(
    number: int,
    run_dir: Path,
    roles: dict[str, str],
    clients: dict[str, Any],
    dictionary: FieldDictionary,
    budget: int,
    usage: list[dict[str, Any]],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="beacon-verify-") as scratch:
        copy_dir = copy_run(run_dir, Path(scratch) / "run")
        report_path = copy_dir / "report.md"
        report = report_path.read_text() if report_path.exists() else ""
        answer_path = copy_dir / "answer.json"
        answer = json.loads(answer_path.read_text()) if answer_path.exists() else {}

        runtime = _runtime(roles["claims"], clients["claims"], steps=1)
        claims, result = extract_claims(report, answer, runtime)
        _record(usage, result, number, "claims", None, roles["claims"])

        audited = audit_claims(copy_dir, claims, dictionary)
        entries: list[dict[str, Any]] = []
        findings: list[dict[str, Any]] = []
        for claim in claims:
            verdict = audited.get(claim.claim_id)
            entry: dict[str, Any] = {
                "claim": claim.to_dict(),
                "audit": None if verdict is None else {
                    "verdict": verdict.verdict, "reason": verdict.reason,
                    "evidence": verdict.evidence,
                },
                "check": None,
                "confirmation": None,
            }
            if verdict is not None and verdict.verdict == "inconsistent":
                findings.append(_finding("audit", claim, verdict.reason, verdict.evidence, None))
            elif needs_checker(claim, verdict):
                reason = verdict.reason if verdict is not None else "no rule covers this kind"
                runtime = _runtime(roles["checker"], clients["checker"], steps=budget + 2)
                check, result = check_claim(
                    claim, copy_dir, runtime, audit_reason=reason, budget=budget
                )
                _record(usage, result, number, "checker", claim.claim_id, roles["checker"])
                entry["check"] = check.to_dict()
                if check.verdict == "contradicted":
                    confirmation = confirm(check, run_dir)
                    entry["confirmation"] = confirmation.to_dict()
                    if confirmation.confirmed:
                        findings.append(_finding(
                            "checker", claim, check.reason,
                            {"quotes": check.evidence, "reproduced": confirmation.stdout},
                            check.probe_code,
                        ))
            entries.append(entry)
    return {"pass": number, "claims": entries, "findings": findings}


def _runtime(model: str, client: Any, *, steps: int) -> AgentRuntime:
    """A runtime with nothing carried over: no checkpoint, no manifest, no handed-back steps."""
    return AgentRuntime(model=model, client=client, max_steps=steps, recovery_steps=0)


def _finding(
    source: str, claim: Claim, reason: str, evidence: Any, probe_code: str | None
) -> dict[str, Any]:
    return {
        "source": source,
        "line": claim.line,
        "kind": claim.kind,
        "referent": claim.referent,
        "text": claim.text,
        "stated_value": claim.stated_value,
        "support": claim.support,
        "reason": reason,
        "evidence": evidence,
        "probe_code": probe_code,
    }


def finding_key(finding: dict[str, Any]) -> tuple[Any, str, str]:
    return (finding.get("line"), finding.get("kind"), str(finding.get("referent")).casefold())


def united(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every pass's findings once each, with the passes that found them, most agreed first."""
    merged: dict[tuple, dict[str, Any]] = {}
    for result in results:
        for finding in result["findings"]:
            key = finding_key(finding)
            if key not in merged:
                merged[key] = {**finding, "passes": []}
            if result["pass"] not in merged[key]["passes"]:
                merged[key]["passes"].append(result["pass"])
    out = []
    for finding in merged.values():
        out.append({**finding, "found_in_passes": len(finding["passes"])})
    return sorted(
        out, key=lambda f: (-f["found_in_passes"], f["line"] if f["line"] is not None else 1e9)
    )


def _record(
    usage: list[dict[str, Any]], result: Any, number: int, role: str, claim_id: str | None,
    model: str,
) -> None:
    for call, counts in enumerate(getattr(result, "usage", None) or [], start=1):
        usage.append({
            "pass": number, "role": role, "claim_id": claim_id, "model": model, "call": call,
            **{key: int(counts.get(key, 0)) for key in TOKEN_KEYS},
        })


def _totals(usage: list[dict[str, Any]]) -> dict[str, Any]:
    def summed(rows: list[dict[str, Any]]) -> dict[str, int]:
        totals = Counter({key: 0 for key in TOKEN_KEYS})
        for row in rows:
            for key in TOKEN_KEYS:
                totals[key] += int(row.get(key, 0))
        return {**dict(totals), "calls": len(rows)}

    return {
        "all": summed(usage),
        "by_role": {role: summed([r for r in usage if r["role"] == role]) for role in ROLES},
    }


def _dictionary_from_environment() -> FieldDictionary:
    path = os.environ.get("BEACON_FIELD_DICTIONARY", "").strip()
    return FieldDictionary.load(path) if path else FieldDictionary({})
