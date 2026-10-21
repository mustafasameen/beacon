"""Verify a delivered run: extract its claims, audit them, check the rest, confirm, repeat.

One pass is: copy the run through the allow-list; one model call turns ``report.md`` and
``answer.json`` into claims; the deterministic audit decides every claim it has rules for; each
claim left undecided gets a fresh checker context; and each contradiction is re-run by
deterministic code before it counts. A finding is an audit inconsistency or a confirmed
contradiction. The labels the run gives itself (answer.json's ``what``, and the names of choices
that took a documented column) are audited once, with no model, and an inconsistent one is a
finding with no report line. A contradiction only the model supports is a candidate, reported
for a person to look at and never counted as a finding.

Passes are independent, because the model's part varies from one call to the next: a claim one
pass misses another may extract. The findings of all passes are united, and each says how many
passes found it and which referent each pass gave it, so a finding every pass agrees on reads
differently from one only a single pass raised; single-pass findings are kept. Two passes'
findings are the same finding when they sit on the same report line and are of the same kind.

Spending is bounded. Every model call is priced from the same table the batch runner uses, and
verification stops once ``max_usd`` is reached, with the claims it did not reach marked so; at
most ``max_claims`` claims per pass go to the checker. A call whose response reported no usage
is recorded as unpriced, with a warning, and never counted as free.

Probes run only where the platform can confine their file access to the copy of the run, unless
the caller passes ``unsafe_no_file_isolation``.

Everything is written to ``verification.json``: the united findings and candidates, every pass's
claims with what the audit, the checker and the confirmation said about each, the cost and
tokens of every model call by pass and role, and anything about the run's files that could not
be read.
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
from beacon.pricing import PRICE_OF, call_cost, check_prices, load_prices, run_cost
from beacon.sandbox.network import file_isolation_available
from beacon.verify.audit import audit_claims, audit_labels, needs_checker
from beacon.verify.checker import CALL_BUDGET, check_claim
from beacon.verify.claims import Claim, extract_claims
from beacon.verify.confirm import confirm
from beacon.verify.routing import ROLES, make_client, model_for, route_for
from beacon.verify.run_copy import allowed_files, copy_run

OUTPUT_NAME = "verification.json"

#: The token counts a model call can report.
TOKEN_KEYS = tuple(PRICE_OF)

#: Spending and checking stop here unless the caller sets other limits.
DEFAULT_MAX_USD = 3.0
DEFAULT_MAX_CLAIMS = 40


class _Spend:
    """The verification's running cost against its limit, and the calls that had no usage."""

    def __init__(self, prices: dict[str, dict[str, float]], max_usd: float) -> None:
        self.prices = prices
        self.max_usd = max_usd
        self.spent = 0.0
        self.unpriced = 0
        self.stopped: str | None = None

    def reached(self, model: str, pending: list[dict[str, int]] | None = None) -> bool:
        extra = run_cost(pending or [], self.prices.get(model)) or 0.0
        if self.spent + extra >= self.max_usd:
            self.stopped = self.stopped or f"the spend limit of ${self.max_usd:g} was reached"
        return self.stopped is not None


def verify_run(
    run_dir: str | Path,
    *,
    passes: int = 3,
    model: str | None = None,
    models: dict[str, str] | None = None,
    dictionary: FieldDictionary | None = None,
    client_factory: Callable[[Any], Any] = make_client,
    budget: int = CALL_BUDGET,
    prices: dict[str, dict[str, float]] | None = None,
    max_usd: float = DEFAULT_MAX_USD,
    max_claims: int = DEFAULT_MAX_CLAIMS,
    unsafe_no_file_isolation: bool = False,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Verify ``run_dir`` ``passes`` times and write ``verification.json``.

    ``model`` applies to both roles; ``models`` sets one role's model by name (``claims`` or
    ``checker``). Unset, each role uses ``BEACON_VERIFIER_MODEL``, else the analyst's model.
    Models are named with their route (``anthropic:<id>`` or ``gateway:<id>``).
    ``dictionary`` defaults to the file named by ``BEACON_FIELD_DICTIONARY``, or to an empty
    one, in which case every metric label is left to the checker. ``prices`` defaults to the
    table at ``BEACON_PRICES``; there must be one, with a price for every model used, because
    the spend limit cannot be kept without it.
    """
    if passes < 1:
        raise ValueError("passes must be at least 1")
    run_dir = Path(run_dir).resolve()
    chosen = {role: (models or {}).get(role) or model for role in ROLES}
    roles = {role: model_for(role, run_dir, chosen[role]) for role in ROLES}
    prices = _prices(prices)
    unpriced_models = sorted({spec for spec in roles.values() if spec not in prices})
    if unpriced_models:
        raise ValueError(
            f"no price for {', '.join(unpriced_models)}: verification cannot keep to a spend "
            "limit without one"
        )
    clients = {role: client_factory(route_for(roles[role])) for role in ROLES}
    dictionary = dictionary if dictionary is not None else _dictionary_from_environment()
    probes_allowed = file_isolation_available() or unsafe_no_file_isolation
    spend = _Spend(prices, max_usd)

    usage: list[dict[str, Any]] = []
    warnings: list[str] = []
    results = []
    for number in range(1, passes + 1):
        if spend.reached(roles["claims"]):
            results.append({"pass": number, "skipped": spend.stopped, "claims": [],
                            "findings": [], "candidates": [], "problems": []})
            continue
        results.append(_one_pass(
            number, run_dir, roles, clients, dictionary, budget, usage, warnings, spend,
            max_claims, probes_allowed,
        ))
    with tempfile.TemporaryDirectory(prefix="beacon-verify-") as scratch:
        labels = audit_labels(copy_run(run_dir, Path(scratch) / "run"), dictionary)
    record = {
        "run_dir": str(run_dir),
        "passes": passes,
        "models": roles,
        "budget_per_claim": budget,
        "probes": (
            "confined to the copy"
            if file_isolation_available()
            else "run without file isolation, by request"
            if unsafe_no_file_isolation
            else "not run: this platform cannot confine a probe's files"
        ),
        "files_seen": [str(p) for p in allowed_files(run_dir)],
        "findings": united(results, "findings") + [
            _label_finding(result) for result in labels if result.verdict == "inconsistent"
        ],
        "label_audits": [
            {"claim_id": r.claim_id, "verdict": r.verdict, "reason": r.reason,
             "evidence": r.evidence}
            for r in labels
        ],
        "candidates": united(results, "candidates"),
        "pass_results": results,
        "spend": {
            "max_usd": max_usd,
            "spent_usd": round(spend.spent, 6),
            "unpriced_calls": spend.unpriced,
            "stopped": spend.stopped,
            "max_claims": max_claims,
        },
        "warnings": warnings,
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
    warnings: list[str],
    spend: _Spend,
    max_claims: int,
    probes_allowed: bool,
) -> dict[str, Any]:
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="beacon-verify-") as scratch:
        copy_dir = copy_run(run_dir, Path(scratch) / "run")
        report_path = copy_dir / "report.md"
        report = report_path.read_text() if report_path.exists() else ""
        answer = _answer(copy_dir / "answer.json", problems)

        runtime = _runtime(roles["claims"], clients["claims"], steps=1, spend=spend)
        claims, result = extract_claims(report, answer, runtime)
        _record(usage, warnings, spend, result, number, "claims", None, roles["claims"])

        audited = audit_claims(copy_dir, claims, dictionary)
        entries: list[dict[str, Any]] = []
        findings: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        checked = 0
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
                "not_checked": None,
            }
            entries.append(entry)
            if verdict is not None and verdict.verdict == "inconsistent":
                findings.append(_finding("audit", claim, verdict.reason, verdict.evidence, None))
                continue
            if not needs_checker(claim, verdict):
                continue
            if checked >= max_claims:
                entry["not_checked"] = f"the limit of {max_claims} checked claims per pass"
                continue
            if spend.reached(roles["checker"]):
                entry["not_checked"] = spend.stopped
                continue
            checked += 1
            reason = verdict.reason if verdict is not None else "no rule covers this kind"
            runtime = _runtime(roles["checker"], clients["checker"], steps=budget + 2, spend=spend)
            check, result = check_claim(
                claim, copy_dir, runtime, audit_reason=reason, budget=budget,
                probes_allowed=probes_allowed,
            )
            _record(usage, warnings, spend, result, number, "checker", claim.claim_id,
                    roles["checker"])
            entry["check"] = check.to_dict()
            if check.verdict != "contradicted":
                continue
            confirmation = confirm(check, claim, run_dir, probes_allowed=probes_allowed)
            entry["confirmation"] = confirmation.to_dict()
            evidence = {"quotes": check.evidence, "computed": confirmation.computed,
                        "perturbed": confirmation.perturbed}
            if confirmation.confirmed:
                findings.append(_finding("checker", claim, check.reason, evidence,
                                         check.probe_code))
            else:
                candidate = _finding("checker", claim, check.reason, evidence, check.probe_code)
                candidate["not_confirmed"] = confirmation.reason
                candidates.append(candidate)
    return {"pass": number, "claims": entries, "findings": findings, "candidates": candidates,
            "problems": problems}


def _answer(path: Path, problems: list[str]) -> Any:
    """answer.json as data; one that cannot be read is reported and handed on as its text."""
    if not path.exists():
        problems.append("answer.json was not delivered")
        return {}
    text = path.read_text(errors="replace")
    try:
        return json.loads(text)
    except ValueError as exc:
        problems.append(f"answer.json could not be read as JSON: {exc}")
        return {"unreadable_answer_json": text[:4000]}


def _runtime(model: str, client: Any, *, steps: int, spend: _Spend) -> AgentRuntime:
    """A runtime with nothing carried over: no checkpoint, no manifest, no handed-back steps.

    It stops between calls once this call's usage would carry the verification past its limit.
    """
    runtime: AgentRuntime | None = None

    def over() -> bool:
        return spend.reached(model, list(getattr(runtime, "_usage", None) or []))

    runtime = AgentRuntime(
        model=route_for(model).model, client=client, max_steps=steps, recovery_steps=0,
        should_stop=over,
    )
    return runtime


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


def _label_finding(result: Any) -> dict[str, Any]:
    """An inconsistent label the run gave itself, as a finding: no report line, no pass."""
    evidence = result.evidence
    return {
        "source": "audit",
        "claim_id": result.claim_id,
        "line": None,
        "kind": "metric_label",
        "referent": evidence.get("column") or "answer",
        "text": evidence.get("label") or "",
        "stated_value": None,
        "support": None,
        "reason": result.reason,
        "evidence": evidence,
        "probe_code": None,
        "passes": [],
        "referents": {},
        "found_in_passes": None,
    }


def finding_key(finding: dict[str, Any]) -> tuple[Any, str]:
    return (finding.get("line"), str(finding.get("kind")))


def united(results: list[dict[str, Any]], field: str = "findings") -> list[dict[str, Any]]:
    """Every pass's findings once each, with the passes and referents, most agreed first."""
    merged: dict[tuple, dict[str, Any]] = {}
    for result in results:
        for finding in result.get(field) or []:
            key = finding_key(finding)
            if key not in merged:
                merged[key] = {**finding, "passes": [], "referents": {}}
            entry = merged[key]
            if result["pass"] not in entry["passes"]:
                entry["passes"].append(result["pass"])
            given = entry["referents"].setdefault(str(result["pass"]), [])
            if finding.get("referent") not in given:
                given.append(finding.get("referent"))
    out = [{**f, "found_in_passes": len(f["passes"])} for f in merged.values()]
    return sorted(
        out, key=lambda f: (-f["found_in_passes"], f["line"] if f["line"] is not None else 1e9)
    )


def _record(
    usage: list[dict[str, Any]],
    warnings: list[str],
    spend: _Spend,
    result: Any,
    number: int,
    role: str,
    claim_id: str | None,
    model: str,
) -> None:
    price = spend.prices.get(model)
    for call, counts in enumerate(getattr(result, "usage", None) or [], start=1):
        cost = call_cost(counts, price) if price is not None else None
        unpriced = not any(key in counts for key in TOKEN_KEYS)
        if unpriced:
            spend.unpriced += 1
            warnings.append(
                f"pass {number}, {role} call {call}"
                + (f" on {claim_id}" if claim_id else "")
                + ": the response reported no usage, so its cost is unknown"
            )
        spend.spent += cost or 0.0
        usage.append({
            "pass": number, "role": role, "claim_id": claim_id, "model": model, "call": call,
            **{key: int(counts.get(key, 0)) for key in TOKEN_KEYS},
            "cost_usd": cost, "unpriced": unpriced,
        })


def _totals(usage: list[dict[str, Any]]) -> dict[str, Any]:
    def summed(rows: list[dict[str, Any]]) -> dict[str, Any]:
        totals = Counter({key: 0 for key in TOKEN_KEYS})
        for row in rows:
            for key in TOKEN_KEYS:
                totals[key] += int(row.get(key, 0))
        return {
            **dict(totals),
            "calls": len(rows),
            "unpriced_calls": sum(1 for row in rows if row.get("unpriced")),
            "cost_usd": round(sum(row.get("cost_usd") or 0.0 for row in rows), 6),
        }

    return {
        "all": summed(usage),
        "by_role": {role: summed([r for r in usage if r["role"] == role]) for role in ROLES},
    }


def _prices(prices: dict[str, dict[str, float]] | None) -> dict[str, dict[str, float]]:
    if prices is not None:
        return check_prices(prices)
    path = os.environ.get("BEACON_PRICES", "").strip()
    if not path:
        raise ValueError(
            "verify_run needs a price table: pass prices or set BEACON_PRICES to its file. The "
            "spend limit cannot be kept without one."
        )
    return load_prices(path)


def _dictionary_from_environment() -> FieldDictionary:
    path = os.environ.get("BEACON_FIELD_DICTIONARY", "").strip()
    return FieldDictionary.load(path) if path else FieldDictionary({})
