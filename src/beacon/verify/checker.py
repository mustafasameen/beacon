"""One claim the audit could not settle, checked by a model with five read-only tool calls.

Each claim gets a runtime of its own, so nothing one check saw or concluded reaches the next.
The three tools work on the verifier's copy of the run and change nothing in it: ``list_files``
and ``read_file`` only read, and ``probe`` runs in :mod:`beacon.sandbox` on a fresh copy of the
copy, with no network and its file access confined to that copy, so a probe that writes leaves
no trace for the next call and a probe cannot read anything the copy does not hold. Where the
platform cannot confine a probe's files, probes are not run at all unless the caller has said
explicitly that running them unconfined is acceptable.

The budget is enforced by the tools, not asked for: a sixth call, in whatever turn it comes, is
refused with a message to give the verdict now. A check that ends without a readable verdict is
``cannot_tell``.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from beacon.agent.tools import ToolError, ToolSpec
from beacon.sandbox import ExecutionSandbox
from beacon.verify.claims import Claim
from beacon.verify.parsing import parse_object
from beacon.verify.prompts import CHECK_SYSTEM, CHECK_USER, LIST_FILES, PROBE, READ_FILE

CALL_BUDGET = 5
VERDICTS = ("supported", "contradicted", "cannot_tell")

#: How much of a file or a probe's output one call returns.
MAX_LINES = 400
MAX_CHARS = 12_000
PROBE_TIMEOUT = 60.0


@dataclass
class Check:
    claim_id: str
    verdict: str
    reason: str
    #: Each item quotes a file and line, or "probe" with no line for a probe's printed output.
    evidence: list[dict[str, Any]] = field(default_factory=list)
    #: The probe the verdict relies on, exactly as the model gave it.
    probe_code: str | None = None
    tool_calls: int = 0
    #: Every probe that ran during the check, with what it printed.
    probes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_claim(
    claim: Claim,
    copy_dir: Path,
    runtime: Any,
    *,
    audit_reason: str,
    budget: int = CALL_BUDGET,
    probes_allowed: bool = True,
) -> tuple[Check, Any]:
    """Check one claim in a fresh context. Returns the verdict and the runtime's result."""
    calls = {"used": 0}
    probes: list[dict[str, Any]] = []
    tools = [
        _budgeted(tool, calls, budget)
        for tool in (
            _list_files(copy_dir), _read_file(copy_dir), _probe(copy_dir, probes, probes_allowed)
        )
    ]
    shown = {
        "text": claim.text,
        "report_line": claim.line,
        "kind": claim.kind,
        "referent": claim.referent,
        "stated_value": claim.stated_value,
        "support": claim.support,
    }
    prompt = CHECK_USER.format(claim=_as_json(shown), audit_reason=audit_reason)
    result = runtime.run(CHECK_SYSTEM, prompt, tools)

    parsed = parse_object(getattr(result, "text", "") or "")
    if parsed is None:
        check = Check(claim.claim_id, "cannot_tell", "the check ended without a verdict")
    else:
        verdict = str(parsed.get("verdict") or "").strip()
        code = parsed.get("probe_code")
        check = Check(
            claim_id=claim.claim_id,
            verdict=verdict if verdict in VERDICTS else "cannot_tell",
            reason=str(parsed.get("reason") or ""),
            evidence=[e for e in parsed.get("evidence") or [] if isinstance(e, dict)],
            probe_code=code if isinstance(code, str) and code.strip() else None,
        )
    check.tool_calls = calls["used"]
    check.probes = probes
    return check, result


def _budgeted(tool: ToolSpec, calls: dict[str, int], budget: int) -> ToolSpec:
    def handler(tool_input: dict[str, Any]) -> Any:
        if calls["used"] >= budget:
            raise ToolError(
                f"the {budget}-call budget for this claim is spent. Give your verdict now, as "
                "the JSON object described, using what you have already seen."
            )
        calls["used"] += 1
        return tool.handler(tool_input)

    return ToolSpec(
        name=tool.name, description=tool.description, input_schema=tool.input_schema,
        handler=handler,
    )


def _list_files(copy_dir: Path) -> ToolSpec:
    def handler(_tool_input: dict[str, Any]) -> dict[str, Any]:
        files = sorted(p for p in copy_dir.rglob("*") if p.is_file())
        return {"files": [{"path": str(p.relative_to(copy_dir)), "bytes": p.stat().st_size}
                          for p in files]}

    return ToolSpec(
        name="list_files", description=LIST_FILES,
        input_schema={"type": "object", "properties": {}}, handler=handler,
    )


def _read_file(copy_dir: Path) -> ToolSpec:
    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        path = _inside(copy_dir, tool_input.get("path"))
        lines = path.read_text(errors="replace").splitlines()
        start = max(1, int(tool_input.get("start") or 1))
        end = min(len(lines), int(tool_input.get("end") or start + MAX_LINES - 1))
        shown, size = [], 0
        for number in range(start, end + 1):
            row = f"{number}: {lines[number - 1]}"
            size += len(row) + 1
            if size > MAX_CHARS:
                break
            shown.append(row)
        last = start + len(shown) - 1
        return {
            "path": str(path.relative_to(copy_dir)),
            "lines": "\n".join(shown),
            "shown": [start, last],
            "total_lines": len(lines),
        }

    return ToolSpec(
        name="read_file",
        description=READ_FILE,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
            },
            "required": ["path"],
        },
        handler=handler,
    )


def _probe(copy_dir: Path, probes: list[dict[str, Any]], allowed: bool = True) -> ToolSpec:
    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        if not allowed:
            raise ToolError(
                "probes are not run here: this platform cannot keep a probe's file access to "
                "the copy of the run. Decide from list_files and read_file."
            )
        code = tool_input.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ToolError("probe needs 'code', a short Python script that prints its findings.")
        outcome = run_probe(code, copy_dir)
        probes.append({"code": code, **outcome})
        return outcome

    return ToolSpec(
        name="probe",
        description=PROBE,
        input_schema={
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
        handler=handler,
    )


def run_probe(code: str, source_dir: Path, *, timeout: float = PROBE_TIMEOUT) -> dict[str, Any]:
    """Run ``code`` on a fresh copy of ``source_dir`` in the sandbox, with no network."""
    with tempfile.TemporaryDirectory(prefix="beacon-probe-") as scratch:
        workdir = Path(scratch) / "run"
        shutil.copytree(source_dir, workdir)
        with ExecutionSandbox(timeout=timeout, workdir=workdir, confine_files=True) as sandbox:
            result = sandbox.run(code)
    return {
        "ok": result.ok,
        "stdout": result.stdout[-MAX_CHARS:],
        "stderr": result.stderr[-2000:],
        "timed_out": result.timed_out,
    }


def _inside(copy_dir: Path, raw: Any) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("read_file needs 'path', relative to the run directory.")
    root = copy_dir.resolve()
    path = (root / raw).resolve()
    if path != root and root not in path.parents:
        raise ToolError(f"{raw!r} is outside the copy of the run.")
    if not path.is_file():
        raise ToolError(f"{raw!r} is not a file in the copy; list_files shows what is there.")
    return path


def _as_json(value: Any) -> str:
    import json

    return json.dumps(value, indent=2, default=str)
