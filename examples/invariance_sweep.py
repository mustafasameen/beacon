"""Does the same agent, with no hazard-specific and no place-specific code, answer both?

This is the generalisability claim as an experiment rather than an assertion. One loop, one tool
belt, one system prompt. Each cell of the matrix is a hazard crossed with a county, and the only
thing that differs between cells is the sentence the agent is asked.

Deliberately runs the analyst loop alone. Whether the agent can select data for a hazard nobody
wrote a branch for, find the columns that carry it, and reduce them to a ranking is the question;
the sensitivity sweep that grades the result is orthogonal to it and costs a hundred times as
much. A cell counts as a success only if a ranking came back, so "it ran without raising" is not
mistaken for "it produced an answer".

    python examples/invariance_sweep.py --hazards flood,wildfire --counties "Harris County, TX"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from beacon.agent.analyst import AnalysisFailed, run_analyst
from beacon.agent.runtime import AgentRuntime
from beacon.agent.workspace import Workspace
from beacon.manifest import Manifest
from beacon.sandbox import ExecutionSandbox

PROMPT = (
    "Prioritise census tracts in {county} for {hazard} mitigation investment, balancing "
    "expected economic loss against social vulnerability."
)

#: Pulled out of the agent's own analysis code afterwards. Which columns it bound is the
#: evidence that a cell was actually about its hazard rather than quietly about flood: a
#: wildfire run whose code reads IFLD_EALT produced a ranking and answered the wrong question.
_NRI_HAZARD_COLUMN = re.compile(r"\b([A-Z]{4})_(?:EALT|EALB|EALP|EALA|RISKS|EALS)\b")


@dataclass
class Cell:
    """One hazard crossed with one county."""

    hazard: str
    county: str
    ok: bool
    seconds: float
    #: True when the cell never got to exercise the system: no credit, no network, a rate limit.
    #: Kept apart from ``ok`` because counting an unrun cell as a failure would make the matrix
    #: assert something false about the agent. A run that was never attempted has produced no
    #: evidence either way, and a summary that says "9 of 15" when six were never tried is
    #: reporting a billing state as a capability.
    not_attempted: bool = False
    steps: int = 0
    units_ranked: int = 0
    sources_fetched: list[str] = field(default_factory=list)
    hazard_columns_bound: list[str] = field(default_factory=list)
    choices_recorded: int = 0
    #: What the agent decided the request meant, when it did not bind its hazard's own columns.
    #: A cell can be right to bind nothing: Los Angeles County has no hurricane risk, and an
    #: agent that says so and records the substitution is behaving better than one that returns
    #: a confident ranking anyway. Without this the matrix cannot tell that apart from an agent
    #: that quietly answered a different question, which is the failure the whole check exists
    #: to catch.
    interpretation: str = ""
    error: str = ""


def run_cell(hazard: str, county: str, *, model: str, out_dir: Path) -> Cell:
    """Run one cell and report what it did, whether or not it worked."""
    prompt = PROMPT.format(county=county, hazard=hazard)
    workdir = out_dir / f"{hazard}__{county.replace(', ', '_').replace(' ', '')}"
    workdir.mkdir(parents=True, exist_ok=True)

    manifest = Manifest(run_id=f"inv-{hazard}", prompt=prompt)
    workspace = Workspace(workdir)
    runtime = AgentRuntime(model=model, max_steps=40)

    started = time.monotonic()
    try:
        with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
            run = run_analyst(
                prompt=prompt,
                runtime=runtime,
                manifest=manifest,
                workspace=workspace,
                sandbox=sandbox,
            )
    except (AnalysisFailed, Exception) as exc:  # noqa: BLE001 -- a failed cell is a result
        message = f"{type(exc).__name__}: {exc}"
        return Cell(
            hazard=hazard,
            county=county,
            ok=False,
            seconds=time.monotonic() - started,
            error=message[:300],
            not_attempted=_is_environmental(message),
        )

    code = ""
    for record in run.result.tool_calls:
        if record.name == "run_code" and not record.is_error:
            code = record.input.get("code") or code

    # Persist the evidence, not just the verdict. A cell that produced a ranking without
    # binding a hazard-specific column is the interesting case, and it cannot be explained
    # from a success flag and a count: the answer is in what the agent chose and why, which
    # is exactly what a summary throws away.
    (workdir / "analysis.py").write_text(code)
    (workdir / "choices_recorded.json").write_text(
        json.dumps(
            [
                {
                    "name": c.name,
                    "taken": str(c.taken),
                    "alternatives": [str(a) for a in c.alternatives],
                    "kind": str(c.kind.value),
                    "rationale": c.rationale,
                }
                for c in manifest.choices
            ],
            indent=2,
        )
    )
    (workdir / "agent_summary.txt").write_text(run.result.text)

    interpretation = ""
    for choice in manifest.choices:
        if "interpret" in choice.name or "hazard" in choice.name:
            interpretation = f"{choice.name}={choice.taken}"
            break

    return Cell(
        hazard=hazard,
        county=county,
        ok=True,
        interpretation=interpretation,
        seconds=time.monotonic() - started,
        steps=run.steps,
        units_ranked=len(run.ranking),
        sources_fetched=sorted({str(f.source) for f in manifest.fetches if f.ok}),
        hazard_columns_bound=sorted(set(_NRI_HAZARD_COLUMN.findall(code))),
        choices_recorded=len(manifest.choices),
    )


#: Failures that say nothing about the agent: the run never reached it. Matched on the message
#: because the SDK reports all of these as the same exception type, so the type alone cannot
#: separate "the agent could not do this" from "the request never left the building".
_ENVIRONMENTAL = (
    "credit balance is too low",
    "rate_limit",
    "overloaded_error",
    "Connection error",
    "Temporary failure in name resolution",
)


def _is_environmental(message: str) -> bool:
    return any(marker.lower() in message.lower() for marker in _ENVIRONMENTAL)


def render(cells: list[Cell]) -> str:
    """The matrix, and the one column that says whether each cell answered its own question."""
    lines = [
        f"{'hazard':<12} {'county':<24} {'ok':<4} {'units':>6} {'steps':>6} "
        f"{'secs':>6}  NRI prefixes bound",
        "-" * 96,
    ]
    for cell in cells:
        bound = ",".join(cell.hazard_columns_bound) or (cell.interpretation or "-")
        mark = "yes" if cell.ok else ("--" if cell.not_attempted else "NO")
        lines.append(
            f"{cell.hazard:<12} {cell.county:<24} {mark:<4} {cell.units_ranked:>6} "
            f"{cell.steps:>6} {cell.seconds:>6.0f}  {bound}"
        )
        if not cell.ok:
            lines.append(f"{'':>12} {'':<24} {cell.error}")
    ok = sum(1 for c in cells if c.ok)
    unrun = sum(1 for c in cells if c.not_attempted)
    attempted = len(cells) - unrun
    lines.append("-" * 96)
    lines.append(f"{ok} of {attempted} attempted cell(s) produced a ranking")
    if unrun:
        lines.append(
            f"{unrun} cell(s) never ran (marked --): the environment stopped them before the "
            "agent was reached, so they are not evidence either way."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hazards", default="flood,wildfire")
    parser.add_argument("--counties", default="Harris County, TX")
    parser.add_argument("--model", default="claude-sonnet-5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    hazards = [h.strip() for h in args.hazards.split(",") if h.strip()]
    counties = [c.strip() for c in args.counties.split(";") if c.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    cells: list[Cell] = []
    for hazard in hazards:
        for county in counties:
            print(f"--- {hazard} x {county} ---", flush=True)
            cell = run_cell(hazard, county, model=args.model, out_dir=args.out)
            cells.append(cell)
            print(
                f"    {'ok' if cell.ok else 'FAILED'} in {cell.seconds:.0f}s"
                f"{'' if cell.ok else ': ' + cell.error}",
                flush=True,
            )
            (args.out / "cells.json").write_text(
                json.dumps([asdict(c) for c in cells], indent=2)
            )

    print()
    print(render(cells))
    (args.out / "matrix.txt").write_text(render(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
