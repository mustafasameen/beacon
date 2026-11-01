"""Re-run the measurement half of a finished run, without calling a model.

A run has two halves that cost very differently. The agent's half spends tokens: it reads source
handbooks, writes code, debugs it, and asks questions. The measurement half spends only compute:
it re-executes code that already exists, decomposes the variance, measures a floor, and grades
the record. Everything the second half needs is on disk when the first half finishes.

That asymmetry is worth exploiting, because the measurement half is the part still under
development. Changing how an effect is decomposed, adding a metric over the sweep, or fixing what
the critic checks should not cost another agent run, and it does not have to: this rebuilds the
inputs from a run directory and does the second half again.

**Nothing here calls a model.** A rebuilt run is the same analysis under the same recorded
alternatives, so a number it produces is comparable to the original. What it cannot do is show
the agent behaving differently, because the agent does not run.

**The code is taken from the transcript, not regenerated.** The cell that saved the answer is
what the replay varies, and it is recorded verbatim. Asking a model to write it again would give
a slightly different analysis, and then a difference between two measurements would not be
attributable to the thing that changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beacon.agent.failures import read_log
from beacon.agent.replay import Sweep, choices_from, sweep as run_sweep
from beacon.agent.workspace import Workspace
from beacon.errors import BeaconError
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionSandbox

#: The calls whose code can have produced the answer. Kept in step with the analyst's own set:
#: a cell is the analysis when it saves a result, whatever shape that result takes.
from beacon.agent.analyst import ANSWER_CALLS


class CannotRebuild(BeaconError):
    """A run directory is missing something the measurement half needs."""


@dataclass
class Rebuilt:
    """What a finished run directory yields without a model."""

    directory: Path
    prompt: str
    code: str
    choices: list[Choice]
    manifest: Manifest
    workspace: Workspace


def _manifest_path(directory: Path) -> Path:
    candidates = sorted(directory.glob("manifest-*.json")) + sorted(directory.glob("manifest.json"))
    if not candidates:
        raise CannotRebuild(
            f"{directory} holds no manifest, so the choices and their alternatives are unknown. "
            f"A run writes one when it finishes; a run that died before then cannot be rebuilt."
        )
    return candidates[-1]


def _answer_code(events: list[dict[str, Any]]) -> str:
    """The last executed cell that saved an answer.

    The last rather than the first: an analysis often saves a draft and then refines it, and the
    cell standing at the end is the one whose result was delivered.
    """
    found = ""
    for event in events:
        if event.get("event") != "tool_call" or event.get("name") != "run_code":
            continue
        payload, result = event.get("input"), event.get("output")
        if event.get("is_error"):
            # A gate that refused the cell after it ran keeps the run's result under "ran":
            # that cell executed and its answer was delivered, so it is the one to rebuild.
            result = event.get("ran")
            if not isinstance(result, dict):
                continue
        if not isinstance(payload, dict) or not isinstance(result, dict):
            continue
        if result.get("ok") is False:
            continue
        # The source that actually ran when the repair loop rewrote the cell, and the agent's
        # own argument otherwise. The argument alone replays code the run itself did not
        # execute: three finished runs rebuilt from it failed every configuration.
        code = result.get("source") or payload.get("code")
        if isinstance(code, dict):  # a shortened field keeps head and tail, and loses the middle
            raise CannotRebuild(
                "the transcript stored a shortened copy of the analysis code, so it cannot be "
                "re-executed. Rebuilding needs a run whose code fitted inside the field cap."
            )
        if isinstance(code, str) and any(call in code for call in ANSWER_CALLS):
            found = code
    return found


def _choices_from_manifest(raw: dict[str, Any]) -> list[Choice]:
    rebuilt = []
    for entry in raw.get("choices", []) or []:
        rebuilt.append(
            Choice(
                name=entry.get("name", ""),
                taken=entry.get("taken"),
                alternatives=list(entry.get("alternatives", []) or []),
                kind=ChoiceKind(entry.get("kind", "technical")),
                rationale=entry.get("rationale", ""),
                stage=entry.get("stage", ""),
                settled_by=Settlement(entry.get("settled_by", "default")),
                answered_by=str(entry.get("answered_by") or ""),
                said=str(entry.get("said") or ""),
                binding=str(entry.get("binding") or ""),
                evidence_family=entry.get("evidence_family"),
                library_alternatives=entry.get("library_alternatives"),
            )
        )
    return rebuilt


def rebuild(directory: str | Path) -> Rebuilt:
    """Recover everything the measurement half needs from a finished run directory."""
    directory = Path(directory)
    if not directory.is_dir():
        raise CannotRebuild(f"{directory} is not a directory.")

    transcript = directory / "transcript.jsonl"
    if not transcript.exists():
        raise CannotRebuild(
            f"{directory} holds no transcript.jsonl, so the analysis code is unknown. Runs "
            f"written before the transcript was persisted cannot be rebuilt."
        )

    workspace_dir = directory / "workspace"
    if not workspace_dir.is_dir():
        raise CannotRebuild(
            f"{directory} holds no workspace/, so the layers the analysis read are gone. The "
            f"replay needs the same data the run used, not a fresh fetch of it."
        )

    raw = json.loads(_manifest_path(directory).read_text())
    events = read_log(transcript)
    code = _answer_code(events)
    if not code:
        raise CannotRebuild(
            f"no executed cell in {transcript.name} saved an answer, so there is nothing to "
            f"replay. A run that produced no result has no measurement half to redo."
        )

    manifest = Manifest(run_id=raw.get("run_id", directory.name), prompt=raw.get("prompt", ""))
    for choice in _choices_from_manifest(raw):
        manifest.record_choice(choice)

    # The notes carry the county the run resolved, and the noise floor is measured for that
    # county. Rebuilding the choices alone leaves the floor unmeasurable, so a rebuilt pass would
    # route every effect against zero while the original had a real threshold.
    for note in raw.get("notes", []) or []:
        manifest.note(str(note))

    return Rebuilt(
        directory=directory,
        prompt=manifest.prompt,
        code=code,
        choices=choices_from(manifest),
        manifest=manifest,
        workspace=Workspace(workspace_dir),
    )


def replay(rebuilt: Rebuilt, *, max_configurations: int | None = None, timeout: int = 300,
           on_progress: Any = None, confine_files: bool = False) -> Sweep:
    """Execute the recovered analysis over its recorded alternatives again.

    ``confine_files`` keeps the replayed code to the rebuilt run's own workspace (read and
    write) and to the interpreter and beacon's source (read only); see
    :class:`~beacon.sandbox.ExecutionSandbox`. ``beacon reverify`` leaves it off, as it always was.
    """
    from beacon.agent.replay import MAX_CONFIGURATIONS

    with ExecutionSandbox(
        timeout=timeout, workdir=rebuilt.workspace.directory, confine_files=confine_files
    ) as sandbox:
        return run_sweep(
            sandbox=sandbox,
            workspace=rebuilt.workspace,
            code=rebuilt.code,
            choices=rebuilt.choices,
            max_configurations=max_configurations or MAX_CONFIGURATIONS,
            on_progress=on_progress,
        )


def write_review(rebuilt: Rebuilt, sweep: Sweep, verified: Any, *, k: int) -> dict[str, Path]:
    """Re-render a finished run's review from its own files and the replayed measurement.

    ``review.json``, ``review.md`` and the report's review section are what the checks say
    about the run's records. When a check changes, this says what the current checks say
    about a run that already happened, from the same files and without a model call. The
    rest of the report is left as the run wrote it.
    """
    import pandas as pd

    from beacon.agent.orchestrate import _region_fips, state_from_workspace
    from beacon.agent.verify import inert_choices
    from beacon.check import review as review_mod

    directory = rebuilt.directory
    ranking = None
    ranking_path = directory / "ranking.csv"
    if ranking_path.exists():
        ranking = pd.read_csv(ranking_path, dtype={"unit": str})
    meta: dict[str, Any] = {}
    for candidate in (directory / "answer.json", directory / "workspace" / "result_meta.json"):
        if candidate.exists():
            meta = json.loads(candidate.read_text())
            break
    unit_column = meta.get("unit_column") or "unit"
    top: list[str] = []
    if ranking is not None and unit_column in ranking.columns:
        top = [str(u) for u in ranking[unit_column].head(k)]
    layers = dict(rebuilt.workspace.layers)
    state = state_from_workspace(
        rebuilt.workspace, ranking, region_fips=_region_fips(rebuilt.manifest)
    )
    assessment = review_mod.run(
        rebuilt.manifest,
        state=state,
        sensitivity=verified.sensitivity,
        ranking=ranking,
        result_meta=meta,
        layers=layers,
        top_k=top,
        extra_findings=inert_choices(sweep, rebuilt.manifest, rebuilt.code, k),
        analysis_code=rebuilt.code,
    )
    written: dict[str, Path] = {}
    review_json = directory / "review.json"
    review_json.write_text(json.dumps(assessment.to_dict(), indent=2, default=str))
    written["review"] = review_json
    markdown = assessment.to_markdown()
    review_md = directory / "review.md"
    review_md.write_text(markdown)
    written["review_md"] = review_md
    report_path = directory / "report.md"
    if report_path.exists():
        head, marker, _ = report_path.read_text().partition("\n## Reliability review")
        if marker:
            report_path.write_text(head.rstrip("\n") + "\n\n" + markdown.lstrip("\n"))
            written["report"] = report_path
    return written
