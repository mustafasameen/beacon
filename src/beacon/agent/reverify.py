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
        if event.get("is_error"):
            continue
        payload, result = event.get("input"), event.get("output")
        if not isinstance(payload, dict) or not isinstance(result, dict):
            continue
        if result.get("ok") is False:
            continue
        code = payload.get("code")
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
           on_progress: Any = None) -> Sweep:
    """Execute the recovered analysis over its recorded alternatives again."""
    from beacon.agent.replay import MAX_CONFIGURATIONS

    with ExecutionSandbox(timeout=timeout, workdir=rebuilt.workspace.directory) as sandbox:
        return run_sweep(
            sandbox=sandbox,
            workspace=rebuilt.workspace,
            code=rebuilt.code,
            choices=rebuilt.choices,
            max_configurations=max_configurations or MAX_CONFIGURATIONS,
            on_progress=on_progress,
        )
