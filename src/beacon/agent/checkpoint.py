"""Save the loop's state after every step, so a run that dies can be picked up.

A run holds two kinds of state and only one of them survives a crash. The layers the agent
fetched are files in the workspace and are still there afterwards. Its conversation is not: the
message history, the tool results it read, and the answers a person gave all live in memory, so a
process that stops for any reason -- a spent budget, a lost connection, a person closing the tab
from beacon.agent.runlog import plain

-- takes them with it. Restarting then re-fetches every source and asks the person the same
questions again, which is the expensive half of a run and the half a person notices.

**Written after every step, not at the end.** The end is exactly what a failed run does not
reach. One small write per step is cheap against a model call, and the step that matters is
always the last one completed rather than the one in flight.

**Replaced atomically.** Written to a temporary file in the same directory and renamed over the
target, so a process dying mid-write leaves the previous checkpoint intact rather than a
half-written file that cannot be parsed. A corrupt checkpoint is worse than none: it turns a
resumable run into a confusing one.

**Resuming is opt-in and verified.** The prompt and the model are recorded with the state, and
:func:`load` refuses a checkpoint written for a different question -- resuming one run into
another produces a conversation that reads as though the agent lost track of what it was doing,
which is far harder to diagnose than starting again.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beacon.agent.runlog import plain

#: Name inside the workspace directory. Beside the staged layers on purpose: the layers and the
#: conversation about them are one run's state and are only useful together.
FILENAME = "run-state.json"


@dataclass
class Resumed:
    """What a usable checkpoint restores."""

    messages: list[dict[str, Any]]
    steps: int
    #: Only the count survives. A ToolCallRecord holds whatever a tool returned, which is not
    #: reliably JSON, and the loop does not read the records back -- they are the audit trail.
    #: Reporting the number lets a resumed run say how much of its own history it inherited.
    tool_calls_before: int
    #: The manifest as it stood at the checkpoint, or None for one written without it.
    manifest: dict[str, Any] | None = None


def save(
    directory: str | Path,
    *,
    prompt: str,
    model: str,
    messages: list[dict[str, Any]],
    steps: int,
    tool_calls: int,
    manifest: Any = None,
) -> Path | None:
    """Write the loop's state. Returns the path, or ``None`` if it could not be written.

    Never raises. A checkpoint is an aid to a future run and must not be able to end the
    current one -- a full disk should cost the ability to resume, not the answer.
    """
    target = Path(directory) / FILENAME
    state = {
        "prompt": prompt,
        "model": model,
        "steps": steps,
        "tool_calls": tool_calls,
        "messages": plain(messages),
    }
    if manifest is not None and hasattr(manifest, "to_dict"):
        try:
            state["manifest"] = manifest.to_dict()
        except Exception:  # noqa: BLE001
            pass

    temporary = target.with_suffix(".json.partial")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(state, default=str))
        os.replace(temporary, target)
        return target
    except (OSError, TypeError, ValueError):
        # Clean up the half-written file. Left behind it accumulates one per failed step, and
        # the next reader has to work out which of two files is the real one.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def load(directory: str | Path, *, prompt: str, model: str) -> Resumed | None:
    """Read a checkpoint, or ``None`` when there is nothing safe to resume.

    ``None`` covers every reason equally -- absent, unreadable, or written for a different
    question -- because in all of them the correct behaviour is the same: start cleanly. A
    caller that needs to distinguish them is asking about the filesystem, not about the run.
    """
    path = Path(directory) / FILENAME
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    if state.get("prompt") != prompt or state.get("model") != model:
        return None
    messages = state.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    # A history ending on an assistant turn that asked for tools has no results for them, and
    # sending it back produces a malformed request. Resuming from the last complete exchange is
    # the only safe point, so an incomplete tail is dropped rather than repaired.
    while messages and messages[-1].get("role") != "user":
        messages.pop()
    if not messages:
        return None

    snapshot = state.get("manifest")
    return Resumed(
        messages=messages,
        steps=int(state.get("steps") or 0),
        tool_calls_before=int(state.get("tool_calls") or 0),
        manifest=snapshot if isinstance(snapshot, dict) else None,
    )


def clear(directory: str | Path) -> None:
    """Remove the checkpoint once a run has finished and produced its outputs."""
    try:
        (Path(directory) / FILENAME).unlink(missing_ok=True)
    except OSError:
        pass


def restore_manifest(manifest: Any, snapshot: dict[str, Any]) -> int:
    """Put a checkpoint's fetches, choices and notes back onto a fresh manifest.

    The conversation resumes with every answer a person gave still in it, but the manifest
    is what the gate, the review and the report read, and a resumed process starts with an
    empty one. Without this, a run continued after a stop would grade as if nobody had been
    asked anything and nothing had been fetched. Records already present are left alone, so
    restoring twice, or onto a manifest that has moved on, adds nothing twice.

    Returns how many records were added.
    """
    import dataclasses

    from beacon.manifest import Choice, ChoiceKind, Fetch, Settlement

    added = 0
    fetch_fields = {f.name for f in dataclasses.fields(Fetch)}
    have_fetches = {(f.source, f.url, f.seconds) for f in manifest.fetches}
    for entry in snapshot.get("fetches") or []:
        if not isinstance(entry, dict):
            continue
        kwargs = {k: v for k, v in entry.items() if k in fetch_fields}
        try:
            fetch = Fetch(**kwargs)
        except TypeError:
            continue
        if (fetch.source, fetch.url, fetch.seconds) in have_fetches:
            continue
        manifest.fetches.append(fetch)
        added += 1

    choice_fields = {f.name for f in dataclasses.fields(Choice)}
    have_choices = {(c.stage, c.name) for c in manifest.choices}
    for entry in snapshot.get("choices") or []:
        if not isinstance(entry, dict):
            continue
        kwargs = {k: v for k, v in entry.items() if k in choice_fields}
        try:
            kwargs["kind"] = ChoiceKind(kwargs.get("kind", "technical"))
            kwargs["settled_by"] = Settlement(kwargs.get("settled_by", "default"))
            kwargs["alternatives"] = list(kwargs.get("alternatives") or [])
            choice = Choice(**kwargs)
        except (TypeError, ValueError):
            continue
        if (choice.stage, choice.name) in have_choices:
            continue
        manifest.choices.append(choice)
        added += 1

    have_notes = set(manifest.notes)
    for note in snapshot.get("notes") or []:
        if isinstance(note, str) and note not in have_notes:
            manifest.notes.append(note)
            have_notes.add(note)
            added += 1
    return added
