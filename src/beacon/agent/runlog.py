"""A machine-readable record of one run, written for analysis rather than for reading.

:mod:`beacon.agent.transcript` renders a run for a person. This writes the same run for a
program: one JSON object per line, so a directory of runs can be concatenated and swept for
patterns without parsing prose.

The distinction matters because of what a run otherwise leaves behind. A run's tool calls, the
errors they returned and the recoveries the agent attempted exist only in the process's terminal
output, which is gone as soon as it exits. Those are the record a failure analysis reads, and
they are not reconstructible from the ranking, the report or the manifest.

**JSON Lines, not one document.** A run that dies mid-loop still leaves every line before the
failure valid and parseable, which is exactly the run whose record is most worth having. A single
JSON object would be truncated and unreadable in that case.

**Tool output is capped, and says so.** A single tool result can run to tens of thousands of
characters. The cap is generous enough that a traceback survives whole -- tracebacks are the
point -- and every truncation is marked, so a count of failures is never quietly a count of
short failures.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

#: Per-field character cap. Chosen to hold a full Python traceback and a wide frame's column
#: listing, the two things most worth having intact, without letting one pathological result
#: dominate a directory of runs.
MAX_FIELD_CHARS = 20_000


def plain(value: Any) -> Any:
    """Turn SDK response blocks into plain data before anything serialises them.

    ``json.dumps(..., default=str)`` writes a content block as its repr, and the file then looks
    complete while holding text no reader and no API can use. Converting before the fallback
    keeps that impossible rather than invisible. Shared with the checkpoint, which stores the
    same objects for a different purpose and lost them the same way.
    """
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, SimpleNamespace):
        # A scripted stand-in for a block, as the tests' fake clients build them. Written as its
        # repr it looked complete and held nothing a reader could use.
        return {key: plain(item) for key, item in vars(value).items()}
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def _clip(value: Any) -> Any:
    """Return ``value`` JSON-ready, marking it when it had to be shortened."""
    if isinstance(value, str) and len(value) > MAX_FIELD_CHARS:
        return {
            "truncated": True,
            "original_chars": len(value),
            "head": value[: MAX_FIELD_CHARS // 2],
            "tail": value[-MAX_FIELD_CHARS // 2 :],
        }
    if isinstance(value, dict):
        return {str(k): _clip(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return _clip(str(value))


def events_for(run: Any, model: str | None = None) -> list[dict[str, Any]]:
    """Build the event list for one :class:`~beacon.agent.orchestrate.FullRun`.

    Separated from writing so the shape can be tested without a filesystem, and so a caller
    that wants to ship these somewhere other than a file does not have to read one back.
    """
    analyst = run.analyst
    result = analyst.result
    manifest = run.manifest

    events: list[dict[str, Any]] = []

    tool_calls = list(getattr(result, "tool_calls", []) or [])
    failures = [c for c in tool_calls if getattr(c, "is_error", False)]

    events.append(
        {
            "event": "run",
            "run_id": getattr(manifest, "run_id", None),
            #: Which arm of the comparison wrote the run, so a directory of transcripts from
            #: both can be told apart without opening anything else.
            "arm": getattr(run, "arm", "beacon"),
            "prompt": getattr(manifest, "prompt", None),
            "model": model,
            "steps": getattr(result, "steps", None),
            "hit_step_cap": getattr(result, "hit_step_cap", None),
            "refused": getattr(result, "refused", None),
            "refusal_category": getattr(result, "refusal_category", None),
            "stopped": getattr(result, "stopped", None),
            "tool_calls": len(tool_calls),
            "tool_failures": len(failures),
            # Recorded per run because it is the number a sweep over many runs is most likely
            # to group by: which tools fail, and how often, is the harness question.
            "failed_tools": sorted({str(getattr(c, "name", "?")) for c in failures}),
            "result_meta": _clip(dict(getattr(analyst, "result_meta", {}) or {})),
            # Only for a run that answered as of a date; without one the event is as it was.
            **(
                {
                    "as_of": manifest.as_of,
                    "as_of_filters": _clip(list(getattr(manifest, "as_of_filters", []) or [])),
                }
                if getattr(manifest, "as_of", None)
                else {}
            ),
            # Only for a run that was shown an evidence file; without one the event is as it was.
            **(
                {
                    "evidence_path": manifest.evidence_path,
                    "evidence_md5": getattr(manifest, "evidence_md5", None),
                }
                if getattr(manifest, "evidence_path", None)
                else {}
            ),
        }
    )

    for index, call in enumerate(tool_calls):
        events.append(
            {
                "event": "tool_call",
                "index": index,
                "name": getattr(call, "name", None),
                "tool_use_id": getattr(call, "tool_use_id", None),
                "is_error": bool(getattr(call, "is_error", False)),
                "input": _clip(getattr(call, "input", None)),
                "output": _clip(getattr(call, "output", None)),
                **(
                    {"ran": _clip(call.ran)}
                    if getattr(call, "ran", None) is not None
                    else {}
                ),
            }
        )

    for index, message in enumerate(list(getattr(result, "messages", []) or [])):
        events.append(
            {
                "event": "message",
                "index": index,
                "role": (message or {}).get("role") if isinstance(message, dict) else None,
                "content": _clip(plain((message or {}).get("content")))
                if isinstance(message, dict)
                else _clip(plain(message)),
            }
        )

    events.append({"event": "final_text", "text": _clip(getattr(result, "text", ""))})

    # Choices last: they are the smallest section and the one most often read on its own, so a
    # reader tailing the file finds them without scrolling back through the message history.
    for choice in list(getattr(manifest, "choices", []) or []):
        events.append(
            {
                "event": "choice",
                "name": getattr(choice, "name", None),
                "taken": _clip(getattr(choice, "taken", None)),
                "alternatives": _clip(list(getattr(choice, "alternatives", []) or [])),
                "kind": str(getattr(choice, "kind", "")),
                "settled_by": str(getattr(choice, "settled_by", "")),
                # Present only when a person answered in words the run could not bind. A sweep
                # over many runs counting these is counting the times the options were wrong.
                "said": _clip(getattr(choice, "said", "")),
                # Present only on an answer given in a person's own words: how it was bound
                # (``option``, ``new``) or ``pending`` when it never was.
                **({"binding": choice.binding} if getattr(choice, "binding", "") else {}),
                # Present only on a choice the agent tagged with a family of the evidence.
                **(
                    {
                        "evidence_family": choice.evidence_family,
                        "library_alternatives": _clip(getattr(choice, "library_alternatives", None)),
                    }
                    if getattr(choice, "evidence_family", None)
                    else {}
                ),
            }
        )

    # What the run cost, per call and in total. Per call so a reader can see where the
    # context grew; in total on the run event so a sweep over many runs has one number to
    # group by. Absent entirely when the runtime recorded nothing, rather than zeros that
    # would read as a free run.
    usage = list(getattr(result, "usage", []) or [])
    if usage:
        totals: dict[str, int] = {}
        for index, counts in enumerate(usage):
            events.append({"event": "usage", "call": index, **counts})
            for name, value in counts.items():
                totals[name] = totals.get(name, 0) + int(value)
        events[0]["usage_total"] = totals
        events[0]["model_calls"] = len(usage)

    return events


def write_run_log(run: Any, directory: str | Path, model: str | None = None) -> Path:
    """Write ``transcript.jsonl`` into ``directory`` and return its path."""
    path = Path(directory) / "transcript.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for event in events_for(run, model=model):
            handle.write(json.dumps(event, default=str) + "\n")
    return path


#: The live record's name, beside ``transcript.jsonl`` in the run directory.
LIVE_NAME = "transcript_live.jsonl"


class LiveTranscript:
    """The run's transcript, written one event at a time and flushed as each is written.

    ``transcript.jsonl`` is written when a run ends, so a run that is killed -- the batch's time
    limit, the spend limit, a machine going to sleep -- leaves nothing of its conversation, and it
    is that run whose conversation is most worth reading. This is the same record kept as it
    happens: one JSON object per line, a flush after each, so the file holds every turn up to the
    last one finished when the process died. A kill takes the Python buffer with it, which is why
    each line is flushed to the operating system and not left to the buffer.

    **Nothing is clipped.** ``transcript.jsonl`` shortens a string over :data:`MAX_FIELD_CHARS`
    for a reader skimming many runs; this file is the full record, and a tool result that was
    cut there is whole here.

    **Never raises.** A full disk costs the record, not the run: after the first failed write the
    file is left as it is and the rest is dropped.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._handle: Any = None
        self._broken = False

    def write(self, event: dict[str, Any]) -> None:
        if self._broken:
            return
        try:
            if self._handle is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self.path.open("a", encoding="utf-8")
            self._handle.write(json.dumps(plain(event), default=str) + "\n")
            self._handle.flush()
        except (OSError, TypeError, ValueError):
            self._broken = True

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
