"""A running account of what the agent is doing, readable while it is still doing it.

Design lineage: makes designed stage 11 (Feedback) partially real, in the narrow sense that a
person can see the run before it ends.

A run takes minutes. Until this existed, the only way to watch one was to read the process's own
stdout, which means the person watching has to be the person who started it, at a terminal. That
is not who the outputs are for.

The mechanism is deliberately a file rather than a socket or a queue. A run started from a
terminal, from a script, or from the browser all write the same file, and anything that can read
a file can follow along -- including a process that starts *after* the run did, which is what
makes a demo recoverable when the page is opened late.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

PROGRESS_FILE = "progress.jsonl"


@dataclass
class Step:
    """One thing the agent did, as a person watching would describe it."""

    index: int
    seconds: float
    tool: str
    ok: bool
    detail: str

    @property
    def is_speech(self) -> bool:
        """Whether this entry is the agent talking rather than the agent acting."""
        return self.tool == "__said__"

    @property
    def headline(self) -> str:
        """What this step was, in words rather than in tool names."""
        return _HEADLINES.get(self.tool, self.tool.replace("_", " "))


#: Tool names are an implementation detail. This is what each one is *for*, said the way the
#: person watching would say it.
_HEADLINES: dict[str, str] = {
    "resolve_region": "Looking up the county",
    # Added with the definitions mechanism and left without a label until a live run showed the
    # fallback -- `tool.replace("_", " ")` -- putting "readings" and "take reading" on screen
    # beside nine human phrases. A tool added without an entry here leaks its own name.
    "readings": "Checking what a contested word can mean",
    "take_reading": "Settling what a contested word will mean here",
    "list_sources": "Seeing what data exists",
    "describe_source": "Reading what a source contains",
    "fetch": "Downloading data",
    "inspect": "Working out which columns matter",
    "run_code": "Writing and running the analysis",
    "record_choice": "Noting a judgement call",
    "ask_person": "Stopping to ask a question",
    "declare_open_questions": "Working out what needs asking",
}


def writer(out_dir: str | Path) -> Callable[[Any], None]:
    """An ``on_tool_call`` callback that appends each step to the run's progress file.

    Appends rather than rewrites, so a reader tailing the file never sees a truncated document,
    and a run that dies leaves everything it managed to do behind rather than an empty file.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / PROGRESS_FILE
    started = time.monotonic()
    counter = {"n": 0}

    def record(call: Any) -> None:
        counter["n"] += 1
        detail = ""
        payload = getattr(call, "input", None) or {}
        if call.name == "fetch":
            detail = str(payload.get("source", ""))
        elif call.name == "inspect":
            detail = str(payload.get("layer", ""))
        elif call.name == "describe_source":
            detail = str(payload.get("name", ""))
        elif call.name == "run_code":
            detail = f"{len(payload.get('code', ''))} characters of Python"
        elif call.name in {"record_choice", "ask_person"}:
            detail = str(payload.get("question") or payload.get("name", ""))
        elif call.name == "resolve_region":
            detail = str(payload.get("region_text", ""))

        line = {
            "index": counter["n"],
            "seconds": round(time.monotonic() - started, 1),
            "tool": call.name,
            "ok": not getattr(call, "is_error", False),
            "detail": detail[:160],
        }
        with path.open("a") as handle:
            handle.write(json.dumps(line) + "\n")

    return record


def say_writer(out_dir: str | Path) -> Callable[[str], None]:
    """An ``on_say`` callback that records the agent's own words into the same stream.

    Interleaved with the actions rather than kept separately, because the interesting thing is
    the order: what it said, then what it did about it. Two parallel logs would have to be
    stitched back together by whoever reads them.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / PROGRESS_FILE
    started = time.monotonic()
    counter = {"n": 0}

    def record(said: str) -> None:
        counter["n"] += 1
        line = {
            "index": counter["n"],
            "seconds": round(time.monotonic() - started, 1),
            "tool": "__said__",
            "ok": True,
            "detail": said[:1200],
        }
        with path.open("a") as handle:
            handle.write(json.dumps(line) + "\n")

    return record


def read(out_dir: str | Path) -> list[Step]:
    """Every step recorded so far. Safe to call while the run is still writing.

    A half-written final line is skipped rather than raising: the file is being appended to by
    another process, and a reader that crashes on the one incomplete line is a reader that
    crashes exactly when someone is watching.
    """
    path = Path(out_dir) / PROGRESS_FILE
    if not path.exists():
        return []
    steps: list[Step] = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        steps.append(
            Step(
                index=int(row["index"]),
                seconds=float(row["seconds"]),
                tool=str(row["tool"]),
                ok=bool(row["ok"]),
                detail=str(row.get("detail", "")),
            )
        )
    return steps


def follow(out_dir: str | Path, *, poll: float = 1.0) -> Iterator[Step]:
    """Yield steps as they appear. For a terminal watcher; the browser polls instead."""
    seen = 0
    while True:
        steps = read(out_dir)
        for step in steps[seen:]:
            yield step
        seen = len(steps)
        time.sleep(poll)
