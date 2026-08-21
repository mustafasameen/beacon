"""A question the agent asks mid-run, and the answer it waits for, passed through files.

Design lineage: the transport for checkpoints 1 and 2 (`ask_person`), which arrive before
anything has been measured and therefore cannot be routed by the gate.

The agent runs in one process and the person is somewhere else -- another terminal, a browser,
sometimes another machine. A callback cannot reach them. So a question is written where it can
be found and the run waits for a reply to appear beside it.

Waiting is deliberate. The alternative is to let the run continue on the agent's own preference
and treat a later answer as a correction, but by then the analysis has been built on the
assumption, and a person answering a question that has already been acted on is being consulted
rather than asked. A run that nobody answers times out and says so, which is the honest outcome.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

QUESTION_FILE = "question.json"
ANSWER_FILE = "answer.json"


def file_answerer(
    directory: str | Path, *, timeout: float = 600.0, poll: float = 1.0
) -> Callable[[dict[str, Any]], Any]:
    """Ask by writing a file, and wait for an answer to appear beside it.

    Returns ``None`` on timeout rather than raising: ``ask_person`` treats that as nobody being
    reachable, records the agent's own recommendation, and says plainly in the run that nobody
    was asked. A timeout is a fact about the run, not a crash.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)

    def ask(payload: dict[str, Any]) -> Any:
        question = root / QUESTION_FILE
        answer = root / ANSWER_FILE
        if answer.exists():
            answer.unlink()
        question.write_text(json.dumps(payload, indent=2, default=str))

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if answer.exists():
                try:
                    given = json.loads(answer.read_text())
                except json.JSONDecodeError:
                    time.sleep(poll)
                    continue
                answer.unlink(missing_ok=True)
                question.unlink(missing_ok=True)
                return given.get("answer")
            time.sleep(poll)

        question.unlink(missing_ok=True)
        return None

    return ask


def pending_question(directory: str | Path) -> dict[str, Any] | None:
    """The question a run is currently waiting on, or None."""
    path = Path(directory) / QUESTION_FILE
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text()))
    except json.JSONDecodeError:
        return None


def answer(directory: str | Path, chosen: Any) -> None:
    """Reply to whatever the run is waiting on."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / ANSWER_FILE).write_text(json.dumps({"answer": chosen}, default=str))
