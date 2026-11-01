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


#: What a scripted person says to a question that is not about the priority. Registered, so every
#: run of every case hears the same words and a reader can find them in one place.
NO_PREFERENCE = "I have no preference on that; use your recommendation."


class ScriptedPerson:
    """A person who says one thing, the same way every time, and keeps a log of why.

    The experiment asks whether a stated priority reaches the computation. For that the person
    cannot be a model, a script that picks among the agent's options, or anyone who reacts to how
    a question is put: it sends the case's priority text once, verbatim, and to everything else it
    gives one registered reply. Two rules, applied in order:

    * ``priority``: the first question, or the first statement the harness asks for
      (:meth:`statement`, used when the agent tries to run code before asking anything), gets the
      priority text exactly as it was written.
    * ``no-preference``: every other question gets ``other_reply``.

    **The first question is the question about the priority.** The point is fixed by position, not
    by what the question says, because a test of topic can fail to find one: an agent that asks
    only about the reference population would never be given the priority, and a pair of runs that
    were never told it compare nothing. ``about_priority``, a function of the question, narrows
    the rule to the first question it accepts when a case needs that.

    It is recorded as a person: it carries no ``answered_by`` label, so ``ask_person`` records
    what it picks as a person's choice. It never picks among options: what it says is not one of
    them unless the priority text happens to be, and an answer that is not an option is the agent's
    to bind. ``log`` has one entry per reply, saying which rule gave it.
    """

    def __init__(
        self,
        priority: str,
        *,
        other_reply: str = NO_PREFERENCE,
        about_priority: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        if not isinstance(priority, str) or not priority.strip():
            raise ValueError("a scripted person needs the priority text it is to say")
        self.priority = priority
        self.other_reply = other_reply
        self._about = about_priority
        #: Whether the priority has been said, by an answer or by :meth:`statement`.
        self.delivered = False
        self.log: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> str:
        about = self._about is None or bool(self._about(payload))
        if not self.delivered and about:
            self.delivered = True
            rule, reply = "priority", self.priority
        else:
            rule, reply = "no-preference", self.other_reply
        self.log.append(
            {
                "n": len(self.log) + 1,
                "channel": str(payload.get("tool") or "ask_person"),
                "name": payload.get("name"),
                "question": payload.get("question"),
                "rule": rule,
                "reply": reply,
            }
        )
        return reply

    @property
    def questions(self) -> list[dict[str, Any]]:
        """The log in the shape a batch writes its questions in (see ``scripts/run_batch.py``)."""
        return [
            {"stage": "analysis", "name": e["name"], "question": e["question"],
             "choice": e["reply"], "rule": e["rule"], "channel": e["channel"]}
            for e in self.log
        ]

    def statement(self) -> str:
        """The priority text, said unasked: for a harness that holds the agent's first cell.

        Counts as the priority having been said, so a question the agent asks afterwards gets the
        no-preference reply.
        """
        self.delivered = True
        self.log.append(
            {"n": len(self.log) + 1, "channel": "statement", "name": None, "question": None,
             "rule": "priority", "reply": self.priority}
        )
        return self.priority
