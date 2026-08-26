"""Read run transcripts back and say where runs go wrong.

Every run writes ``transcript.jsonl``: one JSON object per line, covering the prompt, every tool
call with its arguments and result, the message history, and the choices the analysis recorded.
Writing it is only half the point. A single failed call is visible in the terminal while the run
happens; what is not visible is that the same call has failed in six runs out of ten, always with
the same argument, always at the same stage. That pattern only exists across files.

This module is the reader. Given a directory of runs it reports which tools fail, what the
failures look like once the varying parts are stripped, and which runs never reached an answer --
the evidence a discussion of failure cases has to rest on, rather than recollection of what
seemed to go wrong.

**A failure's identity comes from :mod:`beacon.agent.recall`.** The agent uses ``shape_of`` during
a run to notice it has hit the same wall twice; this module uses the same function afterwards to
count how often that wall is hit across runs. One definition, so a failure the agent treated as a
repeat is the same failure the corpus counts as a repeat.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from beacon.agent.recall import shape_of

#: How much of a failure message to show in a report line. Full text stays in the transcript;
#: a summary that prints a traceback per row cannot be read.
EXCERPT_CHARS = 160


def read_log(path: str | Path) -> list[dict[str, Any]]:
    """Parse one ``transcript.jsonl``.

    A malformed line is skipped rather than fatal. These files are written during runs that
    sometimes die mid-write, and a truncated last line is the normal way that shows up -- losing
    the whole transcript because of it would discard exactly the run most worth reading.
    """
    events: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


def _text_of(output: Any) -> str:
    """The error message inside a tool result, whatever shape the writer clipped it to."""
    if isinstance(output, dict):
        # A clipped field keeps its head and tail; the head is where an error message starts.
        if "head" in output:
            return str(output.get("head", ""))
        return json.dumps(output, sort_keys=True)
    return str(output if output is not None else "")


@dataclass
class Failure:
    """One tool call that came back an error."""

    run: str
    tool: str
    index: int
    message: str

    @property
    def shape(self) -> str:
        return shape_of(self.tool, self.message)

    @property
    def excerpt(self) -> str:
        flat = " ".join(self.message.split())
        return flat[:EXCERPT_CHARS] + ("..." if len(flat) > EXCERPT_CHARS else "")


def failures_in(events: Iterable[dict[str, Any]], run: str = "") -> list[Failure]:
    """Every errored tool call in one transcript, in the order they happened."""
    found = []
    for event in events:
        if event.get("event") != "tool_call" or not event.get("is_error"):
            continue
        found.append(
            Failure(
                run=run,
                tool=str(event.get("name") or "unknown"),
                index=int(event.get("index") or 0),
                message=_text_of(event.get("output")),
            )
        )
    return found


#: What a replayed run records as its model. Written by the offline replay harness, which sends
#: no request to any model at all.
REPLAYED = "replayed"


@dataclass
class RunSummary:
    """What one transcript says about its own run."""

    run: str
    prompt: str = ""
    model: str = ""
    calls: int = 0
    failures: list[Failure] = field(default_factory=list)
    answered: bool = False

    @property
    def failure_rate(self) -> float:
        return len(self.failures) / self.calls if self.calls else 0.0

    @property
    def is_replay(self) -> bool:
        """Whether this transcript is a re-execution of another run's recorded calls.

        A replay feeds a recording's tool calls back through the loop with no model involved, so
        it reproduces that run's failures by construction. It is a check on the harness and it is
        not an independent observation of the agent, which is the only thing the across-runs
        count is asking about.
        """
        return self.model == REPLAYED


def summarise_run(path: str | Path) -> RunSummary:
    """Read one transcript and report what happened in it."""
    path = Path(path)
    run = path.parent.name or path.stem
    events = read_log(path)

    header = next((e for e in events if e.get("event") == "run"), {})
    calls = [e for e in events if e.get("event") == "tool_call"]
    final = next((e for e in events if e.get("event") == "final_text"), {})

    # An answer was reached if the run saved one. The final text is the agent's own account of
    # what it did and is present whether or not anything was produced, so it cannot stand in.
    answered = any(
        (c.get("name") in {"run_code"}) and not c.get("is_error") for c in calls
    ) and bool(str(final.get("text") or "").strip())

    return RunSummary(
        run=run,
        prompt=str(header.get("prompt") or ""),
        model=str(header.get("model") or ""),
        calls=len(calls),
        failures=failures_in(events, run=run),
        answered=answered,
    )


def find_logs(root: str | Path) -> Iterator[Path]:
    """Every transcript under a directory, including the directory's own."""
    root = Path(root)
    if root.is_file():
        yield root
        return
    yield from sorted(root.rglob("transcript.jsonl"))


@dataclass
class Corpus:
    """Many runs read together, which is the only level the patterns exist at."""

    runs: list[RunSummary] = field(default_factory=list)

    @property
    def failures(self) -> list[Failure]:
        return [f for run in self.runs for f in run.failures]

    @property
    def by_tool(self) -> Counter[str]:
        return Counter(f.tool for f in self.failures)

    @property
    def by_shape(self) -> Counter[str]:
        """Distinct failures, counted across runs. This is the column that ranks the work."""
        return Counter(f.shape for f in self.failures)

    def example_of(self, shape: str) -> Failure | None:
        return next((f for f in self.failures if f.shape == shape), None)

    @property
    def independent(self) -> list[RunSummary]:
        """The runs an agent actually drove. Replays are excluded; see :attr:`RunSummary.is_replay`."""
        return [run for run in self.runs if not run.is_replay]

    @property
    def replays(self) -> list[RunSummary]:
        return [run for run in self.runs if run.is_replay]

    @property
    def across_runs(self) -> dict[str, int]:
        """How many *separate runs* each failure shape appears in.

        A shape hit twenty times inside one run is one run's bad afternoon. A shape hit once in
        each of eight runs is a defect in the system, and the second is what to fix first.

        **Counted over independent runs only.** A replay re-executes one run's own recorded calls,
        so every failure it reproduces is the same observation twice. Counting it doubled the
        evidence for exactly the shapes this column is meant to rank, which is the one number
        anyone would act on.
        """
        seen: dict[str, set[str]] = {}
        for run in self.independent:
            for f in run.failures:
                seen.setdefault(f.shape, set()).add(f.run)
        return {shape: len(runs) for shape, runs in seen.items()}


def read_corpus(root: str | Path) -> Corpus:
    """Read every transcript under ``root``."""
    return Corpus(runs=[summarise_run(p) for p in find_logs(root)])


def report(corpus: Corpus, limit: int = 10) -> str:
    """A plain-text summary of what fails, ordered by how many runs it touches."""
    if not corpus.runs:
        return "No transcripts found."

    answered = sum(1 for r in corpus.runs if r.answered)
    calls = sum(r.calls for r in corpus.runs)
    lines = [
        f"{len(corpus.runs)} run(s), {calls} tool call(s), "
        f"{len(corpus.failures)} failed ({len(corpus.failures) / calls:.0%})."
        if calls
        else f"{len(corpus.runs)} run(s), no tool calls recorded.",
        f"{answered} of {len(corpus.runs)} reached an answer.",
    ]
    if corpus.replays:
        # Said rather than left implicit: a reader comparing "3 runs" against the ranking below
        # would otherwise wonder why nothing appears in three.
        lines.append(
            f"{len(corpus.independent)} of those were driven by an agent; "
            f"{len(corpus.replays)} replayed a recording and count for nothing in the "
            f"ranking below ({', '.join(r.run for r in corpus.replays)})."
        )

    if corpus.failures:
        lines.append("")
        lines.append("By tool:")
        for tool, count in corpus.by_tool.most_common():
            lines.append(f"  {count:>4}  {tool}")

        spread = corpus.across_runs
        ranked = sorted(
            corpus.by_shape.items(), key=lambda kv: (-spread.get(kv[0], 0), -kv[1])
        )[:limit]
        lines.append("")
        lines.append("Distinct failures, by how many runs they appear in:")
        for shape, count in ranked:
            example = corpus.example_of(shape)
            lines.append(
                f"  {spread.get(shape, 0):>3} run(s), {count:>3} time(s)  "
                f"{example.tool if example else '?'}: {example.excerpt if example else ''}"
            )

    unanswered = [r for r in corpus.runs if not r.answered]
    if unanswered:
        lines.append("")
        lines.append("Runs that reached no answer:")
        for run in unanswered:
            lines.append(f"  {run.run}: {run.prompt[:80]}")

    return "\n".join(lines)
