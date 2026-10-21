#!/usr/bin/env python3
"""Run a recorded run end to end again, with no model call.

A transcript holds every assistant turn a run produced, in order. Feeding those turns back to the loop instead of asking a model drives the *whole* pipeline --
the tool belt, the guards, the sandbox, the sweep, the outputs -- against a real request, for
nothing.

That matters because the expensive failures are late ones. A run can spend its whole budget and
die at the final call on an argument name, or reach the sweep and lose all 384 configurations to
a guard. Both were found by paying for a run, fixing one, and paying again. Both were reachable
here.

    python3 scripts/replay_transcript.py path/to/a/finished/run
    python3 scripts/replay_transcript.py path/to/a/finished/run --out /tmp/check

**What it does prove.** That the recorded sequence of tool calls still runs: the same arguments
against the current guards, the same code through the current sandbox, the same result through
the current writers. A change that breaks any of those breaks this.

**What it cannot prove.** That a model would still choose that sequence. The turns are fixed, so
this tests the harness, not the agent. A prompt change needs a live run; everything downstream of
the model's choices does not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
# Only supply the package if nothing on the path already does. Inserting unconditionally at the
# front made this tool import the main checkout's ``beacon`` even when run from another worktree
# with PYTHONPATH pointing at it, so a replay meant to exercise a branch silently exercised main.
import importlib.util as _ilu
if _ilu.find_spec("beacon") is None:
    sys.path.insert(0, str(REPO / "src"))


class _Stream:
    """Stands in for the SDK's streaming context manager."""

    def __init__(self, response):
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def get_final_message(self):
        return self._response

    def __iter__(self):
        return iter(())


class _Messages:
    def __init__(self, responses):
        self._responses = list(responses)
        self.sent = 0

    def stream(self, **_kwargs):
        self.sent += 1
        if not self._responses:
            raise AssertionError(
                f"the transcript held {self.sent - 1} assistant turn(s) and the loop asked for "
                f"another. The recorded run took a path this build no longer takes, which is "
                f"itself the finding: something before this point behaved differently."
            )
        return _Stream(self._responses.pop(0))


class TranscriptClient:
    """A client that answers from a recording rather than from a model."""

    def __init__(self, responses):
        self.messages = _Messages(responses)


def _blocks(message: dict) -> list:
    """Rebuild one assistant turn's content blocks from the recorded message."""
    content = message.get("content")
    if isinstance(content, str):
        return [SimpleNamespace(type="text", text=content)]
    blocks = []
    for entry in content or []:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("type")
        if kind == "text":
            blocks.append(SimpleNamespace(type="text", text=entry.get("text", "")))
        elif kind == "tool_use":
            blocks.append(SimpleNamespace(
                type="tool_use", id=entry.get("id", "t"),
                name=entry.get("name", ""), input=entry.get("input") or {}))
        elif kind == "thinking":
            blocks.append(SimpleNamespace(
                type="thinking", thinking=entry.get("thinking", ""),
                signature=entry.get("signature", "")))
    return blocks


def responses_from(transcript: Path) -> list:
    """Every assistant turn in the recording, as the loop expects to receive them.

    Rebuilt from the ``tool_call`` records rather than the message history. The two say the same
    thing about what the agent did, and the tool calls survive serialisation: each is a name and
    an argument dict, which are plain data. Message content is a list of model objects, and
    transcripts written before those were converted hold their repr strings instead. Reading the
    tool calls makes the harness work on recordings already on disk as well as on new ones.
    """
    events = [json.loads(line) for line in transcript.read_text().splitlines() if line.strip()]

    turns = []
    for event in events:
        if event.get("event") != "tool_call":
            continue
        name = event.get("name")
        payload = event.get("input")
        if not name or not isinstance(payload, dict):
            continue
        turns.append(SimpleNamespace(
            stop_reason="tool_use",
            content=[SimpleNamespace(type="tool_use", id=f"t{len(turns)}",
                                     name=name, input=payload)],
            stop_details=None,
        ))

    final = next((e for e in events if e.get("event") == "final_text"), None)
    text = final.get("text") if isinstance(final, dict) else ""
    if isinstance(text, dict):
        text = text.get("head", "")
    turns.append(SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text=str(text) or "done")],
        stop_details=None,
    ))
    return turns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a finished run directory")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write the replayed run (default: a sibling -replay dir)")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-configurations", type=int, default=64)
    args = parser.parse_args()

    import shutil

    from beacon.agent.orchestrate import run_everything, write_outputs
    from beacon.agent.runtime import AgentRuntime
    from beacon.agent.workspace import Workspace, figure_files
    from beacon.manifest import Manifest
    from beacon.sandbox import ExecutionSandbox

    transcript = args.run / "transcript.jsonl"
    if not transcript.exists():
        print(f"{args.run} holds no transcript.jsonl", file=sys.stderr)
        return 1

    events = [json.loads(line) for line in transcript.read_text().splitlines() if line.strip()]
    header = next((e for e in events if e.get("event") == "run"), {})
    prompt = header.get("prompt", "")
    turns = responses_from(transcript)
    print(f"run        {args.run.name}")
    print(f"prompt     {prompt}")
    print(f"turns      {len(turns)} recorded assistant turn(s)\n")

    out = args.out or args.run.parent / f"{args.run.name}-replay"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    workdir = out / "workspace"

    # Start from the layers the recording fetched, so no network is touched and the analysis
    # reads exactly the data it read the first time.
    source_workspace = args.run / "workspace"
    if source_workspace.is_dir():
        shutil.copytree(source_workspace, workdir)
        for stale in ("run-state.json", "result.csv", "result_meta.json", "objectives.csv"):
            (workdir / stale).unlink(missing_ok=True)
        # The figures the recording drew are not the replay's: it draws its own, or none.
        for figure in figure_files(workdir):
            figure.unlink()
    else:
        workdir.mkdir()

    manifest = Manifest(run_id=out.name, prompt=prompt)
    runtime = AgentRuntime(client=TranscriptClient(turns), manifest=manifest,
                           max_steps=max(len(turns) + 4, 12))

    with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
        try:
            run = run_everything(
                prompt=prompt, runtime=runtime, workspace=Workspace(workdir), sandbox=sandbox,
                manifest=manifest, k=args.top_k,
                max_configurations=args.max_configurations, measure_noise_floor=False,
            )
        except Exception as exc:  # noqa: BLE001 -- the failure is the result here
            print(f"FAILED at {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    from beacon.agent.orchestrate import OutputsIncomplete

    try:
        written = write_outputs(run, out, model="replayed")
    except OutputsIncomplete as exc:
        for failure in exc.failures:
            print(f"FAILED to write {failure['part']}: {failure['error']}", file=sys.stderr)
        return 1
    print(f"replayed cleanly; {len(written)} artifact(s) written to {out}")
    for name in sorted(written):
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
