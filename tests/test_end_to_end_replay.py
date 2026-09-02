"""The whole pipeline, driven by a recorded run, with no model.

Every other test exercises a part. This one feeds a real run's own tool calls back through the
loop and checks the entire path still runs: the belt, the guards, the sandbox, the sweep, the
writers.

It exists because four consecutive paid runs each died at a different late point -- a report
field named `text` where the code wanted `body`, a checkpoint that could not be resumed, a guard
that refused every configuration of a replay. Each was a full run's cost to discover and each was
reachable here for nothing. A change that breaks the end-to-end path should fail in the suite,
not on a run someone paid for.

The recording is fixed, so this tests the harness rather than the agent. A prompt change still
needs a live run; everything downstream of what the model chose does not.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "project-notes" / "tools"
RECORDINGS = Path(__file__).resolve().parents[2] / "runs"


def _recording() -> Path:
    """A finished run to replay, or nothing to do.

    Recordings live outside the repository: they hold live service responses and a county's worth
    of staged data, which is not what a submission should carry. The check runs where they exist,
    which is any working copy that has done a run.
    """
    if not RECORDINGS.is_dir():
        return None
    for candidate in sorted(RECORDINGS.iterdir()):
        if (candidate / "transcript.jsonl").exists() and (candidate / "workspace").is_dir():
            return candidate
    return None


@pytest.mark.slow
def test_a_recorded_run_still_runs_end_to_end(tmp_path):
    recording = _recording()
    if recording is None:
        pytest.skip("no recorded run available; this check runs where one exists")
    if not TOOLS.is_dir():
        pytest.skip("the replay driver lives outside the repository and is not present here")

    # The package under test is imported before the driver. The driver adds a source path of its
    # own, and importing it first let that path win: run from a worktree, this test exercised
    # the main checkout and reported the branch as passing.
    from beacon.agent.orchestrate import run_everything, write_outputs
    from beacon.agent.runtime import AgentRuntime
    from beacon.agent.workspace import Workspace
    from beacon.manifest import Manifest
    from beacon.sandbox import ExecutionSandbox

    sys.path.insert(0, str(TOOLS))
    try:
        from replay_transcript import TranscriptClient, responses_from
    finally:
        sys.path.remove(str(TOOLS))

    events = [json.loads(line) for line in
              (recording / "transcript.jsonl").read_text().splitlines() if line.strip()]
    prompt = next((e.get("prompt", "") for e in events if e.get("event") == "run"), "")
    turns = responses_from(recording / "transcript.jsonl")
    assert turns, f"{recording.name} recorded no tool calls to replay"

    out = tmp_path / "replayed"
    workdir = out / "workspace"
    shutil.copytree(recording / "workspace", workdir)
    for stale in ("run-state.json", "result.csv", "result_meta.json", "objectives.csv"):
        (workdir / stale).unlink(missing_ok=True)

    manifest = Manifest(run_id="replayed", prompt=prompt)
    runtime = AgentRuntime(client=TranscriptClient(turns), manifest=manifest,
                           max_steps=len(turns) + 4)

    with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
        run = run_everything(
            prompt=prompt, runtime=runtime, workspace=Workspace(workdir), sandbox=sandbox,
            manifest=manifest, k=20,
            # Two levels per choice is enough to exercise the sweep; the full product is what a
            # real run pays for and adds nothing this check is looking at.
            max_configurations=512, measure_noise_floor=False,
        )

    written = write_outputs(run, out, model="replayed")

    assert not run.analyst.ranking.empty
    assert run.sweep.results and any(r.ok for r in run.sweep.results)
    for expected in ("ranking", "report", "sweep", "transcript", "answer"):
        assert expected in written, f"the run wrote no {expected}"
    assert (out / "report.md").read_text().startswith("# BEACON run report")
