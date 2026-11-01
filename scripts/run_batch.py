"""Run many analyses with nobody present: every request, under every model, several times.

    python scripts/run_batch.py --requests requests.json \\
        --models anthropic:claude-opus-5 gateway:claude-4.5-sonnet \\
        --replicates 3 --out ../runs/batch --prices prices.json --max-usd 40 --timeout 3600

``requests.json`` is a list of ``{"id", "prompt", "domain"}``, each optionally with an ``"as_of"``
ISO date (``"2024-09-20"``): the run then answers as of that date, and the storm and fire sources
return only records dated strictly before it (``docs/as_of.md``). The prompt is not changed. The
date is in ``batch_spec.json``, ``batch_run.json``, the manifest and the transcript's run event.
A request may also carry an ``"evidence"`` path (absolute, or relative to the requests file): a
file of held-out evidence about the analyst's judgement calls, checked against its schema when the
requests are loaded, and bound to the request: the request then needs a ``"county"`` and an
``"as_of"`` equal to the file's, and a run refuses to start if the file's bytes have changed since
(``docs/evidence_arm.md``). The BEACON arm and ``--arm plain_evidence`` show
the rendered evidence to the agent; ``--arm plain`` does not. Each (request, model, replicate)
runs into ``<out>/<request id>/<model>/rep<n>/`` and writes the same outputs ``beacon run``
writes. One line per attempt goes to ``<out>/batch_log.jsonl``: the ids, the model, the attempt,
the status, the seconds, the tokens, the priced cost, the cache hits and the questions asked.

Resume. A run whose outputs were delivered (its ``batch_run.json`` says ``ok``) is skipped, so
the same command picks up where an interrupted batch stopped. A run that failed, timed out or was
stopped is attempted again, continuing from its own checkpoint, up to two attempts in all;
``--no-retry`` attempts nothing that was attempted before.

Isolation. Each run executes in a child process of this script, in a session of its own. A run
that passes ``--timeout`` is killed together with everything it started, and the batch moves on.
A child whose batch has gone stops between model calls instead of spending on. One failed run
never stops the batch.

Routing. A model is named with its route: ``anthropic:<id>`` is called on the Anthropic API
directly with ``ANTHROPIC_API_KEY``; ``gateway:<id>`` goes to ``BEACON_BASE_URL`` with
``BEACON_API_KEY``. The route is never inferred from the name, because gateways publish names of
their own that look like Anthropic's. A client is built with its key, endpoint and an empty auth
token given explicitly and every ``ANTHROPIC_*`` variable out of its sight, so nothing from the
environment can redirect it or add a credential to it. Keys are read from the environment (which,
as everywhere in this repository, includes ``.env``), are never printed or written, and are
redacted from every error the batch records.

Spend. ``--max-usd`` is required, and ``--prices`` must price every model: a JSON table of US
dollars per million tokens, ``{"anthropic:claude-opus-5": {"input": 5, "output": 25,
"cache_read": 0.5, "cache_write": 6.25}}``, keyed by the model as given. A missing cache price is
charged at the input price. Every run's usage is priced. Once the batch's total, counting the
runs already in the log, reaches ``--max-usd``, no new run starts. A run in progress is stopped
between model calls once it alone would carry the total past the limit, so the limit is overshot
by at most one model call. A model call whose response reported no usage is logged as unpriced,
never as free, and the batch stops once three runs have had one.

Arms. ``--arm plain`` runs the plain-agent arm of the comparison: the same model, data sources,
code execution, step cap and output contract, with the plain analyst
(:data:`beacon.agent.analyst.PLAIN_SYSTEM`) and none of BEACON's procedures, and nothing after the
agent's loop: no sweep, noise floor, review or questions. The default, ``--arm beacon``, is the
system as it was. The arm is in ``batch_spec.json``, ``batch_run.json`` and every line of
``batch_log.jsonl``. The layout is the same in both, so give each arm an ``--out`` of its own; a
batch refuses an ``--out`` whose log holds runs of the other arm. ``--arm plain_evidence`` is the
plain arm shown the request's evidence block after its prompt; every request in the batch needs an
evidence file, and the batch is not started otherwise. A run shown evidence writes
``evidence_block.txt`` in its directory and records ``evidence_path`` and ``evidence_md5`` in
``batch_run.json`` and its manifest.

Questions. Nobody can answer during a batch, so ``ask_person`` is answered by ``batch-default``:
the option the agent proposed, or the first option when it proposed none. The choice is recorded
as a default, never as a person's answer. Questions the routing gate raises after the analysis
are settled the same way, by the agent's recommendation, recorded as defaults. Every question,
its options and the choice are logged, with ``stage`` saying which of the two it was. Each choice
the batch answered carries ``batch-default`` as ``answered_by`` in the manifest and in the run's
``choice_effects.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from beacon.agent.asking import ScriptedPerson
from beacon.agent.runlog import LIVE_NAME
from beacon.pricing import load_prices, run_cost, token_totals, unpriced_calls
from beacon.routing import (  # noqa: F401
    ANTHROPIC_API,
    Route,
    child_environment,
    make_client,
    missing_settings,
    redact,
    route_for,
)

LOG_NAME = "batch_log.jsonl"
#: Written by a run when it ends, whatever the outcome; ``"status": "ok"`` marks it delivered.
DONE_NAME = "batch_run.json"
#: The run's token usage and questions so far, rewritten after every tool call, so a run that is
#: killed at its time limit still reports what it spent.
PROGRESS_NAME = "batch_progress.json"
SPEC_NAME = "batch_spec.json"
CHILD_LOG_NAME = "batch_child.log"
#: Written beside a run's outputs when it was shown evidence: the block, word for word.
EVIDENCE_BLOCK_NAME = "evidence_block.txt"

BATCH_DEFAULT = "batch-default"

#: The arms of the comparison a batch can run. ``beacon`` is the default and the system as built.
ARMS = ("beacon", "plain", "plain_evidence")

#: The arms that run the agent's loop alone, and the arms shown a request's evidence file.
PLAIN_ARMS = ("plain", "plain_evidence")
EVIDENCE_ARMS = ("beacon", "plain_evidence")

#: Attempts a run gets across invocations of the batch, the first included.
MAX_ATTEMPTS = 2

#: Runs with an unpriced model call the batch tolerates before it stops.
MAX_UNPRICED_RUNS = 3

#: How long a killed run's process group gets to exit on SIGTERM before SIGKILL.
KILL_GRACE_SECONDS = 10.0


def _logged_runs(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    entries = []
    for line in log_path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and "request_id" in entry:
            entries.append(entry)
    return entries


def logged_spend(log_path: Path) -> float:
    """What the runs already in the log cost, so a resumed batch keeps to the same limit."""
    return sum(float(entry.get("cost_usd") or 0.0) for entry in _logged_runs(log_path))


# -- questions -------------------------------------------------------------------------------


class BatchAnswerer:
    """Answers ``ask_person`` when nobody can: the agent's own proposal, or the first option.

    ``answered_by`` tells ``ask_person`` that this is not a person, so the choice is recorded
    as a default under this label rather than as a person's answer.
    """

    answered_by = BATCH_DEFAULT

    def __init__(self, say: Callable[[str], None] = print) -> None:
        self.questions: list[dict[str, Any]] = []
        self._say = say

    def __call__(self, payload: dict[str, Any]) -> Any:
        options = list(payload.get("options") or [])
        recommended = payload.get("recommended")
        choice = recommended if recommended in options else (options[0] if options else None)
        self.questions.append(
            {
                "stage": "analysis",
                "name": payload.get("name"),
                "question": payload.get("question"),
                "options": options,
                "recommended": recommended,
                "choice": choice,
                "answered_by": BATCH_DEFAULT,
            }
        )
        self._say(
            f"question answered by {BATCH_DEFAULT}: {payload.get('question')!r} "
            f"options {options!r} -> {choice!r}"
        )
        return choice


# -- one run ---------------------------------------------------------------------------------


def run_one(spec: dict[str, Any], *, client_factory: Callable[[Route], Any] = make_client) -> dict:
    """Run one request under one model into its own directory, and say how it went.

    Runs in the current process; :func:`execute_in_child` is what puts it in a process of its
    own. Whatever happens, ``batch_run.json`` is written with the status, the usage, the cache
    hits and the questions, and a failure is returned as a status rather than raised. A run that
    was stopped (the spend limit, or its batch gone) is ``stopped``, writes no outputs and is not
    delivered, whatever it had saved by then.
    """
    from beacon.agent.evidence import read_evidence, render_evidence
    from beacon.agent.orchestrate import (
        OutputsIncomplete,
        run_everything,
        traceback_tail,
        write_outputs,
    )
    from beacon.agent.runtime import AgentRuntime
    from beacon.agent.workspace import Workspace
    from beacon.manifest import Manifest
    from beacon.sandbox import ExecutionSandbox

    request = spec["request"]
    arm = spec.get("arm") or "beacon"
    route = route_for(spec["model"])
    run_dir = Path(spec["run_dir"]).resolve()
    workdir = run_dir / "workspace"
    workdir.mkdir(parents=True, exist_ok=True)
    price = spec.get("price")
    remaining = spec.get("remaining_usd")
    parent = spec.get("parent_pid")
    # Nobody can answer a batch, unless the spec scripts a person: a case's priority text, said
    # verbatim to the first question (``beacon.agent.asking.ScriptedPerson``). Its replies are
    # recorded as a person's, not as a default.
    person = spec.get("person")
    answerer = ScriptedPerson(**person) if person else BatchAnswerer()
    as_of = spec.get("as_of") or request.get("as_of") or None
    manifest = Manifest(prompt=request["prompt"], as_of=as_of)
    #: The evidence file this run is shown, when it is. The plain arm is shown none, whatever its
    #: request carries.
    evidence_source = (
        (spec.get("evidence") or request.get("evidence") or None) if arm in EVIDENCE_ARMS else None
    )
    evidence: dict[str, Any] | None = None
    evidence_md5: str | None = None
    started = time.monotonic()
    runtime: Any = None
    stopped_because: list[str] = []
    post_run: list[dict[str, Any]] = []
    #: Each phase's wall-clock start and seconds; ``seconds`` is None while it runs.
    phases: dict[str, dict[str, Any]] = {}
    phase_started: dict[str, float] = {}
    current: list[str] = []

    def usage() -> list[dict[str, int]]:
        # The runtime starts a fresh list for each loop, so it is read when asked for.
        return list(getattr(runtime, "_usage", None) or [])

    def should_stop() -> bool:
        if not stopped_because:
            cost = run_cost(usage(), price)
            if remaining is not None and cost is not None and cost >= remaining:
                stopped_because.append("the spend limit was reached")
            elif parent is not None and not _alive(int(parent)):
                stopped_because.append("the batch that started this run is gone")
        return bool(stopped_because)

    def save_progress(_record: Any = None) -> None:
        _write_json(run_dir / PROGRESS_NAME, {
            "usage": usage(), "questions": answerer.questions + post_run,
            "phase": current[-1] if current else None, "phases": phases,
        })

    def on_phase(name: str, event: str) -> None:
        # Written as each phase starts and ends, so a run killed at its time limit still says
        # which phase it was in and how long the others took.
        if event == "start":
            current.append(name)
            phase_started[name] = time.monotonic()
            phases[name] = {"started_at": _now(), "seconds": None}
        elif name in phase_started:
            phases[name]["seconds"] = round(time.monotonic() - phase_started[name], 1)
        save_progress()

    runtime = AgentRuntime(
        model=route.model,
        client=client_factory(route),
        manifest=manifest,
        state_dir=workdir,
        on_tool_call=save_progress,
        should_stop=should_stop,
        # The transcript as the run goes, unclipped: a run killed at its time limit keeps it.
        transcript_path=run_dir / LIVE_NAME,
        **({"max_steps": int(spec["max_steps"])} if spec.get("max_steps") else {}),
    )

    status, error = "ok", None
    trace: str | None = None
    output_failures: list[dict[str, str]] = []
    written: list[str] = []
    try:
        if arm == "plain_evidence" and not evidence_source:
            raise ValueError("arm plain_evidence needs an evidence file; this request has none")
        if evidence_source:
            # Read once: the checked content and the hash are of the same bytes. The requests
            # were checked when they were loaded; a file that has changed since is not the
            # evidence the batch was started with, and no model call is made for it.
            evidence, evidence_md5 = read_evidence(evidence_source)
            expected_md5 = spec.get("evidence_md5") or request.get("evidence_md5")
            if expected_md5 and evidence_md5 != expected_md5:
                raise ValueError(
                    f"the evidence file {evidence_source} has changed since the requests were "
                    f"loaded (md5 {evidence_md5}, was {expected_md5}); the run was not started"
                )
            manifest.evidence_path = str(Path(evidence_source).resolve())
            manifest.evidence_md5 = evidence_md5
            # Exactly the words the agent is shown, before it starts: a run that fails still
            # leaves the block it saw.
            (run_dir / EVIDENCE_BLOCK_NAME).write_text(render_evidence(evidence), encoding="utf-8")
        # Confined to its own workspace: the code a model wrote may read there, in the Python
        # installation and in beacon's source, and write only there. A run that could read the
        # files around it could read other runs' answers, or the evidence's own source.
        with ExecutionSandbox(timeout=300, workdir=workdir, confine_files=True) as sandbox:
            run = run_everything(
                prompt=request["prompt"],
                runtime=runtime,
                workspace=Workspace(workdir),
                sandbox=sandbox,
                manifest=manifest,
                k=int(spec.get("top_k") or 20),
                answerer=answerer,
                measure_noise_floor=bool(spec.get("measure_noise_floor", True)),
                on_phase=on_phase,
                arm=arm,
                evidence=evidence,
                # Off unless the spec asks: the plain arm's question tool, and the person's
                # priority said before the agent's first cell when it asked nothing first.
                ask_user=bool(spec.get("ask_user")),
                statement=(
                    answerer.statement if person and spec.get("inject_statement") else None
                ),
            )
        if getattr(run.analyst.result, "stopped", False):
            status = "stopped"
            error = f"stopped before it finished: {', '.join(stopped_because) or 'asked to stop'}"
        else:
            # The plain arms have no routing gate, so there is nothing to settle.
            if arm not in PLAIN_ARMS:
                post_run.extend(_settle_by_default(run))
            on_phase("outputs", "start")
            try:
                written = sorted(p.name for p in write_outputs(
                    run, run_dir, model=spec["model"]).values())
            finally:
                on_phase("outputs", "end")
    except OutputsIncomplete as exc:
        # Everything that could be written was; the run is failed, and says what it has.
        status = "failed"
        error = str(exc)[:2000]
        written = sorted(Path(p).name for p in exc.written.values())
        output_failures = [
            {"part": f["part"], "error": redact(f["error"]), "traceback": redact(f["traceback"])}
            for f in exc.failures
        ]
        trace = output_failures[0]["traceback"] if output_failures else None
    except Exception as exc:  # noqa: BLE001 -- one run's failure is a status, not a crash
        stopped = stopped_because or getattr(getattr(exc, "result", None), "stopped", False)
        status = "stopped" if stopped else "failed"
        error = f"{type(exc).__name__}: {exc}"[:2000]
        if stopped_because:
            error = f"stopped before it finished: {', '.join(stopped_because)}. {error}"
        trace = redact(traceback_tail(traceback.format_exc()))
        _write_partial_transcript(exc, manifest, run_dir, spec["model"], arm)

    result = {
        "arm": arm,
        "status": status,
        "error": redact(error),
        "seconds": round(time.monotonic() - started, 1),
        "phase": current[-1] if current else None,
        "phases": {name: entry["seconds"] for name, entry in phases.items()},
        "usage": usage(),
        "questions": answerer.questions + post_run,
        "fetches": len(manifest.fetches),
        "cache_hits": sum(1 for f in manifest.fetches if f.from_cache),
        # Only for a run that answered as of a date; without one the file is as it was.
        **({"as_of": as_of, "as_of_filters": manifest.as_of_filters} if as_of else {}),
        # Only for a run that was shown an evidence file; without one the file is as it was.
        **(
            {"evidence_path": manifest.evidence_path, "evidence_md5": evidence_md5}
            if manifest.evidence_path
            else {}
        ),
    }
    if trace:
        result["traceback"] = trace
        _append_text(run_dir / CHILD_LOG_NAME, f"[{_now()}] the run failed ({status}):\n{trace}\n")
    if output_failures:
        result["output_failures"] = output_failures
        result["written"] = written
        for failure in output_failures[1:]:
            _append_text(run_dir / CHILD_LOG_NAME,
                         f"[{_now()}] {failure['part']} also failed:\n{failure['traceback']}\n")
    save_progress()
    _write_json(run_dir / DONE_NAME, result)
    return result


def _alive(pid: int) -> bool:
    """Whether the batch that started this run is still there to receive what it spends."""
    if os.getppid() != pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _settle_by_default(run: Any) -> list[dict[str, Any]]:
    """Settle what the routing gate escalated by the agent's recommendation, as defaults.

    The same as ``beacon run --defaults``: each is recorded as settled by default, never by a
    person. Each is also returned for the batch log, with ``stage`` ``post_run``, and noted in
    the manifest as answered by ``batch-default``.
    """
    if not run.verified.escalations:
        return []
    try:
        from beacon.hitl import run_hitl

        summary = run_hitl(
            run.manifest,
            run.verified.decisions,
            sensitivity=run.verified.sensitivity,
            consequences=run.verified.consequences,
            defaults=True,
            analysis_code=run.analysis_code,
            commit_first=True,
            announce_summary=False,
        )
    except Exception as exc:  # noqa: BLE001 -- the delivered run must not be lost to this step
        run.manifest.note(redact(f"batch: escalated questions were not settled ({exc})")[:300])
        return []
    recorded = {c.name: c for c in run.manifest.choices}
    settled = []
    for record in summary.records:
        choice = recorded.get(record.choice)
        if choice is not None:
            choice.answered_by = BATCH_DEFAULT
        options = [choice.taken, *choice.alternatives] if choice is not None else []
        settled.append({
            "stage": "post_run",
            "name": record.choice,
            "question": (choice.question if choice is not None else "") or record.choice,
            "options": options,
            "recommended": record.recommended,
            "choice": record.selected,
            "settled_by": record.settlement.value,
            "answered_by": BATCH_DEFAULT,
        })
        run.manifest.note(
            f"batch: the post-run question about {record.choice!r} was answered by "
            f"{BATCH_DEFAULT} with the agent's recommendation, {record.selected!r}; nobody was "
            "asked."
        )
    return settled


def _write_partial_transcript(
    exc: Exception, manifest: Any, run_dir: Path, model: str, arm: str = "beacon"
) -> None:
    """Keep what the loop did before it failed, the way ``beacon run`` does."""
    partial = getattr(exc, "result", None)
    if partial is None:
        return
    from types import SimpleNamespace

    from beacon.agent.runlog import write_run_log

    try:
        write_run_log(
            SimpleNamespace(
                analyst=SimpleNamespace(result=partial, result_meta={}),
                manifest=getattr(exc, "manifest", manifest),
                arm=arm,
            ),
            run_dir,
            model=model,
        )
    except Exception:  # noqa: BLE001 -- a lost transcript must not hide the failure
        pass


# -- one run in a process of its own ---------------------------------------------------------


def run_with_limit(
    command: list[str], timeout: float, *, output: Any = None, env: dict[str, str] | None = None
) -> tuple[bool, int | None]:
    """Run ``command`` in a session of its own; past ``timeout`` seconds, kill the session.

    Returns whether it finished and its exit code. Killing the whole process group matters:
    a run has its own sandboxed children, and killing only the run would leave them running.
    """
    process = subprocess.Popen(
        command,
        stdout=output,
        stderr=subprocess.STDOUT if output is not None else None,
        start_new_session=True,
        cwd=REPO,
        env=env,
    )
    try:
        return True, process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        return False, None
    except BaseException:
        _kill_group(process)
        raise


def _kill_group(process: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, KILL_GRACE_SECONDS), (signal.SIGKILL, None)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def execute_in_child(spec: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Run one spec in a child process of this script, within ``timeout`` seconds."""
    run_dir = Path(spec["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in (DONE_NAME, PROGRESS_NAME):
        (run_dir / stale).unlink(missing_ok=True)
    spec = {**spec, "parent_pid": os.getpid()}
    spec_path = run_dir / SPEC_NAME
    _write_json(spec_path, spec)

    started = time.monotonic()
    with open(run_dir / CHILD_LOG_NAME, "a") as output:
        finished, code = run_with_limit(
            [sys.executable, str(Path(__file__).resolve()), "--one", str(spec_path)],
            timeout,
            output=output,
            env=child_environment(route_for(spec["model"])),
        )
    seconds = round(time.monotonic() - started, 1)

    result = _read_json(run_dir / DONE_NAME)
    if finished and result is not None:
        return {**result, "seconds": seconds}
    progress = _read_json(run_dir / PROGRESS_NAME) or {}
    phase = progress.get("phase")
    return {
        "status": "timeout" if not finished else "failed",
        "error": (
            f"killed after {timeout:g} seconds" + (f", in the {phase} phase" if phase else "")
            if not finished
            else f"the run process exited with code {code} and reported nothing"
        ),
        "seconds": seconds,
        "phase": phase,
        "phases": _phase_seconds(progress.get("phases")),
        "usage": progress.get("usage") or [],
        "questions": progress.get("questions") or [],
    }


def _phase_seconds(phases: Any) -> dict[str, float | None]:
    """Each phase's seconds; one that never ended is timed from its start until now."""
    out: dict[str, float | None] = {}
    for name, entry in (phases or {}).items():
        seconds = entry.get("seconds") if isinstance(entry, dict) else None
        if seconds is None and isinstance(entry, dict) and entry.get("started_at"):
            try:
                began = datetime.fromisoformat(str(entry["started_at"]))
                seconds = round((datetime.now(timezone.utc) - began).total_seconds(), 1)
            except ValueError:
                seconds = None
        out[name] = seconds
    return out


# -- the batch -------------------------------------------------------------------------------


def delivered(run_dir: Path) -> bool:
    """Whether this run's outputs were already written by a run that finished."""
    result = _read_json(run_dir / DONE_NAME)
    return bool(result) and result.get("status") == "ok" and (run_dir / "report.md").exists()


def safe_name(name: str) -> str:
    """A directory name for a request id or a model name. Never a path out of the batch."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return cleaned or "unnamed"


def load_requests(path: Path, arm: str = "beacon") -> list[dict[str, str]]:
    """The requests in ``path``, checked. Raises ``ValueError`` naming the first thing wrong.

    A request's ``evidence`` is a path, absolute or relative to this file's directory; it is
    replaced by the absolute path, and the file it names is read once and checked against the
    schema (:func:`beacon.agent.evidence.read_evidence`); the hash of the bytes read goes in the
    request as ``evidence_md5``, and a run refuses to start if the file no longer has it. A request
    with evidence needs a ``county`` (a 5-digit FIPS code) and an ``as_of``, and they must be the
    evidence file's own: it is not evidence about some other county or date. With
    ``arm="plain_evidence"`` every request must have evidence.
    """
    from beacon.agent.evidence import EvidenceError, read_evidence
    from beacon.sources.as_of import parse_as_of

    requests = json.loads(path.read_text())
    if not isinstance(requests, list) or not requests:
        raise ValueError(f"{path}: expected a non-empty list of requests")
    seen: set[str] = set()
    for index, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError(f"{path}: request {index} is not an object")
        for key in ("id", "prompt", "domain"):
            if not isinstance(request.get(key), str) or not request[key].strip():
                raise ValueError(f"{path}: request {index} needs a non-empty {key!r}")
        if request.get("as_of") is not None:
            try:
                if not isinstance(request["as_of"], str):
                    raise ValueError(f"not text: {request['as_of']!r}")
                parse_as_of(request["as_of"])
            except ValueError as exc:
                raise ValueError(
                    f"{path}: request {index} has an 'as_of' that is not an ISO date "
                    f"such as 2024-09-20 ({exc})"
                ) from exc
        if request.get("county") is not None and not (
            isinstance(request["county"], str) and re.fullmatch(r"\d{5}", request["county"])
        ):
            raise ValueError(
                f"{path}: request {index} has a 'county' that is not a 5-digit FIPS code: "
                f"{request['county']!r}"
            )
        if request.get("evidence") is not None:
            if not isinstance(request["evidence"], str) or not request["evidence"].strip():
                raise ValueError(
                    f"{path}: request {index} has an 'evidence' that is not a file path: "
                    f"{request['evidence']!r}"
                )
            who = f"{path}: request {index} ({request['id']!r})"
            if request.get("county") is None:
                raise ValueError(
                    f"{who} has evidence and needs a 'county' (a 5-digit FIPS code) to check it "
                    "against"
                )
            if request.get("as_of") is None:
                raise ValueError(
                    f"{who} has evidence and needs an 'as_of' to check it against"
                )
            located = Path(request["evidence"]).expanduser()
            if not located.is_absolute():
                located = path.resolve().parent / located
            located = located.resolve()
            try:
                evidence, evidence_hash = read_evidence(located)
            except EvidenceError as exc:
                raise ValueError(
                    f"{who} has an evidence file that does not fit the schema: {exc}"
                ) from exc
            if evidence["county"] != request["county"]:
                raise ValueError(
                    f"{who} is for county {request['county']} but its evidence file is for "
                    f"county {evidence['county']}"
                )
            if evidence["as_of"] != request["as_of"].strip():
                raise ValueError(
                    f"{who} is as of {request['as_of']} but its evidence file is as of "
                    f"{evidence['as_of']}; they must be the same date"
                )
            request["evidence"] = str(located)
            request["evidence_md5"] = evidence_hash
        elif arm == "plain_evidence":
            raise ValueError(
                f"{path}: request {index} ({request['id']!r}) has no 'evidence' file, and the "
                "plain_evidence arm shows each request its evidence"
            )
        name = safe_name(request["id"])
        if name in seen:
            raise ValueError(f"{path}: two requests share the directory name {name!r}")
        seen.add(name)
    return requests


def run_batch(
    requests: list[dict[str, str]],
    models: list[str],
    *,
    out: Path,
    replicates: int = 1,
    timeout: float = 3600.0,
    prices: dict[str, dict[str, float]] | None = None,
    max_usd: float | None = None,
    top_k: int = 20,
    max_steps: int | None = None,
    measure_noise_floor: bool = True,
    retry: bool = True,
    execute: Callable[[dict[str, Any], float], dict[str, Any]] = execute_in_child,
    say: Callable[[str], None] = print,
    arm: str = "beacon",
) -> dict[str, Any]:
    """Run every (request, model, replicate) that has not been delivered yet."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {', '.join(ARMS)}; got {arm!r}")
    if arm == "plain_evidence":
        lacking = [str(r.get("id")) for r in requests if not r.get("evidence")]
        if lacking:
            raise ValueError(
                f"the plain_evidence arm shows each request its evidence, and these have none: "
                f"{', '.join(lacking)}"
            )
    for spec in models:
        route_for(spec)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / LOG_NAME
    logged = _logged_runs(log_path)
    other = sorted({str(e.get("arm") or "beacon") for e in logged} - {arm})
    if other:
        raise ValueError(
            f"{log_path} holds runs of the {', '.join(other)} arm; this batch is the {arm} arm. "
            "Give each arm an --out of its own."
        )
    spent = sum(float(entry.get("cost_usd") or 0.0) for entry in logged)
    unpriced_runs = sum(1 for entry in logged if entry.get("unpriced_calls"))
    attempts: dict[str, int] = {}
    for entry in logged:
        attempts[str(entry.get("run_dir"))] = attempts.get(str(entry.get("run_dir")), 0) + 1
    summary: dict[str, Any] = {
        "ran": 0, "skipped": 0, "failed": 0, "exhausted": 0, "stopped": False, "reason": None,
    }

    def stop(reason: str, message: str) -> dict[str, Any]:
        _append(log_path, {
            "event": "stopped", "reason": reason, "spent_usd": round(spent, 6),
            "max_usd": max_usd, "unpriced_runs": unpriced_runs, "at": _now(),
        })
        say(f"stopped: {message}")
        return {**summary, "stopped": True, "reason": reason, "spent_usd": round(spent, 6)}

    for request in requests:
        for model in models:
            for replicate in range(1, replicates + 1):
                relative = Path(safe_name(request["id"])) / safe_name(model) / f"rep{replicate}"
                run_dir = out / relative
                if delivered(run_dir):
                    summary["skipped"] += 1
                    say(f"skip {relative}: already delivered")
                    continue
                before = attempts.get(str(relative), 0)
                if before and not retry:
                    summary["skipped"] += 1
                    say(f"skip {relative}: attempted before and --no-retry is set")
                    continue
                if before >= MAX_ATTEMPTS:
                    summary["exhausted"] += 1
                    say(f"skip {relative}: {before} attempts made, the most a run gets")
                    continue
                if max_usd is not None and spent >= max_usd:
                    return stop("spend", f"${spent:.2f} spent reaches the ${max_usd:.2f} limit")
                if unpriced_runs >= MAX_UNPRICED_RUNS:
                    return stop(
                        "unpriced",
                        f"{unpriced_runs} runs made model calls that reported no usage, so "
                        "their cost is unknown",
                    )

                price = (prices or {}).get(model)
                spec = {
                    "request": request,
                    "model": model,
                    "replicate": replicate,
                    "run_dir": str(run_dir.resolve()),
                    "arm": arm,
                    "top_k": top_k,
                    "max_steps": max_steps,
                    "measure_noise_floor": measure_noise_floor,
                    "price": price,
                    "remaining_usd": None if max_usd is None else max_usd - spent,
                    **({"as_of": request["as_of"]} if request.get("as_of") else {}),
                    **(
                        {
                            "evidence": request["evidence"],
                            **(
                                {"evidence_md5": request["evidence_md5"]}
                                if request.get("evidence_md5")
                                else {}
                            ),
                        }
                        if request.get("evidence") and arm in EVIDENCE_ARMS
                        else {}
                    ),
                }
                say(f"run {relative} (attempt {before + 1})")
                started = time.monotonic()
                try:
                    outcome = execute(spec, timeout)
                except Exception as exc:  # noqa: BLE001 -- one run never stops the batch
                    outcome = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:2000]}
                usage = list(outcome.get("usage") or [])
                cost = run_cost(usage, price)
                spent += cost or 0.0
                unpriced = unpriced_calls(usage)
                if unpriced:
                    unpriced_runs += 1
                    say(f"  warning: {unpriced} model call(s) reported no usage; cost unknown")
                status = str(outcome.get("status") or "failed")
                error = redact(outcome.get("error"))
                attempts[str(relative)] = before + 1
                _append(log_path, {
                    "request_id": request["id"],
                    "domain": request["domain"],
                    "model": model,
                    "replicate": replicate,
                    "arm": arm,
                    **({"as_of": request["as_of"]} if request.get("as_of") else {}),
                    "attempt": before + 1,
                    "run_dir": str(relative),
                    "status": status,
                    "seconds": outcome.get("seconds", round(time.monotonic() - started, 1)),
                    "phase": outcome.get("phase"),
                    "phases": outcome.get("phases") or {},
                    "tokens": token_totals(usage),
                    "unpriced_calls": unpriced,
                    "cost_usd": cost,
                    "spent_usd": round(spent, 6),
                    "fetches": outcome.get("fetches"),
                    "cache_hits": outcome.get("cache_hits"),
                    "questions": list(outcome.get("questions") or []),
                    "error": error,
                    "finished_at": _now(),
                })
                summary["ran"] += 1
                if status != "ok":
                    summary["failed"] += 1
                    say(f"  {status}: {error or 'no detail'}"[:300])
    return {**summary, "spent_usd": round(spent, 6)}


# -- files -----------------------------------------------------------------------------------


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _append(path: Path, entry: dict[str, Any]) -> None:
    with open(path, "a") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def _append_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        handle.write(text)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# -- command line ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--one", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--requests", type=Path, help="JSON list of {id, prompt, domain}")
    parser.add_argument(
        "--models", nargs="+", help="models with their route: anthropic:<id> or gateway:<id>"
    )
    parser.add_argument("--replicates", type=int, default=1, help="runs per pair (default 1)")
    parser.add_argument("--out", type=Path, help="directory for the runs and batch_log.jsonl")
    parser.add_argument(
        "--timeout", type=float, default=3600.0, help="wall-clock seconds per run (default 3600)"
    )
    parser.add_argument("--prices", type=Path, help="JSON price table, dollars per million")
    parser.add_argument(
        "--max-usd", type=float, dest="max_usd", help="required: stop once spend reaches this"
    )
    parser.add_argument(
        "--no-retry", action="store_false", dest="retry",
        help="attempt nothing that was attempted before",
    )
    parser.add_argument("--top-k", type=int, default=20, dest="top_k")
    parser.add_argument("--max-steps", type=int, default=60, dest="max_steps")
    parser.add_argument(
        "--arm", choices=ARMS, default="beacon",
        help="beacon (the system as built), plain (the plain-agent arm) or plain_evidence "
        "(the plain agent shown each request's evidence file); use an --out per arm",
    )
    args = parser.parse_args(argv)

    from beacon import config

    config.load_env()

    if args.one is not None:
        run_one(json.loads(args.one.read_text()))
        return 0

    if not (args.requests and args.models and args.out):
        parser.error("--requests, --models and --out are required")
    if args.replicates < 1:
        parser.error("--replicates must be at least 1")
    if args.max_usd is None or args.prices is None:
        parser.error("--max-usd and --prices are required: every run makes paid model calls")

    try:
        for spec in args.models:
            route_for(spec)
        requests = load_requests(args.requests, arm=args.arm)
        prices = load_prices(args.prices)
    except (OSError, ValueError) as exc:
        print(f"batch not started: {exc}")
        return 2
    unpriced = [m for m in args.models if m not in prices]
    if unpriced:
        print(f"batch not started: no price for {', '.join(unpriced)}")
        return 2
    missing = missing_settings(args.models)
    if missing:
        print(f"batch not started: set {', '.join(missing)} in the environment")
        return 2

    try:
        summary = run_batch(
            requests,
            args.models,
            out=args.out,
            replicates=args.replicates,
            timeout=args.timeout,
            prices=prices,
            max_usd=args.max_usd,
            top_k=args.top_k,
            max_steps=args.max_steps,
            retry=args.retry,
            arm=args.arm,
        )
    except ValueError as exc:
        print(f"batch not started: {exc}")
        return 2
    print(
        f"{summary['ran']} run(s) attempted, {summary['failed']} not delivered, "
        f"{summary['skipped']} skipped, {summary['exhausted']} out of attempts; "
        f"${summary['spent_usd']:.2f} spent"
        + (f"; stopped ({summary['reason']})" if summary["stopped"] else "")
    )
    return 1 if summary["failed"] or summary["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
