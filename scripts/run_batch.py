"""Run many analyses with nobody present: every request, under every model, several times.

    python scripts/run_batch.py --requests requests.json \\
        --models anthropic:claude-opus-5 gateway:claude-4.5-sonnet \\
        --replicates 3 --out ../runs/batch --prices prices.json --max-usd 40 --timeout 3600

``requests.json`` is a list of ``{"id", "prompt", "domain"}``. Each (request, model, replicate)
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

Questions. Nobody can answer during a batch, so ``ask_person`` is answered by ``batch-default``:
the option the agent proposed, or the first option when it proposed none. The choice is recorded
as a default, never as a person's answer. Questions the routing gate raises after the analysis
are settled the same way, by the agent's recommendation, recorded as defaults. Every question,
its options and the choice are logged, with ``stage`` saying which of the two it was.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

#: Anthropic's own endpoint, given explicitly so nothing in the environment can replace it.
ANTHROPIC_API = "https://api.anthropic.com"

LOG_NAME = "batch_log.jsonl"
#: Written by a run when it ends, whatever the outcome; ``"status": "ok"`` marks it delivered.
DONE_NAME = "batch_run.json"
#: The run's token usage and questions so far, rewritten after every tool call, so a run that is
#: killed at its time limit still reports what it spent.
PROGRESS_NAME = "batch_progress.json"
SPEC_NAME = "batch_spec.json"
CHILD_LOG_NAME = "batch_child.log"

BATCH_DEFAULT = "batch-default"

#: Attempts a run gets across invocations of the batch, the first included.
MAX_ATTEMPTS = 2

#: Runs with an unpriced model call the batch tolerates before it stops.
MAX_UNPRICED_RUNS = 3

#: Token counts as the runtime records them, and the price-table entry each is charged at.
PRICE_OF = {
    "input_tokens": "input",
    "output_tokens": "output",
    "cache_read_input_tokens": "cache_read",
    "cache_creation_input_tokens": "cache_write",
}

#: How long a killed run's process group gets to exit on SIGTERM before SIGKILL.
KILL_GRACE_SECONDS = 10.0


# -- routing ---------------------------------------------------------------------------------

ROUTE_KINDS = ("anthropic", "gateway")


@dataclass(frozen=True)
class Route:
    """Where one model's requests go, and which environment variable holds the key."""

    #: The model as given, with its route: ``anthropic:<id>`` or ``gateway:<id>``.
    spec: str
    kind: str
    #: The id sent to the endpoint.
    model: str
    base_url: str
    key_variable: str
    #: The variable the base URL came from, or ``None`` for Anthropic's own endpoint.
    base_url_variable: str | None


def route_for(spec: str) -> Route:
    kind, separator, model = str(spec).partition(":")
    if not separator or kind not in ROUTE_KINDS or not model.strip():
        raise ValueError(
            f"{spec!r} does not name a route: write 'anthropic:<id>' for the Anthropic API or "
            "'gateway:<id>' for BEACON_BASE_URL. Gateways publish names that look like "
            "Anthropic's, so the route is never guessed from the name."
        )
    model = model.strip()
    if kind == "anthropic":
        return Route(spec, kind, model, ANTHROPIC_API, "ANTHROPIC_API_KEY", None)
    base_url = os.environ.get("BEACON_BASE_URL", "").strip()
    return Route(spec, kind, model, base_url, "BEACON_API_KEY", "BEACON_BASE_URL")


def missing_settings(specs: list[str]) -> list[str]:
    """The environment variables these models need and do not have. Names only, never values."""
    missing: set[str] = set()
    for spec in specs:
        route = route_for(spec)
        if not os.environ.get(route.key_variable, "").strip():
            missing.add(route.key_variable)
        if route.base_url_variable and not route.base_url:
            missing.add(route.base_url_variable)
    return sorted(missing)


@contextlib.contextmanager
def _without_anthropic_environment() -> Iterator[None]:
    """Hide every ``ANTHROPIC_*`` variable while a client is built, then put them back.

    The SDK reads a base URL and an auth token from the environment whenever they are not given,
    and an explicit ``None`` counts as not given. So passing them is not enough: the variables
    have to be out of sight while the client reads its settings.
    """
    names = [name for name in os.environ if name.startswith("ANTHROPIC_")]
    saved = {name: os.environ.pop(name) for name in names}
    try:
        yield
    finally:
        os.environ.update(saved)


def make_client(route: Route) -> Any:
    """A client for this route: its key, its endpoint and no auth token, all given explicitly."""
    import anthropic

    key = os.environ.get(route.key_variable, "").strip()
    with _without_anthropic_environment():
        return anthropic.Anthropic(api_key=key, base_url=route.base_url, auth_token=None)


def child_environment(route: Route) -> dict[str, str]:
    """The environment a run's process starts with: no ``ANTHROPIC_*`` it does not need."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    if route.kind == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    return env


# -- keeping keys out of what is written -----------------------------------------------------

#: Text shaped like a credential, whatever variable it came from.
_KEY_SHAPES = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)\b(api[_-]?key|x-api-key|auth[_-]?token|access[_-]?token|token|secret|password)"
        r"(\s*[:=]\s*)(['\"]?)[^\s'\",;&]{6,}"
    ),
    re.compile(r"\b[A-Za-z0-9_-]{40,}\b"),
)

#: Environment variables whose values are redacted wherever they appear.
_SECRET_NAMES = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)


def redact(text: Any) -> Any:
    """``text`` with anything key-shaped, and any secret from the environment, replaced."""
    if not isinstance(text, str) or not text:
        return text
    out = text
    for name, value in os.environ.items():
        if value and len(value) >= 8 and _SECRET_NAMES.search(name):
            out = out.replace(value, "[redacted]")
    out = _KEY_SHAPES[0].sub("[redacted]", out)
    out = _KEY_SHAPES[1].sub("Bearer [redacted]", out)
    out = _KEY_SHAPES[2].sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[redacted]", out)
    return _KEY_SHAPES[3].sub("[redacted]", out)


# -- spend -----------------------------------------------------------------------------------


def load_prices(path: Path) -> dict[str, dict[str, float]]:
    table = json.loads(path.read_text())
    if not isinstance(table, dict):
        raise ValueError(f"{path}: the price table must map each model to its prices")
    for model, price in table.items():
        if not isinstance(price, dict) or not all(
            isinstance(price.get(k), (int, float)) for k in ("input", "output")
        ):
            raise ValueError(
                f"{path}: {model!r} needs numeric 'input' and 'output' prices, in US dollars "
                "per million tokens"
            )
    return table


def run_cost(usage: list[dict[str, int]], price: dict[str, float] | None) -> float | None:
    """What a run's priced model calls cost in US dollars, or ``None`` with no price."""
    if price is None:
        return None
    total = 0.0
    for call in usage:
        for count, entry in PRICE_OF.items():
            rate = price.get(entry, price["input"]) if entry.startswith("cache") else price[entry]
            total += float(call.get(count, 0)) * float(rate) / 1_000_000
    return round(total, 6)


def unpriced_calls(usage: list[dict[str, int]]) -> int:
    """Model calls whose response reported no token counts, so their cost is unknown."""
    return sum(1 for call in usage if not any(key in call for key in PRICE_OF))


def token_totals(usage: list[dict[str, int]]) -> dict[str, int]:
    totals = {count: sum(int(call.get(count, 0)) for call in usage) for count in PRICE_OF}
    totals["calls"] = len(usage)
    return totals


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
    from beacon.agent.orchestrate import run_everything, write_outputs
    from beacon.agent.runtime import AgentRuntime
    from beacon.agent.workspace import Workspace
    from beacon.manifest import Manifest
    from beacon.sandbox import ExecutionSandbox

    request = spec["request"]
    route = route_for(spec["model"])
    run_dir = Path(spec["run_dir"]).resolve()
    workdir = run_dir / "workspace"
    workdir.mkdir(parents=True, exist_ok=True)
    price = spec.get("price")
    remaining = spec.get("remaining_usd")
    parent = spec.get("parent_pid")
    answerer = BatchAnswerer()
    manifest = Manifest(prompt=request["prompt"])
    started = time.monotonic()
    runtime: Any = None
    stopped_because: list[str] = []
    post_run: list[dict[str, Any]] = []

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
        })

    runtime = AgentRuntime(
        model=route.model,
        client=client_factory(route),
        manifest=manifest,
        state_dir=workdir,
        on_tool_call=save_progress,
        should_stop=should_stop,
        **({"max_steps": int(spec["max_steps"])} if spec.get("max_steps") else {}),
    )

    status, error = "ok", None
    try:
        with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
            run = run_everything(
                prompt=request["prompt"],
                runtime=runtime,
                workspace=Workspace(workdir),
                sandbox=sandbox,
                manifest=manifest,
                k=int(spec.get("top_k") or 20),
                answerer=answerer,
                measure_noise_floor=bool(spec.get("measure_noise_floor", True)),
            )
        if getattr(run.analyst.result, "stopped", False):
            status = "stopped"
            error = f"stopped before it finished: {', '.join(stopped_because) or 'asked to stop'}"
        else:
            post_run.extend(_settle_by_default(run))
            write_outputs(run, run_dir, model=spec["model"])
    except Exception as exc:  # noqa: BLE001 -- one run's failure is a status, not a crash
        stopped = stopped_because or getattr(getattr(exc, "result", None), "stopped", False)
        status = "stopped" if stopped else "failed"
        error = f"{type(exc).__name__}: {exc}"[:2000]
        if stopped_because:
            error = f"stopped before it finished: {', '.join(stopped_because)}. {error}"
        _write_partial_transcript(exc, manifest, run_dir, spec["model"])

    result = {
        "status": status,
        "error": redact(error),
        "seconds": round(time.monotonic() - started, 1),
        "usage": usage(),
        "questions": answerer.questions + post_run,
        "fetches": len(manifest.fetches),
        "cache_hits": sum(1 for f in manifest.fetches if f.from_cache),
    }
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


def _write_partial_transcript(exc: Exception, manifest: Any, run_dir: Path, model: str) -> None:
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
    return {
        "status": "timeout" if not finished else "failed",
        "error": (
            f"killed after {timeout:g} seconds"
            if not finished
            else f"the run process exited with code {code} and reported nothing"
        ),
        "seconds": seconds,
        "usage": progress.get("usage") or [],
        "questions": progress.get("questions") or [],
    }


# -- the batch -------------------------------------------------------------------------------


def delivered(run_dir: Path) -> bool:
    """Whether this run's outputs were already written by a run that finished."""
    result = _read_json(run_dir / DONE_NAME)
    return bool(result) and result.get("status") == "ok" and (run_dir / "report.md").exists()


def safe_name(name: str) -> str:
    """A directory name for a request id or a model name. Never a path out of the batch."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return cleaned or "unnamed"


def load_requests(path: Path) -> list[dict[str, str]]:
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
) -> dict[str, Any]:
    """Run every (request, model, replicate) that has not been delivered yet."""
    for spec in models:
        route_for(spec)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / LOG_NAME
    logged = _logged_runs(log_path)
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
                    "top_k": top_k,
                    "max_steps": max_steps,
                    "measure_noise_floor": measure_noise_floor,
                    "price": price,
                    "remaining_usd": None if max_usd is None else max_usd - spent,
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
                    "attempt": before + 1,
                    "run_dir": str(relative),
                    "status": status,
                    "seconds": outcome.get("seconds", round(time.monotonic() - started, 1)),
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
        requests = load_requests(args.requests)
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
    )
    print(
        f"{summary['ran']} run(s) attempted, {summary['failed']} not delivered, "
        f"{summary['skipped']} skipped, {summary['exhausted']} out of attempts; "
        f"${summary['spent_usd']:.2f} spent"
        + (f"; stopped ({summary['reason']})" if summary["stopped"] else "")
    )
    return 1 if summary["failed"] or summary["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
