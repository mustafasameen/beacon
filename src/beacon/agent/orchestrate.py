"""One prompt in, a graded and reported answer out.

This is the product's entry point. It runs the agent loop, then everything the agent cannot
reach: it re-executes the analysis under each alternative the agent recorded, measures the noise
floor for the region the agent resolved, decomposes the variance, routes what a person must
settle, puts those questions to them, and writes the artefacts.

Order matters in one place. The noise floor is measured **for this run's own region**, not passed
in. Every routing decision compares a measured effect against it, so a run quoting a floor
measured somewhere else is reporting a threshold it did not establish. It is measured after the
sweep rather than before because the sweep is what fails fast: a run whose analysis cannot be
replayed has nothing to compare against a floor, and spending a thousand resampling draws to
discover that would be waste.

Design lineage: The entry point. Runs the agent, then stages 7-10 around it.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import re
import shutil
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beacon.agent.analyst import (
    ANSWER_CALLS,
    ARMS,
    PLAIN_ARMS,
    result_meta_of,
    AnalystRun,
    run_analyst,
)
from beacon.agent import report_sections as sections
from beacon.agent.answer_sections import _section_entry
from beacon.agent.replay import (
    DELIVERED_STATE_FILES,
    Sweep,
    _default_workers,
    choices_from,
    layer_worker_slots,
    replay_once,
    restore_delivered_state,
    snapshot_delivered_state,
    sweep as run_sweep,
)
from beacon.agent.runtime import AgentRuntime
from beacon.agent.verify import VerifiedRun, verify
from beacon.agent.workspace import FIGURE_SUFFIXES, Workspace, figure_files
from beacon.check import gate
from beacon.errors import BeaconError
from beacon.manifest import Manifest, Settlement
from beacon.sources.cdc_svi import SocialVulnerabilityIndex
from beacon.measure.noise_floor import (
    estimate_margin_pairs,
    floor_from_layers,
    usable_margin_count,
)
from beacon.sandbox import ExecutionSandbox

STAGE = "orchestrate"

#: Matches the five-digit state-plus-county FIPS code inside a filter the agent wrote, so the
#: noise floor can be measured for the county the run actually analysed. Reading it back out of
#: the agent's own query rather than asking for it separately keeps the two from disagreeing:
#: whatever the analysis was filtered to is what the floor is measured on.
#:
#: Applied to the percent-decoded URL. Encoded, a quoted code arrives as ``%2748201%27`` and the
#: digits run together with the escape sequences into ``2748201``, which no five-digit boundary
#: match can find -- the county silently becomes unrecoverable and the run loses its floor.

#: The county the ``resolve_region`` tool recorded on the manifest. Read in preference to the
#: fetch records, which hold each service's endpoint without its query string and therefore do
#: not carry the filter the agent applied.


@dataclass
class FullRun:
    """Everything one prompt produced: the analysis, the sweep over it, and the grading.

    A run of the plain arm (``arm="plain"``) is the analysis alone: it has no sweep and no
    grading, so ``sweep`` and ``verified`` are ``None`` and so are the floor, the trade-off and the
    equity spread. ``k`` is then the size of the priority set the map marks.
    """

    analyst: AnalystRun
    sweep: Sweep | None
    verified: VerifiedRun | None
    manifest: Manifest
    workspace: Workspace
    analysis_code: str
    floor_detail: dict[str, Any] | None = None
    #: The frontier and weight curve, when the analysis declared competing objectives. ``None``
    #: is the ordinary case -- most requests measure one thing -- and is not a failure.
    tradeoff: Any = None
    #: Per-group exclusion spread across the sweep and under resampling, both in shares of the
    #: group's population. ``None`` when the floor was not measured or the units are not tracts.
    equity: dict[str, Any] | None = None
    #: Which arm of the comparison produced this run: ``"beacon"``, ``"plain"`` or
    #: ``"plain_evidence"``.
    arm: str = "beacon"
    #: The size of the priority set, for a run that has no ``verified`` to say.
    k: int | None = None


# Kept for callers that import these names from here; the snapshot and restore now live with the
# sweep that needs them (:mod:`beacon.agent.replay`), and cover the choices file as well.
RESULT_FILES = DELIVERED_STATE_FILES
snapshot_results = snapshot_delivered_state
restore_results = restore_delivered_state


def _staged_layer_of(workspace: Workspace, source: str) -> Path | None:
    """The staged file of the first layer that came from ``source``, whatever the analysis named it.

    Found through the workspace's own index rather than by file name: an analysis names its layers
    as it likes, and the same CDC SVI layer has been staged as svi, svi_harris and cdc_svi_tract.
    """
    index_path = Path(workspace.directory) / "layers.json"
    if not index_path.exists():
        return None
    for _name, entry in sorted(json.loads(index_path.read_text()).items()):
        if entry.get("source") == source:
            path = Path(entry.get("path", ""))
            path = path if path.is_absolute() else Path(workspace.directory) / path
            if path.exists():
                return path
    return None


def _floor_not_measured(
    manifest: Manifest, reason: str, *, k: int, answer_kind: str
) -> tuple[None, dict[str, Any], None, None]:
    """The result of a floor that could not be measured, with the reason on the manifest.

    The detail carries the ``k`` and the answer kind the floor was asked for, as a measured
    detail does, so a reader of the saved floor knows what it was, or would have been, a floor of.
    """
    manifest.note(f"noise floor not measured: {reason}")
    return None, {"floor": None, "reason": reason, "k": k, "answer_kind": answer_kind}, None, None


def _staged_layers_with_margins(workspace: Workspace) -> dict[str, tuple[Path, str]]:
    """Every staged layer that publishes margins of error: name -> (file, format).

    The first layer from the SVI source is always one, as before. Any other staged layer is one
    when its columns hold estimate and margin pairs, such as ACS estimates with their ``...M``
    margins. A second layer from the SVI source is left out: the floor resamples one SVI layer,
    with its index chain, and a second copy drawn without that chain would disagree with it.
    """
    index_path = Path(workspace.directory) / "layers.json"
    if not index_path.exists():
        return {}
    svi_path = _staged_layer_of(workspace, SocialVulnerabilityIndex.name)
    found: dict[str, tuple[Path, str]] = {}
    for name, entry in sorted(json.loads(index_path.read_text()).items()):
        path = Path(entry.get("path", ""))
        path = path if path.is_absolute() else Path(workspace.directory) / path
        fmt = str(entry.get("format") or "")
        if not path.exists() or fmt not in ("parquet", "geoparquet"):
            continue
        if entry.get("source") == SocialVulnerabilityIndex.name:
            if svi_path is not None and path.resolve() == svi_path.resolve():
                found[name] = (path, fmt)
            continue
        import pyarrow.parquet as pq

        if estimate_margin_pairs(pq.read_schema(path).names):
            found[name] = (path, fmt)
    return found


def _read_layer(path: Path, fmt: str) -> Any:
    if fmt == "geoparquet":
        import geopandas as gpd

        return gpd.read_parquet(path)
    import pandas as pd

    return pd.read_parquet(path)


def _read_staged_layers(
    workspace: Workspace,
) -> tuple[dict[str, tuple[Path, str]], str | None, dict[str, Any]]:
    """Every staged layer with margins, the name of the SVI layer among them, and each frame.

    Raises whatever finding or reading a layer raises, such as a file that is not valid parquet;
    :func:`measure_run_floor` turns that into a reason.
    """
    staged = _staged_layers_with_margins(workspace)
    svi_path = _staged_layer_of(workspace, SocialVulnerabilityIndex.name)
    svi_real = svi_path.resolve() if svi_path is not None else None
    svi_name = next((n for n, (p, _f) in staged.items() if p.resolve() == svi_real), None)
    frames = {name: _read_layer(path, fmt) for name, (path, fmt) in staged.items()}
    return staged, svi_name, frames


def measure_run_floor(
    manifest: Manifest,
    *,
    workspace: Workspace,
    sandbox: ExecutionSandbox,
    code: str,
    delivered: list[str],
    k: int,
    draws: int,
    answer_is_number: bool = False,
) -> tuple[float | None, dict[str, Any] | None, Any, Any]:
    """Measure this run's own noise floor, or report why it could not be.

    The delivered code is replayed, every recorded choice at its delivered value, on resampled
    copies of every layer the run staged that publishes margins of error: the SVI layer, with its
    index chain, and any other layer with estimate and margin pairs, such as ACS estimates, all
    drawn together in each draw (:func:`beacon.measure.noise_floor.floor_from_layers`). A layer
    none of whose margins is usable (:func:`beacon.measure.noise_floor.usable_margin_count`) is
    left out of the draw, and a run with no layer left has no floor. A staged layer that cannot
    be found or read gives no floor, with a reason, rather than an error. The staged layers and
    the delivered result files are put back afterwards whatever happens.
    Returns ``(floor, detail, layer, resample)``, where ``layer`` is the SVI frame (``None`` when
    no SVI layer was staged) and ``resample(i)`` is draw ``i``'s top-k set, so later
    measurements use the same draws. The detail names the layers perturbed, and always carries
    ``k`` and ``answer_kind`` (``"number"`` or ``"ranking"``). When the floor cannot be measured,
    the floor, layer and resampler are ``None`` and the detail holds only the reason and those
    two keys; the reason also goes on the manifest: a run without a floor is still worth
    reporting, and one that silently substituted a default is not. A run that staged no layer
    with margins has nothing to resample, so its floor is not measured, since a floor of zero
    would let every movement clear it.
    """
    answer_kind = "number" if answer_is_number else "ranking"
    if answer_is_number:
        # The floor is a distance between delivered sets. A single number has none, and its
        # choices carry no movement for a floor to be compared with.
        return _floor_not_measured(
            manifest, "the answer is a single number, not a set of units", k=k,
            answer_kind=answer_kind,
        )
    taken = {c.name: c.taken for c in manifest.choices}
    workers = max(1, min(_default_workers(), draws))
    state = snapshot_results(workspace)
    staged: dict[str, tuple[Path, str]] = {}
    originals: dict[str, bytes] = {}
    layers: dict[str, Any] = {}
    svi_name: str | None = None
    # The step under way, named in the reason if it fails. Reading the staged layers can fail on a
    # file that is not what the layer index says it is, which is not a failure of the replays.
    doing = "the staged layers could not be read"
    try:
        staged, svi_name, frames = _read_staged_layers(workspace)
        if not staged:
            return _floor_not_measured(
                manifest, "no input this run staged publishes a margin of error", k=k,
                answer_kind=answer_kind,
            )
        originals = {name: path.read_bytes() for name, (path, _fmt) in staged.items()}
        # A layer whose margins are all missing, zero or a code cannot move, and perturbing it
        # would report a floor of zero for an input that never had its uncertainty measured.
        layers = {name: frame for name, frame in frames.items() if usable_margin_count(frame) > 0}
        if not layers:
            return _floor_not_measured(
                manifest,
                "no staged layer publishes a usable margin of error "
                "(every margin is missing or zero)",
                k=k,
                answer_kind=answer_kind,
            )
        if svi_name not in layers:
            svi_name = None
        doing = "the replays failed"
        # The sweep's worker directories, each with its own copy of every layer that moves, so
        # the draws run several at a time and never write to the delivered run's files.
        files = [staged[name][0].name for name in layers]
        with layer_worker_slots(workspace, sandbox, workers, files) as slots:
            free: queue.Queue = queue.Queue()
            for slot in slots:
                free.put(slot)

            def replay(drawn: dict[str, Any]) -> list[str] | None:
                worker_workspace, worker_sandbox = free.get()
                try:
                    for name, frame in drawn.items():
                        own = worker_workspace.directory / staged[name][0].name
                        frame.to_parquet(own, index=False)
                    result = replay_once(
                        sandbox=worker_sandbox, workspace=worker_workspace, code=code, assignment=taken
                    )
                    return result.top_k(k) if result.ok else None
                finally:
                    free.put((worker_workspace, worker_sandbox))

            detail = floor_from_layers(
                replay, layers, delivered, svi=svi_name, draws=draws, seed=0, workers=workers
            )
    except Exception as exc:  # noqa: BLE001 -- absence is reportable, not fatal
        reason = f"{doing}: {type(exc).__name__}: {exc}"[:300]
        return _floor_not_measured(manifest, reason, k=k, answer_kind=answer_kind)
    finally:
        for name, blob in originals.items():
            staged[name][0].write_bytes(blob)
        restore_results(workspace, state)

    detail["k"] = k
    detail["answer_kind"] = answer_kind
    tops = detail["draw_top_k"]
    manifest.note(
        f"noise floor: {detail['floor']:.3f} (standard error {detail['standard_error']:.4f}) over "
        f"{draws} replays of the delivered analysis at k={k}, perturbing "
        f"{', '.join(detail['layers_perturbed'])}; a lower bound, see lower_bound_reason"
    )
    svi_frame = layers.get(svi_name) if svi_name is not None else None
    return float(detail["floor"]), detail, svi_frame, (lambda i: tops[i % len(tops)])


#: Group population columns the CDC SVI frame publishes, with the names a report can print.
#: Counts, not shares, per the exclusion measure's own contract: a share would weight a tract
#: of ten people the same as a tract of ten thousand.
_EQUITY_GROUPS: list[tuple[str, str]] = [
    ("E_TOTPOP", "all residents"),
    ("E_MINRTY", "minority residents"),
    ("E_AGE65", "residents 65 and over"),
    ("E_AGE17", "residents under 18"),
    ("E_DISABL", "residents with a disability"),
    ("E_LIMENG", "limited-English households"),
    ("E_NOVEH", "households with no vehicle"),
]


def measure_equity_for(
    manifest: Manifest,
    *,
    sweep: Sweep,
    k: int,
    frame: Any,
    resample: Any,
    noise_draws: int = 200,
) -> dict[str, Any] | None:
    """Who the priority set serves, across the sweep's own configurations and under data noise.

    Two spreads per group, in the same units -- the share of that group's population excluded
    from the priority set -- so they are comparable the way the gate's movement and floor now
    are. The first is across the analytic alternatives the run recorded; the second is across
    resampling draws with no choice changed. A group whose exclusion moves further under the
    choices than under the noise is a group the run's discretion, not its data, decides about.

    Returns ``None``, with the reason on the manifest, whenever the measurement would be
    fiction: no SVI frame (the floor was not measured), or units that are not census tracts and
    so cannot be joined to published group counts.
    """
    if frame is None or resample is None:
        return None

    selections = [r.top_k(k) for r in sweep.results if r.ok and r.top_k(k)]
    if not selections:
        manifest.note("equity spread not measured: the sweep produced no priority sets")
        return None
    if not all(str(u).isdigit() and len(str(u)) == 11 for u in selections[0]):
        manifest.note(
            "equity spread not measured: the published group counts join on an 11-digit "
            "Census unit identifier, and this run's units do not carry one"
        )
        return None

    from beacon.measure import equity_spread as eq

    groups = [(col, label) for col, label in _EQUITY_GROUPS if col in frame.columns]
    if not groups:
        manifest.note("equity spread not measured: the SVI frame carries no group counts")
        return None
    units = frame[["FIPS", *[c for c, _ in groups]]].copy()
    units["FIPS"] = units["FIPS"].astype(str)

    taken = {c.name: c.taken for c in manifest.choices}
    delivered = None
    for row, result in zip(sweep.design, sweep.results):
        if result.ok and all(
            f not in taken or row[i] == taken[f] for i, f in enumerate(sweep.factor_names)
        ):
            delivered = result.top_k(k)
            break

    across_choices = eq.measure(
        units,
        selections,
        unit_column="FIPS",
        group_columns=[c for c, _ in groups],
        delivered=delivered,
    )
    noise_sets = [resample(i) for i in range(noise_draws)]
    under_noise = eq.measure(
        units, noise_sets, unit_column="FIPS", group_columns=[c for c, _ in groups]
    )

    manifest.note(
        f"equity: exclusion spread measured for {len(across_choices.groups)} group(s) over "
        f"{across_choices.configurations} configurations and {noise_draws} resampling draws"
    )
    return {
        "labels": dict(groups),
        "across_choices": across_choices,
        "under_noise": under_noise,
    }


DEFAULT_MAX_CONFIGURATIONS = 400


def _configuration_cap(explicit: int | None) -> int:
    """How many configurations this sweep may execute.

    ``BEACON_MAX_CONFIGURATIONS`` lowers it without editing code. A live demonstration is the
    reason: one run built a 288-configuration design, which is right for the measurement and is
    also ten minutes of a panel watching a progress line. Lowering the cap makes the screening
    pass trim the design to what actually moves the ranking instead, and the run reports which
    choices were pinned -- so a shorter sweep stays an honest one rather than a quiet one.
    """
    if explicit is not None:
        return explicit
    raw = os.environ.get("BEACON_MAX_CONFIGURATIONS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_MAX_CONFIGURATIONS


def run_everything(
    *,
    prompt: str,
    runtime: AgentRuntime,
    workspace: Workspace,
    sandbox: ExecutionSandbox,
    manifest: Manifest | None = None,
    k: int = 20,
    floor_draws: int = 200,
    max_configurations: int | None = None,
    measure_noise_floor: bool = True,
    answerer: Any = None,
    on_sweep_progress: Any = None,
    on_analysis_ready: Any = None,
    on_phase: Any = None,
    arm: str = "beacon",
    evidence: dict[str, Any] | None = None,
    ask_user: bool = False,
    statement: Any = None,
) -> FullRun:
    """Run the agent, replay it under its own alternatives, grade the result.

    ``ask_user`` gives a plain arm its free-text question tool, and ``statement`` is put to the
    agent when it first tries to run a cell having asked nothing; both are passed to
    :func:`~beacon.agent.analyst.run_analyst`, which says what they do. Both are off by default.

    ``arm="plain"`` runs the agent phase alone, with the plain analyst (see
    :data:`~beacon.agent.analyst.PLAIN_SYSTEM`): no sweep, no noise floor, no review, no equity
    spread and no trade-off. It returns a :class:`FullRun` with ``sweep`` and ``verified`` set to
    ``None``. ``arm="plain_evidence"`` is the same run with a checked evidence file (``evidence``,
    see :func:`~beacon.agent.analyst.run_analyst`) shown in its prompt. The BEACON arm given
    ``evidence`` runs as usual, shown the same block and its tagging fields.

    ``on_phase(name, event)`` is told when each phase starts and ends (``event`` is ``"start"``
    or ``"end"``, the end told even when the phase raises), so a caller can see where a run spent
    its time and where it was when it was stopped. The phases are ``agent`` (the analysis loop),
    ``sweep``, ``noise_floor`` and ``review`` (the decomposition, the routing, the checks, the
    trade-off and the equity spread). Writing the outputs is the caller's own phase.

    ``floor_draws`` replays of the delivered analysis measure the noise floor, run on the sweep's
    workers. Each costs about as much as one sweep configuration, so two hundred add well under a
    minute on a typical machine; the floor's Monte Carlo standard error is reported, and a movement
    within two of them of the floor is treated as at the floor rather than on either side of it.

    ``answerer`` is passed straight through to :func:`~beacon.agent.analyst.run_analyst`, which
    passes it straight through to ``ask_person`` (see :mod:`beacon.agent.toolbelt`). Before this
    parameter existed, nothing calling this entry point could ever answer a mid-run question --
    ``run_analyst`` would be called with the default ``answerer=None``, so every ask_person call
    would go unanswered regardless of whether a live caller was watching. A caller with no person
    to ask (a batch job, most tests) leaves this at ``None`` and gets exactly the old behaviour.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {', '.join(ARMS)}; got {arm!r}")
    manifest = manifest or Manifest(run_id="beacon", prompt=prompt)

    with run_phase(on_phase, "agent"):
        analyst = run_analyst(
            prompt=prompt,
            runtime=runtime,
            manifest=manifest,
            workspace=workspace,
            sandbox=sandbox,
            answerer=answerer,
            arm=arm,
            evidence=evidence,
            ask_user=ask_user,
            statement=statement,
        )

    # The answer exists now. Hand it over before the sweep runs: the sweep is the slow part
    # and it can fail -- one live run lost a finished analysis, five figures and a written
    # report because the design came out above the configuration cap and the replay refused.
    # Delivering the answer first also puts the report and its figures together, ahead of the
    # sensitivity work, which is the order a reader wants them in.
    if on_analysis_ready is not None:
        try:
            on_analysis_ready(analyst)
        except Exception:  # noqa: BLE001 -- presentation must never cost the run its answer
            import traceback

            traceback.print_exc()

    if arm in PLAIN_ARMS:
        # The agent phase is the whole run. The code that saved the answer is kept for the
        # record, but a run whose answer was saved some other way is not failed for it: nothing
        # here replays it.
        try:
            code = _last_successful_code(analyst)
        except BeaconError:
            code = ""
        manifest.note(f"arm: {arm}; no sweep, noise floor, review, equity spread or trade-off ran")
        return FullRun(
            analyst=analyst,
            sweep=None,
            verified=None,
            manifest=manifest,
            workspace=workspace,
            analysis_code=code,
            arm=arm,
            k=k,
        )

    code = _last_successful_code(analyst)
    choices = choices_from(manifest, stage="analyst")

    # Every configuration re-executes the analysis in this same workspace and rewrites its result
    # files, so when the sweep ends they describe whichever configuration happened to run last.
    # The run directory keeps its own copy of the answer, which is what the report and the audit
    # read; the *workspace* is what everything afterwards computes against -- a follow-up
    # question, a what-if, a person opening the directory -- and it was left describing a
    # different analysis. On one run the workspace's priority set shared none of the delivered
    # set's twenty units, so a follow-up asking why the top unit ranked where it did would have
    # answered, with real numbers, about a unit that was never on the page.
    delivered_state = snapshot_results(workspace)
    try:
        with run_phase(on_phase, "sweep"):
            sweep = run_sweep(
                max_configurations=_configuration_cap(max_configurations),
                sandbox=sandbox,
                workspace=workspace,
                code=code,
                choices=choices,
                on_progress=on_sweep_progress,
            )
    finally:
        restore_results(workspace, delivered_state)

    # Into the record, because a sweep that quietly lost its parallelism looks the same as one
    # that never had it: the same answer, several times the wait, and nothing saying which.
    manifest.note(
        f"sweep: {len(sweep.results)} configuration(s) executed "
        + (f"{sweep.workers_used} at a time" if sweep.workers_used > 1 else "one at a time")
    )

    floor: float | None = None
    detail: dict[str, Any] | None = None
    svi_frame: Any = None
    svi_resample: Any = None
    if measure_noise_floor:
        with run_phase(on_phase, "noise_floor"):
            floor, detail, svi_frame, svi_resample = measure_run_floor(
                manifest,
                workspace=workspace,
                sandbox=sandbox,
                code=code,
                delivered=[str(u) for u in analyst.ranking["unit"].head(k)],
                k=k,
                draws=floor_draws,
                answer_is_number=any(r.ok and r.value is not None for r in sweep.results),
            )

    with run_phase(on_phase, "review"):
        verified, trade, equity = _review(
            manifest=manifest, workspace=workspace, analyst=analyst, sweep=sweep, k=k,
            floor=floor, detail=detail, code=code, svi_frame=svi_frame,
            svi_resample=svi_resample,
        )

    return FullRun(
        analyst=analyst,
        sweep=sweep,
        verified=verified,
        manifest=manifest,
        workspace=workspace,
        analysis_code=code,
        floor_detail=detail,
        tradeoff=trade,
        equity=equity,
    )


@contextlib.contextmanager
def run_phase(on_phase: Any, name: str) -> Any:
    """Tell ``on_phase`` that a phase starts and, however it ends, that it ended."""
    _tell(on_phase, name, "start")
    try:
        yield
    finally:
        _tell(on_phase, name, "end")


def _tell(on_phase: Any, name: str, event: str) -> None:
    if on_phase is None:
        return
    try:
        on_phase(name, event)
    except Exception:  # noqa: BLE001 -- watching a run must never change it
        traceback.print_exc()


def _review(
    *, manifest: Manifest, workspace: Workspace, analyst: AnalystRun, sweep: Sweep, k: int,
    floor: float | None, detail: dict[str, Any] | None, code: str, svi_frame: Any,
    svi_resample: Any,
) -> tuple[VerifiedRun, Any, dict[str, Any] | None]:
    """Decompose, route and check the run, then its trade-off and its equity spread."""
    plural = str(dict(analyst.result_meta).get("units") or "units").strip()
    try:
        state = state_from_workspace(workspace, analyst.ranking, region_fips=_region_fips(manifest))
    except Exception:  # noqa: BLE001 -- the checks run without it, and say what they lacked
        state = None
    verified = verify(
        sweep=sweep,
        manifest=manifest,
        k=k,
        noise_floor=floor,
        noise_floor_se=float((detail or {}).get("standard_error") or 0.0),
        analysis_code=code,
        ranking=analyst.ranking,
        unit_word=plural,
        state=state,
    )

    # Computed here rather than in write_outputs so an interface can show the curve without
    # first writing files, and wrapped because a run with a delivered ranking must not be lost
    # to a frontier that could not be built.
    trade = None
    try:
        from beacon.agent import tradeoffs

        trade = tradeoffs.compute(
            workspace.read_objectives(),
            list(dict(analyst.result_meta).get("objectives") or []),
            k=verified.k,
        )
    except Exception as exc:  # noqa: BLE001
        manifest.notes.append(
            f"tradeoff: the frontier could not be computed ({type(exc).__name__}: {exc})"
        )

    equity = None
    try:
        equity = measure_equity_for(
            manifest, sweep=sweep, k=verified.k, frame=svi_frame, resample=svi_resample
        )
    except Exception as exc:  # noqa: BLE001 -- the ranking must not be lost to this measurement
        manifest.note(f"equity spread not measured ({type(exc).__name__}: {exc})"[:300])

    return verified, trade, equity


def _code_ran(record: Any) -> bool:
    """Whether a run_code call's code actually executed, not merely dispatched.

    ``run_code`` reports a sandbox failure as ``{"ok": False, ...}`` in its *return value* and
    does not raise, so ``record.is_error`` is False for a cell whose code blew up. Reading only
    ``is_error`` treats a traceback as a success.

    The reverse holds too. A gate that refuses a cell after it ran, because the answer it saved
    does not read a recorded choice, makes the call an error while the code ran and its answer
    was kept. Such a record carries what ran, and that is what is read.
    """
    if record.is_error:
        ran = getattr(record, "ran", None)
        return isinstance(ran, dict) and bool(ran.get("ok", False))
    output = record.output
    if isinstance(output, dict):
        return bool(output.get("ok", True))
    if isinstance(output, str):
        # Serialised payload: a failed run carries its own flag and its traceback.
        return '"ok": false' not in output.lower().replace("'", '"')
    return True


def _last_successful_code(analyst: AnalystRun) -> str:
    """The code that produced the answer: the analysis to replay.

    Two conditions, and the run that motivated each is different.

    **It must have executed.** ``run_code`` returns a sandbox failure as a value rather than
    raising, so ``not record.is_error`` is true for a cell that ended in a traceback. A Harris
    County road-network run replayed a cell calling ``beacon_ws.load_result`` -- a function that
    does not exist -- and all 729 configurations failed with the same AttributeError, because
    the cell had "succeeded" by that measure.

    **It must have saved the result.** The agent's later cells are often narration or a summary,
    and its earlier ones are exploratory -- printing shapes, checking a column. Replaying either
    varies choices in code that produces no answer. The cell that calls one of
    :data:`~beacon.agent.analyst.ANSWER_CALLS` is by definition the one that produced the answer
    being varied.
    """
    code = None
    for record in analyst.result.tool_calls:
        if record.name != "run_code" or not _code_ran(record):
            continue
        # The source that ACTUALLY ran, when the repair loop rewrote it, and the agent's own
        # argument otherwise. Reading the argument alone replays code that is known not to work.
        # A cell a gate refused after it ran keeps its result under ``ran``.
        output = record.ran if record.is_error else record.output
        output = output if isinstance(output, dict) else {}
        candidate = output.get("source") or record.input.get("code")
        if (
            isinstance(candidate, str)
            and candidate.strip()
            and any(call in candidate for call in ANSWER_CALLS)
        ):
            code = candidate
    if code is None:
        raise BeaconError(
            f"{STAGE}: the analyst produced a ranking but no run_code call both executed "
            "cleanly and saved a result, so there is no analysis to replay and nothing whose "
            "sensitivity can be measured."
        )
    return code


def _geometry_for(run: FullRun) -> Any:
    """The staged layer whose identifiers match what the analysis actually scored, or None.

    Taken from what the agent fetched rather than fetched again here: the geometry the result
    refers to is already on disk, and re-requesting it would introduce a second vintage and a
    chance of the map disagreeing with the numbers it draws.

    The identifier column is whatever the analysis declared, not ``GEOID``. This used to look
    only for GEOID, which was fine while a census tract was the only thing the system could
    score and silently produced no map for anything else -- a hospital-level result would have
    come out as a table with no geometry and no explanation of why.
    """
    import geopandas as gpd

    meta = result_meta_of(run)
    # The staged layers carry the agent's original column, not the delivered table's "unit".
    unit_column = meta.get("source_unit_column") or meta.get("unit_column")
    if not unit_column:
        # No default. A missing declaration is a defect in the run, and guessing GEOID here
        # would silently re-impose census tracts on an analysis that scored something else --
        # the exact assumption this path was rewritten to remove.
        return None
    units = {str(u) for u in run.analyst.ranking["unit"]} if len(run.analyst.ranking) else set()

    # The analysis says where the geometry came from. Searching for it is the fallback, not the
    # plan: a hospitals run whose units were named by NAME found no matching layer, produced no
    # priority map, and said nothing -- the only plot was the sweep-frequency one, which needs
    # no join. A declared layer is checked first and its failure is reported rather than
    # absorbed into the general search.
    declared = result_meta_of(run).get("geometry_from")
    if declared:
        layer = run.workspace.layers.get(str(declared))
        if layer is None:
            run.manifest.note(
                f"map: the analysis named {declared!r} as the geometry for its units, and no "
                f"layer of that name is staged. No priority map was drawn."
            )
        else:
            frame = gpd.read_parquet(layer.path)
            if unit_column not in frame.columns:
                run.manifest.note(
                    f"map: layer {declared!r} has no {unit_column!r} column to join the result "
                    f"on, so no priority map was drawn. It has: {', '.join(frame.columns[:8])}."
                )
            elif "geometry" not in frame.columns or not frame.geometry.notna().any():
                run.manifest.note(
                    f"map: layer {declared!r} carries no usable geometry, so no priority map "
                    "was drawn."
                )
            else:
                frame[unit_column] = frame[unit_column].astype(str)
                return frame[[unit_column, "geometry"]].rename(columns={unit_column: "unit"})

    candidates = [
        (layer, unit_column)
        for layer in run.workspace.layers.values()
        if layer.format == "geoparquet" and unit_column in layer.fields
    ]

    for layer, column in candidates:
        frame = gpd.read_parquet(layer.path)
        if "geometry" not in frame.columns or not frame.geometry.notna().any():
            continue
        frame[column] = frame[column].astype(str)
        # Prefer a layer whose identifiers actually overlap the result. A layer can carry the
        # right column name and the wrong vintage of it, and a map drawn from that is a map of
        # somewhere else.
        if units and not (set(frame[column]) & units):
            continue
        return frame[[column, "geometry"]].rename(columns={column: "unit"})

    # Last resort: match on the identifiers themselves rather than on what the column is
    # called. The analysis routinely renames the column it scored -- GEOID becomes `tract_id`,
    # FACILITY becomes `name` -- and a search keyed on the name then finds nothing, which cost
    # one live run its geojson, its priority map and its selection-frequency map at once. The
    # values are the join; the column name is only a label for them.
    if units:
        for layer in run.workspace.layers.values():
            if layer.format != "geoparquet":
                continue
            frame = gpd.read_parquet(layer.path)
            if "geometry" not in frame.columns or not frame.geometry.notna().any():
                continue
            for column in frame.columns:
                if column == "geometry":
                    continue
                values = set(frame[column].astype(str))
                # Most of the units, not merely one: a stray coincidental match on some
                # unrelated code would draw a map of the wrong places.
                if len(values & units) >= max(1, len(units) // 2):
                    run.manifest.note(
                        f"map: the result's units were matched to layer {layer.name!r} on its "
                        f"{column!r} column by value, because no layer carried a column named "
                        f"{unit_column!r}. Pass geometry_from to save_result to say so directly."
                    )
                    out = frame[[column, "geometry"]].copy()
                    out[column] = out[column].astype(str)
                    return out.rename(columns={column: "unit"})

    run.manifest.note(
        f"map: no staged layer carries both a {unit_column!r} column and geometry matching the "
        "result, so no priority map was drawn. Pass geometry_from to save_result to name the "
        "layer the units came from."
    )
    return None


def _write_map(joined: Any, out: Path, title: str, top_k: int) -> Path | None:
    """A choropleth of the priority set over the study area.

    Drawn from the joined frame rather than from scores alone so that a tract with no ranking --
    excluded for suppressed data, say -- is visibly absent rather than silently coloured as if
    it scored zero.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # How the top set is marked depends on what the units are, and ``.boundary`` is wrong for
    # two of the three. A point's boundary is empty and plotting a frame of them raises. A
    # line's boundary is its two endpoints, so a road ranking would be highlighted as a pair of
    # dots per segment with the segment itself unmarked. Only a polygon has a boundary that
    # means what the highlight is trying to say.
    kinds = set(joined.geom_type.dropna())
    points = kinds <= {"Point", "MultiPoint"}
    lines = kinds <= {"LineString", "MultiLineString"}

    # The colour scale spans the bulk of the scores, not their extremes. One live run carried
    # five tracts whose score was a leaked sentinel (-999 turned into -699 by the blend); on a
    # scale that reached down to them every other tract was the same yellow and the answer was
    # invisible. The bar still reports the true range in its label, so nothing is hidden.
    finite_scores = [v for v in joined["score"].tolist() if v == v]
    limits: dict[str, float] = {}
    clipped = False
    if len(finite_scores) >= 20:
        ordered = sorted(finite_scores)
        lo, hi = ordered[int(0.02 * (len(ordered) - 1))], ordered[int(0.98 * (len(ordered) - 1))]
        if hi > lo and (ordered[0] < lo or ordered[-1] > hi):
            limits = {"vmin": lo, "vmax": hi}
            clipped = True

    fig, ax = plt.subplots(figsize=(8, 8))
    joined.plot(ax=ax, column="score", cmap="viridis",
                linewidth=0 if points else (1.1 if lines else 0.1),
                edgecolor="none" if points else "#ffffff",
                markersize=34 if points else None,
                missing_kwds={"color": "#e6e6e6", "label": "no ranking"}, legend=True,
                **limits)
    top = joined.nlargest(top_k, "score")
    if points:
        top.plot(ax=ax, facecolor="none", edgecolor="#c1121f", linewidth=1.4, markersize=110)
    elif lines:
        # Redrawn thicker in the highlight colour: a line has no interior to outline.
        top.plot(ax=ax, color="#c1121f", linewidth=2.6)
    else:
        # Filled as well as outlined: a thin outline on a same-coloured field is the part of
        # the map a reader looks for first and finds last.
        top.plot(ax=ax, facecolor="#c1121f", alpha=0.55, edgecolor="#c1121f", linewidth=1.1)
    # Wrapped, not cut. The title was sliced at 70 characters, which ended it mid-sentence --
    # "...California are most exposed" -- and read as a rendering fault rather than a question.
    import textwrap

    heading = "\n".join(textwrap.wrap(title.strip(), width=64)[:3])
    marked = "highlighted" if not points and not lines else "outlined"
    scale_note = (
        f"; colour scale spans the 2nd to 98th percentile of scores "
        f"(full range {min(finite_scores):,.3g} to {max(finite_scores):,.3g})"
        if clipped else ""
    )
    subtitle = "\n".join(textwrap.wrap(f"top {len(top)} {marked}{scale_note}", width=64))
    ax.set_title(f"{heading}\n{subtitle}", fontsize=10)
    ax.set_axis_off()
    ax.margins(0.08)

    # Expected annual loss runs to billions, and matplotlib renders that as a bare "1e10"
    # offset that a reader has to decode. Label the bar and write the numbers out.
    if fig.axes and len(fig.axes) > 1:
        bar = fig.axes[-1]
        try:
            finite = [v for v in joined["score"].tolist() if v == v]
            if finite and max(finite) >= 1_000:
                bar.yaxis.set_major_formatter(
                    plt.matplotlib.ticker.FuncFormatter(_compact_number)
                )
            bar.set_ylabel("score", fontsize=9)
            bar.tick_params(labelsize=8)
        except Exception:  # noqa: BLE001 -- cosmetic only; never lose the figure over a tick
            pass

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _compact_number(value: float, _pos: int = 0) -> str:
    """1_700_000_000 -> "1.7B". A colourbar a planner can read without decoding an exponent."""
    for cut, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= cut:
            return f"{value / cut:.1f}{suffix}"
    return f"{value:.0f}"


def _write_frequency_map(
    joined: Any, out: Path, configurations: int, unit_word: str = "unit"
) -> Path:
    """How often each unit is selected, across every configuration of the agent's choices.

    One map for the whole sweep rather than one per configuration. With a hundred-odd
    configurations a per-configuration gallery is unreadable and an intersection is almost
    always empty; what a planner can act on is how often a place comes up whatever you assume.
    A tract selected in nine runs out of ten is a different proposition from one selected in
    two, and a single choropleth of that frequency says so at a glance.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    joined.plot(
        ax=ax, column="selected_share", cmap="magma_r", linewidth=0.1, edgecolor="#ffffff",
        vmin=0, vmax=1, legend=True,
        missing_kwds={"color": "#f0f0f0", "label": "never selected"},
    )
    ax.set_title(
        f"How often each {unit_word} is in the priority set\nacross {configurations} "
        "configurations of the agent's own choices",
        fontsize=11,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _write_alternative_maps(
    run: FullRun, geometry: Any, directory: Path
) -> dict[str, Path]:
    """One map per alternative of each escalated choice: the answer under each position.

    This is what a value-laden question looks like on a wall rather than in a terminal. The
    weighting between economic loss and social vulnerability is not a fact to be settled by
    measurement, so showing only the agent's own reading would present one position as the
    answer. Drawing each one lets a person see what they are choosing between.

    Only escalated choices get this treatment. A choice the gate settled or spanned is one
    nothing turns on, and a map of it would imply a decision that was not actually open.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: dict[str, Path] = {}
    for decision in run.verified.escalations:
        consequence = run.verified.consequences.get(decision.choice)
        if consequence is None:
            continue
        options = list(consequence.per_alternative.items())
        if len(options) < 2:
            continue
        fig, axes = plt.subplots(1, len(options), figsize=(6 * len(options), 6.4))
        axes = axes if hasattr(axes, "__len__") else [axes]
        for ax, (level, units) in zip(axes, options):
            selected = set(units)
            frame = geometry.copy()
            frame["in_set"] = frame["unit"].isin(selected).astype(int)
            frame.plot(ax=ax, color="#e9edf2", linewidth=0.08, edgecolor="#ffffff")
            chosen = frame[frame["in_set"] == 1]
            if len(chosen):
                chosen.plot(ax=ax, color="#c1121f", linewidth=0.3, edgecolor="#7a0b16")
            ax.set_title(f"{decision.choice} = {str(level)[:38]}\n{len(selected)} selected",
                         fontsize=10)
            ax.set_axis_off()
        fig.suptitle(
            f"What changes if '{decision.choice}' is answered differently", fontsize=12
        )
        fig.tight_layout()
        path = directory / f"alternatives_{_slug(decision.choice)}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written[f"alternatives:{decision.choice}"] = path
    return written


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in str(text))[:48]


def _unit_word(run: FullRun) -> str:
    """What the things being scored are called, in the words the analysis used.

    "1,110 analysis units" is what a system says when it does not know what it counted.
    """
    return str(result_meta_of(run).get("units") or "units").strip()


def _answers_with_a_number(run: FullRun) -> bool:
    """Whether this run answered with one quantity rather than a ranked set of places."""
    return str(result_meta_of(run).get("kind", "ranking")) == "number"


def _result_line(run: FullRun) -> str:
    """The one-line statement of what was produced, in the shape the answer actually has."""
    meta = result_meta_of(run)
    steps = f"in {run.analyst.steps} agent step(s)."
    if _answers_with_a_number(run):
        value = meta.get("value")
        rendered = f"{value:,.4g}" if isinstance(value, (int, float)) else str(value)
        return f"**Result.** {rendered} {meta.get('what', '')}".rstrip() + f", {steps}"
    return (
        f"**Result.** {len(run.analyst.ranking)} {_unit_word(run)} ranked by "
        f"{meta.get('what', 'score')}, {steps}"
    )


def _equity_lines(equity: dict[str, Any]) -> list[str]:
    """The per-group exclusion table, choices beside noise, in one unit.

    Both columns are shares of the group's population excluded from the priority set. The
    comparison that matters is between them: a group whose exclusion moves further across the
    recorded alternatives than across resampling draws is a group the run's discretion, not its
    data, decides about. No Jaccard number appears here on purpose; the floor is a set distance
    and these are population shares, and the gate's own history shows what comparing across
    units earns.
    """
    labels: dict[str, str] = equity.get("labels", {})
    across = equity["across_choices"]
    noise = equity.get("under_noise")
    noise_by_group = {g.group: g for g in noise.groups} if noise is not None else {}

    lines = [
        f"How much of each group the priority set leaves out, across the "
        f"{across.configurations} configurations the sweep executed, next to how much that "
        f"same share moves when only the input data is resampled:",
        "",
        "| group | exclusion across choices | across noise alone | choices vs noise | delivered |",
        "|---|---|---|---|---|",
    ]
    # How far the choices move a group's exclusion, as a multiple of how far noise does.
    # A ratio per group says which groups the analysis decides about and by how much; a
    # list of every group over the line says only that there is a line.
    ratios: list[tuple[float, str]] = []
    for g in across.groups:
        n = noise_by_group.get(g.group)
        name = labels.get(g.group, g.group)
        noise_cell = f"{n.lowest:.3f}\u2013{n.highest:.3f}" if n is not None else "not measured"
        ratio_cell = "\u2014"
        if n is not None:
            if n.spread > 0:
                ratios.append((g.spread / n.spread, name))
                ratio_cell = f"{g.spread / n.spread:.1f}\u00d7"
            elif g.spread > 0:
                ratios.append((float("inf"), name))
                ratio_cell = "noise did not move it"
            else:
                ratios.append((0.0, name))
                ratio_cell = "neither moves it"
        delivered = "\u2014" if g.delivered is None else f"{g.delivered:.3f}"
        lines.append(
            f"| {name} | {g.lowest:.3f}\u2013{g.highest:.3f} "
            f"| {noise_cell} | {ratio_cell} | {delivered} |"
        )
    lines.append("")
    decided = [(ratio, name) for ratio, name in ratios if ratio > 1.0]
    if decided:
        widest_ratio, widest = max(decided)
        by_how_much = (
            "further than resampling moves it at all"
            if widest_ratio == float("inf")
            else f"{widest_ratio:.1f} times as far as resampling does"
        )
        lines.append(
            f"For {len(decided)} of {len(ratios)} groups the recorded choices move the exclusion "
            f"further than resampling the data does; the widest gap is {widest}, where the "
            f"choices move it {by_how_much}. How much of these groups the answer reaches was "
            "decided by the analysis, not the data."
        )
    elif noise_by_group:
        lines.append(
            "No group's exclusion moves further across the recorded choices than it moves "
            "under resampling alone."
        )
    if across.undefined:
        lines.append(
            "No population in the region, so exclusion is undefined: "
            + ", ".join(labels.get(u, u) for u in across.undefined)
            + "."
        )
    return lines


def _region_fips(manifest: Any) -> str | None:
    """The five-digit county FIPS the run resolved its region to, from the manifest's own note."""
    for note in getattr(manifest, "notes", None) or []:
        match = re.search(r"\bfips=(\d{5})\b", str(note))
        if match:
            return match.group(1)
    return None


def _rows_in_region(frame: Any, fips: str) -> int | None:
    """How many rows of ``frame`` carry an identifier inside the county ``fips``, or None.

    Looked for in any column whose values are digit strings that begin with the FIPS: a tract
    GEOID, an NRI TRACTFIPS, an SVI FIPS, a facility's COUNTYFIPS all qualify. A frame with
    no such column returns None rather than zero, because "cannot tell" is a different
    answer from "none".
    """
    best: int | None = None
    for column in getattr(frame, "columns", []):
        if column == "geometry":
            continue
        try:
            values = frame[column].astype(str)
            digits = values.str.fullmatch(r"\d{5,}")
            if not bool(digits.any()):
                continue
            count = int(values[digits].str.startswith(fips).sum())
        except Exception:  # noqa: BLE001
            continue
        if best is None or count > best:
            best = count
    return best


def state_from_workspace(workspace: Any, ranking: Any, region_fips: str | None = None) -> Any:
    """What the critic's data checks read: the delivered units and every staged layer.

    The critic's sentinel, range, row-count and coordinate-system checks take a
    :class:`~beacon.contracts.State`, and no live run ever built one, so those checks had
    only ever run in tests. This assembles it from what a run already has on disk: each staged
    layer is read back with its frame, and the units are the delivered ranking joined to the
    boundary layer's geometry when there is one. A layer that cannot be read is left out
    rather than failing the review, and says so through the layer's absence.
    """
    from beacon.contracts import Layer, State

    layers: dict[str, Any] = {}
    boundary = None
    epsg: int | None = None
    try:
        staged = dict(getattr(workspace, "layers", {}) or {})
    except Exception:  # noqa: BLE001 -- a review must never be what breaks a finished run
        staged = {}
    for name, spec in staged.items():
        try:
            import pandas as _pd

            path = getattr(spec, "path", None)
            if path is None:
                continue
            fmt = str(getattr(spec, "format", "parquet"))
            if fmt == "geoparquet":
                import geopandas as _gpd

                frame = _gpd.read_parquet(path)
                kind = "vector"
                layer_epsg = frame.crs.to_epsg() if frame.crs is not None else getattr(spec, "epsg", None)
            else:
                frame = _pd.read_parquet(path)
                kind = "vector"
                layer_epsg = None
            role = str(getattr(spec, "role", "unknown") or "unknown")
            if role == "boundary" and boundary is None:
                boundary = frame
                epsg = layer_epsg
            layers[str(name)] = (frame, kind, layer_epsg, role, str(getattr(spec, "source", "") or ""))
        except Exception:  # noqa: BLE001 -- same reasoning: skip what cannot be read
            continue
    if epsg is None:
        for frame, kind, layer_epsg, role, source in layers.values():
            if layer_epsg is not None:
                epsg = layer_epsg
                break
    units = ranking
    try:
        # A quantity result is one row named "(the answer)"; it is not a unit frame, and
        # every layer would mismatch it row for row.
        if ranking is not None and len(ranking) == 1 and str(ranking["unit"].iloc[0]) == "(the answer)":
            units = None
    except Exception:  # noqa: BLE001
        pass
    # Which staged layer the result's units come from: the one whose identifiers are the
    # ranking's own. Every other layer is a lookup the analysis read values from, and a row
    # count that differs from the units is what a lookup looks like, not a failed join.
    aligned: dict[str, str] = {}
    try:
        if ranking is not None and "unit" in getattr(ranking, "columns", []):
            wanted_ids = set(ranking["unit"].astype(str))
            # Every layer that shares the result's identifiers is at the units' resolution;
            # a boundary table and a loss table can both be, and a dropped unit shows in
            # whichever of them still carries it. The rest are lookups.
            for name, (frame, kind, layer_epsg, role, source) in layers.items():
                overlap = 0
                for candidate in frame.columns:
                    if candidate == "geometry":
                        continue
                    try:
                        overlap = max(overlap, len(wanted_ids & set(frame[candidate].astype(str))))
                    except Exception:  # noqa: BLE001
                        continue
                if overlap < max(1, len(wanted_ids) // 2):
                    aligned[name] = "lookup"
                    continue
                aligned[name] = "units"
                if len(frame) > len(wanted_ids) * 1.1:
                    # Wider than the result. If the county explains it -- the rows inside the
                    # region are about the result's size -- the analysis filtered a wider
                    # layer, which is a scope decision, not a loss. If nothing in the layer
                    # says which county its rows are in, the width is unexplained.
                    in_region = _rows_in_region(frame, region_fips) if region_fips else None
                    if in_region is not None and abs(in_region - len(wanted_ids)) <= 0.1 * max(1, in_region):
                        aligned[name] = "units-filtered"
                    else:
                        aligned[name] = "units-wider"
    except Exception:  # noqa: BLE001
        aligned = {}
    try:
        if units is not None and boundary is not None and ranking is not None and "unit" in getattr(ranking, "columns", []):
            # The boundary column that identifies the units is the one whose values are the
            # ranking's own unit identifiers: no column name is assumed, so a facility, a road
            # segment and a tract all resolve the same way.
            wanted = set(ranking["unit"].astype(str))
            unit_column = None
            best = 0
            for candidate in boundary.columns:
                if candidate == "geometry":
                    continue
                try:
                    overlap = len(wanted & set(boundary[candidate].astype(str)))
                except Exception:  # noqa: BLE001 -- an unhashable column is not the key
                    continue
                if overlap > best:
                    best, unit_column = overlap, candidate
            if unit_column is not None and best < max(1, len(wanted) // 2):
                unit_column = None
            if unit_column is not None:
                geometry = boundary[[unit_column, "geometry"]].rename(columns={unit_column: "unit"})
                geometry["unit"] = geometry["unit"].astype(str)
                merged = geometry.merge(ranking.assign(unit=ranking["unit"].astype(str)), on="unit", how="right")
                units = merged
    except Exception:  # noqa: BLE001
        units = ranking
    built: dict[str, Any] = {}
    for name, (frame, kind, layer_epsg, role, source) in layers.items():
        allowed = {"hazard", "population", "infrastructure", "mobility", "boundary", "terrain"}
        built[name] = Layer(
            name=name,
            role=role if role in allowed else "population",  # type: ignore[arg-type]
            data=frame,
            kind=kind,  # type: ignore[arg-type]
            # A plain table has no coordinate system to disagree with the units' one.
            epsg=int(layer_epsg if layer_epsg is not None else (epsg or 0)),
            source=source,
            alignment=aligned.get(name),
        )
    # No coordinate system is claimed for the units. The frame here is the boundary layer as
    # fetched, which is always geographic, and coordinate discipline for the agent's own
    # computations is enforced inside the sandbox where they happen; a CRS finding raised on
    # this assembled frame would be about the assembly, not the analysis.
    return State(layers=built, units=units, epsg=None)


def review_of(run: FullRun, extra_findings: list | None = None):
    """Assemble the reliability review for a finished run.

    One place builds it so the report, the JSON artefact and anything reading a run afterwards
    all see the same assessment. Everything it needs is already on ``run``; nothing here
    re-executes the analysis or calls a model.
    """
    from beacon.check import review as review_mod

    meta = dict(result_meta_of(run))
    ranking = run.analyst.ranking
    unit_column = meta.get("unit_column") or "unit"
    top: list[str] = []
    try:
        if ranking is not None and unit_column in ranking.columns:
            top = [str(u) for u in ranking[unit_column].head(run.verified.k)]
    except Exception:  # noqa: BLE001 -- a review must never be what breaks a finished run
        top = []
    try:
        layers = dict(run.workspace.layers)  # a property, not a call
    except Exception:  # noqa: BLE001 -- same reasoning
        layers = {}
    try:
        state = state_from_workspace(run.workspace, ranking, region_fips=_region_fips(run.manifest))
    except Exception:  # noqa: BLE001 -- same reasoning
        state = None

    return review_mod.run(
        run.manifest,
        state=state,
        sensitivity=run.verified.sensitivity,
        ranking=ranking,
        result_meta=meta,
        layers=layers,
        top_k=top,
        extra_findings=list(extra_findings or []),
        analysis_code=getattr(run, "analysis_code", None),
    )


def redeliver_under(run: FullRun, workdir: str | Path, overridden: dict[str, Any]) -> dict[str, Any]:
    """Re-execute the analysis under the person's post-run answers and deliver that.

    A question answered after the analysis ran changes the record, and until now only the
    record: the ranking, the number and the map stayed as the agent had computed them under
    its own value, while the report said the person had chosen otherwise. The replay can
    execute the same code under any assignment without a model, so it is run once more here
    under the full current configuration, and what it produces is what gets delivered. The
    agent's own narrative is left as written and marked as written under its own values.

    ``overridden`` maps the choices a person changed to what they chose. Returns what was
    done, for the report; a re-execution that fails leaves the agent's delivery in place and
    says so rather than delivering nothing.
    """
    from beacon.agent.replay import replay_once

    assignment = {choice.name: choice.taken for choice in run.manifest.choices}
    names = ", ".join(f"{name} = {value!r}" for name, value in overridden.items())
    outcome: dict[str, Any] = {"overridden": dict(overridden), "ok": False}
    # What the agent delivered, kept to compare against: a recomputation that reproduces it
    # exactly means the code never read the choice the person answered, and a record saying
    # the person chose otherwise would then describe an answer nobody computed.
    meta_before = getattr(run.analyst, "result_meta", None)
    meta_before = meta_before if isinstance(meta_before, dict) else {}
    before_ranking = _ranking_signature(getattr(run.analyst, "ranking", None), meta_before)
    before_value = meta_before.get("value")
    try:
        with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
            result = replay_once(
                sandbox=sandbox, workspace=run.workspace, code=run.analysis_code,
                assignment=assignment,
            )
    except Exception as exc:  # noqa: BLE001 -- the agent's delivery stands, and the note says why
        run.manifest.note(
            f"delivered: could not be recomputed under the person's answers ({names}): "
            f"{type(exc).__name__}: {exc}"[:400]
        )
        return outcome
    if not result.ok or result.ranking is None:
        run.manifest.note(
            f"delivered: the analysis failed under the person's answers ({names}); the agent's "
            f"own configuration is delivered instead. {result.stderr[-300:]}"
        )
        outcome["stderr"] = result.stderr[-300:]
        return outcome
    unchanged = _ranking_signature(result.ranking, meta_before) == before_ranking and (
        result.value is None or before_value is None or _same_number(result.value, before_value)
    )
    run.analyst.ranking = result.ranking
    if result.value is not None:
        run.analyst.result_meta["value"] = result.value
    if unchanged:
        run.manifest.note(
            f"delivered: recomputed under the person's answers ({names}) and nothing changed: "
            "the analysis computed the same result under them, so its code does not act on "
            "these choices. The choice on record is the person's; the answer delivered is the "
            "agent's own."
        )
        outcome["unchanged"] = True
    else:
        run.manifest.note(
            f"delivered: recomputed under the person's answers ({names}). The narrative the "
            "agent wrote describes its own configuration; the ranking, number, map and files "
            "are the configuration the person chose."
        )
    outcome["ok"] = True
    return outcome


def _ranking_signature(frame: Any, meta: dict[str, Any] | None = None) -> Any:
    """What a delivered ranking is, for an equality test: every unit with its score.

    The agent's frame carries the columns it named in the result description; a replay's
    carries ``unit`` and ``score``. Both are read through the description, so the same
    ranking under two spellings compares as the same.
    """
    if frame is None:
        return None
    meta = meta or {}
    try:
        columns = list(frame.columns)
        candidates_unit = ["unit", meta.get("source_unit_column"), meta.get("unit_column")]
        candidates_score = ["score", meta.get("source_score_column"), meta.get("score_column")]
        unit = next((c for c in candidates_unit if c in columns), columns[0])
        score = next((c for c in candidates_score if c in columns), columns[1])
        rows = sorted(
            (str(u), round(float(v), 9) if v == v else None)
            for u, v in zip(frame[unit], frame[score])
        )
        return tuple(rows)
    except Exception:  # noqa: BLE001 -- an unreadable frame compares as changed
        return object()


def _same_number(a: Any, b: Any) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _delivery_notes(run: FullRun) -> list[str]:
    return [n[len("delivered: "):] for n in run.manifest.notes if str(n).startswith("delivered: ")]


def readable_sections(sections: Any) -> tuple[list[dict[str, str]], list[str]]:
    """The analysis's own sections the report can show, and a description of each it cannot.

    Read entry by entry with the helper's own rule (:func:`_section_entry`), so one malformed
    entry, from a run saved before the rule covered every way of saving, costs that entry and not
    the report.
    """
    if not sections:
        return [], []
    if not isinstance(sections, (list, tuple)):
        return [], [f"the sections are a {type(sections).__name__}, not a list of sections"]
    shown: list[dict[str, str]] = []
    skipped: list[str] = []
    for number, entry in enumerate(sections, start=1):
        section = _section_entry(entry)
        if section is None:
            skipped.append(f"section {number} ({repr(entry)[:80]})")
        else:
            shown.append(section)
    return shown, skipped


#: The tools only the BEACON arm has. A plain run's report does not count calls to them: the tool
#: belt has no such tool, and a call the model made to one anyway is an error that did no work.
_BEACON_ONLY_TOOLS = ("record_choice", "ask_person", "declare_open_questions")


def _work_lines(run: FullRun, *, plain: bool = False) -> list[str]:
    """One bullet per kind of work the agent did, with how often and how many calls errored."""
    out: list[str] = []
    # A count per kind of work, not a line per call. The previous version printed the raw
    # sequence -- `resolve_region (ok)`, `list_sources (ok)`, `describe_source (ok)` four times --
    # which is a trace of the machine rather than an account of the work, and rendered a
    # deliberate refusal (the preflight gate, the binding gate) as a bare "failed" with no
    # indication that the run was supposed to do that.
    from collections import Counter

    tally = Counter(record.name for record in run.analyst.result.tool_calls)
    refused = Counter(
        record.name for record in run.analyst.result.tool_calls if record.is_error
    )
    for name, phrase in (
        ("resolve_region", "resolved the region"),
        ("list_sources", "listed the registered sources"),
        ("describe_source", "read a source's handbook"),
        ("fetch", "fetched a source"),
        ("inspect", "inspected a staged layer"),
        ("run_code", "wrote and ran analysis code"),
        ("record_choice", "recorded a judgement call"),
        ("ask_person", "put a question to a person"),
        ("declare_open_questions", "declared what the request left open"),
    ):
        count = tally.get(name, 0)
        if not count or (plain and name in _BEACON_ONLY_TOOLS):
            continue
        times = "once" if count == 1 else f"{count} times"
        note = ""
        if refused.get(name):
            # Counted, not explained. This said "refused by a gate ... which is the gate working
            # rather than a failure", and the count is every errored call: a guard refusing a
            # malformed argument, and an upstream service returning HTTP 500, are the same number
            # here. One run spent eight fetches on FEMA 500s and the report called them the gate
            # working. The exception type is not kept on the record, and our own fetch wraps an
            # upstream error in the same class, so there is nothing to classify them by -- which
            # makes stating the cause a guess, and a self-flattering one.
            note = (
                f" ({refused[name]} of these returned an error and was retried)"
                if refused[name] == 1
                else f" ({refused[name]} of these returned an error and were retried)"
            )
        out.append(f"- {phrase}, {times}{note}")
    return out


def _data_chosen_lines_plain(run: FullRun) -> list[str]:
    """The section on which sources the agent used and which it passed over, or nothing.

    As in a BEACON report, without the paragraph on what the sensitivity analysis does not cover:
    a plain run has none.
    """
    used = sorted({f.source for f in run.manifest.fetches if f.ok})
    if not used:
        return []
    try:
        from beacon.sources import registry as _registry

        available = sorted(_registry.registered())
    except Exception:  # noqa: BLE001
        available = []
    unused = [n for n in available if n not in used]
    lines = ["", f"## {sections.DATA_CHOSEN}", "", f"Used: {', '.join(used)}."]
    if unused:
        lines += ["", f"Registered and not used: {', '.join(unused)}."]
    return lines


def _is_plain(run: Any) -> bool:
    """Whether ``run`` came from a plain-agent arm (with or without evidence). A run object
    without an arm is a BEACON run."""
    return getattr(run, "arm", "beacon") in PLAIN_ARMS


def _table_cell(value: Any) -> str:
    return str(value).replace("|", "/").replace("\n", " ").strip()


def _ranking_table(run: FullRun) -> list[str]:
    """The top of the delivered ranking as a markdown table: rank, unit and score."""
    import pandas as pd

    ranking = run.analyst.ranking
    k = int(run.k or 20)
    scored = ranking.assign(_score=pd.to_numeric(ranking["score"], errors="coerce"))
    top = scored.sort_values("_score", ascending=False, kind="stable").head(k)
    meta = result_meta_of(run)
    unit = _unit_word(run)
    unit = unit[:-1] if unit.endswith("s") else unit
    lines = [
        f"| rank | {_table_cell(unit)} | {_table_cell(meta.get('what', 'score'))} |",
        "|---|---|---|",
    ]
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        score = row["_score"]
        shown = f"{score:,.4g}" if score == score else row["score"]
        lines.append(f"| {rank} | {_table_cell(row['unit'])} | {_table_cell(shown)} |")
    return lines


#: The statement of the arm in a plain-family report, under the reliability heading.
_ARM_STATEMENT = {
    "plain": (
        "**Arm: plain.** This run is from the plain-agent arm of the comparison: the same model, "
        "data sources, code execution, step cap and answer files as a BEACON run, with none "
        "of BEACON's procedures. The agent recorded no choices, was given no written readings, "
        "was not able to ask a person anything, and nothing checked its answer afterwards."
    ),
    "plain_evidence": (
        "**Arm: plain_evidence.** This run is from the plain-agent arm of the comparison with "
        "evidence: the same model, data sources, code execution, step cap and answer files as a "
        "BEACON run, with none of BEACON's procedures, and a block of evidence from earlier "
        "floods in other counties after its instructions (evidence_block.txt). The agent "
        "recorded no choices, was given no written readings, was not able to ask a person "
        "anything, and nothing checked its answer afterwards."
    ),
}


def _report_plain(run: FullRun) -> str:
    """The report of a plain-arm run: the agent's answer, its own closing note and the ranking.

    Laid out so a reader of the answer sees the same report as for a BEACON run, with the sections
    that need the sweep or the review missing. The closing note and the ranking table sit under
    the agent's account of its work, and the statement of the arm, with what was not run, sits
    under the reliability heading, which is where a reader's copy of the report stops
    (:func:`beacon.verify.run_copy.report_for_reading`). Nothing above that says which arm wrote
    the run.
    """
    sections_shown, sections_skipped = readable_sections(result_meta_of(run).get("sections"))
    for skipped in sections_skipped:
        note = f"report: {skipped} could not be read as a heading and a body, so it is left out"
        if note not in run.manifest.notes:
            run.manifest.note(note)
    headline = str(result_meta_of(run).get("headline") or "").strip()
    lines = [
        "# BEACON run report",
        "",
        f"**Request.** {run.manifest.prompt}",
        "",
        f"**What this says.** {headline}" if headline else "",
        "",
        _result_line(run),
        "",
    ]
    for skipped in sections_skipped:
        lines += [
            f"**Delivery note.** The analysis wrote {skipped}, which is not a heading and a "
            "body, so it is left out of this report.",
            "",
        ]
    for section in sections_shown:
        lines += [f"## {section['heading']}", "", section["body"], ""]

    lines += [f"## {sections.AGENT_DID}", ""]
    lines += _work_lines(run, plain=True)
    closing = str(getattr(run.analyst.result, "text", "") or "").strip()
    if closing:
        lines += ["", "### What the agent said at the end", "", closing]
    if not _answers_with_a_number(run):
        lines += ["", f"### The ranking, top {int(run.k or 20)}", ""] + _ranking_table(run)
    lines += _data_chosen_lines_plain(run)

    figure_notes = [n for n in run.manifest.notes if n.startswith("figures:")]
    if figure_notes:
        lines += ["", f"## {sections.FIGURES}", ""]
        for note in figure_notes:
            lines.append(f"- {note[len('figures:'):].strip()}")
    map_notes = [n for n in run.manifest.notes if n.startswith("map:")]
    if map_notes:
        lines += ["", f"## {sections.NOT_PRODUCED}", ""]
        for note in map_notes:
            lines.append(f"- {note[len('map:'):].strip()}")

    lines += [
        "",
        f"## {sections.RELIABILITY_REVIEW}",
        "",
        _ARM_STATEMENT[getattr(run, "arm", "plain")],
        "",
        "Not run: plain arm.",
        "",
    ]
    for heading in (
        sections.CHOICES_COST, sections.WEIGHTING, sections.SERVES, sections.STABILITY,
        sections.PUT_TO_A_PERSON,
    ):
        lines.append(f"- {heading}: not run: plain arm")
    lines += [
        "- The sensitivity sweep, the noise floor and the checks of the answer: not run: plain arm",
        "",
        "Nothing in this report says how stable the answer is or what it would have been under "
        "another defensible choice.",
    ]
    return "\n".join(lines)


def _report(run: FullRun) -> str:
    """A plain-language account of what the agent did and what the grading found."""
    if _is_plain(run):
        return _report_plain(run)
    v = run.verified
    sections_shown, sections_skipped = readable_sections(result_meta_of(run).get("sections"))
    for skipped in sections_skipped:
        note = f"report: {skipped} could not be read as a heading and a body, so it is left out"
        if note not in run.manifest.notes:
            run.manifest.note(note)
    lines = [
        "# BEACON run report",
        "",
        f"**Request.** {run.manifest.prompt}",
        "",
        f"**What this says.** {result_meta_of(run).get('headline', '').strip()}"
        + (" *(written by the agent under its own configuration; see the delivery note below)*"
           if _delivery_notes(run) else "")
        if result_meta_of(run).get("headline")
        else "",
        "",
        _result_line(run),
        "",
    ]
    for note in _delivery_notes(run):
        lines += [f"**Delivered.** {note}", ""]
    for skipped in sections_skipped:
        lines += [
            f"**Delivery note.** The analysis wrote {skipped}, which is not a heading and a "
            "body, so it is left out of this report.",
            "",
        ]

    # The agent's own account, in the parts it chose, before anything of ours. What a question
    # needs said about its answer is a property of the question, and a fixed set of headings
    # answers whichever question it was written for. Everything after this is the evidence for
    # the answer rather than the answer, and stays in the same place in every run so a reader
    # auditing two runs can compare them.
    for section in sections_shown:
        lines += [f"## {section['heading']}", "", section["body"], ""]

    lines += [
        f"## {sections.AGENT_DID}",
        "",
    ]
    lines += _work_lines(run)
    # Which sources to use is a decision with alternatives, made before any of the choices the
    # sweep varies, and it is not one of them: varying it would mean re-fetching a different
    # dataset for every configuration. So it is reported rather than measured. Leaving it out
    # entirely would let a report that accounts for every judgement call omit the first one.
    used = sorted({f.source for f in run.manifest.fetches if f.ok})
    if used:
        try:
            from beacon.sources import registry as _registry

            available = sorted(_registry.registered())
        except Exception:  # noqa: BLE001
            available = []
        unused = [n for n in available if n not in used]
        lines += ["", f"## {sections.DATA_CHOSEN}", ""]
        lines.append(f"Used: {', '.join(used)}.")
        if unused:
            lines.append("")
            lines.append(
                f"Registered and not used: {', '.join(unused)}. Choosing among these is a "
                "judgement call like any other, and it is the one the sensitivity analysis "
                "below does **not** cover -- varying it means fetching a different dataset for "
                "every configuration rather than re-running the same code. A different source "
                "here could move the answer by more than anything that was measured."
            )

    lines += ["", f"## {sections.CHOICES_COST}", ""]
    effects = {e.choice: e for e in v.sensitivity.effects}
    floor = v.sensitivity.noise_floor
    # Three different things used to print as "0.000 / no": a choice measured and found inert, a
    # choice never varied because screening pinned it, and a choice varied whose alternative
    # crashed on every attempt. A reader cannot tell them apart, and the second and third are not
    # findings about the world at all -- they are findings about this run. Only the first is
    # evidence that a choice does not matter.
    tested = _levels_actually_run(run.sweep)
    # The routed quantity leads. "Moved the answer" is the movement, in the floor's own units;
    # the variance share attributes but does not route, and printing it beside a floor verdict
    # derived from movement -- which this table once did -- invites reading a share as if the
    # floor applied to it.
    lines.append("| choice | taken | moved the answer | share of variance | above the noise floor? |")
    lines.append("|---|---|---|---|---|")
    for choice in run.manifest.choices:
        effect = effects.get(choice.name)
        ran = tested.get(choice.name)
        if ran is not None and len(ran) < 2:
            moved, share, above = "not varied", "--", "--"
        elif effect is None:
            moved, share, above = "not measured", "--", "--"
        else:
            moved = "not measured" if effect.movement is None else f"{effect.movement:.3f}"
            share = f"{effect.total_effect:.3f}"
            # Compared at the precision shown. An effect of 0.0004 against an unmeasured floor of
            # zero printed as "0.000" and "yes", which reads as nonsense and is: a run reported a
            # choice as mattering and as having no effect, in one row. If it rounds to nothing at
            # the precision a reader is given, it is not something to act on.
            band = 2 * v.sensitivity.noise_floor_se
            above = (
                "not measured"
                if effect.movement is None
                else "no floor" if not v.floor_measured
                else "yes" if round(effect.movement, 3) > round(floor + band, 3)
                else "no" if round(effect.movement, 3) <= round(floor - band, 3)
                else "at the floor"
            )
        lines.append(
            f"| {choice.name} | {str(choice.taken)[:48]} | {moved} | {share} | {above} |"
        )

    # What the sweep left out of the design in the first place. `Sweep` records both so a report
    # can say the multiverse was narrower than the one recorded; until now nothing read them, so
    # a run that dropped alternatives to fit the budget presented its remainder as the whole.
    screened = list(getattr(run.sweep, "screened_out", []) or [])
    narrowed = list(getattr(run.sweep, "narrowed", []) or [])
    if screened:
        lines += ["", f"**Pinned by screening: {', '.join(screened)}.** Varying each alone moved "
                  "nothing, so they were held at the agent's own value and the product was built "
                  "over the rest. A one-at-a-time screen cannot see two choices that do nothing "
                  "alone and something together."]
    if narrowed:
        lines += ["", f"**Alternatives dropped to fit the configuration budget:** "
                  f"{'; '.join(narrowed)}. The value the analysis took was never dropped."]

    unvaried = [c.name for c in run.manifest.choices
                if (tested.get(c.name) is not None and len(tested[c.name]) < 2)]
    if unvaried:
        lines += [
            "",
            f"**Not varied: {', '.join(unvaried)}.** Either the screening pass pinned them or "
            "every configuration using an alternative failed. Nothing here says these choices do "
            "not matter; it says this run did not find out.",
        ]
    if v.floor_measured:
        lines += [
            "",
            f"Noise floor: **{floor:.4f}** (standard error "
            f"{v.sensitivity.noise_floor_se:.4f}; measured by replaying this analysis on inputs "
            "resampled within their published margins).",
            "",
            "An effect below the floor moved the ranking less than resampling the input data",
            "within its own published margins does. One at the floor lies within two standard",
            "errors of it and cannot be told apart from it.",
        ]
    else:
        reason = (run.floor_detail or {}).get("reason")
        lines += [
            "",
            "Noise floor: **not measured**" + (f" ({reason})" if reason else "")
            + ". Effects are compared against zero, so none of them is shown to exceed the "
            "data's own uncertainty.",
        ]
    # A priority set that holds every unit with a non-zero score, and more, cannot move when
    # a choice reorders the scored units. Observed on a hospital run: 9 exposed of 35, a set
    # of 20, every effect exactly zero, and nothing on the page saying why.
    try:
        import pandas as _pd

        ranking = run.analyst.ranking
        score_column = result_meta_of(run).get("score_column") or "score"
        scored = int((_pd.to_numeric(ranking[score_column], errors="coerce").fillna(0) != 0).sum())
        if 0 < scored < v.k:
            lines += [
                "",
                f"**{scored} of {len(ranking)} units score above zero, and the priority set holds "
                f"{v.k}.** Every configuration's set holds all {scored} of them and is filled out "
                "with units that score zero, so a choice that only reorders the scored units cannot "
                "move it. The effects above measure membership, not order, and here membership is "
                "settled by how few units score at all.",
            ]
    except Exception:  # noqa: BLE001 -- a report note must never be what breaks a report
        pass

    # The trade-off, when the analysis declared one. Placed after the choices and before the
    # statistical stability section for the reason transcript.py sets out: a weighting between
    # competing goods is a position about what matters, not uncertainty about a fact, and it is
    # the one thing on the page a reader is entitled to decide for themselves.
    trade = getattr(run, "tradeoff", None)
    if trade is not None and getattr(trade, "objectives", None):
        from beacon.agent import tradeoffs

        lines += ["", f"## {sections.WEIGHTING}", ""]
        lines += tradeoffs.summarise(trade, unit_word=_unit_word(run))

    if run.equity:
        lines += ["", f"## {sections.SERVES}", ""]
        lines += _equity_lines(run.equity)

    lines += [
        "",
        f"## {sections.STABILITY}",
        "",
        f"Across {v.configurations} configuration(s) of the agent's own alternatives:",
        "",
    ]
    if _answers_with_a_number(run):
        # Membership counts describe a priority set. A single quantity has a range instead, and
        # printing "0 units appear in every one" for it would be true and meaningless.
        produced = [r.value for r in run.sweep.results if r.ok and r.value is not None]
        if produced:
            lines += [
                f"- the answer ranged from **{min(produced):,.4g}** to **{max(produced):,.4g}**",
                f"- it was **{result_meta_of(run).get('value'):,.4g}** under the "
                "configuration delivered above",
            ]
        else:
            lines.append("- no configuration produced a usable number")
    else:
        contested = [u for u in v.units_seen if u not in set(v.robust_core)]
        lines += [
            f"- {len(v.robust_core)} unit(s) were in the priority set under every "
            "configuration tried",
            f"- {len(contested)} were in it under some and not others, so their place "
            "depends on a choice rather than on the data",
            f"- {len(v.units_seen)} appeared at all",
            "",
            f"Of the contested ones, {len(v.selected_at_least(0.9))} came up in at least 90% of "
            f"configurations and {len(v.selected_at_least(0.5))} in at least half. **These are "
            "counts over the configurations that were run, not probabilities.** Reading them as "
            "likelihoods would assume every configuration is equally likely to be the right one "
            "and that they are interchangeable, which is not something this run establishes -- "
            "the alternatives were proposed by the agent, not weighed against each other.",
        ]
    lines += []
    if v.failed_configurations:
        lines.append(f"- {v.failed_configurations} configuration(s) could not be computed")
    # An output that was expected and not produced has to be said, not left to be noticed by its
    # absence. The map notes are recorded when a geometry lookup fails; without this they sat in
    # the manifest while the report listed the files that *were* written and implied that was all
    # there was.
    figure_notes = [n for n in run.manifest.notes if n.startswith("figures:")]
    if figure_notes:
        lines += ["", f"## {sections.FIGURES}", ""]
        for note in figure_notes:
            lines.append(f"- {note[len('figures:'):].strip()}")

    map_notes = [n for n in run.manifest.notes if n.startswith("map:")]
    if map_notes:
        lines += ["", f"## {sections.NOT_PRODUCED}", ""]
        for note in map_notes:
            lines.append(f"- {note[len('map:'):].strip()}")

    lines += ["", f"## {sections.PUT_TO_A_PERSON}", ""]
    # Both routes, not one. A person reaches this system two ways: the agent stops mid-run
    # through ask_person when the request itself leaves something open (checkpoints 1 and 2,
    # before anything is measured), and the gate escalates a measured choice afterwards
    # (checkpoint 3). This section used to read only the gate's escalations, so a run in which
    # a person answered two questions before any data was fetched reported "Nothing was
    # escalated" -- which is the evidence for the interactive requirement, saying it did not
    # happen.
    answered = [c for c in run.manifest.choices if c.settled_by is Settlement.HUMAN]
    escalated = list(v.escalations)

    if answered:
        lines.append(
            f"A person settled {len(answered)} choice(s) in this run."
            if len(answered) != 1
            else "A person settled 1 choice in this run."
        )
        lines.append("")
        from beacon.agent.verify import inert_choices as _inert

        inert_names: set[str] = set()
        screened_names = {str(n) for n in (getattr(run.sweep, "screened_out", []) or [])}
        for finding in _inert(run.sweep, run.manifest, run.analysis_code, v.k):
            code = str(getattr(finding, "code", "") or "")
            if code.startswith(("choice_inert:", "choice_never_bound:")):
                inert_names.add(code.split(":", 1)[1])
        for choice in answered:
            asked = choice.question or choice.name.replace("_", " ")
            lines.append(f"- **{asked}**")
            if choice.said:
                # Their own words, beside the value the agent bound them to. The words are what
                # they said; the value is the agent's reading of them, and a reader needs both
                # to judge whether the analysis did what the person asked.
                lines.append(f'  - they said: "{choice.said}"')
                lines.append(
                    f"  - the analysis used **{choice.taken}**, which the agent bound their words "
                    + (
                        "to, one of the options it had offered"
                        if choice.binding == "option"
                        else "to as a new alternative"
                    )
                )
            else:
                lines.append(f"  - they chose **{choice.taken}**")
            others = [a for a in choice.alternatives if a != choice.taken]
            if others:
                lines.append(f"  - over: {', '.join(str(o) for o in others)}")
            if choice.name in inert_names:
                # A person deserves to know their answer was not used. The check below says
                # so in its own terms; here it is said beside the answer it is about.
                lines.append(
                    "  - **this answer changed nothing**: every alternative produced the same "
                    "priority set, because the analysis code never branched on it. The choice "
                    "was recorded and not honoured; see the checks below."
                )
            elif choice.name in screened_names:
                # Pinned by the one-at-a-time screen: the same silence as above, one step
                # earlier, and until now said only in the choices section under a name the
                # person never saw. Observed live: a person chose life-safety facilities over
                # hospitals, the delivered ranking was of hospitals, and this section said
                # nothing.
                lines.append(
                    "  - **varying this answer alone moved nothing**: with every other choice "
                    "held fixed, each alternative gave the same priority set, so it was pinned "
                    "at the value chosen and left out of the sweep. Either the analysis code "
                    "did not act on it or it matters only together with another choice; this "
                    "run did not find out which."
                )

    # Said, but not usable as a value. Reported separately and not folded in with the answered
    # ones: a person did answer these, and the run did not act on what they said. Leaving that
    # out of the section titled "what they said" would be the one omission this section exists
    # to prevent.
    unmatched = [
        c for c in run.manifest.choices
        if getattr(c, "said", "") and c.settled_by is not Settlement.HUMAN
    ]
    if unmatched:
        lines.append("")
        lines.append(
            f"{len(unmatched)} answer(s) were given in a person's own words and were never bound "
            "to an alternative, so the analysis did not use them and ran on the recommendation "
            "instead:"
        )
        lines.append("")
        for choice in unmatched:
            asked = choice.question or choice.name.replace("_", " ")
            lines.append(f"- **{asked}**")
            lines.append(f'  - they said: "{choice.said}"')
            lines.append(f"  - the analysis used **{choice.taken}**")

    # Only when a person appears nowhere in the record. Saying "nobody was asked" directly
    # beneath a quotation of what somebody said contradicts the section it is in.
    if not answered and not unmatched:
        lines.append(
            "Nobody was asked anything in this run. Either the request left nothing open that "
            "a measurement could not settle, or nobody was reachable when the agent stopped to "
            "ask -- the fetch and choice records above say which."
        )

    unanswered = [d for d in escalated if d.choice not in {c.name for c in answered}]
    if unanswered:
        lines += ["", f"{len(unanswered)} further choice(s) were escalated and not answered:", ""]
        by_name = {c.name: c for c in run.manifest.choices}
        for decision in unanswered:
            choice = by_name.get(decision.choice)
            settled = getattr(getattr(choice, "settled_by", None), "value", "unknown")
            taken = f"**{choice.taken}**" if choice else "no record"
            lines.append(f"- **{decision.choice}** -- {decision.basis}")
            lines.append(f"  - left at {taken}, settled by {settled}")

    # Re-run the critic here rather than reporting the findings verification produced. Those
    # were computed before anyone was asked, so a report built from them states that a
    # value-laden choice was settled by default at the same moment the manifest records a
    # person settling it. A report that contradicts the record it is drawn from is worse than
    # one that omits the section.
    from beacon.agent.verify import inert_choices

    # The critic is re-run so it sees the human's answers (above), but re-running it alone drops
    # the inert-choice findings that verify() adds -- and those are the blocking ones. A wildfire
    # run shipped a report.md carrying two benign notes while transcript.md carried four findings
    # including the defect: the artifact that reads like an executive summary was the one hiding
    # it. Whatever the report says about checks has to be the whole set, or the summary is a
    # filter rather than a summary.
    extra = inert_choices(run.sweep, run.manifest, run.analysis_code, v.k)
    lines += ["", review_of(run, extra_findings=extra).to_markdown()]
    return "\n".join(lines)


def _write_tradeoff_curve(trade: Any, path: Path) -> Path | None:
    """Plot what each weighting achieves on both objectives.

    Achieved totals rather than the weight itself on both axes: the question a person moving a
    slider is asking is "what do I give up", and that is only visible when both quantities are
    shown against each other. A weight-versus-score plot answers the easier question of how the
    blended number moves, which nobody needs to decide anything.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [str(o["name"]) for o in trade.objectives]
    if len(names) != 2 or len(trade.sweep) < 2:
        return None

    xs = [point.achieved.get(names[0], 0.0) for point in trade.sweep]
    ys = [point.achieved.get(names[1], 0.0) for point in trade.sweep]

    figure, axes = plt.subplots(figsize=(6.5, 5))
    axes.plot(xs, ys, "-o", markersize=4, linewidth=1.4, color="#1f4e79")
    # The ends are what a reader orients by: each is one objective pursued alone.
    axes.annotate(
        f"all weight on\n{names[1]}", (xs[0], ys[0]), fontsize=8,
        xytext=(6, 0), textcoords="offset points", va="center",
    )
    axes.annotate(
        f"all weight on\n{names[0]}", (xs[-1], ys[-1]), fontsize=8,
        xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
    )
    axes.set_xlabel(f"total {names[0]} in the selected set")
    axes.set_ylabel(f"total {names[1]} in the selected set")
    axes.set_title(f"What each weighting buys, at a fixed budget of {len(trade.sweep[0].selected)}")
    axes.grid(alpha=0.25, linewidth=0.6)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _levels_actually_run(sweep) -> dict[str, set]:
    """Per choice, which of its levels appear in a configuration that actually executed.

    A level present in the design but absent from every successful configuration was not tested,
    whatever the decomposition reports for it: the decomposition sees a factor that never varied
    among the rows it was given and correctly reports no effect, which reads in a table as "this
    does not matter" rather than "this was not tried".
    """
    ran: dict[str, set] = {}
    names = list(getattr(sweep, "factor_names", []) or [])
    if not names:
        return ran
    for name in names:
        ran[name] = set()
    for combination, result in zip(getattr(sweep, "design", []), getattr(sweep, "results", [])):
        if not getattr(result, "ok", False):
            continue
        for name, level in zip(names, combination):
            try:
                ran[name].add(str(level))
            except (TypeError, ValueError):  # a level that will not stringify is still a level
                ran[name].add(repr(level))
    return ran


def sweep_table_rows(results: list[Any], k: int) -> list[dict[str, Any]]:
    """One row per configuration: its choice values, whether it ran, and its top-k set.

    A single-number answer has no set to list (its top-k column holds the placeholder unit), so when
    any configuration produced a number, each row also carries that number as ``answer_value``;
    otherwise the table is unchanged.
    """
    numeric = any(getattr(r, "value", None) is not None for r in results)
    rows = []
    for result in results:
        row = dict(result.assignment)
        row["ok"] = result.ok
        row["top_k"] = "|".join(result.top_k(k))
        if numeric:
            row["answer_value"] = result.value
        rows.append(row)
    return rows


def sweep_full_rows(results: list[Any], k: int) -> list[dict[str, Any]]:
    """The rows of ``sweep.csv`` with the whole ranking in place of the top k.

    Row for row the same as :func:`sweep_table_rows` (same order, the same choice columns, the same
    ``ok``, the same ``answer_value`` when there is one), with ``top_k`` replaced by two columns.
    ``ranking`` holds every unit of the configuration's ranking in rank order, ``|``-joined, and is
    empty for a replay that failed. ``scores`` holds the score each of those units got in that
    configuration, ``|``-joined in the same order, so that units tied on a score can be told from
    units that are only adjacent; it is empty for a failed replay and for a result with no score
    column.
    """
    rows = sweep_table_rows(results, k)
    full = []
    for row, result in zip(rows, results):
        row = {key: value for key, value in row.items() if key != "top_k"}
        row["ranking"] = "|".join(result.ranked_units())
        row["scores"] = "|".join(result.ranked_scores())
        full.append(row)
    return full


def write_sweep_full(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Write ``rows`` as a gzipped CSV whose bytes depend on nothing but the rows (no timestamp)."""
    import gzip
    import io

    import pandas as pd

    path = Path(path)
    text = pd.DataFrame(rows).to_csv(index=False)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            with io.TextIOWrapper(handle, encoding="utf-8", newline="") as writer:
                writer.write(text)
    return path


#: How the gate's comparison of a movement with the floor reads in ``choice_effects.json``. The
#: gate separates a movement at the floor, within the floor's own uncertainty, from one below it;
#: the file keeps one word for both, since neither clears the floor.
_FLOOR_VERDICT_WORDS = {
    "above": "above",
    "at the floor": "inside",
    "below": "inside",
    "no floor": "no floor",
    "not measured": "not measured",
}


def _finite(value: Any) -> float | None:
    """``value`` as a float, or ``None`` when it is missing, not a number or not finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def choice_effects(run: FullRun) -> list[dict[str, Any]]:
    """One entry per recorded choice: what it is, how far it moved the answer, and how it routed.

    Everything is read from what the run already holds. The route is the gate's decision for the
    choice as verification left it, never worked out again. The movement is the one the gate
    compared with the floor (:func:`beacon.check.gate.effect_for`), and ``floor_verdict`` is that
    comparison made by :meth:`~beacon.contracts.Sensitivity.floor_verdict`, which uses the same
    two tests the gate does: ``above`` when the movement clears the floor and its uncertainty,
    ``inside`` when it does not, ``no floor`` when the run measured none. The comparison is made
    for every kind of choice, though the gate acts on it only for a technical one, and it is made
    on the exact movement, where the report's table rounds both sides to three decimals first.

    A choice with no movement has ``null`` for it, and the verdict says why. ``not measured`` is
    the word :meth:`~beacon.contracts.Sensitivity.floor_verdict` gives a missing movement, such as
    any choice under a single-number answer, which has no distance to compare. ``not varied`` is
    the report's word for a choice the sweep never ran at a second level; its shares are ``null``
    too, because the zeros the decomposition reports for it say nothing was tried.

    ``floor`` and ``floor_standard_error`` repeat the run's measured floor on every entry, and are
    ``null`` when none was measured (routing then compared against zero). ``answered_by`` is
    ``human`` for a choice a person settled, the automatic answerer's label (``batch-default``)
    for one it answered, and ``null`` when nobody was asked or nothing recorded who answered.
    """
    sensitivity = run.verified.sensitivity
    effects = {e.choice: e for e in sensitivity.effects}
    decisions: dict[str, Any] = {}
    for decision in run.verified.decisions:
        decisions.setdefault(decision.choice, decision)
    tested = _levels_actually_run(run.sweep)
    measured = bool(sensitivity.noise_floor_measured)
    floor = _finite(sensitivity.noise_floor) if measured else None
    floor_se = _finite(sensitivity.noise_floor_se) if measured else None

    entries: list[dict[str, Any]] = []
    for choice in run.manifest.choices:
        levels = tested.get(choice.name)
        never_varied = levels is not None and len(levels) < 2
        movement = None if never_varied else _finite(gate.effect_for(choice, sensitivity))
        effect = effects.get(choice.name)
        first_order = effect.first_order if effect is not None else choice.first_order
        total = effect.total_effect if effect is not None else choice.total_effect
        if never_varied:
            first_order = total = None
            verdict = "not varied"
        else:
            verdict = _FLOOR_VERDICT_WORDS[sensitivity.floor_verdict(movement)]
        decision = decisions.get(choice.name)
        entries.append({
            "name": choice.name,
            "kind": choice.kind.value,
            "settled_by": choice.settled_by.value,
            "answered_by": (
                "human" if choice.settled_by is Settlement.HUMAN else (choice.answered_by or None)
            ),
            "movement": movement,
            "first_order": _finite(first_order),
            "total": _finite(total),
            "floor": floor,
            "floor_standard_error": floor_se,
            "floor_verdict": verdict,
            "route": decision.route if decision is not None else None,
        })
    return entries


#: Where the figures the agent saved are copied to, inside the run directory.
AGENT_FIGURES = "agent_figures"

#: The figures this module draws itself into the run directory, by name and by prefix. They are
#: not the agent's, and they sit among its files when the run directory is the workspace.
_OWN_FIGURES = ("priority_map.png", "selection_frequency_map.png", "tradeoff_curve.png")
_OWN_FIGURE_PREFIXES = ("alternatives_",)


def _copy_agent_figures(run: FullRun, directory: Path) -> list[Path]:
    """Copy the image files the agent saved in its workspace into ``directory/agent_figures``.

    The agent's code runs with the workspace as its working directory, so a figure it saves with
    a bare name is there and not in the run directory. Names are kept. Only the image files
    :func:`~beacon.agent.workspace.figure_files` finds are copied, so a staged layer or any
    other file is not. The copies are what the sweep left behind after it put the delivered
    answer's figures back, so they are the delivered analysis's and not the last configuration's.

    Returns the copies, with a PDF after the images so the first is one that can be shown. A
    second write into the same directory replaces the folder's figures rather than adding to them.
    """
    workspace = getattr(run, "workspace", None)
    if workspace is None:
        return []
    sources = figure_files(workspace.directory)
    if Path(workspace.directory).resolve() == directory.resolve():
        sources = [
            path for path in sources
            if path.name not in _OWN_FIGURES and not path.name.startswith(_OWN_FIGURE_PREFIXES)
        ]
    folder = directory / AGENT_FIGURES
    if folder.is_dir():
        for stale in folder.iterdir():
            if stale.is_file() and stale.suffix.lower() in FIGURE_SUFFIXES:
                stale.unlink()
    if not sources:
        return []
    folder.mkdir(parents=True, exist_ok=True)
    copies = [Path(shutil.copy2(path, folder / path.name)) for path in sources]
    return sorted(copies, key=lambda path: (path.suffix.lower() == ".pdf", path.name))


#: Lines of a failed part's traceback kept in the run's records.
TRACEBACK_LINES = 40

#: The file that says which outputs a run wrote and which failed, with their tracebacks.
DELIVERY_FILE = "delivery.json"


class OutputsIncomplete(BeaconError):
    """Some outputs could not be written. Everything else was, and ``written`` says what."""

    def __init__(self, failures: list[dict[str, str]], written: dict[str, Path]) -> None:
        self.failures = failures
        self.written = written
        parts = ", ".join(failure["part"] for failure in failures)
        first = failures[0]["error"] if failures else ""
        super().__init__(f"outputs incomplete: {parts} could not be written ({first})")


def traceback_tail(text: str, lines: int = TRACEBACK_LINES) -> str:
    """The last ``lines`` lines of a traceback, where the cause is."""
    return "\n".join(text.rstrip("\n").splitlines()[-lines:])


def write_outputs(run: FullRun, out_dir: str | Path, model: str | None = None) -> dict[str, Path]:
    """Write what a person can open without the process that produced it.

    The ranking as a table and as geometry, a map, the full sweep record, what each choice did
    and how the gate routed it (``choice_effects.json``), the manifest, and a report in plain
    language. The map is drawn from the geometry the agent already fetched rather than from a
    fresh request, so it cannot disagree with the numbers it draws, and it is drawn in every
    ranking run, so every run has one system map that looks the same. The figures the agent saved
    in its workspace are copied to ``agent_figures/`` and registered beside it.

    The transcript and the manifest are written first, before anything that can fail, so every
    run can be diagnosed, and both are written again at the end with everything that happened.
    Each other part is written on its own: one that raises is recorded, with its traceback, in
    the manifest's notes and in ``delivery.json``, and the parts after it are still written.
    ``delivery.json`` lists what was written and what failed. When any part failed, this raises
    :class:`OutputsIncomplete` after everything else has been written.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    failures: list[dict[str, str]] = []
    #: A plain-arm run has no sweep, floor, review or trade-off to write, and says which arm it
    #: is in every file that carries metadata. A BEACON run's files are written as they always
    #: were.
    plain = _is_plain(run)

    @contextlib.contextmanager
    def part(name: str) -> Any:
        try:
            yield
        except Exception as exc:  # noqa: BLE001 -- recorded, and the other parts still run
            error = f"{type(exc).__name__}: {exc}"[:500]
            failures.append({
                "part": name,
                "error": error,
                "traceback": traceback_tail(traceback.format_exc()),
            })
            run.manifest.note(f"outputs: {name} could not be written ({error})"[:300])

    def write_manifest() -> Path:
        manifest_path = directory / f"manifest-{run.manifest.run_id}.json"
        record = (
            {**run.manifest.to_dict(), "arm": run.arm} if plain else run.manifest.to_dict()
        )
        manifest_path.write_text(json.dumps(record, indent=2, default=str))
        return manifest_path

    def write_records() -> None:
        from beacon.agent.runlog import write_run_log

        for name, write in (
            ("transcript", lambda: write_run_log(run, directory, model=model)),
            ("manifest", write_manifest),
        ):
            before = len(failures)
            with part(name):
                written[name] = write()
            if len(failures) == before:
                # Written now, so an earlier failure to write it no longer leaves it missing.
                failures[:] = [f for f in failures if f["part"] != name]

    # Every defect found in this system so far was found by watching a live run, and a run that
    # failed while writing its outputs used to leave neither record behind. Both go first.
    write_records()

    ranking = run.analyst.ranking
    with part("ranking"):
        path = directory / "ranking.csv"
        ranking.to_csv(path, index=False)
        written["ranking"] = path

    # The delivered answer's own description, kept in the run directory rather than left in the
    # workspace. The sweep re-executes the analysis once per configuration and each execution
    # rewrites the workspace's result files, so after a run those hold the last configuration's
    # output rather than the answer that was delivered. Anything reading them afterwards -- a
    # report, an audit, a person -- would be reading a different analysis.
    with part("answer"):
        answer_path = directory / "answer.json"
        answer = dict(run.analyst.result_meta)
        if plain:
            answer["arm"] = run.arm
        answer_path.write_text(json.dumps(answer, indent=2, default=str))
        written["answer"] = answer_path

    # The floor is a distribution over a thousand resampling draws, and the report quotes one
    # number out of it. Written whole because the two things anyone does with a floor need the
    # rest: drawing it as a band rather than a line, which is what it is, and checking that the
    # quoted figure is the one the run claims. Neither is possible from a scalar in prose.
    if run.floor_detail:
        with part("noise_floor"):
            floor_path = directory / "noise_floor.json"
            floor_path.write_text(json.dumps(run.floor_detail, indent=2, default=str))
            written["noise_floor"] = floor_path

    # Same reasoning as the floor: the report quotes a handful of numbers out of a per-group
    # distribution, and anyone auditing which groups the discretion moved needs the rest.
    if run.equity:
        with part("equity_spread"):
            from dataclasses import asdict, is_dataclass

            equity_path = directory / "equity_spread.json"
            equity_path.write_text(
                json.dumps(
                    {
                        key: (asdict(value) if is_dataclass(value) else value)
                        for key, value in run.equity.items()
                    },
                    indent=2,
                    default=str,
                )
            )
            written["equity_spread"] = equity_path

    # The priority set now exists on disk, so the run has delivered. Set here because this is
    # where it becomes true: a run that reports itself as having produced nothing, while shipping
    # a ranking, a map and a report, teaches a reader to ignore the field.
    run.manifest.delivered = "ranking" in written and "answer" in written

    # The agent saves its figures in its workspace, which is not this directory, so they are
    # copied here. This runs after its loop and before any figure of ours is written below.
    drawn_by_agent: list[Path] = []
    with part("agent_figures"):
        drawn_by_agent = _copy_agent_figures(run, directory)

        # Registered before and outside the geometry branch. Nested inside it, a run whose units
        # could not be matched to a staged layer -- which is a fact about OUR map, not about the
        # agent's -- silently showed none of the figures the agent drew. One live run produced
        # three good ones and displayed nothing.
        if drawn_by_agent:
            written["map"] = drawn_by_agent[0]
            for extra, path in enumerate(drawn_by_agent[1:], start=2):
                written[f"figure {extra}"] = path
            # Deliberately NOT a "map:" note. The report renders those under "Outputs that
            # could not be produced", and the agent drawing its own figures is the intended
            # path, not a failure -- filing it there reads as though something went wrong on
            # every good run.
            run.manifest.notes.append(
                f"figures: drawn by the agent for this question, copied to {AGENT_FIGURES}/ -- "
                + ", ".join(p.name for p in drawn_by_agent)
            )

    # The size of the priority set the map marks: the grading's own, or the plain arm's.
    k = run.verified.k if run.verified is not None else int(run.k or 20)

    with part("maps"):
        geometry = _geometry_for(run)
        if geometry is not None:
            joined = geometry.merge(ranking, on="unit", how="left")
            gj = directory / "ranking.geojson"
            joined.to_file(gj, driver="GeoJSON")
            written["geojson"] = gj

            top = joined.nlargest(k, "score")
            tj = directory / f"priority_top{k}.geojson"
            top.to_file(tj, driver="GeoJSON")
            written["priority"] = tj

            try:
                # Also when the agent drew figures of its own. Runs are read and compared side
                # by side, and that needs one map drawn the same way in every run; the agent's
                # figures are what it chose to show for this question, and they go beside this
                # one, under "figure 1" onwards, rather than instead of it.
                png = _write_map(joined, directory / "priority_map.png", run.manifest.prompt, k)
                if png:
                    if drawn_by_agent:
                        written["figure 1"] = drawn_by_agent[0]
                    written["map"] = png
            except Exception as exc:  # noqa: BLE001 -- a missing figure must not lose the data
                # Recorded, not swallowed. Silently, this left the run shipping the sweep's
                # frequency map as its only figure, which reads as though the diagnostic were
                # the finding. The report's "Outputs that could not be produced" section reads
                # this.
                run.manifest.notes.append(
                    f"map: the priority map could not be drawn ({type(exc).__name__}: {exc})"
                )

            # What the sweep found: the plain arm has none of it to draw.
            if not plain:
                try:
                    frequency = geometry.copy()
                    frequency["selected_share"] = (
                        frequency["unit"].map(run.verified.selection_frequency).fillna(0.0)
                    )
                    plural = _unit_word(run)
                    written["frequency_map"] = _write_frequency_map(
                        frequency,
                        directory / "selection_frequency_map.png",
                        run.verified.configurations,
                        unit_word=plural[:-1] if plural.endswith("s") else plural,
                    )
                except Exception as exc:  # noqa: BLE001 -- a supplementary map, noted when missing
                    run.manifest.notes.append(
                        "map: the selection frequency map could not be drawn "
                        f"({type(exc).__name__}: {exc})"
                    )

                try:
                    written.update(_write_alternative_maps(run, geometry, directory))
                except Exception as exc:  # noqa: BLE001 -- a supplementary map, noted when missing
                    run.manifest.notes.append(
                        f"map: the alternatives maps could not be drawn ({type(exc).__name__}: {exc})"
                    )

    with part("report"):
        report_path = directory / "report.md"
        report_path.write_text(_report(run))
        written["report"] = report_path

    if not plain:
        # The review is written as its own two artefacts as well as being embedded in the report.
        # The JSON is what a calibration pass reads: every check carries a stable id and an
        # ``expert_agrees`` slot, so several people marking the same run produce comparable rows
        # without anyone hand-transcribing findings out of prose. The markdown is the same
        # assessment for a person who is not going to open a JSON file.
        with part("review"):
            from beacon.agent.verify import inert_choices

            assessment = review_of(
                run,
                extra_findings=inert_choices(
                    run.sweep, run.manifest, run.analysis_code, run.verified.k
                ),
            )
            review_path = directory / "review.json"
            review_path.write_text(json.dumps(assessment.to_dict(), indent=2, default=str))
            written["review"] = review_path
            review_md = directory / "review.md"
            review_md.write_text(assessment.to_markdown())
            written["review_md"] = review_md

        with part("sweep"):
            import pandas as pd

            sweep_rows = sweep_table_rows(run.sweep.results, run.verified.k)
            sweep_path = directory / "sweep.csv"
            pd.DataFrame(sweep_rows).to_csv(sweep_path, index=False)
            written["sweep"] = sweep_path

            # The same rows with every unit of each configuration's ranking, for choosing among
            # the replayed alternatives afterwards: the top k alone cannot say where a unit that
            # missed the cut stood.
            full_path = directory / "sweep_full.csv.gz"
            write_sweep_full(full_path, sweep_full_rows(run.sweep.results, run.verified.k))
            written["sweep_full"] = full_path

        # What each choice did and how the gate routed it, for whoever reads the run afterwards. Read
        # back instead of worked out again from the sweep and the report, which can disagree with the
        # gate. Never part of what an expert is shown: it says how the run was routed.
        with part("choice_effects"):
            effects_path = directory / "choice_effects.json"
            effects_path.write_text(json.dumps(choice_effects(run), indent=2))
            written["choice_effects"] = effects_path

    # The frontier and the curve it implies.
    trade = getattr(run, "tradeoff", None)
    if trade is not None and getattr(trade, "sweep", None):
        try:
            import pandas as _pd

            names = [str(o["name"]) for o in trade.objectives]
            rows = [
                {
                    "weight_on_" + names[0].replace(" ", "_"): point.weight,
                    **{f"achieved_{n.replace(' ', '_')}": point.achieved.get(n) for n in names},
                    "selected": "|".join(point.selected),
                }
                for point in trade.sweep
            ]
            curve_path = directory / "tradeoff.csv"
            _pd.DataFrame(rows).to_csv(curve_path, index=False)
            written["tradeoff"] = curve_path

            png = _write_tradeoff_curve(trade, directory / "tradeoff_curve.png")
            if png:
                written["tradeoff_curve"] = png
        except Exception as exc:  # noqa: BLE001
            run.manifest.notes.append(
                f"tradeoff: the curve could not be written ({type(exc).__name__}: {exc})"
            )

    # Again, now with every note this function added and the delivered flag set.
    write_records()

    try:
        delivery_path = directory / DELIVERY_FILE
        delivery = {
            "complete": not failures,
            "written": {name: Path(path).name for name, path in sorted(written.items())},
            "failed": failures,
        }
        if plain:
            delivery["arm"] = run.arm
        delivery_path.write_text(json.dumps(delivery, indent=2))
        written["delivery"] = delivery_path
    except Exception:  # noqa: BLE001 -- the manifest and the batch record still say what failed
        traceback.print_exc()

    if failures:
        raise OutputsIncomplete(failures, written)
    return written
