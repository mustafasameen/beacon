"""Re-run the agent's own analysis under different values for the choices it recorded.

Nothing downstream of the agent works without this. The sensitivity decomposition needs the
ranking recomputed under every combination of the alternatives the agent named; the gate needs
those effect sizes to decide what a person should be asked; the human-in-the-loop questions need
to say which units enter and leave under each option. All of it reduces to one capability: run
the analysis again, changed in exactly one respect, and see what moved.

The mechanism is deliberately not "ask the model to do it again". A second model call would vary
in ways nobody asked about, and a difference between two rankings would no longer be attributable
to the choice under test. Instead the agent's *code* is kept and re-executed unchanged, with the
values it reads through ``beacon_ws.choice`` rewritten between runs. The only thing that differs
between two replays is the one value being varied, which is what makes the attribution sound.

This is also why the system prompt insists the agent read discretionary values through
``beacon_ws.choice`` rather than writing them as literals: a literal cannot be varied, so the
choice it represents silently drops out of the analysis and is reported as having no effect --
the same failure mode as recording a choice with no alternatives.

Design lineage: Makes designed stage 7 (Measure) possible against generated code. The design assumed
the analysis was written in advance and could simply be re-run; this re-runs one the agent wrote.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import tempfile
import contextlib
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from beacon.agent.workspace import Workspace, figure_files
from beacon.errors import BeaconError
from beacon.manifest import Choice, Manifest
from beacon.sandbox import ExecutionSandbox

#: Configurations a single sweep will execute before refusing. The product grows multiplicatively
#: and the agent is thorough: two live runs produced designs of 2,000 and 2,160 configurations
#: from five and six choices respectively, because each carried four or five alternatives.
#:
#: The bound is set where it is because one replay costs roughly half a second and six choices
#: with two alternatives each -- what the system prompt now asks for -- is 729 executions, a few
#: minutes. Anything materially larger is a design nobody chose deliberately, and refusing
#: loudly beats discovering the cost after an hour of sandbox time.
MAX_CONFIGURATIONS = 1_000

#: The workspace files that describe the answer an analysis delivered: its result files, and the
#: choices file that selected the configuration it ran under. Every configuration a sweep runs
#: rewrites them, so :func:`sweep` puts them back when it ends. The figures the analysis saved
#: (:func:`~beacon.agent.workspace.figure_files`) are kept and put back with them.
DELIVERED_STATE_FILES = ("result.csv", "result_meta.json", "objectives.csv", "choices.json")


def snapshot_delivered_state(workspace: Workspace) -> dict[str, bytes | None]:
    """The delivered answer's own files, held in memory across a sweep.

    Kept as bytes rather than re-derived: the point is to put back exactly what the analysis
    wrote, not a reconstruction that could differ in a column order or a float's last digit. The
    result files are there by name, ``None`` for one the answer had not written, and so is every
    figure the analysis had saved by then, because code that draws from a choice draws something
    else under each configuration the sweep tries.
    """
    snapshot: dict[str, bytes | None] = {}
    for name in DELIVERED_STATE_FILES:
        path = workspace.directory / name
        snapshot[name] = path.read_bytes() if path.is_file() else None
    for figure in figure_files(workspace.directory):
        snapshot[figure.name] = figure.read_bytes()
    return snapshot


def restore_delivered_state(workspace: Workspace, snapshot: dict[str, bytes | None]) -> None:
    """Put the delivered answer back, including deleting what it had not written.

    A file absent before the sweep and present after is the sweep's, not the answer's, and that
    holds for a figure saved under a name the delivered analysis did not use as it does for a
    result file. Pass a snapshot taken by :func:`snapshot_delivered_state`: it names every figure
    the delivered answer has, and any other figure in the workspace is removed.
    """
    for name, blob in snapshot.items():
        path = workspace.directory / name
        if blob is None:
            path.unlink(missing_ok=True)
        elif not (path.is_file() and path.read_bytes() == blob):
            path.write_bytes(blob)
    for figure in figure_files(workspace.directory):
        if figure.name not in snapshot:
            figure.unlink()


class ReplayError(BeaconError):
    """A replay could not be executed, or produced no ranking."""


@dataclass
class ReplayResult:
    """One execution of the agent's analysis under one assignment of its choices."""

    assignment: dict[str, Any]
    ranking: pd.DataFrame | None
    ok: bool
    stderr: str = ""
    seconds: float = 0.0
    #: Set when the analysis answered with a single number rather than a ranked set. The
    #: replay is identical either way; what differs is how far apart two answers are, which
    #: has no meaning across kinds and so is dispatched on this.
    value: float | None = None

    def top_k(self, k: int) -> list[str]:
        """The k highest-scoring unit identifiers, or an empty list for a failed replay."""
        if self.ranking is None or self.ranking.empty:
            return []
        column = "unit" if "unit" in self.ranking.columns else self.ranking.columns[0]
        return [str(g) for g in self.ranking[column].head(k)]

    def ranked_scores(self) -> list[str]:
        """The score each unit of :meth:`ranked_units` got, as text, in the same order.

        Empty for a failed replay and for a result that has no ``score`` column. A number is
        written as Python writes it (``0.5``, ``3.0``, ``nan``), so equal scores read as equal.
        """
        if self.ranking is None or self.ranking.empty or "score" not in self.ranking.columns:
            return []
        out = []
        for value in self.ranking["score"]:
            try:
                out.append(repr(float(value)))
            except (TypeError, ValueError):
                out.append(str(value))
        return out

    def ranked_units(self) -> list[str]:
        """Every unit of the ranking in rank order, or an empty list for a failed replay.

        What :meth:`top_k` takes the head of: the same column, in the order the analysis saved.
        """
        if self.ranking is None or self.ranking.empty:
            return []
        column = "unit" if "unit" in self.ranking.columns else self.ranking.columns[0]
        return [str(g) for g in self.ranking[column]]


@dataclass
class Sweep:
    """Every configuration executed, and the design that produced them."""

    factor_names: list[str]
    design: list[list[Any]]
    results: list[ReplayResult] = field(default_factory=list)
    #: Factors a screening pass pinned to their agent-chosen value because varying them one at a
    #: time did not move the ranking. They remain in ``factor_names`` with a single level, so the
    #: design stays a complete product and they are reported as having no effect -- which is what
    #: the screen measured. Empty when the complete product was executed directly.
    screened_out: list[str] = field(default_factory=list)
    #: Alternatives dropped to fit the configuration cap, as "choice (dropped 'value')". The
    #: multiverse actually executed is narrower than the one recorded, and a report that does
    #: not say so overstates what was examined.
    narrowed: list[str] = field(default_factory=list)
    #: How many configurations were executed at once. One means the serial path ran, either
    #: because the design was that small or because building the workers failed and it fell
    #: back. Recorded so a run that quietly lost its parallelism is visible rather than merely
    #: slow.
    workers_used: int = 1

    @property
    def failures(self) -> list[ReplayResult]:
        return [r for r in self.results if not r.ok]

    def selections(self, k: int) -> list[list[str]]:
        return [r.top_k(k) for r in self.results]


def levels_for(choice: Choice) -> list[Any]:
    """Every value one recorded choice could take: what was taken, then its alternatives.

    ``taken`` comes first so the agent's own configuration is the design's first cell, which
    makes it the natural reference to measure the others against.
    """
    levels = [choice.taken]
    for alternative in choice.alternatives:
        if alternative not in levels:
            levels.append(alternative)
    return levels


def replay_once(
    *,
    sandbox: ExecutionSandbox,
    workspace: Workspace,
    code: str,
    assignment: dict[str, Any],
) -> ReplayResult:
    """Execute ``code`` once with ``assignment`` in force, and read back what it produced.

    A replay that raises, or that exits cleanly without writing a ranking, is returned as a
    failed :class:`ReplayResult` rather than raising. One configuration failing is a finding
    about that configuration -- an alternative that turns out not to be computable is worth
    reporting -- and aborting the sweep on it would discard every other configuration's result.
    """
    workspace.write_choices(assignment)
    workspace.clear_result()
    result = sandbox.run(code)
    if not result.ok:
        return ReplayResult(
            assignment=assignment,
            ranking=None,
            ok=False,
            stderr=result.stderr[-2000:],
            seconds=result.seconds,
        )
    try:
        ranking = workspace.read_result()
        answer_value = workspace.result_meta().get("value")
    except (FileNotFoundError, ValueError) as exc:
        return ReplayResult(
            assignment=assignment,
            ranking=None,
            ok=False,
            stderr=f"executed cleanly but produced no usable ranking: {exc}",
            seconds=result.seconds,
        )
    return ReplayResult(
        assignment=assignment, ranking=ranking, ok=True, seconds=result.seconds,
        value=None if answer_value is None else float(answer_value),
    )


def _ranking_order(result: ReplayResult) -> tuple[str, ...]:
    """The full ordered list of units a replay produced, as a comparable signature.

    The whole order rather than a top-k, because the screen has no k to be told and a choice
    that only reorders positions 21 and 22 has still moved the ranking. A choice that changes
    scores without changing any position has not moved it, which is the right answer for a
    ranking.
    """
    if result.ranking is None or result.ranking.empty:
        return ()
    column = "unit" if "unit" in result.ranking.columns else result.ranking.columns[0]
    return tuple(str(unit) for unit in result.ranking[column])


def _screen(
    *,
    factor_names: Sequence[str],
    level_sets: Sequence[Sequence[Any]],
    run: Any,
    always_keep: frozenset[str] = frozenset(),
) -> tuple[list[list[Any]], list[str]]:
    """Find which choices move the ranking, one at a time, before the full product is built.

    The complete product over every recorded choice is what makes the decomposition exact, and
    it is also what makes it unaffordable: eight choices at three levels is 6,561 executions of
    the whole analysis, which on a real run is about ninety minutes of a person watching nothing
    happen. Almost all of that is spent on choices that turn out not to matter.

    So: vary each choice alone against the agent's own value for everything else -- one run per
    extra level, plus the baseline -- and keep only the choices whose ranking differs from the
    baseline's. Screening then analysing is standard practice (Morris before Sobol); what is
    specific here is that the survivors get the **complete** product rather than a sample, so
    the decomposition over them is still exact.

    A screened-out choice is **pinned to its baseline value rather than dropped**: it keeps its
    place in ``factor_names`` with a single level, so the design remains a complete product and
    the decomposition reports it as having no effect. That is precisely what the screen measured,
    and it keeps the choice visible in the report instead of quietly disappearing.

    **The limitation, stated because it is real.** A one-at-a-time screen cannot see a pair of
    choices that each do nothing alone and something together. ``test_measure_sobol`` validates
    the decomposition against exactly that case -- XOR, first-order 0.000 and total effect 1.000
    -- and this screen would drop both of its factors. Interactions of that shape are rare in a
    weighted composite, where the parts mostly add, but "rare" is not "impossible" and a run
    that screened is a run whose interaction structure was not examined. ``Sweep.screened_out``
    records which choices were pinned so a report can say so rather than implying the product
    was complete.

    Choices named in ``always_keep`` are never screened out. A choice tagged with a family of the
    run's evidence is one that evidence-guided resolution must be able to set, together with the
    other tagged choices; an exposure weight and the vulnerability measure it multiplies are the
    common case, where the measure moves nothing at the agent's weight of 1.0 and everything at
    0.7. A one-at-a-time screen would pin the measure, and the resolved combination would then
    have no replayed configuration.
    """
    baseline = [levels[0] for levels in level_sets]
    baseline_result = run(baseline)
    if not baseline_result.ok:
        # Without this, a broken analysis screens every choice out: the baseline order is empty,
        # every probe is equally empty, nothing "moves", and the run reports that no choice
        # matters. That is the most confident possible statement of nothing.
        raise ReplayError(
            "the analysis does not run at the agent's own values, so there is no baseline to "
            "screen choices against. Every alternative would appear to change nothing, and the "
            f"run would report that no choice matters.\n\n{baseline_result.stderr[-800:]}"
        )
    reference = _ranking_order(baseline_result)

    kept: list[list[Any]] = []
    screened_out: list[str] = []
    for position, levels in enumerate(level_sets):
        if factor_names[position] in always_keep:
            kept.append(list(levels))
            continue
        moved = False
        for level in levels[1:]:
            probe = list(baseline)
            probe[position] = level
            probed = run(probe)
            # A crashing alternative is kept, not screened out: "this option cannot be computed"
            # is a consequence a person is entitled to see, and Consequence.uncomputable exists
            # downstream to render exactly that.
            if not probed.ok or _ranking_order(probed) != reference:
                moved = True
                break
        if moved:
            kept.append(list(levels))
        else:
            kept.append([baseline[position]])
            screened_out.append(factor_names[position])
    return kept, screened_out


def _default_workers() -> int:
    """How many configurations to execute at once.

    Each one re-runs the whole analysis in its own process and they never interact, so the
    only thing that ever serialised them was the single workspace directory they wrote their
    assignment and read their result through. Left at one core, a 324-configuration design is
    minutes of a person watching nothing happen.

    Conservative by default: every configuration's process is allowed 2 GB, so the count is
    held well below the core count rather than at it. ``BEACON_SWEEP_WORKERS`` overrides.
    """
    raw = os.environ.get("BEACON_SWEEP_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, min(6, (os.cpu_count() or 1) - 2))


@contextlib.contextmanager
def _worker_slots(workspace: Workspace, sandbox: ExecutionSandbox, workers: int) -> Any:
    """One workspace directory and sandbox per worker, all reading the same staged layers.

    Threads rather than processes, because every configuration's real work already happens in
    a subprocess: the pool only has to keep several of those in flight, and a thread waiting on
    one holds no lock worth having. Processes would also mean re-importing the caller's main
    module in every worker, which turns any script without a main guard into a fork bomb.

    The staged layers are opened read-only by all of them and are linked, never copied. What each
    worker needs of its own is the helper module, the assignment it is running, the result that
    assignment writes, and a copy of any other file the analysis may write again.
    """
    recorded = json.loads((workspace.directory / "layers.json").read_text())
    absolute: dict[str, Any] = {}
    for name, entry in recorded.items():
        entry = dict(entry)
        path = Path(entry.get("path", ""))
        if not path.is_absolute():
            path = (workspace.directory / path).resolve()
        if not path.exists():
            raise ReplayError(f"staged layer {name!r} is not on disk at {path}")
        entry["path"] = str(path)
        absolute[name] = entry
    index_json = json.dumps(absolute, indent=2)
    staged = {Path(entry["path"]).resolve() for entry in absolute.values()}

    # Everything a worker's directory must look like the real workspace for, beyond the index.
    # Analysis code is written by a model and does not always go through the helper: it opens
    # 'tracts.parquet' by name against its working directory, or writes a figure beside it. A
    # worker holding only the index breaks exactly those lines, and the run then reports every
    # configuration as failed. Staged layers are linked rather than copied, so this stays cheap.
    written_per_run = {
        "layers.json", "beacon_ws.py", "choices.json", "result.csv", "result_meta.json",
        "objectives.csv", "run-state.json",
    }
    to_link = [
        entry for entry in sorted(workspace.directory.iterdir())
        if entry.is_file() and entry.name not in written_per_run
    ]

    root = Path(tempfile.mkdtemp(prefix="beacon-sweep-"))
    with contextlib.ExitStack() as stack:
        slots = []
        for index in range(workers):
            directory = root / f"w{index}"
            directory.mkdir(parents=True, exist_ok=True)
            for source in to_link:
                link = directory / source.name
                if link.exists():
                    continue
                # Staged layers are only ever read, so they are linked; anything else in the
                # workspace (a figure, a note) may be written again by the replay, and a write
                # through a link would change the delivered run's own file, so it is copied.
                if source.resolve() in staged:
                    try:
                        link.symlink_to(source.resolve())
                        continue
                    except OSError:
                        pass
                shutil.copy2(source, link)
            (directory / "layers.json").write_text(index_json)
            worker_sandbox = stack.enter_context(ExecutionSandbox(
                timeout=sandbox.timeout,
                max_memory_mb=sandbox.max_memory_mb,
                max_output_bytes=sandbox.max_output_bytes,
                allow_network=sandbox.allow_network,
                workdir=directory,
                # A worker is confined when the sandbox it stands in for is. It reads the staged
                # layers through links into the run's own workspace, so that directory (and
                # wherever a layer is staged) is readable to it and writable to nobody.
                confine_files=sandbox.confine_files,
                extra_read_roots=[
                    *sandbox.extra_read_roots,
                    str(workspace.directory.resolve()),
                    *sorted({str(Path(entry["path"]).resolve().parent) for entry in absolute.values()}),
                ],
            ))
            slots.append((Workspace(directory), worker_sandbox))
        try:
            yield slots
        finally:
            shutil.rmtree(root, ignore_errors=True)



@contextlib.contextmanager
def layer_worker_slots(
    workspace: Workspace,
    sandbox: ExecutionSandbox,
    workers: int,
    layer_file: str | Sequence[str],
) -> Any:
    """Worker slots as :func:`_worker_slots` builds them, each with its own copy of some layers.

    The sweep's workers share every staged layer through links and an index of absolute paths,
    so a worker that rewrote a layer would rewrite the delivered run's own file. For replays that
    change layers, each worker gets files of its own under the same names and its index points
    there; everything else stays shared and read-only. ``layer_file`` is one file name or several.
    """
    files = [layer_file] if isinstance(layer_file, str) else list(layer_file)
    with _worker_slots(workspace, sandbox, workers) as slots:
        for worker_workspace, _worker_sandbox in slots:
            index_path = worker_workspace.directory / "layers.json"
            index = json.loads(index_path.read_text())
            for name in files:
                own = worker_workspace.directory / name
                if own.is_symlink() or own.exists():
                    own.unlink()
                shutil.copy2(workspace.directory / name, own)
                for entry in index.values():
                    if Path(entry.get("path", "")).name == name:
                        entry["path"] = str(own)
            index_path.write_text(json.dumps(index, indent=2))
        yield slots

def _execute_design(
    *,
    design: list[list[Any]],
    factor_names: Sequence[str],
    workspace: Workspace,
    sandbox: ExecutionSandbox,
    code: str,
    on_progress: Any,
) -> tuple[list[ReplayResult], int]:
    """Run every configuration, several at a time when there is more than one worker.

    Returns the results in design order, whatever order they finished in, because the
    decomposition reads them positionally against the design.

    Falls back to running them one at a time if the workers cannot be built or a worker
    fails outright: a slow sensitivity analysis is worth having and a missing one is not.
    """
    total = len(design)

    def _serial() -> list[ReplayResult]:
        out = []
        for index, combo in enumerate(design, start=1):
            out.append(replay_once(
                sandbox=sandbox, workspace=workspace, code=code,
                assignment=dict(zip(factor_names, combo)),
            ))
            if on_progress is not None:
                on_progress(index, total)
        return out

    workers = min(_default_workers(), total)
    if workers <= 1:
        return _serial(), 1

    try:
        with _worker_slots(workspace, sandbox, workers) as slots:
            free: queue.Queue = queue.Queue()
            for slot in slots:
                free.put(slot)
            results: list[ReplayResult | None] = [None] * total

            def _one(position: int, combo: Sequence[Any]) -> tuple[int, ReplayResult]:
                worker_workspace, worker_sandbox = free.get()
                try:
                    return position, replay_once(
                        sandbox=worker_sandbox, workspace=worker_workspace, code=code,
                        assignment=dict(zip(factor_names, combo)),
                    )
                finally:
                    free.put((worker_workspace, worker_sandbox))

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_one, position, combo)
                    for position, combo in enumerate(design)
                ]
                finished = 0
                for future in as_completed(futures):
                    position, result = future.result()
                    results[position] = result
                    finished += 1
                    if on_progress is not None:
                        on_progress(finished, total)
        if any(result is None for result in results):
            raise ReplayError("a worker returned no result")
        return [r for r in results if r is not None], workers
    except Exception:  # noqa: BLE001 -- see the docstring: never lose the analysis over this
        return _serial(), 1


def sweep(
    *,
    sandbox: ExecutionSandbox,
    workspace: Workspace,
    code: str,
    choices: Sequence[Choice],
    max_configurations: int = MAX_CONFIGURATIONS,
    on_progress: Any = None,
) -> Sweep:
    """Execute the agent's analysis over the complete product of its recorded alternatives.

    Complete rather than sampled, because the factors are categorical and few: enumerating the
    product makes the variance decomposition exact rather than estimated, with no convergence
    question to argue about (see :func:`beacon.measure.sensitivity.exact_sobol_indices`). A
    choice recorded with no alternatives contributes one level and therefore no variance, which
    is the correct treatment of something that was never actually in question.
    """
    varying = [c for c in choices if levels_for(c)]
    if not varying:
        raise ReplayError(
            "no recorded choices to vary, so there is nothing to measure. The agent records "
            "choices through record_choice; a run that recorded none has nothing whose effect "
            "on the ranking can be reported."
        )

    # Every configuration rewrites the workspace's result and choices files, so without this the
    # workspace would end the sweep describing whichever configuration ran last, not the delivered
    # answer. Doing it here covers every caller: the run, the chat follow-up, and ``reverify``.
    delivered_state = snapshot_delivered_state(workspace)
    try:
        factor_names = [c.name for c in varying]
        level_sets = [levels_for(c) for c in varying]
        total = 1
        for levels in level_sets:
            total *= len(levels)
        def _run(combo: Sequence[Any]) -> ReplayResult:
            return replay_once(
                sandbox=sandbox,
                workspace=workspace,
                code=code,
                assignment=dict(zip(factor_names, combo)),
            )

        screened_out: list[str] = []
        narrowed: list[str] = []
        # Choices tagged with an evidence family are kept through the screen and narrowed last, so
        # the combination evidence-guided resolution selects has a replayed configuration.
        tagged = frozenset(c.name for c in varying if getattr(c, "evidence_family", None))
        if total > max_configurations:
            level_sets, screened_out = _screen(
                factor_names=factor_names, level_sets=level_sets, run=_run, always_keep=tagged
            )
            total = 1
            for levels in level_sets:
                total *= len(levels)
            # Still too large: narrow the widest factors rather than refuse. Refusing produced no
            # sensitivity analysis at all, which is worse than one that says what it left out --
            # and the choices reaching this point are exactly the ones the screen showed DO move
            # the ranking, so throwing the whole design away discards the finding. Alternatives
            # are dropped from the end, never the value the analysis actually took, and every drop
            # is recorded so the report can say the multiverse was narrowed and by how much.
            while total > max_configurations:
                # Untagged choices are narrowed first; a tagged one only when no untagged choice
                # has more than two levels left.
                narrowable = [i for i in range(len(level_sets)) if len(level_sets[i]) > 2]
                untagged = [i for i in narrowable if factor_names[i] not in tagged]
                pool = untagged or narrowable
                if not pool:
                    break
                widest = max(pool, key=lambda i: len(level_sets[i]))
                dropped = level_sets[widest][-1]
                level_sets[widest] = level_sets[widest][:-1]
                narrowed.append(f"{factor_names[widest]} (dropped {dropped!r})")
                total = 1
                for levels in level_sets:
                    total *= len(levels)

            if total > max_configurations:
                sizes = ", ".join(
                    f"{n} x{len(v)}" for n, v in zip(factor_names, level_sets) if len(v) > 1
                )
                raise ReplayError(
                    f"even after screening and narrowing every choice to two alternatives, the "
                    f"design is {total:,} configurations ({sizes}), above the "
                    f"{max_configurations:,} this sweep will execute. Each configuration re-runs "
                    "the whole analysis, so the cost is real rather than notional. Raise "
                    "max_configurations deliberately, or record fewer choices."
                )

        design = [list(combo) for combo in itertools.product(*level_sets)]
        # Report as it goes. The sweep makes no tool calls, so a progress feed that hooks tool calls
        # shows nothing for its whole duration -- three and a half minutes of a finished-looking
        # screen on one run, ninety on a large design. A person watching cannot tell that from a
        # hang.
        results, workers_used = _execute_design(
            design=design, factor_names=factor_names, workspace=workspace, sandbox=sandbox,
            code=code, on_progress=on_progress,
        )
        return Sweep(
            factor_names=factor_names,
            design=design,
            results=results,
            screened_out=screened_out,
            narrowed=narrowed,
            workers_used=workers_used,
        )
    finally:
        restore_delivered_state(workspace, delivered_state)


@dataclass
class ReplayEquality:
    """Whether replaying the analysis at its own taken values reproduces the delivered answer.

    This is condition B2 of the decision record: every replayed movement is a statement about the
    delivered program only if that program, run again with every choice at the value it took,
    gives back the answer that was delivered. ``verdict`` is ``"pass"``, ``"fail"``, or
    ``"not checked"`` (the delivered ranking was not supplied, or no replayed configuration holds
    every choice at its taken value). A fail is recorded with what differed; nothing routes on it,
    so it has to be read where it is written (the manifest, ``choice_effects.json``, the review).
    """

    verdict: str
    k: int | None = None
    #: Why, in a sentence: what was compared, or why it could not be.
    reason: str = ""
    #: Units in the delivered priority set and not in the replayed one, and the reverse.
    only_delivered: list[str] = field(default_factory=list)
    only_replayed: list[str] = field(default_factory=list)
    #: A pass whose two priority sets differ only in which of several units tied on the score at
    #: the cut were taken. The override check (``orchestrate.redeliver_under``) reads the same
    #: situation the same way: the rankings are the same, in a different order among equal scores.
    tie_order_only: bool = False

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    @property
    def failed(self) -> bool:
        return self.verdict == "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "k": self.k,
            "reason": self.reason,
            "only_delivered": list(self.only_delivered),
            "only_replayed": list(self.only_replayed),
            "tie_order_only": self.tie_order_only,
        }


def _score_signature(frame: Any) -> Any:
    """Every unit with its score to nine decimals, order ignored.

    The comparison :func:`beacon.agent.orchestrate._ranking_signature` makes for the override
    check, so two rankings that differ only in the order of units tied on a score, or in the
    last digits of a float, compare as the same. ``None`` for a frame it cannot read.
    """
    try:
        columns = list(frame.columns)
        unit = "unit" if "unit" in columns else columns[0]
        rows = [
            (str(u), round(float(v), 9) if v == v else None)
            for u, v in zip(frame[unit], frame["score"])
        ]
        return tuple(sorted(rows, key=lambda row: (row[0], repr(row[1]))))
    except Exception:  # noqa: BLE001 -- an unreadable frame compares as different
        return None


def check_replay_equality(
    sweep: Sweep, taken: dict[str, Any], delivered: Any, k: int
) -> ReplayEquality:
    """Compare the replay at the taken configuration with the answer the run delivered.

    ``taken`` maps a choice name to the value the delivered analysis took; the replayed
    configuration compared is the one that holds every swept choice at that value. The delivered
    answer is ``delivered``, the ranking the agent saved. For a set of units the two priority sets
    (the first ``k`` units of each) must be the same, or the rankings the same up to the order of
    units tied on a score (see :func:`_score_signature`); for a single number the two numbers
    must agree to a relative 1e-9. A replay that did not run at the taken configuration is a fail:
    the delivered program does not reproduce itself.
    """
    if delivered is None or len(delivered) == 0:
        return ReplayEquality("not checked", k, "no delivered ranking was supplied to compare with")
    position = next(
        (
            i for i, (row, result) in enumerate(zip(sweep.design, sweep.results))
            if all(
                name not in taken or row[j] == taken[name]
                for j, name in enumerate(sweep.factor_names)
            )
        ),
        None,
    )
    if position is None:
        return ReplayEquality(
            "not checked", k, "no replayed configuration holds every choice at its taken value"
        )
    result = sweep.results[position]
    if not result.ok:
        return ReplayEquality(
            "fail", k,
            "the analysis failed when replayed at its own taken values, so the replay cannot "
            f"reproduce the delivered answer: {result.stderr.strip()[-300:] or 'no output'}",
        )

    if result.value is not None:
        try:
            wanted = float(delivered["score"].iloc[0])
        except Exception:  # noqa: BLE001
            return ReplayEquality("not checked", k, "the delivered number could not be read")
        if abs(result.value - wanted) <= 1e-9 * max(1.0, abs(result.value), abs(wanted)):
            return ReplayEquality("pass", k, "the replayed number equals the delivered number")
        return ReplayEquality(
            "fail", k,
            f"the replay at the taken values gives {result.value!r} and the delivered number is "
            f"{wanted!r}",
        )

    delivered_top = ReplayResult(assignment={}, ranking=delivered, ok=True).top_k(k)
    replayed_top = result.top_k(k)
    if set(delivered_top) == set(replayed_top):
        return ReplayEquality("pass", k, f"the same {len(set(delivered_top))} units in both")
    signature = _score_signature(delivered)
    if signature is not None and signature == _score_signature(result.ranking):
        return ReplayEquality(
            "pass", k,
            "the two rankings are the same apart from the order of units tied on a score at the "
            "cut",
            tie_order_only=True,
        )
    only_delivered = sorted(set(delivered_top) - set(replayed_top))
    only_replayed = sorted(set(replayed_top) - set(delivered_top))
    return ReplayEquality(
        "fail", k,
        f"the replay at the taken values selects a different priority set than the one "
        f"delivered: {len(only_delivered)} unit(s) only in the delivered set, "
        f"{len(only_replayed)} only in the replayed one",
        only_delivered=only_delivered, only_replayed=only_replayed,
    )


def choices_from(manifest: Manifest, *, stage: str | None = None) -> list[Choice]:
    """The recorded choices a sweep should vary, optionally limited to one stage."""
    return [c for c in manifest.choices if stage is None or c.stage == stage]
