"""Command-line interface for beacon.

Four subcommands. ``sources`` lists what the source registry knows about. ``check``
probes those sources live and reports whether each one actually answered, validating
the parsed body rather than trusting the HTTP status code. ``run`` drives the agent
end to end for a prompt, printing the resolved frame, the
priority set, and everything the run decided about its own choices. ``manifest`` turns
a written run record back into something a person can read.

The source registry lives under ``beacon.sources``, which is being built separately and
may not import cleanly at any given moment. Every use of it here is defensive: import
failures and interface surprises are reported as a clear message, never a crash.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from beacon import config
from beacon.manifest import Manifest
from beacon.contracts import Analysis, Decision, Finding, Frame

# ------------------------------------------------------------------------------------
# small shared helpers
# ------------------------------------------------------------------------------------


def _short(text: str, limit: int = 68) -> str:
    """Keep a table readable. An error body can run to hundreds of characters."""
    collapsed = " ".join(str(text).split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """Print a plain fixed-width table. No colour, no box drawing, safe to pipe."""
    widths = [len(str(h)) for h in headers]
    str_rows = [[str(cell) for cell in row] for row in rows]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths))

    print(fmt(list(headers)))
    print("  ".join("-" * w for w in widths))
    for row in str_rows:
        print(fmt(row))


# ------------------------------------------------------------------------------------
# beacon.sources access -- always defensive, this package is being built concurrently
# ------------------------------------------------------------------------------------


def load_registered_sources() -> list[Any] | None:
    """Import beacon.sources and return what its registry has registered.

    Returns None, after printing a clear message to stderr, if the sources package
    cannot be imported yet or its registry does not expose the expected entry point.
    A failure here must never look like a traceback: the package is under active,
    concurrent development and may be mid-edit at any given moment.
    """
    try:
        import beacon.sources  # noqa: F401 -- imported for any registration side effect
        from beacon.sources import registry
    except Exception as exc:  # noqa: BLE001 -- deliberately broad, see docstring
        print(f"beacon.sources is not available: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None

    try:
        entries = list(registry.registered())
    except Exception as exc:  # noqa: BLE001
        print(
            f"beacon.sources.registry.registered() failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None

    return entries


# ------------------------------------------------------------------------------------
# endpoint liveness probing -- shared by `beacon check` and scripts/check_endpoints.py
# ------------------------------------------------------------------------------------


def cmd_sources(args: argparse.Namespace) -> int:
    """List every registered data source."""
    try:
        from beacon.probe import describe_sources
    except Exception as exc:  # noqa: BLE001
        print(f"could not load the source registry: {type(exc).__name__}: {exc}")
        return 1

    import beacon.sources  # noqa: F401  - importing registers every source

    infos = describe_sources()
    if not infos:
        print("no sources registered")
        return 0
    _print_table(
        ["name", "needs key", "type", "description"],
        [
            [i.name, "yes" if i.requires_key else "no", i.expects, i.description]
            for i in infos
        ],
    )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Probe every registered source for liveness, through the real fetch path."""
    try:
        import beacon.sources  # noqa: F401  - importing registers every source
        from beacon.manifest import Manifest as _Manifest
        from beacon.probe import probe_all
    except Exception as exc:  # noqa: BLE001
        print(f"could not load the source registry: {type(exc).__name__}: {exc}")
        return 1

    manifest = _Manifest(prompt="beacon check")
    fetches = probe_all(manifest, timeout=args.timeout)
    if not fetches:
        print("no sources registered")
        return 0

    live = sum(1 for f in fetches if f.ok)
    blocking = [f for f in fetches if not f.ok and not f.optional]
    print(f"{live}/{len(fetches)} live\n")
    _print_table(
        ["name", "live", "detail", "seconds"],
        [
            [
                f.source,
                "yes" if f.ok else "no",
                _short(f"{f.n_records} record(s)" if f.ok else (f.error or "failed")),
                f"{f.seconds:.2f}",
            ]
            for f in fetches
        ],
    )
    if blocking:
        print(f"\n{len(blocking)} required source(s) unavailable")
        return 1
    if live < len(fetches):
        print(f"\n{len(fetches) - live} optional source(s) unavailable; a run would proceed "
              "with a stated reduction")
    return 0


# ------------------------------------------------------------------------------------
# `beacon run` -- printing helpers
# ------------------------------------------------------------------------------------

_SEVERITY_ORDER = {"blocking": 0, "warning": 1, "note": 2}


def _print_frame(frame: Frame) -> None:
    print("resolved frame:")
    print(f"  objective: {frame.objective}")
    print(f"  hazard:    {frame.hazard}")
    if frame.hazard_detail:
        print(f"  hazard detail: {frame.hazard_detail}")
    print(f"  region:    {frame.region}")
    if frame.definitions:
        print(f"  definitions:      {', '.join(d.name for d in frame.definitions)}")
    if frame.required_sources:
        print(f"  required sources: {', '.join(frame.required_sources)}")
    if frame.gaps:
        print("  gaps:")
        for gap in frame.gaps:
            print(f"    - {gap}")
    if frame.conflicts:
        print("  conflicts:")
        for conflict in frame.conflicts:
            print(f"    - {conflict}")


def _print_timing(manifest: Manifest) -> None:
    print()
    print("stage timing:")
    timings: dict[str, float | None] = getattr(manifest, "stage_timings", {})
    if not timings:
        print("  (no timing recorded)")
        return
    _print_table(
        ["stage", "seconds"],
        [
            [name, f"{seconds:.3f}" if seconds is not None else "skipped"]
            for name, seconds in timings.items()
        ],
    )


def _print_analysis(analysis: Analysis) -> None:
    print()
    print("priority set by definition:")
    if not analysis.rankings:
        print("  (no rankings produced)")
    for ranking in analysis.rankings:
        print(f"  {ranking.definition} (top {len(ranking.top_k)}):")
        print(f"    {', '.join(ranking.top_k) if ranking.top_k else '(empty)'}")
    print()
    print("robust core (top-k under every definition):")
    print(f"  {', '.join(analysis.robust_core) if analysis.robust_core else '(none)'}")


def _print_decisions(decisions: list[Decision]) -> None:
    print()
    print("routing decisions:")
    if not decisions:
        print("  (none -- GATE did not run; see manifest notes for why)")
        return
    groups: dict[str, list[Decision]] = {"settle": [], "span": [], "ask": []}
    for decision in decisions:
        groups.setdefault(decision.route, []).append(decision)
    for route in ("settle", "span", "ask"):
        group = groups.get(route, [])
        if not group:
            continue
        print(f"  {route} ({len(group)}):")
        for decision in group:
            print(f"    {decision.choice}: {decision.basis}")


def _print_findings(findings: list[Finding]) -> None:
    print()
    print("critic findings, most severe first:")
    if not findings:
        print("  (none)")
        return
    ordered = sorted(findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 99))
    for finding in ordered:
        print(f"  [{finding.severity}] {finding.stage}: {finding.message}")
        if finding.remedy:
            print(f"      remedy: {finding.remedy}")


# ------------------------------------------------------------------------------------
# subcommands
# ------------------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    """Run the agent end to end for a prompt and print what it found.

    This drives :func:`beacon.agent.orchestrate.run_everything` -- the agent writes and executes
    its own analysis, the run is replayed under its own recorded alternatives, and the result is
    graded against a measured noise floor.

    An API key is required. There is no offline path any more: the previous ``--no-agent`` flag
    substituted a hand-built frame so a run could proceed without a model, and the agent has
    no equivalent -- writing the analysis is the thing it does.
    """
    ask_dir = getattr(args, "ask_dir", None)
    if ask_dir is not None and args.defaults:
        print(
            "run failed: --ask-dir relays every question to a person and --defaults answers "
            "them all for one; choose one"
        )
        return 1
    answerer = None
    if ask_dir is not None:
        from beacon.agent.asking import ANSWER_FILE, QUESTION_FILE, file_answerer

        # Fifteen minutes per question. Long enough for a person who is watching the
        # directory; short enough that an unattended run still finishes and says so.
        answerer = file_answerer(ask_dir, timeout=900.0)
        print(
            f"questions go to {Path(ask_dir) / QUESTION_FILE}; answer each by writing "
            f"{ANSWER_FILE} beside it\n"
        )

    if config.api_key() is None:
        print(
            "run failed: ANTHROPIC_API_KEY is not set. This command runs the agent, which writes "
            "and executes its own analysis, so a model is not optional here. Set the key and "
            "retry; `beacon sources` and `beacon check` work without one."
        )
        return 1

    from beacon.agent.orchestrate import run_everything, write_outputs
    from beacon.agent.runtime import AgentRuntime
    from beacon.agent.verify import summarise
    from beacon.agent.workspace import Workspace
    from beacon.sandbox import ExecutionSandbox

    # Absolute, so every path the run records -- staged layers, the result, the question
    # file -- reads the same from the sandbox child, whose working directory is not the
    # caller's, as from the process that wrote it.
    out = (Path(args.out) if args.out else Path.cwd() / "beacon-run").resolve()
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "workspace"
    workdir.mkdir(parents=True, exist_ok=True)

    manifest = Manifest(prompt=args.prompt)
    print(f"running: {args.prompt}\n")

    try:
        with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
            run = run_everything(
                prompt=args.prompt,
                runtime=AgentRuntime(
                    manifest=manifest, state_dir=workdir,
                    **({"max_steps": args.max_steps} if args.max_steps else {}),
                ),
                workspace=Workspace(workdir),
                sandbox=sandbox,
                manifest=manifest,
                k=args.top_k,
                answerer=answerer,
            )
    except Exception as exc:  # noqa: BLE001 -- report every failure, never a raw traceback
        print(f"run failed: {type(exc).__name__}: {exc}")
        if manifest.stopped_at:
            print(f"stopped at: {manifest.stopped_at}")

        # Persist what the loop did before it failed. A failed run is the one whose record is
        # worth reading, and writing nothing here is what made the failure corpus impossible to
        # build: every wall the agent hit was lost the moment it hit one too many.
        partial = getattr(exc, "result", None)
        if partial is not None:
            from beacon.agent.runlog import write_run_log
            from types import SimpleNamespace

            try:
                path = write_run_log(
                    SimpleNamespace(
                        analyst=SimpleNamespace(result=partial, result_meta={}),
                        manifest=getattr(exc, "manifest", manifest),
                    ),
                    out,
                    model=config.model(),
                )
                print(f"transcript written to {path}")
                print("read it back with:  beacon failures " + str(out))
            except Exception as writing:  # noqa: BLE001 -- a lost trace must not mask the failure
                print(f"(the transcript could not be written: {writing})")
        return 1

    # Put the escalated choices to a person. Without this the gate decides what needs asking and
    # nothing asks it, so every value-laden question is answered by the software.
    if run.verified.escalations:
        try:
            from beacon.hitl import run_hitl

            print()
            summary = run_hitl(
                run.manifest,
                run.verified.decisions,
                sensitivity=run.verified.sensitivity,
                consequences=run.verified.consequences,
                defaults=args.defaults,
                answerer=answerer,
                analysis_code=run.analysis_code,
                commit_first=True,
            )
            if summary.answered_by_human:
                rate = summary.agreement_rate
                print(
                    f"\nthe agent's proposal matched the person on "
                    f"{rate:.0%} of the {len(summary.answered_by_human)} question(s) answered"
                )
                # Into the record, not only onto the terminal: the manifest is what a reader
                # of the run has, and the questions asked after the analysis are part of it.
                changed = [
                    f"{record.choice} -> {record.selected!r}"
                    for record in summary.answered_by_human
                    if record.selected != record.recommended
                ]
                run.manifest.note(
                    f"asked after the run: {len(summary.answered_by_human)} question(s) answered "
                    f"by a person, {rate:.0%} matching the agent's proposal; changed: "
                    + (", ".join(changed) or "none")
                )
            overridden = {
                record.choice: record.selected
                for record in summary.answered_by_human
                if record.selected != record.recommended
            }
            if overridden:
                # The person chose differently from the agent after the analysis ran. What is
                # delivered should be what they chose, not a record saying they chose it.
                from beacon.agent.orchestrate import redeliver_under

                print(f"recomputing the answer under the person's answers: {', '.join(overridden)}")
                outcome = redeliver_under(run, workdir, overridden)
                print("  delivered under the person's answers" if outcome.get("ok")
                      else "  could not be recomputed; the agent's own configuration is delivered and the report says so")
        except Exception as exc:  # noqa: BLE001 - a failed prompt must not lose the run
            print(f"could not run the human-in-the-loop step: {type(exc).__name__}: {exc}")

    print()
    print(summarise(run.verified))

    from beacon.agent.orchestrate import OutputsIncomplete

    failures: list[dict[str, str]] = []
    try:
        written = write_outputs(run, out, model=config.model())
    except OutputsIncomplete as exc:
        written, failures = exc.written, exc.failures
    print()
    print(f"{len(written)} output file(s) written to {out}")
    for name, path in sorted(written.items()):
        print(f"  {name:12s} {path.name}")
    for failure in failures:
        print(f"  not written: {failure['part']} ({failure['error']})")
    if failures:
        print("the run is incomplete; delivery.json in the output folder has each traceback")
        return 1
    return 0


def cmd_failures(args: argparse.Namespace) -> int:
    """Report what goes wrong across a set of runs.

    A single run's failures are visible while it happens. What is only visible across runs is
    that one wall is hit by six of them, which is the difference between an incident and a
    defect -- so the listing is ordered by how many separate runs a failure appears in.
    """
    from beacon.agent.failures import read_corpus, report

    path: Path = args.path
    if not path.exists():
        print(f"could not read {path}: no such file or directory", file=sys.stderr)
        return 1

    print(report(read_corpus(path), limit=args.limit))
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    """Report which of a write-up's numbers were computed, typed, or produced by nothing.

    Reports each run separately. A rate over a pile of runs would hide the case that matters,
    which is one sentence carrying an operational recommendation built on a quantity nothing
    measured.
    """
    from beacon.agent.failures import find_logs, read_log
    from beacon.check.traceability import audit, report

    path: Path = args.path
    if not path.exists():
        print(f"could not read {path}: no such file or directory", file=sys.stderr)
        return 1

    logs = list(find_logs(path))
    if not logs:
        print("No transcripts found.")
        return 0

    for index, log in enumerate(logs):
        if len(logs) > 1:
            print(f"{'' if index == 0 else chr(10)}{log.parent.name}")
        print(report(audit(read_log(log), run_dir=log.parent)))
    return 0


def cmd_lineage(args: argparse.Namespace) -> int:
    """Measure what kind of quantity a run's delivered answer is, and audit its labels with it.

    Replays the delivered saving cell on scaled copies of the documented columns it names, writes
    what it found to ``lineage.json`` in the run directory, and prints the derived kind beside the
    answer's own ``what`` and the labels its recorded choices give the columns they took.
    """
    from beacon.check.claims_audit import audit_answer_label, audit_choice_labels
    from beacon.check.field_dictionary import FieldDictionary
    from beacon.check.lineage import LINEAGE_FILE, write_lineage

    source = args.dictionary or os.environ.get("BEACON_FIELD_DICTIONARY", "").strip()
    if not source:
        print("lineage needs a field dictionary: pass --dictionary or set "
              "BEACON_FIELD_DICTIONARY", file=sys.stderr)
        return 2
    if not (args.path / "answer.json").exists():
        print(f"{args.path} holds no answer.json, so there is no delivered answer to trace",
              file=sys.stderr)
        return 1
    dictionary = FieldDictionary.load(source)
    record = write_lineage(args.path, dictionary, seed=args.seed)

    candidates = record["candidates"]
    inputs = [c["column"] for c in candidates if c["input"]]
    others = [c["column"] for c in candidates if c["input"] is False]
    print(f"inputs     {', '.join(inputs) or 'none'}"
          + (f"  (named but not inputs: {', '.join(others)})" if others else ""))
    if record["degrees"]:
        print("degrees    " + ", ".join(
            f"{kind} {degree:.3f}" if degree is not None else f"{kind} not measured"
            for kind, degree in record["degrees"].items()
        ))
    print(f"kind       {record['derived_kind'] or 'none'}: {record['reason']}")
    print(f"replays    {record['replay_count']} in {record['seconds']:.1f}s"
          + (f", {sum(1 for r in record['replays'] if not r['ok'])} failed"
             if any(not r["ok"] for r in record["replays"]) else ""))
    results = [audit_answer_label(args.path, dictionary)]
    results += audit_choice_labels(args.path, dictionary)
    for result in (r for r in results if r is not None):
        print(f"{result.claim_id:<10} {result.verdict}: {result.reason}"[:200])
    print(f"wrote      {args.path / LINEAGE_FILE}")
    return 0


def cmd_reverify(args: argparse.Namespace) -> int:
    """Redo the decomposition, the routing and the grading on a run that already happened.

    Costs compute and no tokens, so a change to how the answer is measured can be checked
    against a real run as often as it takes.
    """
    from beacon.agent import reverify as rebuild_run
    from beacon.agent.verify import verify

    try:
        rebuilt = rebuild_run.rebuild(args.path)
    except rebuild_run.CannotRebuild as exc:
        print(f"cannot rebuild: {exc}", file=sys.stderr)
        return 1

    print(f"run        {rebuilt.directory.name}")
    print(f"prompt     {rebuilt.prompt}")
    print(f"choices    {len(rebuilt.choices)} recorded")
    for choice in rebuilt.choices:
        alts = ", ".join(str(a) for a in choice.alternatives) or "(none)"
        print(f"             {choice.name} = {choice.taken!r}  against {alts}")

    swept = rebuild_run.replay(rebuilt, max_configurations=args.max_configurations)
    ran = sum(1 for r in swept.results if r.ok)
    print(f"\nreplayed   {ran} of {len(swept.results)} configuration(s) ran")

    # Without the floor no effect can be compared with the data's noise, so movers are asked. The
    # floor is this run's own: its delivered analysis replayed on resampled copies of the layer it
    # staged, measured the same way the run itself measures it.
    floor, floor_se = None, 0.0
    recorded_floor = args.path / "noise_floor.json"
    if args.write and recorded_floor.exists() and not args.no_floor:
        # The review being rewritten sits next to a report that quotes the floor the run
        # measured. Reusing that floor keeps the two saying one number; a fresh measurement
        # differs in the third decimal from draw to draw.
        try:
            recorded = json.loads(recorded_floor.read_text())
            floor = float(recorded["floor"])
            floor_se = float(recorded.get("standard_error") or 0.0)
            print(f"floor      {floor:.4f} recorded by the run, reused so the rewritten review "
                  "matches the report")
        except (KeyError, TypeError, ValueError):
            floor = None
    if floor is None and not args.no_floor:
        import pandas as pd

        from beacon.agent.orchestrate import measure_run_floor
        from beacon.sandbox import ExecutionSandbox

        ranking_path = args.path / "ranking.csv"
        delivered = (
            [str(u) for u in pd.read_csv(ranking_path, dtype={"unit": str})["unit"].head(args.top_k)]
            if ranking_path.exists() else []
        )
        with ExecutionSandbox(timeout=300, workdir=rebuilt.workspace.directory) as sandbox:
            floor, spread, _frame, _resample = measure_run_floor(
                rebuilt.manifest, workspace=rebuilt.workspace, sandbox=sandbox, code=rebuilt.code,
                delivered=delivered, k=args.top_k, draws=args.floor_draws,
            )
        if floor is None:
            print("floor      could not be measured; see the manifest notes")
        else:
            band = spread or {}
            floor_se = float(band.get("standard_error") or 0.0)
            # The point estimate with the spread it came out of. A single number reads like a
            # constant, and the thing it is comparing effects against has a width.
            print(f"floor      {floor:.4f} (standard error {floor_se:.4f}) over "
                  f"{band.get('draws', args.floor_draws)} replays"
                  + (f"  (p50 {band['p50']:.4f}, p90 {band['p90']:.4f}, max {band['max']:.4f};"
                     f" {band['identical_share']:.0%} of draws moved nothing)"
                     if {"p50", "p90", "max", "identical_share"} <= set(band) else "")
                  + (f"  {band['reason']}" if band.get("reason") else ""))

    try:
        verified = verify(sweep=swept, manifest=rebuilt.manifest, k=args.top_k,
                          noise_floor=floor, noise_floor_se=floor_se, analysis_code=rebuilt.code)
    except ValueError as exc:
        print(f"nothing to decompose: {exc}", file=sys.stderr)
        return 1

    print("\neffects, largest first:")
    for effect in sorted(verified.sensitivity.effects, key=lambda e: -e.total_effect):
        print(f"  {effect.total_effect:6.3f} total  {effect.first_order:6.3f} first  "
              f"{effect.choice}")
    if verified.floor_measured:
        above = verified.sensitivity.above_floor()
        print(f"\nabove the floor: {len(above)} of {len(verified.sensitivity.effects)} choice(s)")
        for effect in above:
            print(f"  {effect.movement:.3f}  {effect.choice}")
    else:
        print("\nfloor      not measured, so a technical choice that moved the set is asked")
    print(f"routing    {len(verified.decisions)} decision(s)")
    if verified.findings:
        print(f"findings   {len(verified.findings)}")
        for finding in verified.findings[:8]:
            print(f"             [{getattr(finding, 'severity', '?')}] {getattr(finding, 'message', finding)}"[:150])
    if args.write:
        written = rebuild_run.write_review(rebuilt, swept, verified, k=args.top_k)
        for path in written.values():
            print(f"wrote      {path}")
    return 0


def cmd_expert(args: argparse.Namespace) -> int:
    """Collect an expert's verdict on the checks a set of finished runs raised, or report them.

    The review already carries a slot per check for this; what was missing was any way for a
    person who is not going to edit JSON to fill it. One file per reviewer, so two people
    marking the same runs neither collide nor see each other's answers before they answer.
    """
    from beacon.check import expert

    if args.report:
        return expert.report(args.runs)
    if not args.reviewer:
        print("say who is marking: beacon expert RUNS --as 'Your Name'", file=sys.stderr)
        print("or read what has been marked already: beacon expert RUNS --report",
              file=sys.stderr)
        return 2
    return expert.mark(
        args.runs, args.reviewer, everything=args.all, limit=args.limit,
    )


def cmd_coverage(args: argparse.Namespace) -> int:
    """Compare repeated runs of one request: how much of the spread do the records explain?

    Reads each run directory's ``sweep.csv`` (the priority set every configuration produced)
    and its manifest (which alternatives the run actually took). The delivered set is the sweep
    row matching the taken configuration, so the comparison is between what the runs delivered
    and what their own records span -- both from the same files a run already writes, with
    nothing recomputed.
    """
    import csv as _csv

    from beacon.measure import coverage as cov

    answers = []
    for raw in args.runs:
        directory = Path(raw)
        sweep_path = directory / "sweep.csv"
        manifests = sorted(directory.glob("manifest*.json"))
        if not sweep_path.exists() or not manifests:
            print(f"skipping {directory}: needs sweep.csv and a manifest*.json")
            continue

        with open(sweep_path, newline="") as handle:
            rows = list(_csv.DictReader(handle))
        ok_rows = [r for r in rows if str(r.get("ok")).strip().lower() == "true" and r.get("top_k")]
        if not ok_rows:
            print(f"skipping {directory}: no successful configurations in sweep.csv")
            continue
        factor_names = [c for c in rows[0] if c not in ("ok", "top_k", "answer_value")]

        k = len(ok_rows[0]["top_k"].split("|"))

        # The delivered set is the ranking the run shipped; sweep-row matching is the fallback.
        # Matching rows by string equality breaks on numeric levels -- pandas writes a mixed
        # int/float column as "1.0" while the manifest's str(1) is "1" -- and a float-taken run
        # would silently vanish from the comparison.
        delivered = None
        ranking_path = directory / "ranking.csv"
        if ranking_path.exists():
            with open(ranking_path, newline="") as handle:
                ranking_rows = list(_csv.DictReader(handle))
            if ranking_rows:
                unit_col = "unit" if "unit" in ranking_rows[0] else list(ranking_rows[0])[0]
                delivered = [r[unit_col] for r in ranking_rows[:k]]

        if delivered is None:
            def _same(cell: str, taken_value: str) -> bool:
                if cell == taken_value:
                    return True
                try:
                    return float(cell) == float(taken_value)
                except (TypeError, ValueError):
                    return False

            taken = {
                c["name"]: str(c["taken"])
                for c in json.loads(manifests[0].read_text()).get("choices", [])
            }
            for row in ok_rows:
                if all(_same(row[f], taken[f]) for f in factor_names if f in taken):
                    delivered = row["top_k"].split("|")
                    break
        if delivered is None:
            print(
                f"skipping {directory}: no ranking.csv and no sweep row matches the "
                "manifest's taken configuration, so the delivered set cannot be identified"
            )
            continue

        answers.append(
            (directory.name, delivered, [r["top_k"].split("|") for r in ok_rows])
        )

    print(cov.report(cov.measure(answers)))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    """Read a written manifest and print a human-readable summary of the run."""
    path: Path = args.path
    try:
        raw = path.read_text()
    except OSError as exc:
        print(f"could not read {path}: {exc}", file=sys.stderr)
        return 1
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"could not parse {path} as JSON: {exc}", file=sys.stderr)
        return 1

    print(f"run id:     {data.get('run_id', '?')}")
    print(f"prompt:     {data.get('prompt', '?')}")
    print(f"started at: {data.get('started_at', '?')}")
    print(f"status:     {data.get('status', 'unknown')}")

    fetches = data.get("fetches", [])
    print()
    print(f"fetches ({len(fetches)}):")
    if fetches:
        headers = ["source", "ok", "http_status", "body_type", "seconds", "optional", "error"]
        rows = [
            [
                f.get("source", ""),
                "yes" if f.get("ok") else "no",
                "" if f.get("http_status") is None else str(f.get("http_status")),
                f.get("body_type") or "",
                "" if f.get("seconds") is None else f"{f.get('seconds'):.3f}",
                "yes" if f.get("optional") else "no",
                f.get("error") or "",
            ]
            for f in fetches
        ]
        _print_table(headers, rows)
    else:
        print("  (none recorded)")

    choices = data.get("choices", [])
    print()
    print(f"choices ({len(choices)}):")
    groups: dict[str, list[dict[str, Any]]] = {}
    for choice in choices:
        groups.setdefault(choice.get("settled_by", "unknown"), []).append(choice)

    order = ["rule", "measurement", "human", "default"]
    remaining = {k: v for k, v in groups.items() if k not in order}
    for settled_by in [*order, *remaining]:
        group = groups.get(settled_by, [])
        if not group:
            continue
        label = f"settled by {settled_by}"
        if settled_by == "default":
            label = "DEFAULTED -- nothing decided these"
        print(f"  {label} ({len(group)}):")
        for choice in group:
            print(
                f"    [{choice.get('kind')}] {choice.get('stage')}.{choice.get('name')}: "
                f"took {choice.get('taken')!r} over {choice.get('alternatives')!r}"
            )
            rationale = choice.get("rationale", "")
            if rationale:
                print(f"        {rationale}")

    notes = data.get("notes", [])
    if notes:
        print()
        print("notes:")
        for note in notes:
            print(f"  - {note}")

    return 0


# ------------------------------------------------------------------------------------
# entry point
# ------------------------------------------------------------------------------------


from beacon.agent.runtime import DEFAULT_MAX_STEPS


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify a delivered run and write verification.json beside it."""
    from beacon.check.field_dictionary import FieldDictionary
    from beacon.pricing import load_prices
    from beacon.verify import verify_run

    record = verify_run(
        args.path,
        passes=args.passes,
        model=args.model,
        dictionary=FieldDictionary.load(args.dictionary) if args.dictionary else None,
        prices=load_prices(args.prices) if args.prices else None,
        max_usd=args.max_usd,
        max_claims=args.max_claims,
        unsafe_no_file_isolation=args.unsafe_no_file_isolation,
    )
    spend = record["spend"]
    print(
        f"{len(record['findings'])} finding(s), {len(record['candidates'])} candidate(s); "
        f"${spend['spent_usd']:.2f} spent, {spend['unpriced_calls']} unpriced call(s); "
        f"probes {record['probes']}"
        + (f"; stopped: {spend['stopped']}" if spend["stopped"] else "")
    )
    print(f"written to {Path(args.path) / 'verification.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beacon",
        description="BEACON -- turn a disaster-risk request into a priority set, "
        "and measure how much of it its own choices decided.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_sources = subparsers.add_parser("sources", help="list every registered source")
    p_sources.set_defaults(func=cmd_sources)

    p_check = subparsers.add_parser("check", help="probe every registered source for liveness")
    p_check.add_argument(
        "--timeout", type=float, default=10.0, help="per-source timeout in seconds (default: 10.0)"
    )
    p_check.set_defaults(func=cmd_check)

    p_run = subparsers.add_parser("run", help="run the agent end to end for a prompt")
    p_run.add_argument("prompt", help="the natural-language disaster-risk request")
    p_run.add_argument(
        "--defaults",
        action="store_true",
        help=(
            "accept the agent's recommendation for every escalated choice without asking. "
            "Recorded as a default rather than a human decision, because nobody was asked"
        ),
    )
    p_run.add_argument(
        "--ask-dir",
        type=Path,
        default=None,
        dest="ask_dir",
        metavar="DIR",
        help=(
            "relay every question to a person through files instead of a terminal: the run "
            "writes question.json into DIR and waits up to fifteen minutes for answer.json "
            "beside it. A question nobody answers in time is recorded as a default, exactly "
            "as under --defaults. Cannot be combined with --defaults"
        ),
    )
    p_run.add_argument(
        "--top-k",
        type=int,
        default=20,
        dest="top_k",
        metavar="N",
        help="size of the priority set per definition (default: 20)",
    )
    p_run.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="DIR",
        help="directory to write the run's manifest into",
    )
    p_run.add_argument(
        "--max-steps", type=int, default=None, metavar="N",
        help=(
            "ceiling on agent loop iterations (default: %d). Raise it for a request needing "
            "several sources; a run that reaches the ceiling says so rather than reporting a "
            "partial answer as a finished one." % DEFAULT_MAX_STEPS
        ),
    )
    p_run.set_defaults(func=cmd_run)

    p_failures = subparsers.add_parser(
        "failures", help="read run transcripts back and report what fails"
    )
    p_failures.add_argument(
        "path", type=Path, metavar="PATH",
        help="a run directory, a directory of run directories, or one transcript.jsonl",
    )
    p_failures.add_argument(
        "--limit", type=int, default=10, metavar="N",
        help="how many distinct failures to list (default: 10)",
    )
    p_failures.set_defaults(func=cmd_failures)

    p_trace = subparsers.add_parser(
        "trace", help="check that every number in a run's write-up came from something that ran"
    )
    p_trace.add_argument(
        "path", type=Path, metavar="PATH",
        help="a run directory, a directory of run directories, or one transcript.jsonl",
    )
    p_trace.set_defaults(func=cmd_trace)

    p_lineage = subparsers.add_parser(
        "lineage", help="measure what kind of quantity a run's derived answer is, by replay"
    )
    p_lineage.add_argument("path", type=Path, metavar="RUN_DIR", help="a finished run directory")
    p_lineage.add_argument(
        "--dictionary", type=Path, help="field dictionary (default: BEACON_FIELD_DICTIONARY)"
    )
    p_lineage.add_argument(
        "--seed", type=int, default=0, help="seed for the input test's draws (default 0)"
    )
    p_lineage.set_defaults(func=cmd_lineage)

    p_reverify = subparsers.add_parser(
        "reverify", help="re-run a finished run's measurement half, without calling a model"
    )
    p_reverify.add_argument("path", type=Path, metavar="RUN_DIR", help="a finished run directory")
    p_reverify.add_argument(
        "--top-k", type=int, default=20, metavar="K", help="priority set size (default: 20)"
    )
    p_reverify.add_argument(
        "--max-configurations", type=int, default=None, metavar="N",
        help="cap the replay, for a quick pass over a wide multiverse",
    )
    p_reverify.add_argument(
        "--no-floor", action="store_true",
        help=(
            "skip measuring the noise floor. Faster, and the effects are still comparable to "
            "the original, but with no floor a technical choice that moved the set is asked "
            "rather than compared with the data's own noise, so the routing is not"
        ),
    )
    p_reverify.add_argument(
        "--floor-draws", type=int, default=200, metavar="N",
        help="replays of the delivered analysis on resampled inputs for the floor (default: 200)",
    )
    p_reverify.add_argument(
        "--write", action="store_true",
        help="rewrite the run's review.json, review.md and the report's review section from "
             "this pass; the rest of the run's files are left as written",
    )
    p_reverify.set_defaults(func=cmd_reverify)

    p_expert = subparsers.add_parser(
        "expert", help="record an expert's verdict on the checks a run raised, or report them"
    )
    p_expert.add_argument(
        "runs", type=Path, metavar="RUNS_DIR",
        help="a directory of finished runs, each holding a review.json",
    )
    p_expert.add_argument(
        "--as", dest="reviewer", default="", metavar="NAME",
        help="who is marking; their answers are written to RUNS_DIR/expert/<name>.json",
    )
    p_expert.add_argument(
        "--report", action="store_true",
        help="read every reviewer's file back and report agreement by failure type",
    )
    p_expert.add_argument(
        "--all", action="store_true",
        help=(
            "offer every check, not only the ones the review says a person has to decide. "
            "About thirty per run rather than five"
        ),
    )
    p_expert.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="stop after N unmarked checks this sitting; the rest keep for next time",
    )
    p_expert.set_defaults(func=cmd_expert)

    p_coverage = subparsers.add_parser(
        "coverage",
        help="compare repeated runs of one request against what their records declare",
    )
    p_coverage.add_argument("runs", nargs="+", help="run directories, each from the same request")
    p_coverage.set_defaults(func=cmd_coverage)

    p_verify = subparsers.add_parser(
        "verify", help="check a delivered run's report against its own outputs"
    )
    p_verify.add_argument("path", type=Path, metavar="RUN_DIR", help="a delivered run directory")
    p_verify.add_argument("--passes", type=int, default=3, help="independent passes (default 3)")
    p_verify.add_argument(
        "--model", help="model for both roles, with its route: anthropic:<id> or gateway:<id>"
    )
    p_verify.add_argument("--prices", type=Path, help="price table (default: BEACON_PRICES)")
    p_verify.add_argument(
        "--max-usd", type=float, dest="max_usd", default=3.0, help="spend limit (default 3)"
    )
    p_verify.add_argument(
        "--max-claims", type=int, dest="max_claims", default=40,
        help="claims checked by the model per pass (default 40)",
    )
    p_verify.add_argument(
        "--dictionary", type=Path, help="field dictionary (default: BEACON_FIELD_DICTIONARY)"
    )
    p_verify.add_argument(
        "--unsafe-no-file-isolation", action="store_true", dest="unsafe_no_file_isolation",
        help="run probes even where the platform cannot confine their files to the run copy",
    )
    p_verify.set_defaults(func=cmd_verify)

    p_manifest = subparsers.add_parser("manifest", help="summarise a written manifest")
    p_manifest.add_argument("path", type=Path, metavar="PATH", help="path to a manifest JSON file")
    p_manifest.set_defaults(func=cmd_manifest)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Before anything parses or probes: every command should see the same environment, whether
    # or not it happens to need a model key.
    config.load_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 -- last-resort safety net, never a raw traceback
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
