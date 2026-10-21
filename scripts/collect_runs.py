"""Tidy two tables out of a directory of delivered batch runs: one row per run, one per choice.

    python scripts/collect_runs.py OUT_DIR [--dest DIR]

``OUT_DIR`` is what ``run_batch.py`` wrote: ``<out>/<request>/<model>/rep<n>/`` for each run and
``<out>/batch_log.jsonl``. ``runs.csv`` and ``choices.csv`` go to ``--dest``, which is ``OUT_DIR``
itself unless given. Nothing in a run directory is changed.

``runs.csv`` has a row for every run that is in the log or on disk, delivered or not: its ids,
its status, whether it answered with a ranking or a single number, the noise floor with its
standard error (or the reason there is none), the sweep's size, how many choices it recorded of
each kind, what it spent, how many attempts it took, the seconds each phase took, the phase it
ended in, and whether every output was written. A run that was not delivered has its status, its
spend, its attempts, its phase times and what its delivery record says, and nothing else, because
nothing else it left behind is read.

``choices.csv`` has a row for every choice a delivered run recorded: the run's ids, the choice's
name, kind and settlement, who answered it, whether the agent put it to a person during its
analysis, how far it moved the priority set, its first-order and total Sobol shares, whether
its movement cleared the noise floor, how it was routed, and ``effects_source``, which says
where those last values came from.

Only delivered files are read, and each field comes from the file that records it:

- ``batch_log.jsonl``: request, domain, model, replicate, status, attempts, tokens, cost, and
  the questions the batch answered by default. A run with several attempts takes the status of
  the last one and the sum of what they spent. ``batch_run.json`` stands in for a missing line.
  ``attempts`` is the number of lines the log holds for the run, or the highest attempt number
  one of them records when that is larger, so a line lost from the log does not lose the count.
- ``asked_by_agent``: the questions of the run's last attempt, which is the one that was
  delivered, read from its log line and from ``batch_run.json`` when the log has no line for the
  run. It is ``True`` for a choice that a question at stage ``analysis`` names, the agent having
  put it to a person during its analysis, and ``False`` for every other choice. A question names
  a choice when its name equals the choice's name exactly. A question put after the analysis,
  at stage ``post_run``, does not count, and neither does one from an earlier attempt, which was
  a different analysis. A run whose record holds no questions asked none, so every one of its
  choices is ``False``. A question that records no stage, as the first batch runner wrote them,
  counts for nothing. The cell is a Python bool, written as ``True`` or ``False`` as
  ``delivery_complete`` is, and it is read from the log for a choice of either
  ``effects_source``.
- ``phase`` and ``seconds_agent``, ``seconds_sweep``, ``seconds_noise_floor``, ``seconds_review``
  and ``seconds_outputs``: the last attempt's log line, or ``batch_run.json`` when the line
  holds none. ``phase`` is the phase the run was in when it ended: ``outputs`` for a run that
  got as far as writing them, and the phase it was killed in for a run that passed its time
  limit. Such a run leaves no ``batch_run.json``, so only the log has its phases. A phase the
  run never reached has an empty cell, and so has ``seconds_noise_floor`` when the floor was
  not measured.
- ``delivery.json``: ``delivery_complete`` says whether every output was written, and
  ``failed_parts`` names the parts that were not, joined with ``|`` as ``sweep.csv`` joins its
  lists, and is empty when none failed. Both are read for a run that failed as well as one that
  was delivered, but not for a run whose last attempt is recorded as ending before its outputs
  were written: a file found there is an earlier attempt's.
- ``manifest-<id>.json``: the choices, their kinds and settlements.
- ``choice_effects.json``: for each choice, who answered it, its movement, shares, floor verdict
  and route, as the run decided them. Read first (see below).
- ``answer.json``: the answer kind. ``noise_floor.json``: the floor, its standard error and the
  reason when it could not be measured. ``sweep.csv``: the configurations.
- ``report.md``: only its table of choices, for the floor verdict of an older run.
- ``transcript.jsonl``: only the model name in its first line, and only when neither the log nor
  ``batch_run.json`` names the model. The conversation below the header is never opened.

``effects_source`` is ``choice_effects.json`` for a choice that file holds, and ``recomputed``
for one it does not, which is every choice of a run written before the file existed. A choice
taken from the file takes everything from it: ``movement``, ``sobol_first_order`` and
``sobol_total`` are its ``movement``, ``first_order`` and ``total``, ``answered_by`` is
``human`` for a person or the label of the automatic answerer (``batch-default``), and
``floor_verdict`` is ``above``, ``inside``, ``no floor``, ``not measured`` or ``not varied``.
``route`` is the gate's, ``settle``, ``span`` or ``ask``. A value the file holds as null is an
empty cell, and is not filled in from anywhere else.

A recomputed choice takes its movement and Sobol shares from the manifest when it holds them. The
agent's runs do not write them there, so they are then computed from ``sweep.csv`` as the run
computed them from its sweep: the configurations that ran are decomposed with the same
functions, which are exact over the product they cover. ``answered_by`` is the label the batch
recorded for the question (``batch-default``), or ``human`` when the manifest says a person
settled the choice, and empty when nothing says. The floor verdict is the report's: ``above``,
``at the floor``, ``below``, ``no floor``, ``not measured`` or ``not varied``, where the file's
``inside`` stands for ``at the floor`` and ``below``. ``route`` is filled only with ``ask``, for a
choice the routing gate put to a question after the analysis: the batch log records those, and
records no other route, so ``settle`` and ``span`` are left empty rather than worked out again.
A cell whose source is missing or unreadable is empty. Nothing is filled in from anywhere else.

A run made before phase times and ``delivery.json`` were recorded has an empty cell in each of
the columns above that come from them, and the rest of its row is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
for _path in (REPO / "src", SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from run_batch import DONE_NAME, LOG_NAME, safe_name

from beacon.pricing import token_totals

#: The phases of a run, in order, as ``batch_run.json`` and the log name them in ``phases``.
PHASES = ("agent", "sweep", "noise_floor", "review", "outputs")

RUN_COLUMNS = [
    "request", "domain", "model", "replicate", "run_dir", "answer_kind",
    "floor", "floor_standard_error", "floor_reason",
    "configurations", "configurations_failed",
    "choices", "choices_rule", "choices_technical", "choices_value",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "model_calls", "unpriced_calls", "cost_usd", "status", "attempts",
    "phase", *(f"seconds_{phase}" for phase in PHASES), "delivery_complete", "failed_parts",
]

CHOICE_COLUMNS = [
    "request", "model", "replicate", "run_dir", "name", "kind", "settled_by", "answered_by",
    "asked_by_agent", "movement", "sobol_first_order", "sobol_total", "floor_verdict", "route",
    "effects_source",
]

#: What the run wrote about each of its choices, and the two values ``effects_source`` takes.
EFFECTS_NAME = "choice_effects.json"
RECOMPUTED = "recomputed"

#: Which outputs a run wrote and which failed, and the separator ``failed_parts`` joins names with.
DELIVERY_NAME = "delivery.json"
LIST_SEPARATOR = "|"

#: The log's token totals and the column each one fills.
TOKEN_COLUMNS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_read_input_tokens": "cache_read_tokens",
    "cache_creation_input_tokens": "cache_write_tokens",
    "calls": "model_calls",
    "unpriced_calls": "unpriced_calls",
}

#: What a choice records about its own effect, and the column of ``choices.csv`` it fills.
EFFECT_FIELDS = {
    "movement": "movement",
    "first_order": "sobol_first_order",
    "total_effect": "sobol_total",
}

#: What an entry of ``choice_effects.json`` calls each effect, and the column it fills.
FILE_EFFECT_FIELDS = {
    "movement": "movement",
    "first_order": "sobol_first_order",
    "total": "sobol_total",
}

#: Columns of ``sweep.csv`` that are not recorded choices.
SWEEP_OUTPUTS = ("ok", "top_k", "answer_value")

#: The header of the choices table in ``report.md``.
REPORT_TABLE = [
    "choice", "taken", "moved the answer", "share of variance", "above the noise floor?",
]

#: The report asks whether a movement is above the floor; the column says where it falls.
REPORT_VERDICTS = {"yes": "above", "no": "below"}

REP_DIRECTORY = re.compile(r"rep(\d+)")


# -- reading ---------------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_dict(path: Path) -> dict[str, Any]:
    value = read_json(path)
    return value if isinstance(value, dict) else {}


def text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def number(value: Any) -> float | None:
    """A finite number, or ``None`` for anything else, including an empty or missing cell."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def whole(value: Any) -> int | None:
    parsed = number(value)
    return None if parsed is None else int(parsed)


def first_recorded(*values: Any) -> float | None:
    """The first of ``values`` that is a number."""
    return next((v for v in map(number, values) if v is not None), None)


def ran(configuration: dict[str, str]) -> bool:
    """Whether a row of ``sweep.csv`` is a configuration that ran."""
    return text(configuration.get("ok")).lower() == "true"


def logged_attempts(log_path: Path) -> dict[str, list[dict[str, Any]]]:
    """The log's attempt lines, grouped by the run directory they belong to, oldest first."""
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or "request_id" not in entry:
            continue
        key = run_key(entry)
        if key:
            grouped.setdefault(key, []).append(entry)
    return grouped


def run_key(entry: dict[str, Any]) -> str:
    """The run's directory relative to the batch's, as the log records it."""
    key = text(entry.get("run_dir")).replace("\\", "/").strip("/")
    if not key:
        replicate = whole(entry.get("replicate"))
        if replicate is None:
            return ""
        key = "/".join(
            (safe_name(entry.get("request_id")), safe_name(entry.get("model")), f"rep{replicate}")
        )
    return "" if any(part in ("", ".", "..") for part in key.split("/")) else key


def run_directories(out: Path) -> list[str]:
    """Every ``<request>/<model>/rep<n>`` directory under ``out``, relative to it."""

    def subdirectories(path: Path) -> list[Path]:
        try:
            return sorted(p for p in path.iterdir() if p.is_dir())
        except OSError:
            return []

    return [
        f"{request.name}/{model.name}/{rep.name}"
        for request in subdirectories(out)
        for model in subdirectories(request)
        for rep in subdirectories(model)
        if REP_DIRECTORY.fullmatch(rep.name)
    ]


def read_manifest(run_dir: Path) -> dict[str, Any] | None:
    """The run's manifest: the delivered one, or the most recently started when several are."""
    found = []
    for path in run_dir.glob("manifest-*.json"):
        manifest = read_json(path)
        if isinstance(manifest, dict) and isinstance(manifest.get("choices"), list):
            found.append((bool(manifest.get("delivered")), text(manifest.get("started_at")),
                          manifest))
    return max(found, key=lambda item: item[:2])[2] if found else None


def read_choice_effects(path: Path) -> dict[str, dict[str, Any]]:
    """A run's ``choice_effects.json`` by choice name; empty when it is missing or unusable."""
    entries = read_json(path)
    if not isinstance(entries, list):
        return {}
    return {
        text(entry.get("name")): entry
        for entry in entries
        if isinstance(entry, dict) and text(entry.get("name"))
    }


def read_sweep(path: Path) -> tuple[list[str], list[dict[str, str]]] | None:
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            return (list(reader.fieldnames), rows) if reader.fieldnames else None
    except (OSError, csv.Error, UnicodeDecodeError):
        return None


def table_cells(line: str) -> list[str] | None:
    line = line.strip()
    if not (line.startswith("|") and line.endswith("|") and len(line) > 1):
        return None
    return [cell.strip() for cell in line[1:-1].split("|")]


def floor_verdicts(report: Path) -> dict[str, str]:
    """Each choice's verdict against the floor, from the choices table in the report.

    The taken value is free text and may hold a pipe, so a row is read from both ends: the name
    is the first cell and the verdict is the last. A choice the table could not compare, which
    it marks with ``--``, takes what the table says in the movement column instead.
    """
    try:
        lines = report.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    start = next((i for i, line in enumerate(lines) if table_cells(line) == REPORT_TABLE), None)
    if start is None:
        return {}
    verdicts: dict[str, str] = {}
    for line in lines[start + 1:]:
        if not line.strip():
            break
        cells = table_cells(line)
        if cells is None or len(cells) < len(REPORT_TABLE) or set("".join(cells)) <= set("-:"):
            continue
        verdict = cells[-1]
        verdicts[cells[0]] = cells[-3] if verdict == "--" else REPORT_VERDICTS.get(verdict, verdict)
    return verdicts


def sweep_effects(
    fieldnames: list[str], rows: list[dict[str, str]]
) -> dict[str, dict[str, float | None]]:
    """Each choice's movement and Sobol shares, decomposed from the sweep as the run did.

    This is the run's own computation (``beacon.agent.verify.verify``) over what the sweep
    wrote: the configurations that ran, one column per choice, the priority set each produced or,
    for a single-number answer, the number. A movement is defined only for a set of units, and a
    choice that was never varied has no entry.
    """
    import numpy as np

    from beacon.measure.sensitivity import (
        exact_sobol_indices,
        membership_matrix,
        per_choice_movement,
    )

    names = [name for name in fieldnames if name not in SWEEP_OUTPUTS]
    succeeded = [row for row in rows if ran(row)]
    if not names or not succeeded:
        return {}
    design = [[row[name] for name in names] for row in succeeded]
    values = [number(row.get("answer_value")) for row in succeeded]
    movements: dict[str, float] = {}
    if "answer_value" in fieldnames and all(value is not None for value in values):
        matrix = np.asarray(values, dtype=float).reshape(-1, 1)
    else:
        selections = [
            text(row.get("top_k")).split("|") if row.get("top_k") else [] for row in succeeded
        ]
        matrix, _ = membership_matrix(selections)
        movements = per_choice_movement(design, selections, names)
    # A choice that took one value in every configuration that ran was never varied. The report
    # says so rather than printing zeros, because a zero would claim it was tried and did nothing.
    varied = {name for name in names if len({row[name] for row in succeeded}) > 1}
    return {
        effect.choice: {
            "movement": movements.get(effect.choice),
            "first_order": effect.first_order,
            "total_effect": effect.total_effect,
        }
        for effect in exact_sobol_indices(design, matrix, names)
        if effect.choice in varied
    }


def transcript_model(run_dir: Path) -> str:
    """The model named in the transcript's header line. Nothing else in it is read."""
    from beacon.verify.routing import analyst_model

    return analyst_model(run_dir) or ""


# -- one run ---------------------------------------------------------------------------------


def spend(
    attempts: list[dict[str, Any]], done: dict[str, Any]
) -> tuple[dict[str, int], float | None]:
    """Tokens and cost over every attempt: each was paid for, and each started from nothing."""
    counted = [a["tokens"] for a in attempts if isinstance(a.get("tokens"), dict)]
    usage = done.get("usage")
    if counted:
        totals = {
            column: sum(whole(tokens.get(field)) or 0 for tokens in counted)
            for field, column in TOKEN_COLUMNS.items()
        }
    elif isinstance(usage, list):
        found = token_totals([call for call in usage if isinstance(call, dict)])
        totals = {column: found[field] for field, column in TOKEN_COLUMNS.items()}
    else:
        totals = {}
    costs = [cost for cost in (number(a.get("cost_usd")) for a in attempts) if cost is not None]
    return totals, (round(sum(costs), 6) if costs else None)


def attempt_count(attempts: list[dict[str, Any]]) -> int | None:
    """How many attempts a run took: its log lines, or the highest attempt number one records.

    A line carries its own attempt number. An older log has none, so its lines are counted, and
    a log from which a line has been lost still reports the number the last line gives.
    """
    numbered = (whole(attempt.get("attempt")) for attempt in attempts)
    return max([len(attempts), *(n for n in numbered if n is not None)]) or None


def phase_facts(
    last: dict[str, Any], done: dict[str, Any]
) -> tuple[str | None, dict[str, float | None]]:
    """The phase a run ended in and each phase's seconds, as its last log line recorded them.

    ``batch_run.json`` stands in when the line holds none. A run killed at its time limit has no
    ``batch_run.json``, so for it only the log has them. Nothing is recorded for an older run.
    """
    phase = text(last.get("phase")) or text(done.get("phase"))
    recorded = next(
        (p for p in (last.get("phases"), done.get("phases")) if isinstance(p, dict) and p), {}
    )
    return phase or None, {name: number(seconds) for name, seconds in recorded.items()}


def delivery_facts(run_dir: Path, phase: str | None) -> dict[str, Any]:
    """``delivery_complete`` and ``failed_parts`` from the run's ``delivery.json``, if it has one.

    The file is written when the outputs are, so a run recorded as ending in an earlier phase was
    stopped before it wrote its own and any file in its directory is an earlier attempt's. That
    is not read. A run with no phase on record, which is every older run, is read as it stands.
    """
    delivery = read_dict(run_dir / DELIVERY_NAME)
    if not delivery or phase not in (None, "outputs"):
        return {}
    complete, failed = delivery.get("complete"), delivery.get("failed")
    names = None
    if isinstance(failed, list):
        parts = dict.fromkeys(text(f.get("part")) for f in failed if isinstance(f, dict))
        names = LIST_SEPARATOR.join(part for part in parts if part)
    return {
        "delivery_complete": complete if isinstance(complete, bool) else None,
        "failed_parts": names,
    }


def named_questions(questions: list[Any]) -> list[tuple[str, dict[str, Any]]]:
    """The questions that name a choice, each with that name as a string."""
    return [
        (str(question["name"]), question)
        for question in questions
        if isinstance(question, dict) and question.get("name") is not None
    ]


def question_facts(
    attempts: list[dict[str, Any]], done: dict[str, Any]
) -> tuple[dict[str, str], set[str], set[str]]:
    """What the batch recorded about the questions put for a run's choices, by choice name.

    Returns who answered each question, the choices the routing gate put to a question after the
    analysis, and the choices the agent put to a person during its analysis. The first two take
    the questions of every attempt. The third takes only the last attempt's, the one that was
    delivered, because an earlier attempt was a different analysis. ``batch_run.json`` stands in
    when the log has no line for the run. A record with no list of questions asked none.
    """
    if attempts:
        merged = [a["questions"] for a in attempts if isinstance(a.get("questions"), list)]
        final = attempts[-1].get("questions")
    else:
        final = done.get("questions")
        merged = [final] if isinstance(final, list) else []
    answered_by: dict[str, str] = {}
    after_analysis: set[str] = set()
    for name, question in named_questions([q for questions in merged for q in questions]):
        if text(question.get("answered_by")):
            answered_by[name] = text(question["answered_by"])
        if question.get("stage") == "post_run":
            after_analysis.add(name)
    asked_by_agent = {
        name
        for name, question in named_questions(final if isinstance(final, list) else [])
        if question.get("stage") == "analysis"
    }
    return answered_by, after_analysis, asked_by_agent


def collect_run(
    out: Path, key: str, attempts: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One run's row and the rows of its choices."""
    run_dir = out / key
    parts = key.split("/")
    last = attempts[-1] if attempts else {}
    done = read_dict(run_dir / DONE_NAME)
    status = text(last.get("status")) or text(done.get("status"))

    replicate = whole(last.get("replicate"))
    if replicate is None:
        found = REP_DIRECTORY.fullmatch(parts[-1])
        replicate = int(found[1]) if found else None
    model = text(last.get("model")) or text(done.get("model"))
    if not model:
        model = transcript_model(run_dir)
    tokens, cost = spend(attempts, done)
    phase, phase_seconds = phase_facts(last, done)
    row: dict[str, Any] = dict.fromkeys(RUN_COLUMNS) | {
        "request": text(last.get("request_id")) or parts[0],
        "domain": text(last.get("domain")),
        "model": model,
        "replicate": replicate,
        "run_dir": key,
        **tokens,
        "cost_usd": cost,
        "status": status,
        "attempts": attempt_count(attempts),
        "phase": phase,
        **{f"seconds_{name}": phase_seconds.get(name) for name in PHASES},
        **delivery_facts(run_dir, phase),
    }

    # A run that did not finish has no outputs worth reading: anything it left is partial.
    if status not in ("", "ok"):
        return row, []
    manifest = read_manifest(run_dir)
    answer = read_dict(run_dir / "answer.json")
    floor = read_dict(run_dir / "noise_floor.json")
    sweep = read_sweep(run_dir / "sweep.csv")
    recorded = [c for c in (manifest or {}).get("choices", []) if isinstance(c, dict)]
    kinds = Counter(text(choice.get("kind")) for choice in recorded)

    row.update({
        "answer_kind": text(answer.get("kind")) or text(floor.get("answer_kind")),
        "floor": number(floor.get("floor")),
        "floor_standard_error": number(floor.get("standard_error")),
        "floor_reason": text(floor.get("reason")),
    })
    if sweep is not None:
        fieldnames, configurations = sweep
        row["configurations"] = len(configurations)
        if "ok" in fieldnames:
            row["configurations_failed"] = sum(not ran(r) for r in configurations)
    if manifest is not None:
        row["choices"] = len(recorded)
        for kind in ("rule", "technical", "value"):
            row[f"choices_{kind}"] = kinds[kind]
    if not recorded:
        return row, []

    written = read_choice_effects(run_dir / EFFECTS_NAME)
    older = [c for c in recorded if text(c.get("name")) not in written]
    computed: dict[str, dict[str, float | None]] = {}
    if sweep is not None and any(
        number(choice.get(field)) is None for choice in older for field in EFFECT_FIELDS
    ):
        try:
            computed = sweep_effects(*sweep)
        except Exception:  # noqa: BLE001 -- a sweep that cannot be decomposed leaves cells empty
            computed = {}
    answered_by, after_analysis, asked_by_agent = question_facts(attempts, done)
    verdicts = floor_verdicts(run_dir / "report.md") if older else {}

    rows = []
    for choice in recorded:
        name = text(choice.get("name"))
        settled_by = text(choice.get("settled_by"))
        entry = written.get(name)
        if entry is not None:
            # What the run decided, as it wrote it down. A null stays empty: it says the movement
            # was not measured or the choice was not varied, and a recomputation would not agree.
            effect = {
                column: number(entry.get(field)) for field, column in FILE_EFFECT_FIELDS.items()
            }
            who, verdict, route = (entry.get(k) for k in ("answered_by", "floor_verdict", "route"))
            source = EFFECTS_NAME
        else:
            effect = {
                column: first_recorded(choice.get(field), computed.get(name, {}).get(field))
                for field, column in EFFECT_FIELDS.items()
            }
            who = answered_by.get(name) or ("human" if settled_by == "human" else "")
            verdict, route = verdicts.get(name, ""), "ask" if name in after_analysis else ""
            source = RECOMPUTED
        rows.append({
            "request": row["request"],
            "model": row["model"],
            "replicate": row["replicate"],
            "run_dir": key,
            "name": name,
            "kind": text(choice.get("kind")),
            "settled_by": settled_by,
            "answered_by": text(who),
            "asked_by_agent": name in asked_by_agent,
            **effect,
            "floor_verdict": text(verdict),
            "route": text(route),
            "effects_source": source,
        })
    return row, rows


def order(key: str) -> tuple[str, str, int, str]:
    parts = key.split("/")
    found = REP_DIRECTORY.fullmatch(parts[-1])
    return parts[0], parts[1] if len(parts) > 1 else "", int(found[1]) if found else 0, key


def collect(out: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The rows of ``runs.csv`` and of ``choices.csv`` for the runs under ``out``."""
    out = Path(out)
    attempts = logged_attempts(out / LOG_NAME)
    runs: list[dict[str, Any]] = []
    choices: list[dict[str, Any]] = []
    for key in sorted(set(attempts) | set(run_directories(out)), key=order):
        row, rows = collect_run(out, key, attempts.get(key, []))
        runs.append(row)
        choices.extend(rows)
    return runs, choices


# -- writing ---------------------------------------------------------------------------------


def write_table(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else row[c] for c in columns])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out", type=Path, metavar="OUT_DIR", help="the directory run_batch wrote")
    parser.add_argument("--dest", type=Path, help="where to write the tables (default OUT_DIR)")
    args = parser.parse_args(argv)

    if not args.out.is_dir():
        print(f"not collected: {args.out} is not a directory")
        return 2
    dest = args.dest or args.out
    runs, choices = collect(args.out)
    write_table(dest / "runs.csv", RUN_COLUMNS, runs)
    write_table(dest / "choices.csv", CHOICE_COLUMNS, choices)
    print(f"{len(runs)} run(s) and {len(choices)} choice(s) written to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
