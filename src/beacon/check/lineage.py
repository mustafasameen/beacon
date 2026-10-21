"""What kind of quantity a derived answer is, measured by replaying the analysis on scaled inputs.

A delivered score is usually a column the analysis made: a sum of two loss columns, a weighted
blend of normalised measures. No publisher documents it, so its kind of quantity cannot be looked
up in the field dictionary the way a published column's can. It can be measured instead, from the
delivered saving cell (the cell the sweep replays) and the staged layers it read:

1. **Candidates.** The strings the cell uses as subscripts (``frame["LOSS_X"]``) that are numeric
   columns of a staged layer and are documented in the field dictionary. A column chosen through a
   recorded choice (``col = beacon_ws.choice("metric", "LOSS_X"); frame[col]``) is a candidate too,
   under the column the choice took, when the cell reads that choice by name.
2. **Inputs.** Each candidate is multiplied row by row by independent draws from Uniform(0.5,
   1.5), with a fixed seed, and the cell replayed. The candidate is an input when the answer
   changes by more than ``1e-9`` relative: the score of any unit, matched by unit id, for a
   ranking, and the value for a single number.
3. **Degrees.** For each kind of quantity among the inputs, every input of that kind is
   multiplied by 2 and the cell replayed. The degree is the median, over units whose answer is
   not zero, of ``log2(|scaled| / |delivered|)``. A degree within 0.05 of 1 means the answer
   carries that kind; within 0.05 of 0, that it does not depend on its scale.
4. **Derived kind.** Kind K when the degree is 1 for K and 0 for every other input kind;
   ``unitless`` (a share, score or index) when the degree is 0 for every kind; otherwise none,
   with the degrees reported.

Replays run in the sweep's sandbox with the sweep's limit on one configuration, in a worker
directory holding its own copies of the layers being changed, and the run's workspace is put back
afterwards as the sweep puts it back. A replay that fails is recorded in ``lineage.json`` and
never raised: it leaves the kind undecided, and the label audit undecidable.
"""

from __future__ import annotations

import ast
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from beacon.check.claims_audit import QUANTITIES, QUANTITY_NAMES, unit_kinds
from beacon.check.field_dictionary import FieldDefinition, FieldDictionary

LINEAGE_FILE = "lineage.json"

#: Seconds one replay may take: the limit the sweep's sandbox gives one configuration.
REPLAY_TIMEOUT = 300

#: Relative change in the answer beyond which a candidate column is an input.
CHANGE_TOLERANCE = 1e-9

#: What every input of one kind is multiplied by in the scaling test.
SCALE = 2.0

#: How close a degree must be to 1 or to 0 to count as that degree.
DEGREE_TOLERANCE = 0.05

#: The derived kind of an answer that does not depend on the scale of any input.
UNITLESS = "unitless"
UNITLESS_KINDS = ("share", "score", "index")

#: Staged layer formats whose columns can be rewritten in place for a replay.
_TABLE_FORMATS = ("parquet", "geoparquet")


@dataclass
class Candidate:
    """A documented numeric column of a staged layer that the cell names as a subscript."""

    column: str
    layer: str
    file: str
    source: str
    #: How the cell names the column: ``subscript``, or ``choice:<name>`` for a recorded choice.
    via: str
    #: The kind of quantity its definition names, or ``None`` when it names none or several.
    kind: str | None
    #: Whether perturbing it moves the answer; ``None`` when its replay failed.
    input: bool | None = None


def subscript_strings(code: str) -> list[str]:
    """Every string the code uses as a subscript, alone or in a list or tuple, in order."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    subscripts = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Subscript)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    found: list[str] = []
    for node in subscripts:
        index = node.slice
        elements = index.elts if isinstance(index, (ast.List, ast.Tuple)) else [index]
        for element in elements:
            value = element.value if isinstance(element, ast.Constant) else None
            if isinstance(value, str) and value not in found:
                found.append(value)
    return found


def choice_reads(code: str) -> list[str]:
    """The names the code reads through ``beacon_ws.choice`` (or a bare ``choice``), in order."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    calls = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    found: list[str] = []
    for call in calls:
        func = call.func
        named = (isinstance(func, ast.Attribute) and func.attr == "choice") or (
            isinstance(func, ast.Name) and func.id == "choice"
        )
        if not named:
            continue
        first = call.args[0] if call.args else next(
            (k.value for k in call.keywords if k.arg == "name"), None
        )
        value = first.value if isinstance(first, ast.Constant) else None
        if isinstance(value, str) and value not in found:
            found.append(value)
    return found


def input_kind(definitions: list[FieldDefinition]) -> str | None:
    """The one kind of quantity the definitions of a column name, or ``None``.

    Read from the publisher's ``quantity`` and ``unit`` as the label audit reads them, without
    its widening: a count of persons is people here, since people is what doubling it doubles.
    Sources that disagree, or a definition naming no kind, give ``None``.
    """
    kinds = set()
    for definition in definitions:
        quantity = definition.quantity.strip().lower()
        named = {k for k, names in QUANTITY_NAMES.items() if quantity in names}
        named |= unit_kinds(definition.unit)
        if not named:
            return None
        kinds.add(next(k for k in QUANTITIES if k in named))
    return kinds.pop() if len(kinds) == 1 else None


def derived_kind(degrees: dict[str, float | None]) -> str | None:
    """The kind an answer carries, from its degree in each input kind, or ``None``."""
    if not degrees or any(d is None for d in degrees.values()):
        return None
    one = [k for k, d in degrees.items() if abs(d - 1.0) <= DEGREE_TOLERANCE]
    zero = [k for k, d in degrees.items() if abs(d) <= DEGREE_TOLERANCE]
    if len(zero) == len(degrees):
        return UNITLESS
    if len(one) == 1 and len(zero) == len(degrees) - 1:
        return one[0]
    return None


def kinds_of(derived: str | None) -> set[str]:
    """The quantity kinds a label may name for an answer of this derived kind."""
    if derived is None:
        return set()
    if derived == UNITLESS:
        return set(UNITLESS_KINDS)
    kinds = {derived}
    if derived == "people":
        kinds.add("count")
    if kinds & {"index", "score"}:
        kinds |= {"index", "score"}
    return kinds


def read_lineage(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / LINEAGE_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_lineage(
    run_dir: Path,
    dictionary: FieldDictionary,
    *,
    seed: int = 0,
    timeout: float = REPLAY_TIMEOUT,
) -> dict[str, Any]:
    """Trace the delivered answer's lineage and write it to ``lineage.json`` in ``run_dir``."""
    record = trace_lineage(run_dir, dictionary, seed=seed, timeout=timeout)
    (Path(run_dir) / LINEAGE_FILE).write_text(json.dumps(record, indent=2, default=str))
    return record


def trace_lineage(
    run_dir: Path,
    dictionary: FieldDictionary,
    *,
    seed: int = 0,
    timeout: float = REPLAY_TIMEOUT,
) -> dict[str, Any]:
    """Measure which documented columns the delivered answer is made of, and in what degree."""
    from beacon.agent.reverify import CannotRebuild, rebuild

    started = time.perf_counter()
    record: dict[str, Any] = {
        "seed": seed,
        "timeout_seconds": timeout,
        "answer": None,
        "candidates": [],
        "replays": [],
        "degrees": {},
        "derived_kind": None,
        "reason": "",
    }
    try:
        rebuilt = rebuild(run_dir)
    except CannotRebuild as exc:
        record["reason"] = f"the run could not be rebuilt: {exc}"
        return _finished(record, started)

    workspace = rebuilt.workspace
    taken = {c.name: c.taken for c in rebuilt.manifest.choices}
    candidates = _candidates(rebuilt.code, workspace, dictionary, taken)
    record["candidates"] = [asdict(c) for c in candidates]
    if not candidates:
        record["reason"] = (
            "the delivered cell names no documented numeric column of a staged layer, as a "
            "subscript or through a recorded choice, so there is nothing to trace"
        )
        return _finished(record, started)

    _replays(record, candidates, workspace, rebuilt.code, taken, seed=seed, timeout=timeout)
    record["candidates"] = [asdict(c) for c in candidates]
    return _finished(record, started)


def _finished(record: dict[str, Any], started: float) -> dict[str, Any]:
    record["replay_count"] = len(record["replays"])
    record["seconds"] = round(time.perf_counter() - started, 3)
    return record


def _candidates(
    code: str, workspace: Any, dictionary: FieldDictionary, taken: dict[str, Any]
) -> list[Candidate]:
    import pyarrow.parquet as pq
    import pyarrow.types as pat

    named = [(column, "subscript") for column in subscript_strings(code)]
    named += [
        (taken[name], f"choice:{name}")
        for name in choice_reads(code)
        if isinstance(taken.get(name), str)
    ]
    found: list[Candidate] = []
    seen: set[str] = set()
    for name, layer in sorted(workspace.layers.items()):
        if layer.format not in _TABLE_FORMATS:
            continue
        try:
            schema = pq.read_schema(layer.path)
        except (OSError, ValueError):
            continue
        numeric = {
            f.name for f in schema if pat.is_integer(f.type) or pat.is_floating(f.type)
        }
        for column, via in named:
            if column in seen or column not in numeric:
                continue
            definitions = dictionary.definitions(column, [layer.source]) or (
                dictionary.definitions(column)
            )
            if not definitions:
                continue
            seen.add(column)
            found.append(Candidate(
                column=column, layer=name, file=Path(layer.path).name, source=layer.source,
                via=via, kind=input_kind(definitions),
            ))
    return found


def _replays(
    record: dict[str, Any],
    candidates: list[Candidate],
    workspace: Any,
    code: str,
    taken: dict[str, Any],
    *,
    seed: int,
    timeout: float,
) -> None:
    """Run the baseline, input and scaling replays, recording each; never raises."""
    import numpy as np

    from beacon.agent.replay import (
        layer_worker_slots,
        replay_once,
        restore_delivered_state,
        snapshot_delivered_state,
    )
    from beacon.sandbox import ExecutionSandbox

    files = sorted({c.file for c in candidates})
    originals = {f: (workspace.directory / f).read_bytes() for f in files}
    rows = {c.column: _row_count(workspace.directory / c.file) for c in candidates}
    state = snapshot_delivered_state(workspace)
    try:
        with (
            ExecutionSandbox(timeout=timeout, workdir=workspace.directory) as sandbox,
            layer_worker_slots(workspace, sandbox, 1, files) as slots,
        ):
            worker_workspace, worker_sandbox = slots[0]

            def replay(factors: dict[str, Any]) -> tuple[dict[str, float] | None, str, float]:
                began = time.perf_counter()
                try:
                    for name in files:
                        own = worker_workspace.directory / name
                        own.write_bytes(originals[name])
                        changed = {
                            c.column: factors[c.column] for c in candidates
                            if c.file == name and c.column in factors
                        }
                        if changed:
                            _rewrite(own, changed)
                    result = replay_once(
                        sandbox=worker_sandbox, workspace=worker_workspace, code=code,
                        assignment=taken,
                    )
                except Exception as exc:  # noqa: BLE001 -- a failed replay is reported
                    error = f"{type(exc).__name__}: {exc}"[:600]
                    return None, error, time.perf_counter() - began
                seconds = time.perf_counter() - began
                if not result.ok:
                    return None, result.stderr[-600:], seconds
                return _answer(result), "", seconds

            _measure(record, candidates, replay, rows, np, seed=seed)
    except Exception as exc:  # noqa: BLE001 -- a run whose replays cannot start is reported
        record["reason"] = f"the replays could not be run: {type(exc).__name__}: {exc}"[:600]
    finally:
        restore_delivered_state(workspace, state)


def _measure(
    record: dict[str, Any],
    candidates: list[Candidate],
    replay: Any,
    rows: dict[str, int],
    np: Any,
    *,
    seed: int,
) -> None:
    replays = record["replays"]
    baseline, error, seconds = replay({})
    replays.append(_entry("baseline", [], None, None, baseline is not None, error, seconds))
    if baseline is None:
        record["reason"] = "the delivered cell did not run at the delivered values"
        return
    record["answer"] = "number" if set(baseline) == {""} else "ranking"

    for index, candidate in enumerate(candidates):
        draw_seed = seed + index
        draws = np.random.default_rng(draw_seed).uniform(0.5, 1.5, size=rows[candidate.column])
        moved, error, seconds = replay({candidate.column: draws})
        entry = _entry(
            "input", [candidate.column], "uniform(0.5, 1.5)", draw_seed, moved is not None,
            error, seconds,
        )
        if moved is not None:
            candidate.input = _changed(baseline, moved)
            entry["changed"] = candidate.input
        replays.append(entry)

    unknown = [c.column for c in candidates if c.input is None]
    if unknown:
        record["reason"] = (
            f"the replay testing {', '.join(unknown)} failed, so whether the answer depends on "
            "it is unknown"
        )
        return
    inputs = [c for c in candidates if c.input]
    if not inputs:
        record["reason"] = "no documented column the cell names moves the answer"
        return
    untyped = [c.column for c in inputs if c.kind is None]
    if untyped:
        record["reason"] = (
            f"the definition of {', '.join(untyped)} names no single kind of quantity, so the "
            "answer's kind cannot be told from its inputs"
        )
        return

    degrees: dict[str, float | None] = {}
    for kind in sorted({c.kind for c in inputs if c.kind}):
        columns = [c.column for c in inputs if c.kind == kind]
        scaled, error, seconds = replay({column: SCALE for column in columns})
        degree = _degree(baseline, scaled) if scaled is not None else None
        entry = _entry("scale", columns, SCALE, None, scaled is not None, error, seconds)
        entry |= {"kind": kind, "degree": degree}
        replays.append(entry)
        degrees[kind] = degree
    record["degrees"] = degrees
    record["derived_kind"] = derived_kind(degrees)
    if any(d is None for d in degrees.values()):
        failed = [k for k, d in degrees.items() if d is None]
        record["reason"] = f"no degree could be measured for {', '.join(failed)}"
    elif record["derived_kind"] is None:
        record["reason"] = "the degrees match no single kind and are not all zero: " + ", ".join(
            f"{k} {d:.3f}" for k, d in degrees.items()
        )
    elif record["derived_kind"] == UNITLESS:
        record["reason"] = "the answer does not depend on the scale of any input"
    else:
        record["reason"] = (
            f"the answer doubles with the {record['derived_kind']} inputs and does not depend on "
            "the scale of any other"
        )


def _entry(
    purpose: str, inputs: list[str], factor: Any, seed: int | None, ok: bool, error: str,
    seconds: float,
) -> dict[str, Any]:
    entry = {
        "purpose": purpose, "inputs": inputs, "factor": factor, "seed": seed, "ok": ok,
        "seconds": round(seconds, 3),
    }
    if error:
        entry["error"] = error
    return entry


def _row_count(path: Path) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def _rewrite(path: Path, factors: dict[str, Any]) -> None:
    """Multiply columns of a staged parquet file in place, keeping its schema's metadata.

    The metadata is what makes a GeoParquet file spatial, so a layer read with geopandas still
    reads as the same layer with one column changed.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    for column, factor in factors.items():
        index = table.schema.get_field_index(column)
        values = table.column(index).to_numpy(zero_copy_only=False).astype(float)
        table = table.set_column(index, pa.field(column, pa.float64()), pa.array(values * factor))
    pq.write_table(table, path)


def _answer(result: Any) -> dict[str, float]:
    """The answer a replay gave: each unit's score, or the single number under the key ''."""
    if result.value is not None:
        return {"": float(result.value)}
    frame = result.ranking
    scores: dict[str, float] = {}
    for unit, score in zip(frame["unit"], frame["score"]):
        scores.setdefault(str(unit), float(score))
    return scores


def _changed(baseline: dict[str, float], other: dict[str, float]) -> bool:
    if set(baseline) != set(other):
        return True
    for unit, before in baseline.items():
        after = other[unit]
        if math.isnan(before) or math.isnan(after):
            if math.isnan(before) != math.isnan(after):
                return True
            continue
        scale = max(abs(before), abs(after))
        if scale and abs(after - before) > CHANGE_TOLERANCE * scale:
            return True
    return False


def _degree(baseline: dict[str, float], scaled: dict[str, float]) -> float | None:
    ratios = []
    for unit, before in baseline.items():
        after = scaled.get(unit)
        if after is None or not before or not math.isfinite(before) or not math.isfinite(after):
            continue
        if after == 0:
            continue
        ratios.append(math.log2(abs(after) / abs(before)))
    return round(median(ratios), 6) if ratios else None
