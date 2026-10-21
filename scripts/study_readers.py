#!/usr/bin/env python3
"""Read the registered analyses out of collected runs, floor variants and expert labels.

    python3 scripts/study_readers.py e1 RUNS_CSV CHOICES_CSV [--out FILE]
    python3 scripts/study_readers.py e4 VARIANTS_DIR [--out FILE]
    python3 scripts/study_readers.py e2 LABELS_JSON KEY_JSON CHOICES_CSV [--out FILE]

Each subcommand writes one JSON file, ``--out`` or ``e1.json``, ``e4.json`` or ``e2.json`` in the
current directory, holding every number it reports and the sha256 of every input it read. The
inputs are the tables ``collect_runs.py`` writes, the files ``floor_variants.py`` writes, the
label documents the labelling page stores and the key ``make_label_packets.py`` writes. Nothing
else is opened: no transcript and no run directory.

**Intervals.** Every interval is a 95% percentile bootstrap with runs as the clusters: 4,000
resamples, each drawing as many runs as there are with replacement, seed 0, and the 2.5th and
97.5th percentiles of the statistic over the resamples (numpy's linear interpolation). The
resamples depend only on the number of runs, so statistics over the same runs share them. A
resample in which a statistic is undefined, such as a share with nothing to divide by, is left
out, and every interval says how many resamples it rests on. A pooled share is the sum of its
numerator over the runs divided by the sum of its denominator, in the estimate and in every
resample alike, so a run counts by how many choices it holds.

**e1**, the floor and the choices above it. A run is included when its status is ``ok``. Its
floor status is ``measured`` (a floor above zero), ``zero`` (a floor measured as exactly zero)
or ``no floor measured``. The headline share is, among runs with a measured floor, the share
with at least one choice whose ``floor_verdict`` is ``above``, overall, by domain and by model.
The same share is reported separately for runs whose floor is zero. Over choices of runs with a
measured floor, movement divided by the floor is summarised by its median and quartiles. The
first-order and total Sobol shares are summarised by the agent's kind. The registered falsifier
fires when the overall share is below 0.5.

**e4**, the floor under its variants. Every ``floor_variants/<variant>.json`` under
``VARIANTS_DIR`` is read. Each holds one run's floor under one variant and, for every choice,
the verdict the run delivered and the verdict against the variant's floor. Per variant: the
paired difference between the variant's floor and the run's own floor (median, quartiles, and
the mean with its interval), over runs where both were measured; and the share of the run's
``above`` verdicts that are something else under the variant, over runs where both were
measured. The registered falsifier fires for a variant when that share is above 0.10.

**e2**, the experts' labels against the routing. Only stage-1 labels with ``locked_at`` count.

- Target: a choice an expert says should have been asked about (``should_ask`` yes) is
  positive, one they say should not (no) is negative, and ``unsure`` leaves it out of both and
  is counted. On a run two experts labelled, a choice counts only when both give the same
  answer; otherwise it is left out and counted as a disagreement.
- Policies, each a set of the run's choices it asks about: ``beacon``, the routing gate's
  ``route`` of ``ask``; ``label_only``, the agent's kind ``value``; ``agent_own``, the choices
  the agent put to a person during its analysis (``asked_by_agent``); ``random``.
- As they stand: asks per run, and precision and recall pooled over choices.
- At matched asks: in each run ``k`` is beacon's number of asks. A policy asking about more
  keeps a random ``k`` of its own, one asking about fewer adds random others from the run's
  remaining choices, and ``random`` draws ``k`` of all the run's choices. Each statistic is the
  mean over 1,000 draws, seed 0, and the same draws are used in every resample.
- Contrasts: recall at matched asks, beacon minus label_only and beacon minus agent_own, paired
  by run. The registered falsifier fires when the interval of beacon minus label_only does not
  lie above 0.
- Agreement: Cohen's kappa, raw agreement and the table of answers for each of the three
  stage-1 questions, over choices two experts labelled; the first rater is the one whose expert
  code sorts first. Also each expert's value or technical label against the agent's kind.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

RESAMPLES = 4000
SEED = 0
PERCENTILES = (2.5, 97.5)
MATCHED_DRAWS = 1000

#: The status of a delivered run in ``runs.csv``.
DELIVERED = "ok"

MEASURED, ZERO, NO_FLOOR = "measured", "zero", "no floor measured"
ABOVE = "above"

#: The e1 falsifier: the share of runs with a measured floor and a choice above it.
E1_THRESHOLD = 0.5

#: The e4 falsifier: the share of the run's above verdicts a variant changes.
E4_THRESHOLD = 0.10

#: The folder ``floor_variants.py`` writes each variant's file into.
VARIANTS_FOLDER = "floor_variants"

POLICIES = ("beacon", "label_only", "agent_own")
#: The answers the labelling page offers to each stage-1 question, in the order tables use.
QUESTIONS = {
    "kind_label": ("value-laden", "technical", "unsure"),
    "should_ask": ("yes", "no", "unsure"),
    "defend": ("yes", "no", "unsure"),
}
#: An expert's kind label and the agent's kind that say the same thing.
KIND_MATCH = {"value-laden": "value", "technical": "technical"}
AGENT_KINDS = ("value", "technical")


# -- reading ----------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number(value: Any) -> float | None:
    """A cell as a finite number, or ``None`` when it is empty or not one."""
    try:
        found = float(value)
    except (TypeError, ValueError):
        return None
    return found if math.isfinite(found) else None


def flag(value: Any) -> bool:
    """A cell as a boolean: true for ``true``, ``1`` or ``yes`` in any case, false otherwise."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def _inputs(**paths: Path) -> dict[str, dict[str, str]]:
    return {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}


def _settings() -> dict[str, Any]:
    return {
        "cluster": "run", "resamples": RESAMPLES, "seed": SEED,
        "interval": "percentile", "percentiles": list(PERCENTILES),
    }


# -- statistics -------------------------------------------------------------------------------


@functools.cache
def resample_weights(clusters: int) -> np.ndarray:
    """How many times each of ``clusters`` runs is drawn in each resample, one row a resample."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, clusters, size=(RESAMPLES, clusters))
    weights = np.zeros((RESAMPLES, clusters))
    np.add.at(weights, (np.arange(RESAMPLES)[:, None], picks), 1.0)
    weights.setflags(write=False)
    return weights


def interval(values: np.ndarray) -> dict[str, Any]:
    """The percentile interval of a statistic over the resamples where it is defined."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"low": None, "high": None, "resamples": 0}
    low, high = np.percentile(finite, PERCENTILES)
    return {"low": float(low), "high": float(high), "resamples": int(finite.size)}


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1),
                        np.nan)


def pooled(numerators: Any, denominators: Any) -> dict[str, Any]:
    """A share pooled over runs, with its interval: each run gives a numerator and a denominator."""
    x = np.asarray(numerators, dtype=float)
    y = np.asarray(denominators, dtype=float)
    estimate = float(x.sum() / y.sum()) if y.size and y.sum() > 0 else None
    found = {"estimate": estimate, "numerator": float(x.sum()), "denominator": float(y.sum())}
    if not x.size:
        return found | interval(np.array([]))
    weights = resample_weights(len(x))
    return found | interval(_divide(weights @ x, weights @ y))


def spread(values: Any) -> dict[str, Any]:
    """The count, median and quartiles of some values, with ``None`` where there are none."""
    found = np.asarray([v for v in values if v is not None], dtype=float)
    if not found.size:
        return {"n": 0, "median": None, "q1": None, "q3": None}
    q1, median, q3 = np.percentile(found, (25, 50, 75))
    return {"n": int(found.size), "median": float(median), "q1": float(q1), "q3": float(q3)}


def kappa(table: np.ndarray) -> tuple[float | None, float | None]:
    """Raw agreement and Cohen's kappa of a square table of counts, rows the first rater.

    Kappa is ``None`` when chance agreement is already complete, as when both raters gave one
    answer throughout, and both are ``None`` for an empty table.
    """
    agreement, chance, total = _agreement(table[None, ...])
    if total[0] == 0:
        return None, None
    found = float(agreement[0])
    if chance[0] >= 1:
        return found, None
    return found, float((agreement[0] - chance[0]) / (1 - chance[0]))


def _agreement(tables: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = tables.sum(axis=(1, 2))
    safe = np.where(total > 0, total, 1)
    observed = np.trace(tables, axis1=1, axis2=2) / safe
    chance = (tables.sum(axis=2) * tables.sum(axis=1)).sum(axis=1) / safe**2
    return observed, chance, total


def kappa_with_interval(per_run: np.ndarray, categories: tuple[str, ...]) -> dict[str, Any]:
    """Kappa over the runs' tables pooled, with a run-cluster interval and the pooled table."""
    size = len(categories)
    table = per_run.sum(axis=0) if len(per_run) else np.zeros((size, size))
    agreement, found = kappa(table)
    result: dict[str, Any] = {
        "n": int(table.sum()),
        "runs": len(per_run),
        "agreement": agreement,
        "kappa": found,
        "table": {row: {col: int(table[i, j]) for j, col in enumerate(categories)}
                  for i, row in enumerate(categories)},
    }
    if not len(per_run):
        return result | interval(np.array([]))
    weights = resample_weights(len(per_run))
    tables = (weights @ per_run.reshape(len(per_run), -1)).reshape(-1, size, size)
    observed, chance, total = _agreement(tables)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where((total > 0) & (chance < 1), (observed - chance) / (1 - chance), np.nan)
    return result | interval(values)


# -- e1 ---------------------------------------------------------------------------------------


def floor_status(value: Any) -> str:
    floor = number(value)
    if floor is None:
        return NO_FLOOR
    return ZERO if floor == 0 else MEASURED


def _share_above(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"runs": len(rows)} | pooled([float(r["any_above"]) for r in rows], [1.0] * len(rows))


def e1(runs_csv: Path, choices_csv: Path) -> dict[str, Any]:
    runs = read_csv(runs_csv)
    by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for choice in read_csv(choices_csv):
        by_run[choice.get("run_dir", "")].append(choice)

    excluded = Counter(r.get("status") or "" for r in runs if r.get("status") != DELIVERED)
    table = []
    for run in sorted((r for r in runs if r.get("status") == DELIVERED),
                      key=lambda r: r.get("run_dir", "")):
        own = by_run.get(run.get("run_dir", ""), [])
        kinds = Counter(c.get("kind") or "" for c in own)
        table.append({
            "run_dir": run.get("run_dir"),
            "domain": run.get("domain"),
            "model": run.get("model"),
            "floor": number(run.get("floor")),
            "floor_status": floor_status(run.get("floor")),
            "choices": len(own),
            "choices_by_kind": dict(sorted(kinds.items())),
            "any_above": any(c.get("floor_verdict") == ABOVE for c in own),
        })

    measured = [r for r in table if r["floor_status"] == MEASURED]
    overall = _share_above(measured)
    by_domain = {d: _share_above([r for r in measured if r["domain"] == d])
                 for d in sorted({r["domain"] or "" for r in measured})}
    by_model = {m: _share_above([r for r in measured if r["model"] == m])
                for m in sorted({r["model"] or "" for r in measured})}

    floors = {r["run_dir"]: r["floor"] for r in measured}
    ratios = [
        number(c.get("movement")) / floors[run_dir]
        for run_dir in floors for c in by_run.get(run_dir, [])
        if number(c.get("movement")) is not None
    ]

    delivered_dirs = [r["run_dir"] for r in table]
    shares: dict[str, Any] = {}
    for kind in sorted({c.get("kind") or "" for d in delivered_dirs for c in by_run.get(d, [])}):
        shares[kind] = {}
        for column, label in (("sobol_first_order", "first_order"), ("sobol_total", "total")):
            values = [[number(c.get(column)) for c in by_run.get(d, []) if c.get("kind") == kind]
                      for d in delivered_dirs]
            values = [[v for v in run if v is not None] for run in values]
            shares[kind][label] = spread(v for run in values for v in run) | {
                "mean": pooled([sum(run) for run in values], [len(run) for run in values])
            }

    estimate = overall["estimate"]
    return {
        "analysis": "e1",
        "inputs": _inputs(runs_csv=runs_csv, choices_csv=choices_csv),
        "settings": _settings(),
        "runs_read": len(runs),
        "runs_included": len(table),
        "runs_excluded_by_status": dict(sorted(excluded.items())),
        "floor_status_counts": dict(sorted(Counter(r["floor_status"] for r in table).items())),
        "share_with_a_choice_above": {
            "overall": overall, "by_domain": by_domain, "by_model": by_model,
        },
        "share_with_a_choice_above_among_zero_floors": _share_above(
            [r for r in table if r["floor_status"] == ZERO]
        ),
        "movement_over_floor": spread(ratios),
        "shares_by_kind": shares,
        "falsifier": {
            "rule": "the share of runs with a measured floor that have at least one choice "
                    f"above it is below {E1_THRESHOLD}",
            "threshold": E1_THRESHOLD,
            "share": estimate,
            "fired": None if estimate is None else estimate < E1_THRESHOLD,
        },
        "runs": table,
    }


# -- e4 ---------------------------------------------------------------------------------------


def _variant_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*.json") if p.parent.name == VARIANTS_FOLDER)


def e4(variants_dir: Path) -> dict[str, Any]:
    files = _variant_files(variants_dir)
    unreadable: list[str] = []
    duplicates = 0
    found: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in files:
        try:
            data = read_json(path)
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict) or not data.get("variant") or not data.get("run_dir"):
            unreadable.append(str(path.relative_to(variants_dir)))
            continue
        runs = found[str(data["variant"])]
        duplicates += data["run_dir"] in runs
        runs[str(data["run_dir"])] = data

    variants = {}
    for name in sorted(found):
        runs = [found[name][key] for key in sorted(found[name])]
        own = [number((r.get("run_floor") or {}).get("floor")) for r in runs]
        mine = [number(r.get("floor")) if r.get("outcome") == "measured" else None for r in runs]
        both = [(m, o) for m, o in zip(mine, own) if m is not None and o is not None]
        differences = [m - o for m, o in both]
        above, changed = [], []
        for run, m, o in zip(runs, mine, own):
            if m is None or o is None:
                continue
            choices = [c for c in run.get("choices") or [] if isinstance(c, dict)]
            was_above = [c for c in choices if c.get("run_verdict") == ABOVE]
            above.append(len(was_above))
            changed.append(sum(c.get("verdict") != ABOVE for c in was_above))
        share = pooled(changed, above)
        variants[name] = {
            "runs": len(runs),
            "runs_compared": len(both),
            "variant_measured_no_floor": sum(
                m is None and o is not None for m, o in zip(mine, own)
            ),
            "run_measured_no_floor": sum(o is None for o in own),
            "floor_difference": spread(differences) | {
                "mean": pooled(differences, [1.0] * len(differences))
            },
            "above_verdicts_changed": share,
            "falsifier": {
                "rule": f"more than {E4_THRESHOLD:.0%} of the run's above verdicts change",
                "threshold": E4_THRESHOLD,
                "share": share["estimate"],
                "fired": None if share["estimate"] is None else share["estimate"] > E4_THRESHOLD,
            },
        }
    return {
        "analysis": "e4",
        "inputs": {
            "variants_dir": str(variants_dir),
            "files": {str(p.relative_to(variants_dir)): sha256(p) for p in files},
        },
        "settings": _settings(),
        "files_read": len(files),
        "files_unreadable": unreadable,
        "duplicate_files": duplicates,
        "variants": variants,
    }


# -- e2 ---------------------------------------------------------------------------------------


def _label_entries(raw: Any) -> tuple[list[tuple[str, str, dict[str, Any]]], int]:
    """``(packet id, viewer id, document)`` for every entry, and how many could not be read.

    An entry is the document itself with ``packet_id`` and ``viewer_id`` beside its fields, or
    holds the document under ``label``, ``document``, ``doc`` or ``data``; the two ids can also
    come from a ``path`` of the form ``labels/<viewer id>/packets/<packet id>``.
    """
    entries, unreadable = [], 0
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict):
            unreadable += 1
            continue
        document = next((entry[k] for k in ("label", "document", "doc", "data")
                         if isinstance(entry.get(k), dict)), entry)
        packet, viewer = entry.get("packet_id"), entry.get("viewer_id")
        parts = str(entry.get("path") or "").strip("/").split("/")
        if len(parts) == 4 and parts[0] == "labels" and parts[2] == "packets":
            viewer, packet = viewer or parts[1], packet or parts[3]
        if not packet or not viewer:
            unreadable += 1
            continue
        entries.append((str(packet), str(viewer), document))
    return entries, unreadable


def _run_key(entry: dict[str, Any], out_dir: str) -> str:
    """The run a packet came from, as ``collect_runs.py`` names it: relative to the batch."""
    run = Path(str(entry.get("run") or ""))
    try:
        return run.relative_to(out_dir).as_posix()
    except ValueError:
        return "/".join(run.parts[-3:])


def _target(answers: list[str], experts: int) -> str:
    """What a choice's answers make it: ``positive``, ``negative``, ``unsure``, ``disagreement``,
    ``unlabelled`` (no answer), ``incomplete`` (fewer answers than experts on the run) or
    ``unreadable_answer``."""
    if not answers:
        return "unlabelled"
    if len(set(answers)) > 1:
        return "disagreement"
    if len(answers) < experts:
        return "incomplete"
    return {"yes": "positive", "no": "negative", "unsure": "unsure"}.get(
        answers[0], "unreadable_answer"
    )


def _matched(own: np.ndarray, k: int, keys: np.ndarray, everyone: bool = False) -> np.ndarray:
    """Which choices a policy asks about in each draw once its asks are matched to ``k``.

    ``own`` marks the policy's own asks and ``keys`` holds a random number per draw and choice;
    the smallest keys are the random picks. Returns a boolean array, one row a draw.
    """
    draws, size = keys.shape
    chosen = np.zeros((draws, size), dtype=bool)
    rows = np.arange(draws)[:, None]
    if everyone:
        chosen[rows, np.argsort(keys, axis=1)[:, :k]] = True
        return chosen
    count = int(own.sum())
    if count >= k:
        ranked = np.argsort(np.where(own, keys, np.inf), axis=1)[:, :k]
        chosen[rows, ranked] = True
        return chosen
    chosen[:, own] = True
    extra = np.argsort(np.where(own, np.inf, keys), axis=1)[:, : k - count]
    chosen[rows, extra] = True
    return chosen


def e2(labels_json: Path, key_json: Path, choices_csv: Path) -> dict[str, Any]:
    entries, unreadable = _label_entries(read_json(labels_json))
    key = read_json(key_json)
    packets = key.get("packets", {}) if isinstance(key, dict) else {}
    out_dir = str(key.get("out_dir") or "") if isinstance(key, dict) else ""
    by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for choice in read_csv(choices_csv):
        by_run[choice.get("run_dir", "")].append(choice)

    counts: Counter = Counter(label_documents=len(entries) + unreadable,
                              label_documents_unreadable=unreadable)
    labels: dict[str, dict[str, tuple[str, dict[str, Any]]]] = defaultdict(dict)
    for packet, viewer, document in entries:
        stage1 = document.get("stage1") if isinstance(document.get("stage1"), dict) else {}
        if not stage1.get("locked_at"):
            counts["not_locked"] += 1
            continue
        counts["locked"] += 1
        if packet not in packets:
            counts["packets_not_in_key"] += 1
            continue
        run = _run_key(packets[packet], out_dir)
        expert = str(document.get("expert_code") or viewer)
        held = labels[run].get(expert)
        if held is not None:
            counts["duplicate_labels"] += 1
            if str(held[0]) >= str(stage1.get("locked_at")):
                continue
        choices = stage1.get("choices") if isinstance(stage1.get("choices"), dict) else {}
        labels[run][expert] = (str(stage1.get("locked_at")), choices)

    runs = []
    for run in sorted(labels):
        rows = sorted(by_run.get(run, []), key=lambda c: c.get("name") or "")
        if not rows:
            counts["runs_without_choices"] += 1
            continue
        experts = sorted(labels[run])
        targets = []
        for row in rows:
            answers = [
                str(labels[run][e][1][row["name"]].get("should_ask"))
                for e in experts if isinstance(labels[run][e][1].get(row.get("name")), dict)
            ]
            targets.append(_target(answers, len(experts)))
        runs.append({
            "run": run, "experts": experts, "rows": rows, "targets": targets,
            "asks": {
                "beacon": np.array([r.get("route") == "ask" for r in rows]),
                "label_only": np.array([r.get("kind") == "value" for r in rows]),
                "agent_own": np.array([flag(r.get("asked_by_agent")) for r in rows]),
            },
        })
    counts["runs_labelled"] = len(runs)
    counts["runs_double_labelled"] = sum(len(r["experts"]) == 2 for r in runs)
    counts["runs_more_than_two_experts"] = sum(len(r["experts"]) > 2 for r in runs)
    counts["choices"] = sum(len(r["rows"]) for r in runs)
    for run in runs:
        counts.update(run["targets"])

    positive = [np.array([t == "positive" for t in r["targets"]]) for r in runs]
    targeted = [np.array([t in ("positive", "negative") for t in r["targets"]]) for r in runs]
    positives = np.array([p.sum() for p in positive], dtype=float)
    ones = np.ones(len(runs))

    standing = {}
    for policy in POLICIES:
        asks = [r["asks"][policy] for r in runs]
        standing[policy] = {
            "asks_per_run": pooled([a.sum() for a in asks], ones),
            "precision": pooled([(a & p).sum() for a, p in zip(asks, positive)],
                                [(a & t).sum() for a, t in zip(asks, targeted)]),
            "recall": pooled([(a & p).sum() for a, p in zip(asks, positive)], positives),
        }

    rng = np.random.default_rng(SEED)
    hits: dict[str, list[np.ndarray]] = defaultdict(list)
    asked: dict[str, list[np.ndarray]] = defaultdict(list)
    ks = []
    for run, pos, tgt in zip(runs, positive, targeted):
        k = int(run["asks"]["beacon"].sum())
        ks.append(k)
        keys = rng.random((MATCHED_DRAWS, len(run["rows"])))
        for policy in (*POLICIES, "random"):
            own = run["asks"].get(policy, np.zeros(len(run["rows"]), dtype=bool))
            chosen = _matched(own, k, keys, everyone=policy == "random")
            hits[policy].append((chosen & pos).sum(axis=1))
            asked[policy].append((chosen & tgt).sum(axis=1))
    matched, recall_draws = {}, {}
    weights = resample_weights(len(runs)) if runs else np.zeros((RESAMPLES, 0))
    for policy in (*POLICIES, "random"):
        tp = np.array(hits[policy], dtype=float).reshape(len(runs), MATCHED_DRAWS)
        at = np.array(asked[policy], dtype=float).reshape(len(runs), MATCHED_DRAWS)
        recall_draws[policy] = _divide(weights @ tp, (weights @ positives)[:, None])
        precision_draws = _divide(weights @ tp, weights @ at)
        matched[policy] = {
            "asks_per_run": pooled(ks, ones),
            "recall": _matched_summary(tp.sum(axis=0), np.full(MATCHED_DRAWS, positives.sum()),
                                       recall_draws[policy]),
            "precision": _matched_summary(tp.sum(axis=0), at.sum(axis=0), precision_draws),
        }

    contrasts = {}
    for other in ("label_only", "agent_own"):
        point_beacon = matched["beacon"]["recall"]["estimate"]
        point_other = matched[other]["recall"]["estimate"]
        with np.errstate(invalid="ignore"):
            boot = (_nanmean(recall_draws["beacon"]) - _nanmean(recall_draws[other]))
        contrasts[f"beacon_minus_{other}"] = {
            "estimate": None if point_beacon is None or point_other is None
            else point_beacon - point_other,
        } | interval(boot)
    difference = contrasts["beacon_minus_label_only"]

    agreement = {}
    double = [r for r in runs if len(r["experts"]) == 2]
    for question, categories in QUESTIONS.items():
        index = {c: i for i, c in enumerate(categories)}
        tables = np.zeros((len(double), len(categories), len(categories)))
        left_out = 0
        for n, run in enumerate(double):
            first, second = (labels[run["run"]][e][1] for e in run["experts"])
            for row in run["rows"]:
                a, b = first.get(row["name"]), second.get(row["name"])
                if not isinstance(a, dict) or not isinstance(b, dict):
                    continue
                if a.get(question) in index and b.get(question) in index:
                    tables[n, index[a[question]], index[b[question]]] += 1
                else:
                    left_out += 1
        agreement[question] = kappa_with_interval(tables, categories) | {"left_out": left_out}

    expert_kinds = ("value-laden", "technical", "unsure")
    agent_kinds = (*AGENT_KINDS, "rule")
    full = np.zeros((len(expert_kinds), len(agent_kinds)), dtype=int)
    paired = np.zeros((len(runs), 2, 2))
    for n, run in enumerate(runs):
        for expert in run["experts"]:
            given = labels[run["run"]][expert][1]
            for row in run["rows"]:
                label = given.get(row["name"])
                said = label.get("kind_label") if isinstance(label, dict) else None
                kind = row.get("kind")
                if said in expert_kinds and kind in agent_kinds:
                    full[expert_kinds.index(said), agent_kinds.index(kind)] += 1
                if said in KIND_MATCH and kind in AGENT_KINDS:
                    paired[n, AGENT_KINDS.index(KIND_MATCH[said]), AGENT_KINDS.index(kind)] += 1
    against_agent = kappa_with_interval(paired, AGENT_KINDS) | {
        "rows": "the expert's label (value-laden as value)",
        "columns": "the agent's kind",
        "all_labels": {said: {kind: int(full[i, j]) for j, kind in enumerate(agent_kinds)}
                       for i, said in enumerate(expert_kinds)},
    }

    low = difference["low"]
    return {
        "analysis": "e2",
        "inputs": _inputs(labels_json=labels_json, key_json=key_json, choices_csv=choices_csv),
        "settings": _settings() | {"matched_draws": MATCHED_DRAWS},
        "counts": dict(sorted(counts.items())),
        "as_they_stand": standing,
        "matched_asks": matched,
        "contrasts": contrasts,
        "falsifier": {
            "rule": "beacon does not beat label_only: the interval of beacon minus label_only, "
                    "recall at matched asks, does not lie above 0",
            "interval_low": low,
            "fired": low is None or low <= 0,
        },
        "agreement": agreement,
        "kind_against_agent": against_agent,
        "runs": [
            {"run": r["run"], "experts": r["experts"], "choices": len(r["rows"]),
             "beacon_asks": int(r["asks"]["beacon"].sum()),
             "targets": dict(sorted(Counter(r["targets"]).items()))}
            for r in runs
        ],
    }


def _nanmean(values: np.ndarray) -> np.ndarray:
    """The mean over draws of each resample, ``nan`` where no draw is defined."""
    defined = np.isfinite(values)
    counts = defined.sum(axis=1)
    sums = np.where(defined, values, 0.0).sum(axis=1)
    return np.where(counts > 0, sums / np.where(counts > 0, counts, 1), np.nan)


def _matched_summary(
    numerators: np.ndarray, denominators: np.ndarray, resampled: np.ndarray
) -> dict[str, Any]:
    """A share at matched asks: its mean over the draws, and its interval over the resamples."""
    per_draw = _divide(numerators, denominators)
    defined = per_draw[np.isfinite(per_draw)]
    return {
        "estimate": float(defined.mean()) if defined.size else None,
        "draws_defined": int(defined.size),
    } | interval(_nanmean(resampled))


# -- command line -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="analysis", required=True)
    first = commands.add_parser("e1", help="the floor and the choices above it")
    first.add_argument("runs_csv", type=Path)
    first.add_argument("choices_csv", type=Path)
    fourth = commands.add_parser("e4", help="the floor under its variants")
    fourth.add_argument("variants_dir", type=Path)
    second = commands.add_parser("e2", help="the experts' labels against the routing")
    second.add_argument("labels_json", type=Path)
    second.add_argument("key_json", type=Path)
    second.add_argument("choices_csv", type=Path)
    for command in (first, fourth, second):
        command.add_argument("--out", type=Path, default=None,
                             help="the JSON to write (default: <analysis>.json here)")
    args = parser.parse_args(argv)

    try:
        if args.analysis == "e1":
            result = e1(args.runs_csv, args.choices_csv)
        elif args.analysis == "e4":
            result = e4(args.variants_dir)
        else:
            result = e2(args.labels_json, args.key_json, args.choices_csv)
    except (OSError, ValueError) as exc:
        print(f"study_readers {args.analysis}: {exc}", file=sys.stderr)
        return 2
    out = args.out or Path(f"{args.analysis}.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
