"""The readers of the registered analyses, on invented inputs whose answers are worked by hand.

Every run, choice, label and number here is invented. Each expected number is derived in the
comment beside it. Quartiles are numpy's linear ones: over sorted values ``v[0..n-1]`` the
quantile ``p`` sits at position ``(n - 1) * p``, between the two values either side of it.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "study_readers.py"


def _load():
    spec = importlib.util.spec_from_file_location("study_readers", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["study_readers"] = module
    spec.loader.exec_module(module)
    return module


readers = _load()

RUN_FIELDS = ["request", "domain", "model", "replicate", "run_dir", "floor", "status"]
CHOICE_FIELDS = ["run_dir", "name", "kind", "movement", "sobol_first_order", "sobol_total",
                 "floor_verdict", "route", "asked_by_agent"]


def _csv(path: Path, fields: list[str], rows: list[dict]) -> Path:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({f: row.get(f, "") for f in fields})
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- e1 ---------------------------------------------------------------------------------------


def _run(name, domain, model, floor, status="ok"):
    return {"request": name, "domain": domain, "model": model, "replicate": 1,
            "run_dir": f"{name}/{model}/rep1", "floor": floor, "status": status}


def _choice(run, name, kind, movement="", verdict="", first="", total="", route="settle",
            asked=False):
    return {"run_dir": run["run_dir"], "name": name, "kind": kind, "movement": movement,
            "sobol_first_order": first, "sobol_total": total, "floor_verdict": verdict,
            "route": route, "asked_by_agent": asked}


def _e1_inputs(tmp_path, *, b_above=True):
    a = _run("made-up-a", "flood", "m1", 0.1)
    b = _run("made-up-b", "flood", "m2", 0.2)
    c = _run("made-up-c", "heat", "m1", 0.1)
    d = _run("made-up-d", "heat", "m2", 0.4)
    e = _run("made-up-e", "flood", "m1", 0.0)
    f = _run("made-up-f", "heat", "m1", "")
    g = _run("made-up-g", "heat", "m2", "", status="failed")
    h = _run("made-up-h", "flood", "m2", "", status="timeout")
    choices = [
        _choice(a, "a1", "technical", 0.3, "above", 0.6, 0.7),
        _choice(a, "a2", "value", 0.05, "inside", 0.3, 0.4),
        _choice(b, "b1", "technical", 0.4, "above" if b_above else "inside", 0.2, 0.3),
        _choice(b, "b2", "rule", "", "not varied"),
        _choice(c, "c1", "technical", 0.1, "inside", 0.1, 0.1),
        _choice(d, "d1", "value", 0.2, "inside", 0.9, 0.9),
        _choice(e, "e1", "technical", 0.2, "above", 0.5, 0.5),
        _choice(f, "f1", "value", 0.2, "no floor"),
        _choice(g, "g1", "value", 0.9, "above", 0.9, 0.9),
    ]
    runs_csv = _csv(tmp_path / "runs.csv", RUN_FIELDS, [a, b, c, d, e, f, g, h])
    choices_csv = _csv(tmp_path / "choices.csv", CHOICE_FIELDS, choices)
    return runs_csv, choices_csv


def test_e1_on_runs_whose_share_sits_exactly_at_the_falsifier(tmp_path):
    runs_csv, choices_csv = _e1_inputs(tmp_path)
    out = tmp_path / "e1.json"

    assert readers.main(["e1", str(runs_csv), str(choices_csv), "--out", str(out)]) == 0
    result = json.loads(out.read_text())

    assert result["inputs"]["runs_csv"]["sha256"] == _sha(runs_csv)
    assert result["inputs"]["choices_csv"]["sha256"] == _sha(choices_csv)
    # Eight runs read; g failed and h timed out, so six are included.
    assert (result["runs_read"], result["runs_included"]) == (8, 6)
    assert result["runs_excluded_by_status"] == {"failed": 1, "timeout": 1}
    # a, b, c, d have floors above zero; e's is zero; f has none.
    assert result["floor_status_counts"] == {"measured": 4, "no floor measured": 1, "zero": 1}
    by_run = {r["run_dir"]: r for r in result["runs"]}
    assert by_run["made-up-a/m1/rep1"]["choices_by_kind"] == {"technical": 1, "value": 1}

    share = result["share_with_a_choice_above"]
    # a and b have a choice above, c and d do not: 2 of 4.
    overall = share["overall"]
    assert (overall["estimate"], overall["numerator"], overall["denominator"]) == (0.5, 2, 4)
    assert 0.0 <= overall["low"] <= 0.5 <= overall["high"] <= 1.0
    assert overall["resamples"] == 4000
    # flood is a and b, both above: 1.0 in every resample. heat is c and d: 0.0 throughout.
    flood, heat = share["by_domain"]["flood"], share["by_domain"]["heat"]
    assert (flood["estimate"], flood["low"], flood["high"]) == (1.0, 1.0, 1.0)
    assert (heat["estimate"], heat["low"], heat["high"]) == (0.0, 0.0, 0.0)
    # m1 is a (above) and c (not); m2 is b (above) and d (not): 0.5 each.
    assert share["by_model"]["m1"]["estimate"] == share["by_model"]["m2"]["estimate"] == 0.5
    # e is the only zero floor, and its one choice is above: 1 of 1.
    zero = result["share_with_a_choice_above_among_zero_floors"]
    assert (zero["runs"], zero["estimate"]) == (1, 1.0)

    # movement / floor over choices of runs with a floor above zero:
    # a1 0.3/0.1 = 3.0, a2 0.05/0.1 = 0.5, b1 0.4/0.2 = 2.0, c1 0.1/0.1 = 1.0, d1 0.2/0.4 = 0.5
    # (b2 has no movement). Sorted 0.5, 0.5, 1.0, 2.0, 3.0: the median at position 2 is 1.0,
    # q1 at position 1 is 0.5, q3 at position 3 is 2.0.
    ratio = result["movement_over_floor"]
    assert ratio["n"] == 5
    assert (ratio["median"], ratio["q1"], ratio["q3"]) == pytest.approx((1.0, 0.5, 2.0))

    # Technical first-order shares of the included runs: a1 0.6, b1 0.2, c1 0.1, e1 0.5.
    # Sorted 0.1, 0.2, 0.5, 0.6: median at 1.5 is 0.35, q1 at 0.75 is 0.1 + 0.75 * 0.1 = 0.175,
    # q3 at 2.25 is 0.5 + 0.25 * 0.1 = 0.525, mean 1.4 / 4 = 0.35.
    technical = result["shares_by_kind"]["technical"]["first_order"]
    assert technical["n"] == 4
    assert (technical["median"], technical["q1"], technical["q3"]) == pytest.approx(
        (0.35, 0.175, 0.525)
    )
    assert technical["mean"]["estimate"] == pytest.approx(0.35)
    # Value totals: a2 0.4, d1 0.9 (f1 has none, g1 is not included): mean 1.3 / 2 = 0.65.
    assert result["shares_by_kind"]["value"]["total"]["mean"]["estimate"] == pytest.approx(0.65)
    # The rule choice b2 has no shares at all.
    rule = result["shares_by_kind"]["rule"]["first_order"]
    assert (rule["n"], rule["mean"]["estimate"]) == (0, None)

    # 0.5 is not below 0.5, so the falsifier does not fire.
    assert result["falsifier"]["share"] == 0.5 and result["falsifier"]["fired"] is False


def test_e1_falsifier_fires_below_one_half(tmp_path):
    runs_csv, choices_csv = _e1_inputs(tmp_path, b_above=False)
    out = tmp_path / "e1.json"

    readers.main(["e1", str(runs_csv), str(choices_csv), "--out", str(out)])
    result = json.loads(out.read_text())

    # Only a has a choice above now: 1 of 4 = 0.25, below 0.5.
    assert result["falsifier"]["share"] == 0.25 and result["falsifier"]["fired"] is True


# -- e4 ---------------------------------------------------------------------------------------


def _variant(directory: Path, run: int, name: str, floor, *, changed=False, outcome="measured",
             run_floor=0.1) -> None:
    run_dir = directory / "made-up-request" / "made-up-model" / f"rep{run}"
    folder = run_dir.parent / f"rep{run}.floor_variants" / "floor_variants"
    folder.mkdir(parents=True, exist_ok=True)
    choices = [
        {"name": "made_up_above", "run_verdict": "above",
         "verdict": "inside" if changed else "above"},
        # A verdict that was inside and is above under the variant is not one of the run's
        # above verdicts, so it never counts.
        {"name": "made_up_inside", "run_verdict": "inside", "verdict": "above"},
    ]
    (folder / f"{name}.json").write_text(json.dumps({
        "variant": name, "run_dir": str(run_dir), "outcome": outcome,
        "floor": floor if outcome == "measured" else None,
        "run_floor": {"floor": run_floor}, "choices": choices,
    }))


def test_e4_reports_a_planted_flip_and_fires_only_above_one_in_ten(tmp_path):
    variants = tmp_path / "batch"
    for run in range(10):
        # Floors 0.10 to 0.19 against the run's 0.1; run 0's above verdict flips.
        _variant(variants, run, "draws1000-zeros_hold-seed0", 0.1 + 0.01 * run,
                 changed=run == 0)
        # The same floor as the run's; runs 0 and 1 flip.
        _variant(variants, run, "draws200-zeros_perturb-seed0", 0.1, changed=run in (0, 1))
        # Only run 9 has replicate tables; the rest measured no floor.
        _variant(variants, run, "replicates-zeros_hold-seed0", 0.12,
                 outcome="measured" if run == 9 else "no floor measured")
    (variants / "made-up-request" / "made-up-model" / "rep0.floor_variants" / "floor_variants"
     / "broken.json").write_text("{")
    (variants / "notes.json").write_text("{}")
    out = tmp_path / "e4.json"

    assert readers.main(["e4", str(variants), "--out", str(out)]) == 0
    result = json.loads(out.read_text())

    # 31 files sit in floor_variants folders (30 variants and the broken one); notes.json does
    # not.
    assert result["files_read"] == 31 and len(result["inputs"]["files"]) == 31
    assert result["files_unreadable"] == [
        "made-up-request/made-up-model/rep0.floor_variants/floor_variants/broken.json"
    ]
    draws = result["variants"]["draws1000-zeros_hold-seed0"]
    # Differences 0.00, 0.01, ..., 0.09: median at position 4.5 is 0.045, q1 at 2.25 is
    # 0.02 + 0.25 * 0.01 = 0.0225, q3 at 6.75 is 0.06 + 0.75 * 0.01 = 0.0675, mean 0.45 / 10.
    difference = draws["floor_difference"]
    assert difference["n"] == 10 and draws["runs_compared"] == 10
    assert (difference["median"], difference["q1"], difference["q3"]) == pytest.approx(
        (0.045, 0.0225, 0.0675)
    )
    assert difference["mean"]["estimate"] == pytest.approx(0.045)
    assert 0.0 <= difference["mean"]["low"] <= 0.045 <= difference["mean"]["high"] <= 0.09
    # One of ten above verdicts changes: 0.1, which is not more than 0.1. A resample without run
    # 0 has a share of 0, and 0.9 ** 10 = 35% of resamples leave it out, so the low end is 0.
    changed = draws["above_verdicts_changed"]
    assert (changed["estimate"], changed["numerator"], changed["denominator"]) == (0.1, 1, 10)
    assert changed["low"] == 0.0
    assert draws["falsifier"]["fired"] is False
    # Two of ten change under perturbed zero margins: 0.2, more than 0.1.
    perturbed = result["variants"]["draws200-zeros_perturb-seed0"]
    assert perturbed["above_verdicts_changed"]["estimate"] == 0.2
    assert perturbed["falsifier"]["fired"] is True
    assert perturbed["floor_difference"]["median"] == 0.0
    # Replicates: nine runs measured no floor and are left out; run 9 kept its verdict, 0 of 1.
    replicates = result["variants"]["replicates-zeros_hold-seed0"]
    assert (replicates["runs"], replicates["runs_compared"]) == (10, 1)
    assert replicates["variant_measured_no_floor"] == 9
    assert replicates["above_verdicts_changed"]["estimate"] == 0.0
    assert replicates["falsifier"]["fired"] is False


# -- e2 ---------------------------------------------------------------------------------------

R1, R2 = "req-a/model-x/rep1", "req-b/model-y/rep1"


def _label(kind, ask, defend="yes"):
    return {"kind_label": kind, "should_ask": ask, "defend": defend, "note": ""}


def _e2_inputs(tmp_path):
    # Run 1: a and b are asked by the gate; a and c are the agent's value choices; the agent put
    # b and d to a person itself.
    # Run 2: e and h are asked by the gate; f and h are value choices; the agent asked e.
    choices = [
        {"run_dir": R1, "name": "a", "kind": "value", "route": "ask", "asked_by_agent": False},
        {"run_dir": R1, "name": "b", "kind": "technical", "route": "ask", "asked_by_agent": True},
        {"run_dir": R1, "name": "c", "kind": "value", "route": "settle", "asked_by_agent": False},
        {"run_dir": R1, "name": "d", "kind": "technical", "route": "settle",
         "asked_by_agent": True},
        {"run_dir": R2, "name": "e", "kind": "technical", "route": "ask", "asked_by_agent": True},
        {"run_dir": R2, "name": "f", "kind": "value", "route": "settle", "asked_by_agent": False},
        {"run_dir": R2, "name": "g", "kind": "technical", "route": "settle",
         "asked_by_agent": False},
        {"run_dir": R2, "name": "h", "kind": "value", "route": "ask", "asked_by_agent": False},
        {"run_dir": R2, "name": "i", "kind": "technical", "route": "settle",
         "asked_by_agent": False},
        # A run nobody labelled.
        {"run_dir": "req-c/model-x/rep1", "name": "z", "kind": "value", "route": "ask",
         "asked_by_agent": True},
    ]
    choices_csv = _csv(tmp_path / "choices.csv", CHOICE_FIELDS, choices)
    key = {"seed": 7, "out_dir": "/made/up/out", "packets": {
        "pk1": {"run": f"/made/up/out/{R1}"},
        "pk2": {"run": f"/made/up/out/{R2}"},
        "pk3": {"run": "/made/up/out/req-c/model-x/rep1"},
    }}
    key_json = tmp_path / "key.json"
    key_json.write_text(json.dumps(key))
    locked = "2026-10-01T10:00:00Z"
    labels = [
        # Expert C on run 1, read from a stored path. d is unsure.
        {"path": "labels/viewer-c/packets/pk1", "data": {
            "expert_code": "EXP-C",
            "stage1": {"locked_at": locked, "choices": {
                "a": _label("value-laden", "yes"), "b": _label("technical", "yes"),
                "c": _label("value-laden", "no"), "d": _label("unsure", "unsure")}}}},
        # Expert D never locked run 1, so their answers do not count.
        {"packet_id": "pk1", "viewer_id": "viewer-d", "expert_code": "EXP-D",
         "stage1": {"locked_at": None, "choices": {
             "a": _label("technical", "no"), "b": _label("technical", "no")}}},
        # Experts A and B on run 2 agree on e, f, g, h and disagree on i.
        {"packet_id": "pk2", "viewer_id": "viewer-a", "expert_code": "EXP-A",
         "stage1": {"locked_at": locked, "choices": {
             "e": _label("technical", "yes"), "f": _label("value-laden", "no"),
             "g": _label("technical", "no"), "h": _label("value-laden", "yes"),
             "i": _label("technical", "yes")}}},
        {"packet_id": "pk2", "viewer_id": "viewer-b", "expert_code": "EXP-B",
         "stage1": {"locked_at": locked, "choices": {
             "e": _label("technical", "yes"), "f": _label("value-laden", "no"),
             "g": _label("technical", "no"), "h": _label("value-laden", "yes"),
             "i": _label("value-laden", "no")}}},
    ]
    labels_json = tmp_path / "labels.json"
    labels_json.write_text(json.dumps(labels))
    return labels_json, key_json, choices_csv


def test_e2_scores_policies_by_the_registered_rules(tmp_path):
    labels_json, key_json, choices_csv = _e2_inputs(tmp_path)
    out = tmp_path / "e2.json"

    assert readers.main(["e2", str(labels_json), str(key_json), str(choices_csv),
                         "--out", str(out)]) == 0
    result = json.loads(out.read_text())

    assert result["inputs"]["labels_json"]["sha256"] == _sha(labels_json)
    assert result["inputs"]["key_json"]["sha256"] == _sha(key_json)
    counts = result["counts"]
    # Four documents, three locked; runs 1 and 2 labelled, run 2 by two experts; nine choices.
    # Targets: a, b, e, h positive; c, f, g negative; d unsure; i a disagreement.
    assert {k: counts[k] for k in ("label_documents", "locked", "not_locked", "runs_labelled",
                                   "runs_double_labelled", "choices", "positive", "negative",
                                   "unsure", "disagreement")} == {
        "label_documents": 4, "locked": 3, "not_locked": 1, "runs_labelled": 2,
        "runs_double_labelled": 1, "choices": 9, "positive": 4, "negative": 3, "unsure": 1,
        "disagreement": 1,
    }

    standing = result["as_they_stand"]
    # beacon asks a, b in run 1 and e, h in run 2: 2 per run, all four positive, so precision
    # 4 / 4 and recall 4 / 4, in every resample too.
    assert standing["beacon"]["asks_per_run"]["estimate"] == 2.0
    assert (standing["beacon"]["precision"]["estimate"],
            standing["beacon"]["recall"]["estimate"]) == (1.0, 1.0)
    assert (standing["beacon"]["recall"]["low"], standing["beacon"]["recall"]["high"]) == (1, 1)
    # label_only asks a, c and f, h: a and h positive, c and f negative. Precision 2 / 4,
    # recall 2 / 4.
    assert (standing["label_only"]["precision"]["estimate"],
            standing["label_only"]["recall"]["estimate"]) == (0.5, 0.5)
    # agent_own asks b, d and e: 3 asks over 2 runs is 1.5. b and e are positive and d is
    # unsure, which is in neither denominator: precision 2 / 2, recall 2 / 4.
    agent = standing["agent_own"]
    assert agent["asks_per_run"]["estimate"] == 1.5
    assert (agent["precision"]["estimate"], agent["recall"]["estimate"]) == (1.0, 0.5)
    assert (agent["precision"]["denominator"], agent["recall"]["denominator"]) == (2, 4)

    matched = result["matched_asks"]
    # k is 2 in both runs. beacon and label_only already ask about 2 in each, so nothing is
    # drawn: recall 1.0 and 0.5 exactly.
    assert matched["beacon"]["asks_per_run"]["estimate"] == 2.0
    assert matched["beacon"]["recall"]["estimate"] == 1.0
    assert matched["label_only"]["recall"]["estimate"] == 0.5
    assert matched["label_only"]["precision"]["estimate"] == 0.5
    # agent_own keeps b, d in run 1 (1 positive) and adds one of f, g, h, i to e in run 2: h
    # with chance 1/4 gives 2 positives, else 1. Recall (1 + 1.25) / 4 = 0.5625 on average.
    # Precision: h gives 3 / 3, f or g 2 / 3, i (no target) 2 / 2, so
    # 0.25 * 1 + 0.5 * 2/3 + 0.25 * 1 = 0.8333.
    assert matched["agent_own"]["recall"]["estimate"] == pytest.approx(0.5625, abs=0.015)
    assert matched["agent_own"]["precision"]["estimate"] == pytest.approx(5 / 6, abs=0.025)
    # random draws 2 of 4 in run 1 (2 positives: 1 expected) and 2 of 5 in run 2 (2 positives:
    # 0.8 expected): recall 1.8 / 4 = 0.45 on average.
    assert matched["random"]["recall"]["estimate"] == pytest.approx(0.45, abs=0.03)

    contrasts = result["contrasts"]
    # beacon's recall is 1 and label_only's 0.5 in run 1 alone (1 / 2), run 2 alone (1 / 2) and
    # both (2 / 4), so the difference is 0.5 in every resample.
    label_only = contrasts["beacon_minus_label_only"]
    assert (label_only["estimate"], label_only["low"], label_only["high"]) == (0.5, 0.5, 0.5)
    assert result["falsifier"]["fired"] is False and result["falsifier"]["interval_low"] == 0.5
    # beacon minus agent_own: 1 - 0.5625 = 0.4375. Run 1 alone gives 1 - 1/2 = 0.5 exactly, and
    # run 2 alone 1 - 1.25 / 2 = 0.375 on average; each is a quarter of the resamples, so they
    # are the interval's ends.
    agent_own = contrasts["beacon_minus_agent_own"]
    assert agent_own["estimate"] == pytest.approx(0.4375, abs=0.015)
    assert agent_own["high"] == 0.5
    assert agent_own["low"] == pytest.approx(0.375, abs=0.03)

    agreement = result["agreement"]
    # should_ask over run 2, A as rows: e, h yes/yes; f, g no/no; i yes/no. Observed 4 / 5 =
    # 0.8. A says yes 3, no 2; B says yes 2, no 3; chance (3 * 2 + 2 * 3) / 25 = 0.48.
    # Kappa (0.8 - 0.48) / (1 - 0.48) = 0.32 / 0.52 = 8 / 13. One run, so every resample is it.
    ask = agreement["should_ask"]
    assert ask["n"] == 5 and ask["agreement"] == pytest.approx(0.8)
    assert ask["kappa"] == pytest.approx(8 / 13)
    assert ask["table"]["yes"] == {"yes": 2, "no": 1, "unsure": 0}
    assert ask["table"]["no"] == {"yes": 0, "no": 2, "unsure": 0}
    assert (ask["low"], ask["high"]) == pytest.approx((8 / 13, 8 / 13))
    # kind_label: f, h value-laden for both; e, g technical for both; i technical for A and
    # value-laden for B. Marginals A 2 value-laden, 3 technical; B 3 and 2. Again 8 / 13.
    kind = agreement["kind_label"]
    assert kind["kappa"] == pytest.approx(8 / 13)
    assert kind["table"]["technical"]["value-laden"] == 1
    # defend: both say yes throughout, so agreement is 1 and chance agreement is 1 too: kappa is
    # undefined, in the estimate and in every resample.
    defend = agreement["defend"]
    assert (defend["agreement"], defend["kappa"], defend["resamples"]) == (1.0, None, 0)

    # Each expert's kind label against the agent's kind, unsure left out:
    # C: a value/value, b technical/technical, c value/value (d unsure is left out);
    # A: e, g, i technical/technical, f, h value/value;
    # B: e, g technical/technical, f, h value/value, i value/technical.
    # 12 agree of 13. Experts: value 7, technical 6. Agent: value 6, technical 7.
    # Chance (7 * 6 + 6 * 7) / 169 = 84 / 169; kappa (156 - 84) / (169 - 84) = 72 / 85.
    against = result["kind_against_agent"]
    assert against["n"] == 13 and against["agreement"] == pytest.approx(12 / 13)
    assert against["kappa"] == pytest.approx(72 / 85)
    assert against["table"]["value"] == {"value": 6, "technical": 1}
    assert against["all_labels"]["unsure"] == {"value": 0, "technical": 1, "rule": 0}


def test_e2_counts_a_disagreement_only_where_both_experts_answered_differently():
    # One expert: their answer. Two who agree: that answer. Two who differ: a disagreement.
    assert readers._target(["yes"], 1) == "positive"
    assert readers._target(["unsure", "unsure"], 2) == "unsure"
    assert readers._target(["no", "yes"], 2) == "disagreement"
    assert readers._target(["no"], 2) == "incomplete"
    assert readers._target([], 1) == "unlabelled"


def test_kappa_on_a_hand_computed_table():
    import numpy as np

    # Rows the first rater, columns the second: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no.
    # Observed (20 + 15) / 50 = 0.7. Rows 25 and 25, columns 30 and 20:
    # chance (25 * 30 + 25 * 20) / 2500 = 0.5. Kappa (0.7 - 0.5) / (1 - 0.5) = 0.4.
    agreement, kappa = readers.kappa(np.array([[20.0, 5.0], [10.0, 15.0]]))

    assert agreement == pytest.approx(0.7) and kappa == pytest.approx(0.4)
