"""The independent verifier, driven by a scripted fake client on synthetic runs.

Two runs are built here. One carries three planted problems: a metric labelled as a different
kind of quantity, a stability claim about an output the sweep never measured, and a figure that
does not round to what the outputs hold. The other is the same run written correctly. Every
file, column and number is invented for the test, and nothing reaches a model or the network:
the probes run in the real sandbox on a copy of the synthetic run.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from beacon.check.field_dictionary import FieldDictionary
from beacon.verify import verify_run
from beacon.verify.routing import ANTHROPIC_API
from beacon.verify.run import united
from beacon.verify.run_copy import allowed_files, copy_run
from tests.test_agent import FakeClient, message, text_block, tool_use_block

DICTIONARY = FieldDictionary.from_mapping({
    "made_up_hazard": {
        "LOSS_SCORE": {
            "definition": "Percentile of a made-up yearly loss",
            "unit": "",
            "quantity": "score",
            "documented_at": "https://example.invalid/made-up-docs",
        },
    },
})

PLANTED = [
    "# A made-up flood report",
    "",
    "Units are ranked by expected annual loss in dollars.",
    "The scores within the top set hold steady across every choice the run varied.",
    "The top unit, U01, scores 0.95.",
    "The highest-ranked units cluster on the west bank.",
]

CLEAN = [
    "# A made-up flood report",
    "",
    "Units are ranked by expected loss percentile.",
    "The top set held steady across every choice the run varied.",
    "The top unit, U01, scores 0.91.",
    "The highest-ranked units cluster on the west bank.",
]

SECRETS = ("SECRET-CONVERSATION", "SECRET-REVIEW", "SECRET-CHECKPOINT", "SECRET-OUTSIDE")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run(tmp_path: Path, report: list[str], name: str = "run") -> Path:
    run = tmp_path / name
    (run / "workspace").mkdir(parents=True)
    (run / "report.md").write_text("\n".join(report) + "\n")
    (run / "answer.json").write_text(json.dumps({
        "kind": "ranking", "score_column": "score", "source_score_column": "LOSS_SCORE",
        "what": "a made-up loss percentile", "units": "units",
        "headline": "the first unit carries the most",
    }))
    _write_csv(run / "ranking.csv", [
        {"unit": "U01", "score": 0.9134}, {"unit": "U02", "score": 0.5},
        {"unit": "U03", "score": 0.25},
    ])
    _write_csv(run / "sweep.csv", [
        {"weighting": w, "ok": True, "top_k": "U01|U02"} for w in (0.2, 0.5, 0.8)
    ])
    (run / "manifest-abc123.json").write_text(json.dumps({
        "run_id": "abc123",
        "choices": [{"name": "weighting", "taken": 0.5, "alternatives": [0.2, 0.8],
                     "kind": "technical"}],
        "fetches": [{"source": "made_up_hazard", "ok": True}],
        "notes": [],
    }))
    (run / "noise_floor.json").write_text(json.dumps({"floor": None, "reason": "none measured"}))
    (run / "workspace" / "layers.json").write_text("{}")
    # What the verifier must never see.
    (run / "transcript.jsonl").write_text(
        json.dumps({"event": "run", "model": "claude-made-up-analyst"}) + "\n"
        + json.dumps({"event": "say", "text": "SECRET-CONVERSATION"}) + "\n"
    )
    (run / "review.json").write_text(json.dumps({"note": "SECRET-REVIEW"}))
    (run / "review.md").write_text("SECRET-REVIEW\n")
    (run / "workspace" / "run-state.json").write_text(json.dumps({"m": "SECRET-CHECKPOINT"}))
    outside = tmp_path / f"{name}-outside.csv"
    outside.write_text("unit,score\nSECRET-OUTSIDE,1\n")
    os.symlink(outside, run / "linked.geojson")
    return run


def _used(response: SimpleNamespace, tokens_in: int = 100, tokens_out: int = 10):
    response.usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out)
    return response


def _say(payload: dict) -> SimpleNamespace:
    return _used(message(stop_reason="end_turn", content=[text_block(json.dumps(payload))]))


def _tools(*calls: tuple[str, dict]) -> SimpleNamespace:
    blocks = [tool_use_block(f"t{i}", name, args) for i, (name, args) in enumerate(calls)]
    return _used(message(stop_reason="tool_use", content=blocks))


def _claims(report: list[str], *keep: str) -> SimpleNamespace:
    """The extraction call's answer: the claims named in ``keep`` (all four by default)."""
    stated = {"figure": 0.95 if report is PLANTED else 0.91}
    referents = {"metric_label": "score", "robustness": "score" if report is PLANTED else "answer",
                 "figure": "score", "spatial": "answer"}
    lines = {"metric_label": 3, "robustness": 4, "figure": 5, "spatial": 6}
    kinds = keep or ("metric_label", "robustness", "figure", "spatial")
    return _say({"claims": [
        {"id": f"c{i}", "text": report[lines[k] - 1], "line": lines[k], "kind": k,
         "referent": referents[k], "stated_value": stated.get(k),
         "support": report[lines[k] - 1]}
        for i, k in enumerate(kinds, start=1)
    ]})


def _verdict(verdict: str, quote: str = "", probe: str | None = None) -> SimpleNamespace:
    evidence = [{"file": "probe", "line": None, "quote": quote}] if quote else []
    return _say({"verdict": verdict, "reason": "made-up", "evidence": evidence,
                 "probe_code": probe})


PROBE = (
    "import pandas as pd\n"
    "r = pd.read_csv('ranking.csv')\n"
    "print('top unit', r.iloc[0]['unit'])\n"
)


def _factory(client: FakeClient, routes: list | None = None):
    def build(route):
        if routes is not None:
            routes.append(route)
        return client

    return build


def _verify(run: Path, client: FakeClient, **kwargs) -> dict:
    kwargs.setdefault("passes", 1)
    kwargs.setdefault("model", "claude-made-up-verifier")
    return verify_run(run, dictionary=DICTIONARY, client_factory=_factory(client), **kwargs)


# -- planted problems and a clean run ---------------------------------------------------------


def test_planted_problems_are_found_by_the_audit_and_located(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED),
        _tools(("list_files", {})),
        _verdict("cannot_tell"),
    ])

    record = _verify(run, client)

    found = {(f["line"], f["kind"], f["source"]) for f in record["findings"]}
    assert found == {(3, "metric_label", "audit"), (4, "robustness", "audit"),
                     (5, "figure", "audit")}
    assert all(f["found_in_passes"] == 1 for f in record["findings"])
    assert json.loads((run / "verification.json").read_text())["findings"] == record["findings"]


def test_the_audits_verdicts_stand_and_only_the_rest_reach_the_model(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([_claims(PLANTED), _verdict("supported")])

    record = _verify(run, client)

    checked = [e["claim"]["kind"] for e in record["pass_results"][0]["claims"] if e["check"]]
    assert checked == ["spatial"]
    assert len(client.messages.calls) == 2, "one extraction call and one check"


def test_a_clean_run_is_silent(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN),
        _tools(("probe", {"code": PROBE})),
        _verdict("supported", "top unit U01", PROBE),
    ])

    record = _verify(run, client)

    assert record["findings"] == []
    verdicts = {e["claim"]["kind"]: (e["audit"] or e["check"])["verdict"]
                for e in record["pass_results"][0]["claims"]}
    assert verdicts == {"metric_label": "consistent", "robustness": "consistent",
                        "figure": "consistent", "spatial": "supported"}


# -- contradictions --------------------------------------------------------------------------


def test_a_contradiction_its_probe_reproduces_becomes_a_finding(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _tools(("probe", {"code": PROBE})),
        _verdict("contradicted", "top unit U01", PROBE),
    ])

    record = _verify(run, client)

    (finding,) = record["findings"]
    assert finding["source"] == "checker" and finding["line"] == 6
    assert finding["probe_code"] == PROBE
    assert "top unit U01" in finding["evidence"]["reproduced"]


def test_a_contradiction_its_probe_does_not_reproduce_is_dropped(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _tools(("probe", {"code": PROBE})),
        _verdict("contradicted", "top unit U07", PROBE),
    ])

    record = _verify(run, client)

    assert record["findings"] == []
    (entry,) = record["pass_results"][0]["claims"]
    assert entry["check"]["verdict"] == "contradicted"
    assert entry["confirmation"]["confirmed"] is False
    assert "U07" in entry["confirmation"]["reason"]


def test_a_contradiction_with_no_probe_is_dropped(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([_claims(CLEAN, "spatial"), _verdict("contradicted", "anything")])

    record = _verify(run, client)

    assert record["findings"] == []
    assert record["pass_results"][0]["claims"][0]["confirmation"]["confirmed"] is False


# -- the budget ------------------------------------------------------------------------------


def test_the_five_call_budget_is_enforced(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _tools(*[("list_files", {})] * 7),
        _verdict("cannot_tell"),
    ])

    record = _verify(run, client)

    check = record["pass_results"][0]["claims"][0]["check"]
    assert check["tool_calls"] == 5
    answered = client.messages.calls[2]["messages"][-1]["content"]
    refused = [r for r in answered if r.get("is_error")]
    assert len(answered) == 7 and len(refused) == 2
    assert all("budget" in str(r["content"]) for r in refused)


def test_each_claim_starts_from_a_fresh_context(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED, "spatial", "spatial"),
        _verdict("cannot_tell"),
        _verdict("cannot_tell"),
    ])

    _verify(run, client)

    second_check = client.messages.calls[2]["messages"]
    assert len(second_check) == 1, "the second claim's check must not carry the first one's turns"


# -- what the verifier can see ---------------------------------------------------------------


def test_forbidden_files_never_reach_the_copy_or_the_model(tmp_path):
    run = _run(tmp_path, CLEAN)

    copied = copy_run(run, tmp_path / "copy")
    names = {str(p.relative_to(copied)) for p in copied.rglob("*") if p.is_file()}

    assert names == {"report.md", "answer.json", "ranking.csv", "sweep.csv", "noise_floor.json",
                     "manifest-abc123.json", "workspace/layers.json"}
    assert [str(p) for p in allowed_files(run)] == sorted(names)

    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _tools(("list_files", {}), ("read_file", {"path": "../review.json"})),
        _verdict("cannot_tell"),
    ])
    _verify(run, client)
    sent = json.dumps(client.messages.calls, default=str)
    for secret in SECRETS:
        assert secret not in sent


# -- passes and their union ------------------------------------------------------------------


def test_the_union_counts_how_many_passes_found_each_finding(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED, "metric_label", "figure"),
        _claims(PLANTED, "figure", "robustness"),
        _claims(PLANTED, "metric_label", "figure"),
    ])

    record = _verify(run, client, passes=3)

    counted = [(f["kind"], f["found_in_passes"], f["passes"]) for f in record["findings"]]
    assert counted == [
        ("figure", 3, [1, 2, 3]),
        ("metric_label", 2, [1, 3]),
        ("robustness", 1, [2]),
    ]
    assert [len(r["findings"]) for r in record["pass_results"]] == [2, 2, 2]


def test_one_finding_is_counted_once_per_pass():
    finding = {"line": 3, "kind": "figure", "referent": "Score", "source": "audit"}
    results = [
        {"pass": 1, "findings": [finding, dict(finding, referent="score")]},
        {"pass": 2, "findings": []},
    ]

    (merged,) = united(results)
    assert merged["found_in_passes"] == 1 and merged["passes"] == [1]


# -- tokens and routing ----------------------------------------------------------------------


def test_tokens_are_recorded_for_every_call(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _tools(("list_files", {})),
        _verdict("cannot_tell"),
    ])

    record = _verify(run, client)

    assert [(u["role"], u["claim_id"], u["call"]) for u in record["usage"]] == [
        ("claims", None, 1), ("checker", "c1", 1), ("checker", "c1", 2),
    ]
    assert record["tokens"]["all"]["input_tokens"] == 300
    assert record["tokens"]["by_role"]["checker"]["calls"] == 2


def test_each_role_is_routed_by_its_model(tmp_path, monkeypatch):
    run = _run(tmp_path, CLEAN)
    monkeypatch.setenv("BEACON_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.delenv("BEACON_VERIFIER_MODEL", raising=False)
    routes: list = []
    client = FakeClient([_claims(CLEAN, "figure")])

    record = verify_run(run, passes=1, dictionary=DICTIONARY, models={"checker": "gw-model"},
                        client_factory=_factory(client, routes))

    assert record["models"] == {"claims": "claude-made-up-analyst", "checker": "gw-model"}
    assert [(r.model, r.base_url, r.key_variable) for r in routes] == [
        ("claude-made-up-analyst", ANTHROPIC_API, "ANTHROPIC_API_KEY"),
        ("gw-model", "https://gateway.invalid/v1", "BEACON_API_KEY"),
    ]
    assert client.messages.calls[0]["model"] == "claude-made-up-analyst"


def test_the_verifier_variable_names_the_model_when_none_is_given(tmp_path, monkeypatch):
    run = _run(tmp_path, CLEAN)
    monkeypatch.setenv("BEACON_VERIFIER_MODEL", "claude-made-up-checker")
    client = FakeClient([_claims(CLEAN, "figure")])

    record = verify_run(run, passes=1, dictionary=DICTIONARY, client_factory=_factory(client))

    assert set(record["models"].values()) == {"claude-made-up-checker"}


def test_passes_must_be_at_least_one(tmp_path):
    with pytest.raises(ValueError):
        verify_run(_run(tmp_path, CLEAN), passes=0, client_factory=lambda _r: None)
