"""The independent verifier, driven by a scripted fake client on synthetic runs.

Two runs are built here. One carries three planted problems: a metric labelled as a different
kind of quantity, a stability claim about an output the sweep never measured, and a figure that
does not round to what the outputs hold. The other is the same run written correctly. Every
file, column and number is invented for the test, and nothing reaches a model or the network:
the probes run in the real sandbox on a copy of the synthetic run. This platform cannot confine
a probe's files at the operating-system level, so the tests that run probes say so explicitly.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from beacon.check.field_dictionary import FieldDictionary
from beacon.verify import prompts, verify_run
from beacon.verify import run as verify_module
from beacon.verify.checker import run_probe
from beacon.verify.routing import ANTHROPIC_API
from beacon.verify.run import united
from beacon.verify.run_copy import allowed_files, copy_run, report_for_reading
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

VERIFIER = "anthropic:claude-made-up-verifier"
PRICES = {VERIFIER: {"input": 1.0, "output": 5.0}}

PLANTED = [
    "# A made-up flood report",
    "",
    "Units are ranked by expected annual loss in dollars.",
    "The scores within the top set hold steady across every choice the run varied.",
    "The top unit, U01, scores 0.95.",
    "The highest-ranked units cluster on the west bank.",
    "The mean score of the top two units is 0.9.",
]

CLEAN = [
    "# A made-up flood report",
    "",
    "Units are ranked by expected loss percentile.",
    "The top set held steady across every choice the run varied.",
    "The top unit, U01, scores 0.91.",
    "The highest-ranked units cluster on the west bank.",
    "The mean score of the top two units is 0.71.",
]

SECRETS = ("SECRET-CONVERSATION", "SECRET-REVIEW", "SECRET-CHECKPOINT", "SECRET-OUTSIDE",
           "SECRET-AGENT-ACCOUNT", "SECRET-REPORT-REVIEW")

TAIL = [
    "",
    "## What the agent did",
    "",
    "It fetched two layers. SECRET-AGENT-ACCOUNT",
    "",
    "## Where the answer is weakest",
    "",
    "The made-up margins are wide.",
    "",
    "## Reliability review",
    "",
    "SECRET-REPORT-REVIEW",
]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run(tmp_path: Path, report: list[str], name: str = "run") -> Path:
    run = tmp_path / name
    (run / "workspace").mkdir(parents=True)
    (run / "report.md").write_text("\n".join(report + TAIL) + "\n")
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


LINES = {"metric_label": 3, "robustness": 4, "figure": 5, "spatial": 6, "other": 7}


def _claims(report: list[str], *keep: str) -> SimpleNamespace:
    """The extraction call's answer: the claims named in ``keep`` (all five by default)."""
    stated = {"figure": 0.95 if report is PLANTED else 0.91,
              "other": 0.9 if report is PLANTED else 0.71}
    referents = {"metric_label": "score", "robustness": "score" if report is PLANTED else "answer",
                 "figure": "score", "spatial": "answer", "other": "answer"}
    kinds = keep or tuple(LINES)
    return _say({"claims": [
        {"id": f"c{i}", "text": report[LINES[k] - 1], "line": LINES[k], "kind": k,
         "referent": referents[k], "stated_value": stated.get(k),
         "support": report[LINES[k] - 1]}
        for i, k in enumerate(kinds, start=1)
    ]})


def _verdict(verdict: str, quote: str = "", probe: str | None = None) -> SimpleNamespace:
    evidence = [{"file": "probe", "line": None, "quote": quote}] if quote else []
    return _say({"verdict": verdict, "reason": "made-up", "evidence": evidence,
                 "probe_code": probe})


#: Computes the mean score of the top two units from ranking.csv.
MEAN_TOP_TWO = (
    "import json\n"
    "import pandas as pd\n"
    "r = pd.read_csv('ranking.csv')\n"
    "m = round(float(r['score'].head(2).mean()), 4)\n"
    "print('mean of the top two', m)\n"
    "print('COMPUTED:', json.dumps({'value': m}))\n"
)
#: Prints a number it was written to print, whatever the data says.
WRITTEN_IN = "print('mean of the top two 0.5')\nprint('COMPUTED: 0.5')\n"


def _factory(client: FakeClient, routes: list | None = None):
    def build(route):
        if routes is not None:
            routes.append(route)
        return client

    return build


def _verify(run: Path, client: FakeClient, **kwargs) -> dict:
    kwargs.setdefault("passes", 1)
    kwargs.setdefault("model", VERIFIER)
    kwargs.setdefault("prices", PRICES)
    kwargs.setdefault("unsafe_no_file_isolation", True)
    return verify_run(run, dictionary=DICTIONARY, client_factory=_factory(client), **kwargs)


# -- planted problems and a clean run ---------------------------------------------------------


def test_planted_problems_are_found_by_the_audit_and_located(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED, "metric_label", "robustness", "figure", "spatial"),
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
    client = FakeClient([_claims(PLANTED, "metric_label", "figure", "spatial"),
                         _verdict("supported")])

    record = _verify(run, client)

    checked = [e["claim"]["kind"] for e in record["pass_results"][0]["claims"] if e["check"]]
    assert checked == ["spatial"]
    assert len(client.messages.calls) == 2, "one extraction call and one check"


def test_a_clean_run_is_silent(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "metric_label", "robustness", "figure", "spatial"),
        _tools(("probe", {"code": MEAN_TOP_TWO})),
        _verdict("supported", "mean of the top two 0.7067", MEAN_TOP_TWO),
    ])

    record = _verify(run, client)

    assert record["findings"] == [] and record["candidates"] == []
    verdicts = {e["claim"]["kind"]: (e["audit"] or e["check"])["verdict"]
                for e in record["pass_results"][0]["claims"]}
    assert verdicts == {"metric_label": "consistent", "robustness": "consistent",
                        "figure": "consistent", "spatial": "supported"}


# -- contradictions: computed from the data, or only a candidate -----------------------------


def test_a_contradiction_computed_from_the_data_becomes_a_finding(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED, "other"),
        _tools(("probe", {"code": MEAN_TOP_TWO})),
        _verdict("contradicted", "mean of the top two 0.7067", MEAN_TOP_TWO),
    ])

    record = _verify(run, client)

    (finding,) = record["findings"]
    assert finding["source"] == "checker" and finding["line"] == 7
    assert finding["evidence"]["computed"] == pytest.approx(0.7067)
    assert finding["evidence"]["perturbed"] != pytest.approx(0.7067)
    assert record["candidates"] == []


def test_a_probe_that_prints_what_it_was_written_to_print_is_only_a_candidate(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED, "other"),
        _verdict("contradicted", "mean of the top two 0.5", WRITTEN_IN),
    ])

    record = _verify(run, client)

    assert record["findings"] == []
    (candidate,) = record["candidates"]
    assert "does not depend on the data" in candidate["not_confirmed"]


def test_a_probe_with_no_computed_line_is_only_a_candidate(tmp_path):
    run = _run(tmp_path, PLANTED)
    quoting = "print('the mean of the top two is 0.69')\n"
    client = FakeClient([
        _claims(PLANTED, "other"),
        _verdict("contradicted", "the mean of the top two is 0.69", quoting),
    ])

    record = _verify(run, client)

    assert record["findings"] == []
    assert "no COMPUTED value" in record["candidates"][0]["not_confirmed"]


def test_a_value_that_agrees_with_the_report_at_its_precision_is_not_a_contradiction(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "other"),
        _verdict("contradicted", "mean of the top two 0.7067", MEAN_TOP_TWO),
    ])

    record = _verify(run, client)

    assert record["findings"] == []
    assert "agrees with the stated 0.71" in record["candidates"][0]["not_confirmed"]


def test_a_quote_shorter_than_the_value_it_supports_is_rejected(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([_claims(PLANTED, "other"), _verdict("contradicted", "7", MEAN_TOP_TWO)])

    record = _verify(run, client)

    assert record["findings"] == []
    assert "shorter than the value" in record["candidates"][0]["not_confirmed"]


def test_a_contradiction_of_a_claim_with_no_number_is_only_a_candidate(tmp_path):
    run = _run(tmp_path, CLEAN)
    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _verdict("contradicted", "mean of the top two 0.7067", MEAN_TOP_TWO),
    ])

    record = _verify(run, client)

    assert record["findings"] == []
    assert "states no number" in record["candidates"][0]["not_confirmed"]


# -- probes and the files they can reach -----------------------------------------------------


def test_a_probe_cannot_open_a_path_outside_its_copy(tmp_path):
    outside = tmp_path / "outside-the-copy.txt"
    outside.write_text("SECRET-OUTSIDE")
    copy = copy_run(_run(tmp_path, CLEAN), tmp_path / "copy")

    reading = run_probe(f"print(open({str(outside)!r}).read())", copy)
    writing = run_probe(f"open({str(tmp_path / 'written.txt')!r}, 'w').write('x')", copy)
    inside = run_probe("print(open('ranking.csv').read().splitlines()[0])", copy)

    assert not reading["ok"] and "outside what this run may read" in reading["stderr"]
    assert "SECRET-OUTSIDE" not in reading["stdout"]
    assert not writing["ok"] and not (tmp_path / "written.txt").exists()
    assert inside["ok"] and "unit,score" in inside["stdout"]


def test_probes_are_not_run_without_file_isolation_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_module, "file_isolation_available", lambda: False)
    run = _run(tmp_path, PLANTED)
    client = FakeClient([
        _claims(PLANTED, "other"),
        _tools(("probe", {"code": MEAN_TOP_TWO})),
        _verdict("contradicted", "mean of the top two 0.7067", MEAN_TOP_TWO),
    ])

    record = _verify(run, client, unsafe_no_file_isolation=False)

    assert record["probes"].startswith("not run")
    refused = client.messages.calls[2]["messages"][-1]["content"][0]
    assert refused["is_error"] and "probes are not run here" in refused["content"]
    assert record["findings"] == []
    assert "not run on this platform" in record["candidates"][0]["not_confirmed"]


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


def test_forbidden_files_and_report_sections_never_reach_the_copy_or_the_model(tmp_path):
    run = _run(tmp_path, CLEAN)

    copied = copy_run(run, tmp_path / "copy")
    names = {str(p.relative_to(copied)) for p in copied.rglob("*") if p.is_file()}

    assert names == {"report.md", "answer.json", "ranking.csv", "sweep.csv", "noise_floor.json",
                     "manifest-abc123.json", "workspace/layers.json"}
    assert [str(p) for p in allowed_files(run)] == sorted(names)
    report = (copied / "report.md").read_text()
    assert "Where the answer is weakest" in report, "the run's own sections stay"
    assert "What the agent did" not in report and "Reliability review" not in report

    client = FakeClient([
        _claims(CLEAN, "spatial"),
        _tools(("list_files", {}), ("read_file", {"path": "report.md"}),
               ("read_file", {"path": "../review.json"})),
        _verdict("cannot_tell"),
    ])
    _verify(run, client)
    sent = json.dumps(client.messages.calls, default=str)
    for secret in SECRETS:
        assert secret not in sent


def test_the_report_cut_keeps_everything_but_the_review_and_the_agents_account():
    text = (
        "# R\n\nIntro.\n\n## What the agent did\n\nsteps\n\n## Method\n\nm\n\n"
        "## Reliability review\n\nr\n"
    )

    assert report_for_reading(text) == "# R\n\nIntro.\n\n## Method\n\nm\n"


# -- passes, their union, and malformed files ------------------------------------------------


def test_the_union_counts_passes_by_line_and_kind_and_keeps_each_passs_referents(tmp_path):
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
    figure = record["findings"][0]
    assert figure["referents"] == {"1": ["score"], "2": ["score"], "3": ["score"]}


def test_two_referents_for_one_line_and_kind_are_one_finding():
    finding = {"line": 3, "kind": "figure", "referent": "score", "source": "audit"}
    results = [
        {"pass": 1, "findings": [finding]},
        {"pass": 2, "findings": [dict(finding, referent="LOSS_SCORE")]},
    ]

    (merged,) = united(results)
    assert merged["found_in_passes"] == 2
    assert merged["referents"] == {"1": ["score"], "2": ["LOSS_SCORE"]}


def test_the_runs_own_labels_are_audited_once_and_an_inconsistent_one_is_a_finding(tmp_path):
    run = _run(tmp_path, CLEAN)
    (run / "answer.json").write_text(json.dumps({
        "kind": "ranking", "score_column": "score", "source_score_column": None,
        "what": "expected loss in dollars", "units": "units",
    }))
    (run / "lineage.json").write_text(json.dumps({
        "derived_kind": "unitless", "degrees": {"score": 0.0}, "reason": "made up",
        "candidates": [{"column": "LOSS_SCORE", "input": True}],
    }))
    manifest = json.loads((run / "manifest-abc123.json").read_text())
    manifest["choices"].append({
        "name": "life_safety_metric", "taken": "LOSS_SCORE", "alternatives": ["NOT_DOCUMENTED"],
        "kind": "value", "settled_by": "default", "question": "",
    })
    (run / "manifest-abc123.json").write_text(json.dumps(manifest))
    client = FakeClient([_claims(CLEAN, "figure")] * 2)

    record = _verify(run, client, passes=2)

    assert "lineage.json" in record["files_seen"]
    audits = {a["claim_id"]: a["verdict"] for a in record["label_audits"]}
    assert audits == {"answer.what": "inconsistent", "choice.life_safety_metric": "inconsistent"}
    labelled = [f for f in record["findings"] if f.get("claim_id")]
    assert {(f["claim_id"], f["line"], f["source"]) for f in labelled} == {
        ("answer.what", None, "audit"), ("choice.life_safety_metric", None, "audit"),
    }


def test_a_malformed_answer_json_is_reported_not_a_crash(tmp_path):
    run = _run(tmp_path, CLEAN)
    (run / "answer.json").write_text("{not json")
    client = FakeClient([_claims(CLEAN, "spatial"), _verdict("cannot_tell")])

    record = _verify(run, client)

    (problem,) = record["pass_results"][0]["problems"]
    assert problem.startswith("answer.json could not be read")


# -- spending ---------------------------------------------------------------------------------


def test_tokens_and_cost_are_recorded_for_every_call(tmp_path):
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
    assert record["usage"][0]["cost_usd"] == pytest.approx((100 * 1.0 + 10 * 5.0) / 1_000_000)
    assert record["spend"]["spent_usd"] == pytest.approx(3 * 150 / 1_000_000)


def test_the_spend_limit_stops_verification_before_the_next_call(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([_claims(PLANTED, "spatial", "other"), _verdict("cannot_tell")])

    record = _verify(run, client, passes=2, max_usd=0.0001)

    assert len(client.messages.calls) == 1, "nothing is called once the limit is reached"
    assert record["spend"]["stopped"].startswith("the spend limit")
    skipped = [e["not_checked"] for e in record["pass_results"][0]["claims"]]
    assert all(reason.startswith("the spend limit") for reason in skipped)
    assert record["pass_results"][1]["skipped"].startswith("the spend limit")


def test_at_most_max_claims_reach_the_checker_per_pass(tmp_path):
    run = _run(tmp_path, PLANTED)
    client = FakeClient([_claims(PLANTED, "spatial", "spatial"), _verdict("cannot_tell")])

    record = _verify(run, client, max_claims=1)

    entries = record["pass_results"][0]["claims"]
    assert entries[0]["check"] is not None
    assert entries[1]["not_checked"] == "the limit of 1 checked claims per pass"


def test_a_response_without_usage_is_unpriced_with_a_warning_never_free(tmp_path):
    run = _run(tmp_path, CLEAN)
    silent = message(stop_reason="end_turn", content=[text_block(json.dumps({"claims": []}))])
    client = FakeClient([silent])

    record = _verify(run, client)

    (row,) = record["usage"]
    assert row["unpriced"] is True and row["cost_usd"] is None
    assert record["spend"]["unpriced_calls"] == 1
    assert "no usage" in record["warnings"][0]


def test_verification_needs_a_price_for_every_model(tmp_path, monkeypatch):
    monkeypatch.delenv("BEACON_PRICES", raising=False)
    run = _run(tmp_path, CLEAN)

    with pytest.raises(ValueError, match="price table"):
        verify_run(run, model=VERIFIER, client_factory=lambda _r: None)
    with pytest.raises(ValueError, match="no price for"):
        verify_run(run, model=VERIFIER, prices={"anthropic:other": {"input": 1, "output": 1}},
                   client_factory=lambda _r: None)


# -- routing and the extractor's instructions ------------------------------------------------


def test_each_role_is_routed_by_its_model(tmp_path, monkeypatch):
    run = _run(tmp_path, CLEAN)
    monkeypatch.setenv("BEACON_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.delenv("BEACON_VERIFIER_MODEL", raising=False)
    routes: list = []
    client = FakeClient([_claims(CLEAN, "figure")])
    prices = {"gateway:claude-made-up-analyst": {"input": 1, "output": 1},
              "gateway:gw-model": {"input": 1, "output": 1}}

    record = verify_run(
        run, passes=1, dictionary=DICTIONARY, models={"checker": "gateway:gw-model"},
        prices=prices, unsafe_no_file_isolation=True, client_factory=_factory(client, routes),
    )

    assert record["models"] == {"claims": "gateway:claude-made-up-analyst",
                                "checker": "gateway:gw-model"}
    assert [(r.model, r.base_url, r.key_variable) for r in routes] == [
        ("claude-made-up-analyst", "https://gateway.invalid/v1", "BEACON_API_KEY"),
        ("gw-model", "https://gateway.invalid/v1", "BEACON_API_KEY"),
    ]
    assert client.messages.calls[0]["model"] == "claude-made-up-analyst"


def test_a_bare_analyst_model_goes_where_beacon_run_sent_it(tmp_path, monkeypatch):
    run = _run(tmp_path, CLEAN)
    monkeypatch.delenv("BEACON_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("BEACON_VERIFIER_MODEL", raising=False)
    routes: list = []
    prices = {"anthropic:claude-made-up-analyst": {"input": 1, "output": 1}}

    verify_run(run, passes=1, dictionary=DICTIONARY, prices=prices,
               unsafe_no_file_isolation=True,
               client_factory=_factory(FakeClient([_claims(CLEAN, "figure")]), routes))

    assert {(r.kind, r.base_url) for r in routes} == {("anthropic", ANTHROPIC_API)}


def test_the_verifier_variable_names_the_model_when_none_is_given(tmp_path, monkeypatch):
    run = _run(tmp_path, CLEAN)
    monkeypatch.setenv("BEACON_VERIFIER_MODEL", "anthropic:claude-made-up-checker")
    client = FakeClient([_claims(CLEAN, "figure")])

    record = verify_run(run, passes=1, dictionary=DICTIONARY,
                        prices={"anthropic:claude-made-up-checker": {"input": 1, "output": 1}},
                        unsafe_no_file_isolation=True, client_factory=_factory(client))

    assert set(record["models"].values()) == {"anthropic:claude-made-up-checker"}


def test_the_extractor_links_stability_of_the_top_set_to_the_answer():
    flat = " ".join(prompts.EXTRACT_SYSTEM.split())
    assert 'has the referent "answer", never ranking.csv, sweep.csv or a column' in flat


def test_passes_must_be_at_least_one(tmp_path):
    with pytest.raises(ValueError):
        verify_run(_run(tmp_path, CLEAN), passes=0, client_factory=lambda _r: None)
