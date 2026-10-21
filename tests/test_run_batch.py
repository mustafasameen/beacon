"""The batch runner: many analyses, several models, nobody present.

Runs are driven by the fake client, so nothing here reaches a model or the network. The batch
loop is tested with an executor that runs each spec in this process; the child process that
enforces the wall-clock limit is tested on its own with a command that would never finish.
Every request, model name, price and key here is invented for the test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from beacon.agent.toolbelt import make_ask_person_tool
from beacon.manifest import Manifest, Settlement
from tests.test_agent import FakeClient, message, text_block, tool_use_block

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_batch.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_batch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_batch"] = module
    spec.loader.exec_module(module)
    return module


batch = _load()

QUESTION = "How much should vulnerability count against expected loss?"

CODE = (
    "import beacon_ws\n"
    "import pandas as pd\n"
    "t = pd.DataFrame({'GEOID': ['a', 'b', 'c'], 'svi': [0.9, 0.2, 0.5], "
    "'eal': [0.1, 0.8, 0.4]})\n"
    "w = beacon_ws.choice('weighting', 0.5)\n"
    "t['score'] = t['svi'] * w + t['eal'] * (1 - w)\n"
    "beacon_ws.save_result(t, 'GEOID', 'score', 'a blend', 'units', geometry_from=None,\n"
    "    headline='the first unit carries the most')\n"
)


def _used(response: SimpleNamespace, tokens_in: int, tokens_out: int) -> SimpleNamespace:
    response.usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out)
    return response


def _scripted_client() -> FakeClient:
    """An agent that declares one open question, asks it, runs one cell and stops."""
    return FakeClient([
        _used(message(stop_reason="tool_use", content=[tool_use_block(
            "d1", "declare_open_questions",
            {"has_open_questions": True, "questions": [QUESTION]})]), 1000, 100),
        _used(message(stop_reason="tool_use", content=[tool_use_block(
            "a1", "ask_person",
            {"name": "weighting", "question": QUESTION, "options": [0.5, 0.2],
             "recommended": 0.5, "gap_kind": "value_laden",
             "why": "the two weights put different units first"})]), 1200, 120),
        _used(message(stop_reason="tool_use", content=[
            tool_use_block("r1", "run_code", {"code": CODE})]), 1500, 300),
        _used(message(stop_reason="end_turn", content=[text_block("done")]), 1600, 40),
    ])


REQUEST = {"id": "flood-made-up", "prompt": "rank three made-up units", "domain": "flood"}


def _spec(run_dir: Path, model: str = "claude-test", **extra) -> dict:
    return {
        "request": REQUEST,
        "model": model,
        "replicate": 1,
        "run_dir": str(run_dir),
        "top_k": 2,
        "max_steps": 8,
        "measure_noise_floor": False,
        "price": None,
        "remaining_usd": None,
        **extra,
    }


@pytest.fixture
def keys(monkeypatch):
    """Invented keys and endpoints, so routing has something to read and a leak can be found."""
    values = {
        "ANTHROPIC_API_KEY": "anthropic-made-up-key-0001",
        "BEACON_API_KEY": "gateway-made-up-key-0002",
        "BEACON_BASE_URL": "https://gateway.invalid/v1",
        "ANTHROPIC_BASE_URL": "https://somewhere-else.invalid",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


def _in_process(routes: list):
    """An executor that runs each spec here, with the fake client, noting each route."""

    def factory(route):
        routes.append(route)
        return _scripted_client()

    def execute(spec, _timeout):
        return batch.run_one(spec, client_factory=factory)

    return execute


def _log(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / batch.LOG_NAME).read_text().splitlines()]


# -- routing ---------------------------------------------------------------------------------


def test_claude_models_go_to_anthropic_directly_and_others_to_the_gateway(keys):
    direct = batch.route_for("claude-test")
    gateway = batch.route_for("gateway-model")

    assert (direct.base_url, direct.key_variable) == (batch.ANTHROPIC_API, "ANTHROPIC_API_KEY")
    assert (gateway.base_url, gateway.key_variable) == (keys["BEACON_BASE_URL"], "BEACON_API_KEY")


def test_the_client_for_each_route_carries_that_routes_endpoint_and_key(keys):
    """Built for real, which needs no network. ANTHROPIC_BASE_URL is set and must be ignored."""
    direct = batch.make_client(batch.route_for("claude-test"))
    gateway = batch.make_client(batch.route_for("gateway-model"))

    assert str(direct.base_url).rstrip("/") == batch.ANTHROPIC_API
    assert direct.api_key == keys["ANTHROPIC_API_KEY"]
    assert str(gateway.base_url).rstrip("/") == keys["BEACON_BASE_URL"]
    assert gateway.api_key == keys["BEACON_API_KEY"]


def test_missing_settings_are_named_without_their_values(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "BEACON_API_KEY", "BEACON_BASE_URL"):
        monkeypatch.delenv(name, raising=False)

    assert batch.missing_settings(["claude-test", "gateway-model"]) == [
        "ANTHROPIC_API_KEY", "BEACON_API_KEY", "BEACON_BASE_URL",
    ]


# -- a run, end to end, and resume -----------------------------------------------------------


def test_each_run_is_routed_by_its_model_and_a_second_batch_skips_finished_runs(
    tmp_path, keys, capsys
):
    routes: list = []
    out = tmp_path / "batch"
    models = ["claude-test", "gateway-model"]

    first = batch.run_batch([REQUEST], models, out=out, execute=_in_process(routes))

    assert first["ran"] == 2 and first["failed"] == 0
    assert [(r.model, r.base_url, r.key_variable) for r in routes] == [
        ("claude-test", batch.ANTHROPIC_API, "ANTHROPIC_API_KEY"),
        ("gateway-model", keys["BEACON_BASE_URL"], "BEACON_API_KEY"),
    ]
    for model in models:
        run_dir = out / "flood-made-up" / model / "rep1"
        assert (run_dir / "report.md").exists()
        assert json.loads((run_dir / batch.DONE_NAME).read_text())["status"] == "ok"

    again = batch.run_batch(
        [REQUEST], models, out=out, execute=lambda *_: pytest.fail("a finished run ran again")
    )

    assert again["skipped"] == 2 and again["ran"] == 0
    assert len(_log(out)) == 2, "a skipped run is not logged as a new run"

    written = "".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())
    printed = capsys.readouterr().out
    for secret in (keys["ANTHROPIC_API_KEY"], keys["BEACON_API_KEY"]):
        assert secret not in written and secret not in printed


def test_the_log_line_carries_ids_status_time_tokens_cost_and_questions(tmp_path, keys):
    out = tmp_path / "batch"
    prices = {"claude-test": {"input": 10.0, "output": 50.0}}

    batch.run_batch([REQUEST], ["claude-test"], out=out, prices=prices, execute=_in_process([]))

    (line,) = _log(out)
    assert line["request_id"] == "flood-made-up" and line["domain"] == "flood"
    assert line["model"] == "claude-test" and line["replicate"] == 1
    assert line["status"] == "ok" and line["seconds"] >= 0
    assert line["tokens"]["input_tokens"] == 5300 and line["tokens"]["output_tokens"] == 560
    assert line["tokens"]["calls"] == 4
    assert line["cost_usd"] == pytest.approx((5300 * 10.0 + 560 * 50.0) / 1_000_000)
    assert [q["question"] for q in line["questions"]] == [QUESTION]


# -- failures --------------------------------------------------------------------------------


def test_a_failing_run_is_logged_and_the_batch_continues(tmp_path):
    out = tmp_path / "batch"
    seen: list[int] = []

    def execute(spec, _timeout):
        seen.append(spec["replicate"])
        if spec["replicate"] == 1:
            raise RuntimeError("the sandbox fell over")
        if spec["replicate"] == 2:
            return {"status": "timeout", "error": "killed after 5 seconds", "usage": []}
        return {"status": "ok", "usage": [], "questions": []}

    summary = batch.run_batch([REQUEST], ["claude-test"], out=out, replicates=3, execute=execute)

    assert seen == [1, 2, 3]
    assert summary["failed"] == 2 and summary["ran"] == 3
    statuses = [(line["replicate"], line["status"]) for line in _log(out)]
    assert statuses == [(1, "failed"), (2, "timeout"), (3, "ok")]
    assert "the sandbox fell over" in _log(out)[0]["error"]


def test_a_run_that_fails_inside_is_reported_as_failed_not_raised(tmp_path, keys):
    def factory(_route):
        return FakeClient([RuntimeError("the endpoint is down")])

    result = batch.run_one(_spec(tmp_path / "run"), client_factory=factory)

    assert result["status"] == "failed"
    assert json.loads((tmp_path / "run" / batch.DONE_NAME).read_text())["status"] == "failed"
    assert not batch.delivered(tmp_path / "run"), "a failed run is attempted again on resume"


def test_a_run_past_its_time_limit_is_killed_with_its_children(tmp_path):
    marker = tmp_path / "grandchild.pid"
    command = [
        sys.executable, "-c",
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n",
    ]

    started = time.monotonic()
    finished, code = batch.run_with_limit(command, 2.0)

    assert (finished, code) == (False, None)
    assert time.monotonic() - started < 30
    if marker.exists() and Path("/proc").is_dir():
        pid = marker.read_text().strip()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            stat = Path(f"/proc/{pid}/stat")
            if not stat.exists() or stat.read_text().split(") ")[-1].startswith("Z"):
                break
            time.sleep(0.2)
        else:
            pytest.fail("the run's own child outlived the time limit")


def test_a_child_that_times_out_is_reported_as_a_timeout(tmp_path, monkeypatch):
    """The real child path, killed long before it could reach any endpoint."""
    monkeypatch.setenv("BEACON_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("BEACON_API_KEY", "not-a-real-key")

    outcome = batch.execute_in_child(_spec(tmp_path / "run", model="gateway-model"), 0.2)

    assert outcome["status"] == "timeout"
    assert "killed after" in outcome["error"]


# -- the spend guard -------------------------------------------------------------------------


def _priced_executor(calls: list):
    def execute(spec, _timeout):
        calls.append(spec["replicate"])
        return {
            "status": "ok",
            "usage": [{"input_tokens": 100_000, "output_tokens": 20_000}],
            "questions": [],
        }

    return execute


PRICES = {"claude-test": {"input": 10.0, "output": 50.0}}  # two dollars a run


def test_the_spend_guard_stops_the_batch_before_a_new_run(tmp_path):
    out = tmp_path / "batch"
    calls: list[int] = []

    summary = batch.run_batch(
        [REQUEST], ["claude-test"], out=out, replicates=4, prices=PRICES, max_usd=3.0,
        execute=_priced_executor(calls),
    )

    assert calls == [1, 2], "the third run must not start once four dollars are spent"
    assert summary["stopped"] is True
    lines = _log(out)
    assert [line.get("status") for line in lines[:2]] == ["ok", "ok"]
    assert lines[-1]["event"] == "stopped" and lines[-1]["spent_usd"] == pytest.approx(4.0)


def test_a_resumed_batch_counts_what_the_log_already_spent(tmp_path):
    out = tmp_path / "batch"
    batch.run_batch(
        [REQUEST], ["claude-test"], out=out, replicates=4, prices=PRICES, max_usd=3.0,
        execute=_priced_executor([]),
    )
    calls: list[int] = []

    summary = batch.run_batch(
        [REQUEST], ["claude-test"], out=out, replicates=4, prices=PRICES, max_usd=3.0,
        execute=_priced_executor(calls),
    )

    assert calls == [] and summary["stopped"] is True


def test_a_run_is_stopped_between_calls_once_it_alone_would_pass_the_limit(tmp_path, keys):
    price = {"input": 10.0, "output": 50.0}

    result = batch.run_one(
        _spec(tmp_path / "run", price=price, remaining_usd=0.01),
        client_factory=lambda _route: _scripted_client(),
    )

    assert result["status"] == "stopped"
    assert len(result["usage"]) == 1, "no model call is made once the limit is reached"


def test_cost_uses_the_price_table_and_charges_cache_at_input_when_unpriced():
    usage = [{"input_tokens": 1_000_000, "output_tokens": 1_000_000,
              "cache_read_input_tokens": 1_000_000}]

    assert batch.run_cost(usage, {"input": 2.0, "output": 8.0}) == pytest.approx(12.0)
    assert batch.run_cost(usage, {"input": 2.0, "output": 8.0, "cache_read": 0.5}) == (
        pytest.approx(10.5)
    )
    assert batch.run_cost(usage, None) is None


# -- the batch answerer ----------------------------------------------------------------------


def test_the_batch_answerer_takes_the_agents_proposal_or_else_the_first_option():
    said: list[str] = []
    answerer = batch.BatchAnswerer(say=said.append)

    first = answerer({"name": "w", "question": "q1", "options": ["a", "b"], "recommended": "b"})
    second = answerer({"name": "v", "question": "q2", "options": ["c", "d"]})

    assert (first, second) == ("b", "c")
    assert [(q["question"], q["options"], q["choice"], q["answered_by"])
            for q in answerer.questions] == [
        ("q1", ["a", "b"], "b", "batch-default"),
        ("q2", ["c", "d"], "c", "batch-default"),
    ]
    assert len(said) == 2 and "q1" in said[0] and "'b'" in said[0]


def test_ask_person_records_a_batch_answer_as_a_default_never_as_a_person():
    manifest = Manifest(prompt="rank made-up units")
    tool = make_ask_person_tool(manifest, answerer=batch.BatchAnswerer(say=lambda _s: None))

    result = tool.handler({
        "name": "weighting", "question": QUESTION, "options": [0.5, 0.2],
        "recommended": 0.2, "gap_kind": "value_laden",
    })

    assert result["answer"] == 0.2
    assert result["answered_by"] == "batch-default"
    assert manifest.choices[0].settled_by is Settlement.DEFAULT
    assert manifest.escalated == []
    assert any("answered by batch-default" in n for n in manifest.notes)


def test_a_run_records_the_batch_answer_in_its_manifest_and_its_result(tmp_path, keys):
    result = batch.run_one(
        _spec(tmp_path / "run"), client_factory=lambda _route: _scripted_client()
    )

    assert result["status"] == "ok"
    assert [(q["name"], q["choice"], q["answered_by"]) for q in result["questions"]] == [
        ("weighting", 0.5, "batch-default")
    ]
    (manifest_path,) = (tmp_path / "run").glob("manifest-*.json")
    recorded = json.loads(manifest_path.read_text())
    weighting = next(c for c in recorded["choices"] if c["name"] == "weighting")
    assert weighting["settled_by"] == "default"
    assert any("answered by batch-default" in n for n in recorded["notes"])


# -- inputs ----------------------------------------------------------------------------------


def test_directory_names_never_leave_the_batch():
    assert batch.safe_name("../../etc") == "etc"
    assert batch.safe_name("vendor/model:latest") == "vendor_model_latest"


def test_requests_need_an_id_a_prompt_and_a_domain_and_distinct_ids(tmp_path):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps([{"id": "a", "prompt": "p"}]))
    with pytest.raises(ValueError, match="domain"):
        batch.load_requests(path)

    path.write_text(json.dumps([
        {"id": "a b", "prompt": "p", "domain": "d"}, {"id": "a/b", "prompt": "q", "domain": "d"},
    ]))
    with pytest.raises(ValueError, match="share the directory name"):
        batch.load_requests(path)


def test_the_command_refuses_to_start_without_its_keys_and_names_them(
    tmp_path, monkeypatch, capsys
):
    for name in ("ANTHROPIC_API_KEY", "BEACON_API_KEY", "BEACON_BASE_URL"):
        monkeypatch.setenv(name, "")
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([REQUEST]))

    code = batch.main(["--requests", str(requests), "--models", "claude-test",
                       "--out", str(tmp_path / "out")])

    assert code == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_a_spend_limit_without_prices_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        batch.main(["--requests", "r.json", "--models", "claude-test", "--out",
                    str(tmp_path), "--max-usd", "5"])
