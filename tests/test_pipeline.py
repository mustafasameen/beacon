"""Tests for beacon.pipeline: orchestration only, never the geospatial work.

Every stage function is replaced with a fake that records what it was called with and
returns a fixed contract object, so these tests assert the wiring -- call order, which
object each stage receives, how a failure is recorded, when the fallback frame applies
-- without touching real data, a network, or an API key.
"""

from __future__ import annotations

import json
from pathlib import Path
import pathlib
from types import SimpleNamespace

import pytest

from beacon import cli, pipeline
from beacon.manifest import Manifest
from beacon.stages.contracts import (
    Analysis,
    Finding,
    Frame,
    PrioritySet,
    Ranking,
    Request,
    State,
)


def _install_fakes(monkeypatch, *, fail_at: str | None = None) -> SimpleNamespace:
    """Replace every stage beacon.pipeline calls with a recording fake.

    ``fail_at`` names one stage ("frame", "align", "state", "analyze", "critic") that
    should raise instead of returning, to exercise the fail-closed path. Returns the
    call log, the kwargs each fake received, and the sentinel objects it handed back,
    so a test can assert on both without depending on any stage's real behaviour.
    """
    calls: list[str] = []
    received: dict[str, dict] = {}

    sentinel_payloads = {"tracts": object()}
    sentinel_layers = {"population": object()}
    sentinel_state = State()
    sentinel_analysis = Analysis(
        rankings=[Ranking(definition="default", scores={"tract-1": 1.0}, top_k=["tract-1"])],
        robust_core=["tract-1"],
    )
    sentinel_findings = [Finding(severity="note", stage="critic", message="looks fine")]
    frame_from_agent = Frame(objective="agent objective", hazard="flood", region="Agent County")

    def fake_frame_run(*, request, manifest, runtime):
        calls.append("frame")
        received["frame"] = {"request": request, "manifest": manifest, "runtime": runtime}
        if fail_at == "frame":
            raise RuntimeError("boom in frame")
        return frame_from_agent

    def fake_acquire_run(*, frame, manifest):
        # ACQUIRE now runs ahead of ALIGN in the real pipeline (see beacon.stages.s03_acquire);
        # faked here, like every other stage below, so these tests keep exercising orchestration
        # only -- never a real network fetch -- for the same reason the rest of this harness
        # exists. See this file's own module docstring.
        calls.append("acquire")
        received["acquire"] = {"frame": frame, "manifest": manifest}
        if fail_at == "acquire":
            raise RuntimeError("boom in acquire")
        return sentinel_payloads

    def fake_align_run(*, payloads, frame, manifest):
        calls.append("align")
        received["align"] = {"payloads": payloads, "frame": frame, "manifest": manifest}
        if fail_at == "align":
            raise RuntimeError("boom in align")
        return sentinel_layers

    def fake_state_run(*, layers, manifest):
        calls.append("state")
        received["state"] = {"layers": layers, "manifest": manifest}
        if fail_at == "state":
            raise RuntimeError("boom in state")
        return sentinel_state

    def fake_analyze_run(*, state, frame, manifest, top_k=20):
        calls.append("analyze")
        received["analyze"] = {
            "state": state,
            "frame": frame,
            "manifest": manifest,
            "top_k": top_k,
        }
        if fail_at == "analyze":
            raise RuntimeError("boom in analyze")
        return sentinel_analysis

    def fake_critic_run(*, manifest, state=None, analysis=None, sensitivity=None):
        calls.append("critic")
        received["critic"] = {
            "manifest": manifest,
            "state": state,
            "analysis": analysis,
            "sensitivity": sensitivity,
        }
        if fail_at == "critic":
            raise RuntimeError("boom in critic")
        return sentinel_findings

    monkeypatch.setattr(pipeline, "s02_frame", SimpleNamespace(run=fake_frame_run))
    monkeypatch.setattr(pipeline, "s03_acquire", SimpleNamespace(run=fake_acquire_run))
    monkeypatch.setattr(pipeline, "s04_align", SimpleNamespace(run=fake_align_run))
    monkeypatch.setattr(pipeline, "s05_state", SimpleNamespace(run=fake_state_run))
    monkeypatch.setattr(pipeline, "s06_analyze", SimpleNamespace(run=fake_analyze_run))
    monkeypatch.setattr(pipeline, "s08_critic", SimpleNamespace(run=fake_critic_run))

    def fake_outputs_run(priority_set, state, out_dir):
        """Artefact writing is s10_outputs' own concern, covered in test_outputs.py.

        Faked here so these tests assert the orchestration rather than re-testing GeoJSON
        and figure rendering against a sentinel State that carries no geometry.
        """
        calls.append("outputs")
        received["outputs"] = {"out_dir": out_dir}
        return {"report_markdown": pathlib.Path(out_dir) / "report.md"}

    monkeypatch.setattr(pipeline, "s10_outputs", SimpleNamespace(run=fake_outputs_run))

    return SimpleNamespace(
        calls=calls,
        received=received,
        sentinel_payloads=sentinel_payloads,
        sentinel_layers=sentinel_layers,
        sentinel_state=sentinel_state,
        sentinel_analysis=sentinel_analysis,
        sentinel_findings=sentinel_findings,
        frame_from_agent=frame_from_agent,
    )


# ------------------------------------------------------------------------------------
# ordering and wiring
# ------------------------------------------------------------------------------------


def test_stages_called_in_order_with_the_right_objects(monkeypatch):
    fakes = _install_fakes(monkeypatch)
    request = Request(prompt="assess flood risk to residents")
    runtime = object()  # never touched for real: s02_frame.run is faked

    result = pipeline.run_pipeline(request, runtime=runtime, top_k=7)

    assert fakes.calls == ["frame", "acquire", "align", "state", "analyze", "critic"]

    assert fakes.received["frame"]["request"] is request
    assert fakes.received["frame"]["runtime"] is runtime
    assert fakes.received["acquire"]["frame"] is fakes.frame_from_agent
    assert fakes.received["align"]["payloads"] is fakes.sentinel_payloads
    assert fakes.received["align"]["frame"] is fakes.frame_from_agent
    assert fakes.received["state"]["layers"] is fakes.sentinel_layers
    assert fakes.received["analyze"]["state"] is fakes.sentinel_state
    assert fakes.received["analyze"]["frame"] is fakes.frame_from_agent
    assert fakes.received["analyze"]["top_k"] == 7
    assert fakes.received["critic"]["state"] is fakes.sentinel_state
    assert fakes.received["critic"]["analysis"] is fakes.sentinel_analysis
    assert fakes.received["critic"]["sensitivity"] is None

    assert isinstance(result, PrioritySet)
    assert result.frame is fakes.frame_from_agent
    assert result.analysis is fakes.sentinel_analysis
    assert result.findings is fakes.sentinel_findings
    assert result.sensitivity is None
    # Routed on kind alone: no measurement is needed to settle a rule or escalate a value.
    assert all(d.route == "ask" for d in result.decisions)


# ------------------------------------------------------------------------------------
# fail closed
# ------------------------------------------------------------------------------------


def test_stage_failure_sets_stopped_at_writes_manifest_and_reraises(monkeypatch, tmp_path):
    fakes = _install_fakes(monkeypatch, fail_at="analyze")
    request = Request(prompt="assess flood risk")

    with pytest.raises(RuntimeError, match="boom in analyze") as excinfo:
        pipeline.run_pipeline(request, region="Test County", hazard="flood", out_dir=tmp_path)

    # frame (fallback), acquire, align, and state ran; analyze raised; critic was never reached.
    assert fakes.calls == ["acquire", "align", "state", "analyze"]

    manifest = excinfo.value.manifest
    assert manifest.stopped_at == "analyze"
    assert manifest.delivered is False

    written = Path(tmp_path) / f"manifest-{manifest.run_id}.json"
    assert written.exists()
    data = json.loads(written.read_text())
    assert data["stopped_at"] == "analyze"
    assert data["delivered"] is False


def test_delivered_true_only_on_a_successful_run(monkeypatch, tmp_path):
    _install_fakes(monkeypatch)
    request = Request(prompt="assess flood risk")

    result = pipeline.run_pipeline(
        request, region="Test County", hazard="flood", out_dir=tmp_path
    )

    assert result.manifest.delivered is True
    written = Path(tmp_path) / f"manifest-{result.manifest.run_id}.json"
    data = json.loads(written.read_text())
    assert data["delivered"] is True
    assert data["status"] == "delivered"


# ------------------------------------------------------------------------------------
# the no-key fallback
# ------------------------------------------------------------------------------------


def test_fallback_with_region_and_hazard_builds_frame_and_records_choice(monkeypatch):
    fakes = _install_fakes(monkeypatch)
    request = Request(prompt="assess flood risk to residents")

    result = pipeline.run_pipeline(
        request, runtime=None, region="Harris County, TX", hazard="flood"
    )

    # FRAME itself never ran: s02_frame.run was never invoked.
    assert "frame" not in fakes.calls
    assert fakes.calls == ["acquire", "align", "state", "analyze", "critic"]

    assert result.frame.region == "Harris County, TX"
    assert result.frame.hazard == "flood"
    assert result.frame.objective == request.prompt

    manifest = result.manifest
    frame_choices = [c for c in manifest.choices if c.name == "frame_source"]
    assert len(frame_choices) == 1
    choice = frame_choices[0]
    assert choice.stage == "frame"
    assert choice.settled_by.value == "human"
    assert choice.alternatives

    assert any("FRAME did not run" in note for note in manifest.notes)


def test_fallback_without_region_or_hazard_raises_clear_error(monkeypatch):
    fakes = _install_fakes(monkeypatch)
    request = Request(prompt="assess flood risk to residents")

    with pytest.raises(pipeline.FrameUnavailable, match="region") as excinfo:
        pipeline.run_pipeline(request, runtime=None)

    # No region was invented, and nothing downstream of FRAME was attempted.
    assert fakes.calls == []
    assert excinfo.value.manifest.stopped_at == "frame"

    # Half-supplied is still unresolved: hazard alone is not enough either.
    with pytest.raises(pipeline.FrameUnavailable):
        pipeline.run_pipeline(request, runtime=None, hazard="flood")
    assert fakes.calls == []


# ------------------------------------------------------------------------------------
# MEASURE / GATE degrade honestly
# ------------------------------------------------------------------------------------


def test_measure_skip_leaves_sensitivity_none_and_does_not_fake_a_floor(monkeypatch):
    _install_fakes(monkeypatch)
    request = Request(prompt="assess flood risk to residents")

    result = pipeline.run_pipeline(request, region="Test County", hazard="flood")

    assert result.sensitivity is None

    measure_notes = [n for n in result.manifest.notes if n.startswith("measure:")]
    assert len(measure_notes) == 1
    assert (
        "rather than reporting a fabricated value or a floor of zero as measured"
        in measure_notes[0]
    )
    assert result.manifest.stage_timings["measure"] is None

    # GATE still routes without a measurement. Only a technical choice needs an effect size;
    # an unmeasured one escalates, because nothing has shown that varying it is harmless.
    gate_notes = [n for n in result.manifest.notes if n.startswith("gate:")]
    assert len(gate_notes) == 1
    assert result.decisions != []
    assert all(d.route == "ask" for d in result.decisions)


# ------------------------------------------------------------------------------------
# cmd_run exit codes
# ------------------------------------------------------------------------------------


def _priority_set(**overrides) -> PrioritySet:
    manifest = overrides.pop("manifest", None) or Manifest(prompt="p")
    defaults = dict(
        request=Request(prompt="p"),
        frame=Frame(objective="p", hazard="flood", region="Test County"),
        analysis=Analysis(rankings=[], robust_core=[]),
        sensitivity=None,
        decisions=[],
        findings=[],
        manifest=manifest,
    )
    defaults.update(overrides)
    return PrioritySet(**defaults)


def test_cmd_run_refuses_without_a_key_rather_than_falling_back(monkeypatch, capsys):
    """``beacon run`` drives the agent now, and the agent is not optional.

    It used to drive the eleven-stage pipeline with the model called only for framing, and
    ``--no-agent`` substituted a hand-built frame so it could run offline. That meant the command
    shipped in this repository ran the superseded system rather than the one the work is about.
    There is no offline equivalent for the agent: writing the analysis is the thing it does, so
    the honest behaviour without a key is a clear refusal naming the commands that still work.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    code = cli.main(["run", "assess flood risk"])

    assert code == 1
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY is not set" in out
    assert "beacon sources" in out


def test_cmd_run_no_longer_accepts_the_pipeline_only_flags():
    """``--region``, ``--hazard`` and ``--no-agent`` belonged to the pipeline's frame substitution.

    The agent resolves its own region and hazard from the prompt, so a flag that pre-set them
    would be answering a question the agent exists to ask.
    """
    for flag in ("--region", "--hazard", "--no-agent"):
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["run", "assess flood risk", flag, "x"])
        assert excinfo.value.code == 2, flag


def test_cmd_run_returns_2_on_bad_usage():
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["run"])  # missing the required prompt positional
    assert excinfo.value.code == 2
