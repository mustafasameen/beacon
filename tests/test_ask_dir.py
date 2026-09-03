"""A scripted run can still put its questions to a person, through files in a directory."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from beacon.cli import build_parser, cmd_run


def test_run_refuses_to_both_ask_a_person_and_answer_for_one(tmp_path, capsys):
    args = build_parser().parse_args(
        ["run", "which tracts flood", "--defaults", "--ask-dir", str(tmp_path)]
    )

    assert cmd_run(args) == 1
    assert "choose one" in capsys.readouterr().out


def _runner():
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_evaluation_set.py"
    spec = importlib.util.spec_from_file_location("run_evaluation_set", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_runner_relays_questions_through_the_run_directory_when_asked(tmp_path):
    runner = _runner()

    asked = runner.command_for("p", tmp_path, 20, None, ask=True)
    defaulted = runner.command_for("p", tmp_path, 20, 40, ask=False)

    assert asked[asked.index("--ask-dir") + 1] == str(tmp_path)
    assert "--defaults" not in asked
    assert "--defaults" in defaulted and "--ask-dir" not in defaulted
    assert defaulted[defaulted.index("--max-steps") + 1] == "40"


def test_the_runner_raises_the_step_ceiling_by_default():
    """A measurement run spends turns asking before it analyses, and is refused code that
    ignores its own choices; the CLI default was sized for neither."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "run_evaluation_set.py").read_text()

    assert '"--max-steps", type=int, default=60' in source


def test_the_run_directory_is_recorded_as_an_absolute_path(tmp_path, monkeypatch):
    """A staged layer's path is read back from inside the sandbox, whose working directory is
    the workspace and not the caller's. Recorded relative to the caller, it points nowhere
    from there; resolving the run directory once up front makes every recorded path hold."""
    import beacon.cli as cli

    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_run_everything(**kwargs):
        captured["workdir"] = kwargs["workspace"].directory
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli.config, "api_key", lambda: "set")
    args = build_parser().parse_args(["run", "which tracts flood", "--out", "relative-dir"])
    import beacon.agent.orchestrate as orchestrate
    monkeypatch.setattr(orchestrate, "run_everything", fake_run_everything)

    cli.cmd_run(args)

    assert captured["workdir"].is_absolute()
    assert captured["workdir"] == (tmp_path / "relative-dir" / "workspace").resolve()


def test_the_runner_only_re_enters_an_existing_run_when_told_to():
    """A finished run must not be overwritten by accident, and a stopped one must not have to
    start over: the same directory is skipped by default and continued under --resume."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "run_evaluation_set.py").read_text()

    assert 'if out_dir.exists() and not args.resume:' in source
    assert '"--resume", action="store_true"' in source
