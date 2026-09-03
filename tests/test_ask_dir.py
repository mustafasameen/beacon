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
