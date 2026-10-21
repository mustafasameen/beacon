"""The page that shows a run: where it finds the agent's figures.

``render_run`` imports a markdown library that is not part of the test environment, so a stand-in
is put in its place while the script is loaded. Only the figures are looked at here.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_run.py"


@pytest.fixture
def render_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "markdown", types.SimpleNamespace(markdown=lambda t, **_: t))
    spec = importlib.util.spec_from_file_location("render_run_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"made up")


def test_the_agents_figures_come_from_the_copies_in_agent_figures(render_run, tmp_path):
    for name in ("priority_map.png", "agent_figures/risk.png", "agent_figures/outline.svg",
                 "agent_figures/notes.txt", "workspace/last_configuration.png"):
        _touch(tmp_path / name)

    page = render_run._figures(tmp_path)

    assert 'src="priority_map.png"' in page
    assert 'src="agent_figures/risk.png"' in page and 'src="agent_figures/outline.svg"' in page
    assert "last_configuration" not in page and "notes.txt" not in page


def test_a_pdf_is_linked_rather_than_put_in_an_image_tag(render_run, tmp_path):
    _touch(tmp_path / "agent_figures" / "vector.pdf")

    page = render_run._figures(tmp_path)

    assert '<a href="agent_figures/vector.pdf">vector.pdf</a>' in page
    assert "<img" not in page


def test_a_run_from_before_the_copies_were_made_shows_its_workspace_figures(render_run, tmp_path):
    _touch(tmp_path / "workspace" / "older.png")

    assert 'src="workspace/older.png"' in render_run._figures(tmp_path)


def test_an_agent_figure_is_captioned_as_the_agents_even_under_one_of_our_names(
    render_run, tmp_path
):
    _touch(tmp_path / "agent_figures" / "priority_map.png")

    page = render_run._figures(tmp_path)

    assert "Drawn by the agent" in page and "colour scale" not in page


def test_a_run_with_no_figures_has_no_figures_section(render_run, tmp_path):
    assert render_run._figures(tmp_path) == ""
