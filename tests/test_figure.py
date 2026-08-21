"""The architecture figure, and keeping its two forms from disagreeing.

The SVG is the source and the PNG is what a paper, a slide or a preview can actually display.
Two files holding the same picture drift the moment one is edited alone, and the version a
reader sees is whichever one their viewer happened to load -- so the check is here rather than
left to whoever remembers.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "docs" / "figure1-architecture.svg"
PNG = ROOT / "docs" / "figure1-architecture.png"


def _renderer():
    spec = importlib.util.spec_from_file_location(
        "render_figure", ROOT / "scripts" / "render_figure.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["render_figure"] = module
    spec.loader.exec_module(module)
    return module


def test_both_forms_of_the_figure_are_committed():
    assert SVG.exists(), "the figure's source is missing"
    assert PNG.exists(), "run: python3 scripts/render_figure.py"


def test_the_png_was_rendered_from_the_svg_as_it_stands():
    """Fails when the SVG has been edited and the PNG not rebuilt.

    The comparison is a hash of the source, not the rendered pixels: pixels differ across
    renderer versions and font substitutions, neither of which means the figure is out of date,
    and a check that cries wolf on those gets disabled.
    """
    render_figure = _renderer()
    assert not render_figure.stale(), (
        "docs/figure1-architecture.png does not match the current SVG. "
        "Run: python3 scripts/render_figure.py"
    )


def test_the_png_matches_the_svg_s_own_aspect_ratio():
    """A PNG at the wrong shape has been letterboxed or cropped by whichever tool made it."""
    Image = pytest.importorskip("PIL.Image", reason="Pillow not installed")
    render_figure = _renderer()

    width, height = render_figure.viewbox(SVG.read_text())
    image = Image.open(PNG)

    assert image.width == width * render_figure.SCALE
    assert image.height == height * render_figure.SCALE


def test_the_png_is_large_enough_to_print():
    """A figure that is legible on screen and not on a printed page fails where it matters."""
    render_figure = _renderer()
    assert render_figure.SCALE >= 2, "below 2x the type in the smaller cards breaks up in print"
