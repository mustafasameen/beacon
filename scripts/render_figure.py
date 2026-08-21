#!/usr/bin/env python3
"""Render ``docs/figure1-architecture.svg`` to PNG, and keep the two in step.

The SVG is the source. The PNG exists because most places the figure has to appear cannot show
an SVG: a paper submission, a slide, a preview thumbnail, a chat message. Keeping the PNG in the
repository rather than generating it on demand means the version a reader sees is the version
that was committed, and a stale one is a caught error rather than a silent difference.

Four renderers are tried in order, because no single one is present everywhere and a figure that
only one machine can rebuild is a figure that stops being rebuilt. Each produces the same pixel
dimensions; ``cairosvg`` and ``rsvg-convert`` are exact, Chrome rasterises the same document its
own engine would show, and Quick Look is the macOS fallback and needs its square canvas cropped
back to the drawing.

    python3 scripts/render_figure.py            # rebuild the PNG
    python3 scripts/render_figure.py --check    # fail if it is stale, for CI

``--check`` compares a hash of the SVG stored beside the PNG. Comparing rendered pixels instead
would fail on a font substitution or a renderer version bump, which says nothing about whether
the figure is current.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "docs" / "figure1-architecture.svg"
PNG = ROOT / "docs" / "figure1-architecture.png"
STAMP = ROOT / "docs" / ".figure1-architecture.sha256"

#: Three times the SVG's own coordinate space. Enough for a printed page and a high-density
#: screen without the file being large enough that anyone hesitates to open it.
SCALE = 3

CHROMES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
]


def viewbox(svg_text: str) -> tuple[int, int]:
    """The figure's own coordinate space, so the PNG is never a guessed aspect ratio."""
    match = re.search(r'viewBox="[\d.\-]+\s+[\d.\-]+\s+([\d.]+)\s+([\d.]+)"', svg_text)
    if not match:
        raise SystemExit("the SVG has no viewBox; cannot determine its size")
    return round(float(match.group(1))), round(float(match.group(2)))


def _with_cairosvg(width: int, height: int) -> bool:
    try:
        import cairosvg
    except ImportError:
        return False
    cairosvg.svg2png(
        url=str(SVG), write_to=str(PNG),
        output_width=width * SCALE, output_height=height * SCALE,
        background_color="white",
    )
    return True


def _with_rsvg(width: int, height: int) -> bool:
    if not shutil.which("rsvg-convert"):
        return False
    subprocess.run(
        ["rsvg-convert", "-w", str(width * SCALE), "-h", str(height * SCALE),
         "-b", "white", str(SVG), "-o", str(PNG)],
        check=True, capture_output=True,
    )
    return True


def _with_chrome(width: int, height: int) -> bool:
    binary = next((c for c in CHROMES if Path(c).exists() or shutil.which(c)), None)
    if binary is None:
        return False
    subprocess.run(
        [binary, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
         "--default-background-color=FFFFFFFF", f"--force-device-scale-factor={SCALE}",
         f"--window-size={width},{height}", f"--screenshot={PNG}", SVG.as_uri()],
        check=True, capture_output=True,
    )
    return PNG.exists()


def _with_quicklook(width: int, height: int) -> bool:
    """macOS fallback. Renders onto a square canvas, so the drawing is cropped back out."""
    if not shutil.which("qlmanage"):
        return False
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return False

    out = PNG.parent
    subprocess.run(
        ["qlmanage", "-t", "-s", str(width * SCALE), "-o", str(out), str(SVG)],
        check=True, capture_output=True,
    )
    produced = out / (SVG.name + ".png")
    if not produced.exists():
        return False
    image = Image.open(produced).convert("RGB")
    background = Image.new("RGB", image.size, (255, 255, 255))
    box = ImageChops.difference(image, background).getbbox()
    if box:
        image = image.crop(box)
    image.save(PNG)
    produced.unlink(missing_ok=True)
    return True


def render() -> str:
    width, height = viewbox(SVG.read_text())
    for name, fn in (
        ("cairosvg", _with_cairosvg),
        ("rsvg-convert", _with_rsvg),
        ("chrome", _with_chrome),
        ("quicklook", _with_quicklook),
    ):
        try:
            if fn(width, height):
                STAMP.write_text(hashlib.sha256(SVG.read_bytes()).hexdigest() + "\n")
                return name
        except (subprocess.CalledProcessError, OSError):
            continue
    raise SystemExit(
        "no renderer available. Install one of: cairosvg (pip install cairosvg), "
        "rsvg-convert (brew install librsvg / apt install librsvg2-bin), or Chrome."
    )


def stale() -> bool:
    """Whether the PNG was built from a different SVG than the one on disk."""
    if not PNG.exists() or not STAMP.exists():
        return True
    return STAMP.read_text().strip() != hashlib.sha256(SVG.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true",
        help="exit non-zero if the PNG does not match the current SVG, and change nothing",
    )
    args = parser.parse_args()

    if args.check:
        if stale():
            print("figure1-architecture.png is stale. Run: python3 scripts/render_figure.py")
            return 1
        print("figure1-architecture.png matches the SVG.")
        return 0

    used = render()
    size = PNG.stat().st_size
    print(f"wrote {PNG.relative_to(ROOT)} via {used} ({size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
