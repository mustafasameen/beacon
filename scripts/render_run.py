"""Render a finished run directory as one HTML page, for reading in a browser.

A run is a directory of markdown, CSV, JSON and figures. That is the right shape for a record
and the wrong shape for showing someone what the system did: the answer, the choices behind it,
who it leaves out and the reliability review sit in two files with the figures in a third
place. This puts them on one page, in the order a reader needs them, and changes nothing.

Usage: python3 scripts/render_run.py RUN_DIR [--out FILE.html]

Figures stay as relative links to the files already in the run, so the page is small and the
run stays the source. Open it from inside the run directory, or serve that directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import markdown

STYLE = """
:root {
  --ink: #17181c; --muted: #5b6070; --rule: #dcdfe6; --ground: #ffffff;
  --panel: #f6f7f9; --accent: #7a1120; --hold: #b3261e; --release: #1f6b3a;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--ground); color: var(--ink);
  font: 16px/1.65 "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif; }
main { max-width: 46rem; margin: 0 auto; padding: 3rem 1.5rem 6rem; }
h1 { font-size: 1.9rem; line-height: 1.2; margin: 0 0 .3rem; letter-spacing: -.01em; }
h2 { font-size: 1.25rem; margin: 2.6rem 0 .8rem; padding-top: 1.4rem;
  border-top: 1px solid var(--rule); letter-spacing: -.005em; }
h3 { font-size: 1.02rem; margin: 1.8rem 0 .5rem; }
p, li { color: var(--ink); }
code, pre { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .86em; }
code { background: var(--panel); padding: .1em .35em; border-radius: 3px; }
table { border-collapse: collapse; width: 100%; margin: 1.1rem 0; font-size: .88rem;
  font-variant-numeric: tabular-nums; display: block; overflow-x: auto; }
th, td { text-align: left; padding: .45rem .7rem; border-bottom: 1px solid var(--rule);
  vertical-align: top; }
th { font-weight: 600; font-size: .78rem; text-transform: uppercase;
  letter-spacing: .06em; color: var(--muted); }
tr:last-child td { border-bottom: none; }
img { max-width: 100%; height: auto; display: block; margin: 1.4rem auto;
  border: 1px solid var(--rule); border-radius: 4px; }
blockquote { margin: 1.2rem 0; padding: .6rem 1rem; border-left: 3px solid var(--accent);
  background: var(--panel); color: var(--muted); }
.banner { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .82rem;
  letter-spacing: .04em; text-transform: uppercase; font-weight: 600;
  padding: .55rem .9rem; border-radius: 4px; display: inline-block; margin-bottom: 1.2rem; }
.hold { background: #fdecea; color: var(--hold); border: 1px solid #f5c2bd; }
.release { background: #eaf5ee; color: var(--release); border: 1px solid #bfe0cb; }
.request { font-size: 1.05rem; color: var(--muted); font-style: italic;
  margin: 0 0 1.6rem; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr));
  gap: .1rem 1.4rem; margin: 0 0 2rem; padding: 1rem 0; border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule); font-size: .84rem; }
.facts div { padding: .25rem 0; }
.facts dt { color: var(--muted); font-size: .72rem; text-transform: uppercase;
  letter-spacing: .06em; }
.facts dd { margin: .1rem 0 0; font-variant-numeric: tabular-nums; font-weight: 600; }
figure { margin: 2rem 0; }
figcaption { color: var(--muted); font-size: .82rem; text-align: center;
  margin-top: .5rem; font-style: italic; }
.note { color: var(--muted); font-size: .82rem; margin-top: 3rem;
  padding-top: 1rem; border-top: 1px solid var(--rule); }
@media (prefers-color-scheme: dark) {
  :root { --ink: #e8e9ec; --muted: #9aa0ae; --rule: #2c2f38; --ground: #14151a;
    --panel: #1c1e25; --accent: #d98b98; --hold: #f2857c; --release: #79c895; }
  .hold { background: #2a1614; border-color: #4a2320; }
  .release { background: #12261a; border-color: #234a31; }
  img { background: #fff; }
}
"""


def _facts(run: Path) -> list[tuple[str, str]]:
    """The few numbers worth putting above the fold, read from the run's own files."""
    out: list[tuple[str, str]] = []
    review_path = run / "review.json"
    if review_path.exists():
        review = json.loads(review_path.read_text())
        counts = review.get("counts") or {}
        checks = review.get("checks") or []
        failed = sum(1 for c in checks if c.get("verdict") == "fail")
        warned = sum(1 for c in checks if c.get("verdict") == "warning")
        out.append(("checks run", str(len(checks)) if checks else str(counts)))
        out.append(("failed", str(failed)))
        out.append(("warnings", str(warned)))
    floor_path = run / "noise_floor.json"
    if floor_path.exists():
        floor = json.loads(floor_path.read_text())
        if floor.get("floor") is not None:
            out.append(("noise floor", f"{float(floor['floor']):.3f}"))
        if floor.get("draws"):
            out.append(("resampling draws", str(floor["draws"])))
    sweep = run / "sweep.csv"
    if sweep.exists():
        rows = sweep.read_text().splitlines()
        if len(rows) > 1:
            out.append(("configurations", str(len(rows) - 1)))
    ranking = run / "ranking.csv"
    if ranking.exists():
        out.append(("units ranked", str(max(0, len(ranking.read_text().splitlines()) - 1))))
    return out


#: What each figure is, when the run wrote one under that name. The agent names its own
#: figures, so anything not listed keeps its filename and is still shown.
_FIGURE_CAPTIONS = {
    "priority_map.png": "The delivered priority set. The colour scale is clipped to the 2nd "
                        "and 98th percentiles, so one extreme unit cannot flatten the rest.",
    "selection_frequency_map.png": "How often each unit is in the priority set across every "
                                   "configuration of the agent's own recorded choices. Counts "
                                   "over what was run, not probabilities.",
    "tradeoff_curve.png": "What each weighting of the two objectives buys, at a fixed budget.",
}


#: What a browser shows in an image tag. A PDF the agent saved is linked rather than shown.
_SHOWN = (".png", ".jpg", ".jpeg", ".svg")
_LINKED = (".pdf",)


def _agent_figures(run: Path) -> list[Path]:
    """The figures the agent saved: the copies in ``agent_figures/``, else its workspace's.

    A run written before the copies were made has its figures only in the workspace, where the
    sweep may have left the last configuration's.
    """
    folder = run / "agent_figures"
    if folder.is_dir():
        return sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _SHOWN + _LINKED
        )
    return sorted((run / "workspace").glob("*.png"))


def _figures(run: Path) -> str:
    """Every figure the run produced, the system's own first and then the agent's.

    The report does not reference them: the system writes its figures beside the report and
    the agent's are copied into ``agent_figures/``. A reader looking at the run in a browser
    wants them on the page rather than in two directories.
    """
    drawn = "Drawn by the agent, which chose this figure."
    figures = [(p, _FIGURE_CAPTIONS.get(p.name, drawn)) for p in sorted(run.glob("*.png"))]
    figures += [(p, drawn) for p in _agent_figures(run)]
    blocks = []
    for path, caption in figures:
        relative = path.relative_to(run).as_posix()
        if path.suffix.lower() in _LINKED:
            shown = f'<a href="{relative}">{path.name}</a>'
        else:
            shown = f'<img src="{relative}" alt="{path.stem}" loading="lazy">'
        blocks.append(f"<figure>{shown}<figcaption>{caption}</figcaption></figure>")
    if not blocks:
        return ""
    return "<h2>Figures</h2>" + "".join(blocks)


def render(run: Path) -> str:
    report_path = run / "report.md"
    if not report_path.exists():
        raise SystemExit(f"{run} has no report.md, so there is no run to show.")
    text = report_path.read_text()

    request = ""
    for line in text.splitlines():
        if line.startswith("**Request.**"):
            request = line.replace("**Request.**", "").strip()
            break

    banner, banner_class = "", "hold"
    if "RELEASE WITH CAVEATS" in text:
        banner, banner_class = "Release with caveats", "release"
    elif "HOLD FOR EXPERT REVIEW" in text:
        banner, banner_class = "Hold for expert review", "hold"
    elif "No issues were found" in text:
        banner, banner_class = "Release", "release"

    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    facts = "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in _facts(run)
    )
    heading = request.rstrip("?") if request else run.name
    return f"""<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{run.name}</title>
<style>{STYLE}</style>
<main>
<h1>{heading}</h1>
<p class="request">{run.name}</p>
{f'<span class="banner {banner_class}">{banner}</span>' if banner else ''}
<dl class="facts">{facts}</dl>
{body}
{_figures(run)}
<p class="note">Rendered from the files in <code>{run.name}/</code>. Nothing here was
recomputed: the report, the review, the figures and the numbers are the ones the run
wrote.</p>
</main>
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render a finished run directory as one HTML page."
    )
    parser.add_argument("run", type=Path, metavar="RUN_DIR")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write it (default: RUN_DIR/run.html)")
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out or run / "run.html"
    out.write_text(render(run))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
