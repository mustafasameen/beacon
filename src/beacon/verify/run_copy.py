"""The copy of a run the verifier works on, built from an allow-list.

What is copied is named, not what is left out. A delivered run directory also holds the
analyst's conversation (``transcript.jsonl``), a review of the run (``review.json`` and
``review.md``) and, when the loop stopped early, its checkpoint (``workspace/run-state.json``),
which holds the conversation too. A verifier that read any of them would be checking the run
against the analyst's account of it. A new file a later version writes is excluded until it is
named here.

The report itself is copied in part. It ends with the run's own reliability review, and it holds
a section summarising what the agent did, which is the analyst's conversation retold; both are
left out (:func:`report_for_reading`), so the verifier reads the report a reader of the answer
would, without the system's checks of it or its account of how it was made.

Only regular files are copied, and only those whose real path is inside the run directory, so a
link cannot bring in anything from outside it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

#: Files at the top of the run directory, by name.
TOP_FILES = frozenset(
    {
        "report.md",
        "answer.json",
        "ranking.csv",
        "sweep.csv",
        "noise_floor.json",
        "equity_spread.json",
        "tradeoff.csv",
        "lineage.json",
    }
)

#: Files at the top of the run directory, by pattern.
TOP_PATTERNS = ("manifest-*.json", "*.geojson")

#: Files in ``workspace/``: the staged layers and the analysis's own result files.
WORKSPACE_FILES = frozenset(
    {"layers.json", "choices.json", "result_meta.json", "result.csv", "objectives.csv"}
)
WORKSPACE_PATTERNS = ("*.parquet", "*.geojson")

#: Never copied, whatever the lists above say. Checked separately so a widened pattern cannot
#: let one of them through.
FORBIDDEN = frozenset({"transcript.jsonl", "review.json", "review.md", "run-state.json"})


#: Where the report's reliability review starts; everything from here on is left out.
REVIEW_HEADING = "\n## Reliability review"

#: Report sections left out wherever they sit, by their heading.
DROPPED_SECTIONS = ("## What the agent did",)


def report_for_reading(text: str) -> str:
    """The report without its reliability review or its account of what the agent did."""
    head = text.partition(REVIEW_HEADING)[0]
    kept: list[str] = []
    dropping = False
    for line in head.splitlines(keepends=True):
        if line.startswith("## "):
            dropping = line.strip().startswith(DROPPED_SECTIONS)
        if not dropping:
            kept.append(line)
    return "".join(kept).rstrip("\n") + "\n"


def allowed_files(run_dir: Path) -> list[Path]:
    """The files of ``run_dir`` the verifier may see, as paths relative to it."""
    root = Path(run_dir).resolve()
    chosen: set[Path] = set()
    for directory, names, patterns in (
        (root, TOP_FILES, TOP_PATTERNS),
        (root / "workspace", WORKSPACE_FILES, WORKSPACE_PATTERNS),
    ):
        if not directory.is_dir():
            continue
        candidates = [directory / name for name in names]
        for pattern in patterns:
            candidates += list(directory.glob(pattern))
        for path in candidates:
            if path.name in FORBIDDEN or path.is_symlink() or not path.is_file():
                continue
            real = path.resolve()
            if root not in real.parents:
                continue
            chosen.add(path.relative_to(root))
    return sorted(chosen)


def copy_run(run_dir: Path, destination: Path) -> Path:
    """Copy the allowed files of ``run_dir`` into ``destination``, which must not exist yet."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for relative in allowed_files(run_dir):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative == Path("report.md"):
            text = (Path(run_dir) / relative).read_text(errors="replace")
            target.write_text(report_for_reading(text))
        else:
            shutil.copyfile(Path(run_dir) / relative, target)
    return destination
