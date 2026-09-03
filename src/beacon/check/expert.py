"""Collect a person's verdict on each check a finished run raised, and aggregate them.

Every :class:`~beacon.check.review.Check` carries a stable ``id`` so that several people
marking finished runs produce a per-failure-type picture rather than one overall accuracy
number. Until this module existed the slot was there and nothing could fill it: the verdicts
live in ``review.json``, and asking a domain expert to hand-edit a JSON file is asking them
not to do it. Twelve runs raised about 350 checks between them and none had been marked.

Two commands, and the separation between them is the point:

``beacon expert RUNS --as NAME`` walks the checks and writes one file per reviewer, so two
people marking the same runs never touch each other's answers and never see them. Independence
is not a nicety here -- the thing being measured is whether people agree with the checks and
with each other, and a shared file would let the first answer anchor the second.

``beacon expert RUNS --report`` reads every reviewer's file back and reports agreement by
check id across runs and people.

**What a mark is attached to.** A review can be re-rendered when a check changes, and the
same check id can then say something different about the same run. Each mark records a short
fingerprint of the finding it was made against, so the report can separate marks still
describing what the reviewer saw from marks made against a version that has since changed.
Without it a re-render would silently relabel somebody's judgement.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

VERDICTS = ("agree", "disagree", "unsure")

#: A layer-scoped or choice-scoped id such as ``critic.units_dropped:svi`` is the same kind of
#: finding as ``critic.units_dropped:tracts``. Aggregation is by kind, so the suffix is cut.
def kind_of(check_id: str) -> str:
    """The failure type an id belongs to, with any instance suffix removed."""
    return str(check_id).split(":", 1)[0]


def fingerprint(finding: str) -> str:
    """A short, stable hash of what a check said, to detect a re-render after the fact."""
    return hashlib.sha256(finding.strip().encode("utf-8")).hexdigest()[:12]


def _slug(name: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in name.strip()]
    return "".join(keep).strip("-") or "reviewer"


def verdict_path(runs_dir: Path, reviewer: str) -> Path:
    return Path(runs_dir) / "expert" / f"{_slug(reviewer)}.json"


def load_marks(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"reviewer": "", "marks": {}}
    data = json.loads(path.read_text())
    data.setdefault("marks", {})
    return data


def save_marks(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def reviews_in(runs_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """Every finished run under ``runs_dir`` that has a review, newest name order."""
    out = []
    for review_path in sorted(Path(runs_dir).glob("*/review.json")):
        try:
            out.append((review_path.parent.name, json.loads(review_path.read_text())))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def prompt_of(runs_dir: Path, run: str) -> str:
    """The request the run answered, so a reviewer is judging a check in context."""
    for manifest_path in sorted((Path(runs_dir) / run).glob("manifest-*.json")):
        try:
            return str(json.loads(manifest_path.read_text()).get("prompt", ""))
        except (OSError, json.JSONDecodeError):
            return ""
    return ""


def checks_to_mark(review: dict[str, Any], *, everything: bool) -> list[dict[str, Any]]:
    """The checks worth a person's time on one run.

    By default only the ones the review itself says a person has to decide: a check that
    passed with nothing asked of anyone does not need a second opinion, and putting 33 of
    them in front of a reviewer is how a review pass gets abandoned at run three.
    """
    checks = list(review.get("checks", []))
    if everything:
        return checks
    return [
        c for c in checks
        if c.get("expert_action") or c.get("verdict") in ("fail", "warning")
    ]


def key_for(run: str, check: dict[str, Any]) -> str:
    return f"{run}/{check.get('id', '')}"


def render_check(run: str, prompt: str, check: dict[str, Any], position: str) -> str:
    """One check as a person needs to see it to judge whether the system was right."""
    lines = [
        "",
        "=" * 78,
        f"{position}  {run}",
        f"request: {prompt}" if prompt else "",
        "-" * 78,
        f"[{str(check.get('verdict', '')).upper()}] {check.get('title', '')}",
        f"id       {check.get('id', '')}",
        f"basis    {check.get('basis', '')}, {check.get('confidence', '')} confidence"
        + ("  (its evidence was stronger than its basis may claim)"
           if check.get("capped_by_basis") else ""),
        "",
        f"what it found:   {check.get('finding', '')}",
    ]
    if check.get("evidence"):
        lines.append(f"evidence:        {check['evidence']}")
    if check.get("remedy"):
        lines.append(f"would clear if:  {check['remedy']}")
    if check.get("expert_action"):
        lines.append(f"asked of you:    {check['expert_action']}")
    lines += [
        "",
        "Is this check right about this run?",
        "  a = agree, it found a real problem (or a real absence of one)",
        "  d = disagree, it is wrong or misleading here",
        "  u = unsure",
        "  s = skip for now, n = note only, q = save and quit",
    ]
    return "\n".join(line for line in lines if line != "" or True)


def mark(
    runs_dir: Path,
    reviewer: str,
    *,
    everything: bool = False,
    limit: int | None = None,
    ask: Any = input,
    write: Any = print,
) -> int:
    """Walk unmarked checks and record this reviewer's verdict on each.

    Resumable by construction: a check already in this reviewer's file is not asked again, so
    a person can stop after ten and come back. ``ask`` and ``write`` are injected so the loop
    is testable without a terminal.
    """
    runs_dir = Path(runs_dir)
    path = verdict_path(runs_dir, reviewer)
    data = load_marks(path)
    data["reviewer"] = reviewer
    marks = data["marks"]

    pending: list[tuple[str, str, dict[str, Any]]] = []
    for run, review in reviews_in(runs_dir):
        prompt = prompt_of(runs_dir, run)
        for check in checks_to_mark(review, everything=everything):
            if key_for(run, check) in marks:
                continue
            pending.append((run, prompt, check))
    if limit is not None:
        pending = pending[:limit]

    if not pending:
        write(f"nothing left to mark for {reviewer}. {len(marks)} check(s) already recorded.")
        write(f"file: {path}")
        return 0

    write(f"{len(pending)} check(s) to mark, {len(marks)} already done. Answers save as you go.")
    answered = 0
    for index, (run, prompt, check) in enumerate(pending, start=1):
        write(render_check(run, prompt, check, f"{index} of {len(pending)}"))
        while True:
            reply = str(ask("> ")).strip().lower()
            if reply in ("q", "quit"):
                save_marks(path, data)
                write(f"\nsaved {answered} new mark(s) to {path}")
                return 0
            if reply in ("s", "skip"):
                break
            if reply in ("n", "note"):
                note = str(ask("note: ")).strip()
                check.setdefault("_note_only", []).append(note)
                continue
            verdict = {"a": "agree", "d": "disagree", "u": "unsure"}.get(reply, reply)
            if verdict not in VERDICTS:
                write(f"answer a, d, u, s, n or q -- not {reply!r}")
                continue
            note = str(ask("why (optional, enter to skip): ")).strip()
            marks[key_for(run, check)] = {
                "run": run,
                "check_id": check.get("id", ""),
                "kind": kind_of(check.get("id", "")),
                "check_verdict": check.get("verdict", ""),
                "check_title": check.get("title", ""),
                "finding_fingerprint": fingerprint(str(check.get("finding", ""))),
                "verdict": verdict,
                "note": note,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            answered += 1
            save_marks(path, data)
            break
    save_marks(path, data)
    write(f"\nsaved {answered} new mark(s) to {path}")
    return 0


def _current_fingerprints(runs_dir: Path) -> dict[str, str]:
    out = {}
    for run, review in reviews_in(runs_dir):
        for check in review.get("checks", []):
            out[key_for(run, check)] = fingerprint(str(check.get("finding", "")))
    return out


#: The three questions asked once per run, about where the system drew its own boundary.
RUN_QUESTIONS = {
    "escalated_were_value_laden":
        "Were the questions it asked genuinely ones no measurement settles?",
    "should_have_asked":
        "Should it have asked about something it decided itself?",
    "would_defend":
        "Would a domain reader defend the analysis?",
}


def _report_run_judgements(reviewers: dict[str, dict], write: Any) -> None:
    """What the per-run questions say about the autonomy boundary.

    Separate from the check agreement because it measures a different thing: the checks ask
    whether the system was right about a run, these ask whether the line between what it
    settled and what it escalated was drawn in the right place. Nothing inside the system
    tests that, which is why it is asked of people.
    """
    by_question: dict[str, Counter] = defaultdict(Counter)
    per_run: dict[str, Counter] = defaultdict(Counter)
    for marks in reviewers.values():
        for key, m in marks.items():
            if m.get("kind") != "run_judgement":
                continue
            by_question[m.get("question", "")][m.get("verdict", "")] += 1
            if m.get("question") == "should_have_asked" and m.get("verdict") == "yes":
                per_run[m.get("run", "")]["missed"] += 1
    total = sum(sum(c.values()) for c in by_question.values())
    if not total:
        return
    write(f"\nthe autonomy boundary, {total} answer(s) across the runs:")
    for question, counts in by_question.items():
        n = sum(counts.values())
        spread = "  ".join(f"{v} {c}" for v, c in counts.most_common())
        write(f"  {RUN_QUESTIONS.get(question, question)}")
        write(f"    n={n}   {spread}")
    if per_run:
        write("  runs where a reader said a choice should have been escalated:")
        for run, counts in sorted(per_run.items(), key=lambda kv: -kv[1]["missed"]):
            write(f"    {run:30s} {counts['missed']} reader(s)")


def report(runs_dir: Path, write: Any = print) -> int:
    """Agreement by failure type, across runs and reviewers.

    Reported as raw agreement with the counts beside it, never as a single score. Raw
    agreement is not chance-corrected, and with three categories and a handful of overlapping
    marks a kappa would be a more confident-looking number resting on the same few rows.
    """
    runs_dir = Path(runs_dir)
    files = sorted((runs_dir / "expert").glob("*.json"))
    if not files:
        write(f"no reviewer files under {runs_dir / 'expert'}.")
        write("collect some with: beacon expert RUNS --as 'Your Name'")
        return 1

    current = _current_fingerprints(runs_dir)
    reviewers: dict[str, dict[str, Any]] = {}
    stale = 0
    for path in files:
        data = load_marks(path)
        name = data.get("reviewer") or path.stem
        reviewers[name] = data.get("marks", {})

    by_kind: dict[str, Counter] = defaultdict(Counter)
    per_reviewer: dict[str, Counter] = defaultdict(Counter)
    by_key: dict[str, dict[str, str]] = defaultdict(dict)
    for name, marks in reviewers.items():
        for key, m in marks.items():
            verdict = m.get("verdict", "")
            if m.get("kind") == "run_judgement" or verdict not in VERDICTS:
                continue
            if current.get(key) and current[key] != m.get("finding_fingerprint"):
                stale += 1
                continue
            by_kind[m.get("kind") or kind_of(m.get("check_id", ""))][verdict] += 1
            per_reviewer[name][verdict] += 1
            by_key[key][name] = verdict

    total = sum(sum(c.values()) for c in by_kind.values())
    write(f"{total} mark(s) from {len(reviewers)} reviewer(s) across {len(by_key)} check(s).")
    if stale:
        write(f"{stale} mark(s) set aside: the review has been re-rendered since they were made.")

    write("\nby reviewer:")
    for name, counts in sorted(per_reviewer.items()):
        n = sum(counts.values())
        write(f"  {name:24s} {n:4d} marked   "
              + "  ".join(f"{v} {counts[v]}" for v in VERDICTS))

    write("\nby failure type (does the expert agree the check was right?):")
    write(f"  {'check':42s} {'n':>4s} {'agree':>7s} {'disagree':>9s} {'unsure':>7s}")
    for kind, counts in sorted(by_kind.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(counts.values())
        write(f"  {kind:42s} {n:4d} {counts['agree'] / n:6.0%} "
              f"{counts['disagree'] / n:8.0%} {counts['unsure'] / n:6.0%}")

    _report_run_judgements(reviewers, write)

    overlapping = {k: v for k, v in by_key.items() if len(v) > 1}
    write(f"\n{len(overlapping)} check(s) marked by more than one reviewer.")
    if overlapping:
        agreed = sum(1 for v in overlapping.values() if len(set(v.values())) == 1)
        write(f"  they gave the same verdict on {agreed} of {len(overlapping)} "
              f"({agreed / len(overlapping):.0%}). Raw agreement, not chance-corrected.")
        for key, v in sorted(overlapping.items()):
            if len(set(v.values())) > 1:
                write(f"  disagreed: {key}")
                for name, verdict in sorted(v.items()):
                    write(f"    {name:24s} {verdict}")
    return 0
