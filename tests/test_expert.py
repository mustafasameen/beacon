"""The expert review pass: collecting verdicts, resuming, and aggregating them."""

from __future__ import annotations

import json
from pathlib import Path

from beacon.check import expert


def _run_dir(root: Path, name: str, checks: list[dict], prompt: str = "which tracts") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "review.json").write_text(json.dumps({"checks": checks}))
    (d / "manifest-a.json").write_text(json.dumps({"prompt": prompt, "choices": []}))
    return d


def _check(cid: str, verdict: str = "fail", finding: str = "something", action: str = "decide it"):
    return {"id": cid, "dimension": "d", "title": cid, "verdict": verdict,
            "finding": finding, "evidence": "", "remedy": "", "expert_action": action,
            "confidence": "high", "basis": "deterministic", "capped_by_basis": False,
            "expert_agrees": None}


class _Ask:
    """Scripted answers, so the loop is testable without a terminal."""

    def __init__(self, replies): self.replies = list(replies)
    def __call__(self, _prompt=""): return self.replies.pop(0) if self.replies else "q"


def test_only_the_checks_a_person_must_decide_are_offered(tmp_path):
    """Would fail by putting thirty passing checks in front of a reviewer, who then stops."""
    _run_dir(tmp_path, "run-a", [
        _check("critic.units_dropped:svi"),
        _check("task.answer_shape", verdict="pass", action=""),
    ])
    review = json.loads((tmp_path / "run-a" / "review.json").read_text())

    assert [c["id"] for c in expert.checks_to_mark(review, everything=False)] == [
        "critic.units_dropped:svi"
    ]
    assert len(expert.checks_to_mark(review, everything=True)) == 2


def test_a_verdict_is_recorded_against_the_finding_it_was_made_on(tmp_path):
    """Would fail by letting a later re-render silently relabel somebody's judgement."""
    _run_dir(tmp_path, "run-a", [_check("critic.units_dropped:svi", finding="five units")])

    expert.mark(tmp_path, "Ally Recalde", ask=_Ask(["a", "clearly right"]), write=lambda *_: None)

    saved = json.loads((tmp_path / "expert" / "ally-recalde.json").read_text())
    mark = saved["marks"]["run-a/critic.units_dropped:svi"]
    assert (mark["verdict"], mark["note"]) == ("agree", "clearly right")
    assert mark["kind"] == "critic.units_dropped"
    assert mark["finding_fingerprint"] == expert.fingerprint("five units")


def test_marking_resumes_where_it_stopped(tmp_path):
    """Would fail by asking a reviewer the same question every time they come back."""
    _run_dir(tmp_path, "run-a", [_check("a.one"), _check("a.two")])

    expert.mark(tmp_path, "Ally", ask=_Ask(["a", ""]), limit=1, write=lambda *_: None)
    lines: list[str] = []
    expert.mark(tmp_path, "Ally", ask=_Ask(["d", "wrong here"]), write=lines.append)

    saved = json.loads((tmp_path / "expert" / "ally.json").read_text())
    assert sorted(saved["marks"]) == ["run-a/a.one", "run-a/a.two"]
    assert saved["marks"]["run-a/a.two"]["verdict"] == "disagree"
    assert any("1 check(s) to mark, 1 already done" in line for line in lines)


def test_reviewers_do_not_share_a_file(tmp_path):
    """Would fail by letting one reviewer's answer anchor the next one's."""
    _run_dir(tmp_path, "run-a", [_check("a.one")])

    expert.mark(tmp_path, "Ally", ask=_Ask(["a", ""]), write=lambda *_: None)
    expert.mark(tmp_path, "Shangkun", ask=_Ask(["d", ""]), write=lambda *_: None)

    assert {p.name for p in (tmp_path / "expert").glob("*.json")} == {"ally.json", "shangkun.json"}


def test_the_report_aggregates_by_failure_type_and_names_disagreements(tmp_path):
    """Would fail by reporting one accuracy number, which is the thing the ids exist to avoid."""
    _run_dir(tmp_path, "run-a", [_check("critic.units_dropped:svi"), _check("verify.choice_inert:w")])
    _run_dir(tmp_path, "run-b", [_check("critic.units_dropped:tracts")])

    expert.mark(tmp_path, "Ally", ask=_Ask(["a", "", "a", "", "a", ""]), write=lambda *_: None)
    expert.mark(tmp_path, "Shangkun", ask=_Ask(["d", "no", "a", "", "a", ""]), write=lambda *_: None)

    lines: list[str] = []
    assert expert.report(tmp_path, write=lines.append) == 0
    text = "\n".join(lines)
    assert "critic.units_dropped" in text and "verify.choice_inert" in text
    assert "3 check(s) marked by more than one reviewer" in text
    assert "disagreed: run-a/critic.units_dropped:svi" in text


def test_a_mark_made_against_a_finding_that_has_since_changed_is_set_aside(tmp_path):
    """Would fail by counting a verdict as if it were about the current review."""
    _run_dir(tmp_path, "run-a", [_check("a.one", finding="five units")])
    expert.mark(tmp_path, "Ally", ask=_Ask(["a", ""]), write=lambda *_: None)

    _run_dir(tmp_path, "run-a", [_check("a.one", finding="nine units, recounted")])
    lines: list[str] = []
    expert.report(tmp_path, write=lines.append)

    assert any("1 mark(s) set aside" in line for line in lines)
    assert any(line.startswith("0 mark(s) from") for line in lines)


def test_run_judgements_are_reported_apart_from_check_agreement(tmp_path):
    """Would fail by mixing two instruments into one number.

    The checks ask whether the system was right about a run. The per-run questions ask
    whether the line between what it settled and what it escalated was drawn in the right
    place. Averaging them together would answer neither.
    """
    _run_dir(tmp_path, "run-a", [_check("critic.units_dropped:svi")])
    (tmp_path / "expert").mkdir(parents=True, exist_ok=True)
    (tmp_path / "expert" / "ally.json").write_text(json.dumps({"reviewer": "Ally", "marks": {
        "run-a/critic.units_dropped:svi": {
            "run": "run-a", "check_id": "critic.units_dropped:svi",
            "kind": "critic.units_dropped", "verdict": "agree", "note": "",
            "finding_fingerprint": expert.fingerprint("something"), "at": "2026-09-03T00:00:00Z"},
        "run-a#should_have_asked": {
            "kind": "run_judgement", "run": "run-a", "question": "should_have_asked",
            "verdict": "yes", "note": "the cutoff", "at": "2026-09-03T00:00:00Z"},
    }}))

    lines: list[str] = []
    assert expert.report(tmp_path, write=lines.append) == 0
    text = "\n".join(lines)

    assert "1 mark(s) from 1 reviewer(s)" in text          # the run judgement is not counted here
    assert "the autonomy boundary, 1 answer(s)" in text
    assert "Should it have asked about something it decided itself?" in text
    assert "run-a" in text.split("should have been escalated")[1]
