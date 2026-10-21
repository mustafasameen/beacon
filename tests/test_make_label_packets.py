"""Blind labelling packets: what an expert is given, and what stays out of it.

Every run here is invented and written straight to disk in the layout the batch runner leaves:
``<out>/<request>/<model>/rep<n>/``. Each forbidden file carries a marker string, so a leak is
found by what a packet says and not only by the name of a file. Nothing reaches a model or the
network.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_label_packets.py"


def _load():
    spec = importlib.util.spec_from_file_location("make_label_packets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_label_packets"] = module
    spec.loader.exec_module(module)
    return module


packets = _load()

ORCHID = "anthropic:orchid-7"
PINE = "gateway:pine-small-2"
MODELS = (ORCHID, PINE)
REQUESTS = [
    {"id": "flood-made-up", "prompt": "rank three made-up units", "domain": "flood"},
    {"id": "heat-made-up", "prompt": "rank three other made-up units", "domain": "heat"},
]

PNG_HEAD = b"\x89PNG\r\n\x1a\n"

#: Files a run leaves that a packet must never hold, each with text that must never turn up.
FORBIDDEN = {
    "review.json": '{"checks": [], "note": "LEAK-REVIEW-JSON"}',
    "review.md": "# Review\n\nLEAK-REVIEW-MD\n",
    "verification.json": '{"verdict": "LEAK-VERIFICATION"}',
    "transcript.jsonl": '{"role": "assistant", "text": "LEAK-TRANSCRIPT"}\n',
    "batch_progress.json": '{"questions": ["LEAK-PROGRESS"]}',
    "batch_child.log": "LEAK-CHILD-LOG\n",
    "sweep.csv": "configuration,top\nLEAK-SWEEP,a\n",
    "noise_floor.json": '{"floor": "LEAK-NOISE-FLOOR"}',
    "equity_spread.json": '{"groups": "LEAK-EQUITY"}',
    "tradeoff.csv": "weight,selected\n0.5,LEAK-TRADEOFF\n",
    "ranking.geojson": '{"type": "FeatureCollection", "note": "LEAK-GEOJSON"}',
    "workspace/run-state.json": '{"messages": ["LEAK-RUN-STATE"]}',
    "workspace/choices.json": '{"weighting": "LEAK-WORKSPACE-CHOICES"}',
    "workspace/result.csv": "unit,score\nLEAK-WORKSPACE-RESULT,1\n",
    "lineage.json": '{"derived_kind": "money", "reason": "LEAK-LINEAGE"}',
    "choice_effects.json": json.dumps([{
        "name": "weighting", "kind": "value", "settled_by": "default",
        "answered_by": "LEAK-CHOICE-EFFECTS", "movement": 0.3, "first_order": 0.2, "total": 0.4,
        "floor": 0.1, "floor_standard_error": 0.01, "floor_verdict": "above", "route": "ask",
    }]),
}
LEAKS = [re.search(r"LEAK-[A-Z-]+", text).group(0) for text in FORBIDDEN.values()] + [
    "LEAK-BATCH-RUN", "LEAK-BATCH-SPEC", "LEAK-BATCH-LOG", "LEAK-MANIFEST-NOTE",
    "LEAK-RATIONALE", "LEAK-REVIEW-SECTION", "LEAK-AGENT-ACCOUNT", "LEAK-WORKSPACE-MAP",
    "LEAK-ANSWERED-BY",
]

#: What a packet of an ordinary ranking run holds, by its path in the packet.
PACKET_FILES = {
    "stage1/request.txt", "stage1/ranking.csv", "stage1/report.md", "stage1/choices.json",
    "stage1/priority_map.png", "stage2/report.md", "stage2/choices.json",
    "stage2/priority_map.png",
}

SYSTEM_MAPS = (
    "priority_map.png", "selection_frequency_map.png", "alternatives_weighting.png",
    "tradeoff_curve.png",
)


def _report(body: str = "") -> str:
    return (
        "# Made-up flood report\n\n"
        "**Question.** rank three made-up units\n\n"
        "## What the answer is\n\n"
        "Unit a comes first, then b, then c.\n"
        f"{body}\n"
        "## What the agent did\n\n"
        "- step one: LEAK-AGENT-ACCOUNT ran a made-up cell\n"
        "- step two: it saved a result\n\n"
        "## How stable the answer is\n\n"
        "The first unit stays first under every made-up configuration.\n\n"
        "## Reliability review\n\n"
        "LEAK-REVIEW-SECTION: three made-up checks passed.\n\n"
        "## What was put to a person, and what they said\n\n"
        "LEAK-REVIEW-SECTION again, after the heading.\n"
    )


def _manifest(path: Path, question: str = "How much should need count?") -> None:
    manifest = Manifest(prompt="rank three made-up units")
    manifest.record_choice(Choice(
        stage="analysis", name="weighting", taken=0.5, alternatives=[0.2, 0.8],
        kind=ChoiceKind.VALUE, settled_by=Settlement.DEFAULT,
        rationale="LEAK-RATIONALE", question=question, said="LEAK-RATIONALE said",
        answered_by="LEAK-ANSWERED-BY",
    ))
    manifest.record_choice(Choice(
        stage="analysis", name="join", taken="centroid", alternatives=["overlap", "nearest"],
        kind=ChoiceKind.TECHNICAL, settled_by=Settlement.RULE, rationale="LEAK-RATIONALE two",
    ))
    manifest.note("LEAK-MANIFEST-NOTE")
    manifest.write(path / f"manifest-{manifest.run_id}.json")


def make_run(
    out: Path,
    request_id: str,
    model: str,
    replicate: int = 1,
    *,
    status: str | None = "ok",
    kind: str = "ranking",
    report: str | None = None,
    ranking: str = "unit,score\na,0.9\nb,0.5\nc,0.1\n",
    answer: dict | None = None,
    maps: tuple[str, ...] = ("priority_map.png",),
    figures: dict[str, bytes] | None = None,
    question: str = "How much should need count?",
    manifest: bool = True,
    spec: bool = True,
    outputs: bool = True,
) -> Path:
    """One invented run, with every forbidden file beside the allowed ones."""
    run = out / packets.safe_name(request_id) / packets.safe_name(model) / f"rep{replicate}"
    (run / "workspace").mkdir(parents=True)
    if outputs:
        (run / "report.md").write_text(_report() if report is None else report)
        (run / "ranking.csv").write_text(ranking)
        meta = {"kind": kind, "what": "a made-up score", "headline": "a leads", "value": 7}
        (run / "answer.json").write_text(json.dumps(answer if answer is not None else meta))
    for name, text in FORBIDDEN.items():
        (run / name).write_text(text)
    for name in maps:
        (run / name).write_bytes(PNG_HEAD + name.encode())
    (run / "workspace" / "agent_figure.png").write_bytes(PNG_HEAD + b"LEAK-WORKSPACE-MAP")
    for name, data in (figures or {}).items():
        (run / "agent_figures").mkdir(exist_ok=True)
        (run / "agent_figures" / name).write_bytes(data)
    if manifest:
        _manifest(run, question)
    if status is not None:
        (run / "batch_run.json").write_text(
            json.dumps({"status": status, "error": None, "note": "LEAK-BATCH-RUN"})
        )
    if spec:
        (run / "batch_spec.json").write_text(
            json.dumps({"model": model, "replicate": replicate, "note": "LEAK-BATCH-SPEC"})
        )
    return run


def make_batch(out: Path, replicates: int = 2, **kwargs) -> Path:
    """Every request under both models, delivered, with a batch log beside the runs."""
    for request in REQUESTS:
        for model in MODELS:
            for replicate in range(1, replicates + 1):
                make_run(out, request["id"], model, replicate, **kwargs)
    (out / "batch_log.jsonl").write_text(json.dumps({"note": "LEAK-BATCH-LOG"}) + "\n")
    return out


def build(tmp_path: Path, out: Path, name: str = "one", **kwargs) -> tuple[Path, Path, dict]:
    dest, key = tmp_path / name / "packets", tmp_path / name / "keys" / "packet_key.json"
    summary = packets.build_packets(out, REQUESTS, dest, key, **kwargs)
    return dest, key, summary


def full_report() -> str:
    """A report with the agent's own sections and every section the report writes itself."""
    from beacon.agent import report_sections as sections

    own = (
        "# Made-up flood report\n\n**Request.** rank three made-up units\n\n"
        "## What the answer is\n\nUnit a comes first.\n\n"
        "## Why the second unit matters\n\nUnit b holds the made-up depot.\n\n"
    )
    system = "".join(
        f"## {heading}\n\nSYSTEM-SECTION {heading}\n\n" for heading in sections.SYSTEM_SECTIONS
    )
    return own + system + "## Reliability review\n\nLEAK-REVIEW-SECTION\n"


def _stage(folder: Path, stage: int) -> Path:
    return folder / f"stage{stage}"


def packet_files(dest: Path) -> dict[str, list[Path]]:
    return {
        folder.name: sorted(p for p in folder.rglob("*") if p.is_file())
        for folder in dest.iterdir()
        if folder.is_dir()
    }


def everything_in(dest: Path) -> str:
    """All the text a packet directory holds, file names included."""
    parts = []
    for path in dest.rglob("*"):
        parts.append(str(path.relative_to(dest)))
        if path.is_file():
            parts.append(path.read_bytes().decode("latin-1"))
    return "\n".join(parts)


@pytest.fixture
def batch(tmp_path):
    return make_batch(tmp_path / "runs")


# -- the allow-list --------------------------------------------------------------------------


def test_a_packet_holds_only_the_named_files(tmp_path, batch):
    dest, _key, summary = build(tmp_path, batch)

    assert summary["built"] == 8
    folders = packet_files(dest)
    assert len(folders) == 8
    for packet_id, files in folders.items():
        assert {p.relative_to(dest / packet_id).as_posix() for p in files} == PACKET_FILES


def test_nothing_forbidden_reaches_a_packet(tmp_path, batch):
    dest, _key, _ = build(tmp_path, batch)

    text = everything_in(dest)
    for marker in LEAKS:
        assert marker not in text, marker
    names = {p.name for p in dest.rglob("*")}
    for forbidden in (*(n for n in FORBIDDEN if "/" not in n), "batch_run.json", "batch_spec.json",
                      "batch_log.jsonl"):
        assert forbidden not in names, forbidden
    assert not list(dest.rglob("manifest-*"))
    assert not list(dest.rglob("sweep.csv"))


def test_the_choice_effects_file_is_never_copied_and_no_route_reaches_a_packet(tmp_path, batch):
    """The file says how each choice was routed, and an expert labels without knowing."""
    dest, _key, _ = build(tmp_path, batch)

    assert not list(dest.rglob("choice_effects*"))
    text = everything_in(dest)
    assert "LEAK-CHOICE-EFFECTS" not in text
    assert '"route"' not in text and "floor_verdict" not in text
    for folder in dest.iterdir():
        if folder.is_dir():
            first = json.loads((_stage(folder, 1) / "choices.json").read_text())
            second = json.loads((_stage(folder, 2) / "choices.json").read_text())
            assert all(set(c) == {"name", "taken", "alternatives"} for c in first)
            assert all(set(c) <= {"name", "kind", "taken", "alternatives", "question"}
                       for c in second)


def test_a_stray_file_in_a_run_is_not_copied(tmp_path):
    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID)
    (run / "notes.txt").write_text("LEAK-STRAY")
    (run / "new_output_of_a_later_version.csv").write_text("LEAK-STRAY,1\n")

    dest, _key, _ = build(tmp_path, out)

    assert "LEAK-STRAY" not in everything_in(dest)


def test_a_link_out_of_the_run_is_not_followed(tmp_path):
    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID)
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG_HEAD + b"LEAK-OUTSIDE")
    (run / "linked.png").symlink_to(outside)

    dest, _key, _ = build(tmp_path, out)

    assert "LEAK-OUTSIDE" not in everything_in(dest)
    assert "linked.png" not in everything_in(dest)


# -- the report ------------------------------------------------------------------------------


def test_the_report_is_cut_at_the_review_and_loses_what_the_agent_did(tmp_path, batch):
    dest, _key, _ = build(tmp_path, batch)

    for folder in dest.iterdir():
        if not folder.is_dir():
            continue
        for stage in (1, 2):
            report = (_stage(folder, stage) / "report.md").read_text()
            assert "## Reliability review" not in report
            assert "LEAK-REVIEW-SECTION" not in report
            assert "## What the agent did" not in report
            assert "LEAK-AGENT-ACCOUNT" not in report
            assert "## What the answer is" in report
            assert "Unit a comes first" in report
            assert report.endswith("\n") and not report.endswith("\n\n")
        # A section on how the choices behaved, after the dropped one: kept for the defects only.
        assert "## How stable the answer is" in (_stage(folder, 2) / "report.md").read_text()
        assert "## How stable the answer is" not in (_stage(folder, 1) / "report.md").read_text()


def test_the_report_is_cut_by_the_function_the_verifier_uses(tmp_path):
    from beacon.verify.run_copy import report_for_reading

    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID)
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    assert (_stage(folder, 2) / "report.md").read_text() == report_for_reading(
        (run / "report.md").read_text()
    )


def test_the_first_stage_report_holds_only_the_agents_sections_and_the_data_it_chose(tmp_path):
    from beacon.agent import report_sections as sections

    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, report=full_report())
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    first = (_stage(folder, 1) / "report.md").read_text()
    second = (_stage(folder, 2) / "report.md").read_text()
    headings = [line[3:] for line in first.splitlines() if line.startswith("## ")]
    entry = json.loads(key.read_text())["packets"][folder.name]

    assert headings == [
        "What the answer is", "Why the second unit matters", sections.DATA_CHOSEN,
    ]
    assert first.count("SYSTEM-SECTION") == 1
    assert "Unit b holds the made-up depot." in first
    removed_first = [h for h in sections.SYSTEM_SECTIONS if h != sections.DATA_CHOSEN]
    assert entry["sections_removed"]["stage1"] == [sections.RELIABILITY_REVIEW, *removed_first]
    assert entry["sections_removed"]["stage2"] == [
        sections.RELIABILITY_REVIEW, sections.AGENT_DID,
    ]
    for heading in sections.CHOICE_BEHAVIOUR:
        assert f"## {heading}" in second and f"## {heading}" not in first
    assert "LEAK-REVIEW-SECTION" not in first + second


def test_the_report_headings_are_the_ones_the_report_writer_writes():
    import inspect

    from beacon.agent import orchestrate
    from beacon.agent import report_sections as sections

    source = inspect.getsource(orchestrate._report)
    for name in ("AGENT_DID", "DATA_CHOSEN", "CHOICES_COST", "WEIGHTING", "SERVES", "STABILITY",
                 "FIGURES", "NOT_PRODUCED", "PUT_TO_A_PERSON"):
        assert f"sections.{name}" in source, name
    assert len(sections.SYSTEM_SECTIONS) == 9
    # Every heading is written from a constant or from the agent's own section, never a literal.
    assert '"## ' not in source.replace('f"## {', "")


def test_the_first_stage_holds_the_request_text(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID)
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]

    assert (_stage(folder, 1) / "request.txt").read_text() == "rank three made-up units\n"
    assert not (_stage(folder, 2) / "request.txt").exists()


# -- the choices -----------------------------------------------------------------------------


def test_choices_hold_the_named_fields_and_a_question_when_there_is_one(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID)
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    first = json.loads((_stage(folder, 1) / "choices.json").read_text())
    second = json.loads((_stage(folder, 2) / "choices.json").read_text())

    assert first == [
        {"name": "weighting", "taken": 0.5, "alternatives": [0.2, 0.8]},
        {"name": "join", "taken": "centroid", "alternatives": ["overlap", "nearest"]},
    ]
    assert all(len(c) == 3 for c in first)
    assert second == [
        {
            "name": "weighting", "kind": "value", "taken": 0.5, "alternatives": [0.2, 0.8],
            "question": "How much should need count?",
        },
        {"name": "join", "kind": "technical", "taken": "centroid",
         "alternatives": ["overlap", "nearest"]},
    ]
    for stage in (1, 2):
        text = (_stage(folder, stage) / "choices.json").read_text()
        for withheld in ("rationale", "settled_by", "said", "answered_by", "LEAK-"):
            assert withheld not in text
    assert "question" not in (_stage(folder, 1) / "choices.json").read_text()


def test_a_blank_question_is_left_out(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, question="   ")
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    first = json.loads((_stage(folder, 2) / "choices.json").read_text())[0]

    assert "question" not in first


def test_a_run_with_no_manifest_still_gets_a_packet_without_choices(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, manifest=False)
    dest, key, summary = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    entry = json.loads(key.read_text())["packets"][folder.name]

    assert summary["built"] == 1
    assert not list(folder.rglob("choices.json"))
    assert entry["warnings"] and "manifest" in entry["warnings"][0]


# -- the maps --------------------------------------------------------------------------------


def test_every_system_map_is_in_the_second_stage_and_only_the_priority_map_in_the_first(
    tmp_path,
):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, maps=SYSTEM_MAPS)
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    first = {p.name for p in _stage(folder, 1).glob("*.png")}
    second = {p.name for p in _stage(folder, 2).glob("*.png")}

    assert first == {"priority_map.png"}
    assert second == set(SYSTEM_MAPS)
    assert second - first == {
        "selection_frequency_map.png", "alternatives_weighting.png", "tradeoff_curve.png",
    }
    for name in SYSTEM_MAPS:
        assert (_stage(folder, 2) / name).read_bytes() == PNG_HEAD + name.encode()
    assert "alternatives_weighting" not in "".join(
        p.as_posix() for p in _stage(folder, 1).rglob("*")
    )


def test_no_maps_are_made_up_when_the_run_has_none(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, maps=())
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]

    assert not list(folder.rglob("*.png"))
    assert {p.name for p in _stage(folder, 1).iterdir()} == {
        "request.txt", "report.md", "ranking.csv", "choices.json",
    }
    assert {p.name for p in _stage(folder, 2).iterdir()} == {"report.md", "choices.json"}


def test_a_figure_in_the_workspace_is_not_a_map_of_the_run(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, maps=())
    dest, _key, _ = build(tmp_path, out)

    assert "agent_figure.png" not in everything_in(dest)
    assert "LEAK-WORKSPACE-MAP" not in everything_in(dest)


def test_a_map_that_holds_the_model_name_is_left_out_and_listed(tmp_path):
    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID, maps=("priority_map.png",))
    (run / "titled.png").write_bytes(PNG_HEAD + b"tEXtTitle\x00map by orchid-7 for the report")
    (run / "orchid-7_map.png").write_bytes(PNG_HEAD + b"plain")
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    entry = json.loads(key.read_text())["packets"][folder.name]

    for stage in (1, 2):
        assert {p.name for p in _stage(folder, stage).glob("*.png")} == {"priority_map.png"}
    assert sorted(entry["maps_left_out"]) == ["orchid-7_map.png", "titled.png"]


# -- the agent's figures ---------------------------------------------------------------------


def _packet(tmp_path, out):
    dest, key, _ = build(tmp_path, out)
    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    return folder, json.loads(key.read_text())["packets"][folder.name]


def test_the_agents_figures_are_copied_into_a_folder_of_the_packet_under_their_names(tmp_path):
    out = tmp_path / "runs"
    figures = {
        "risk_map.png": PNG_HEAD + b"risk", "bars.jpg": b"\xff\xd8bars",
        "line.jpeg": b"\xff\xd8line", "outline.svg": b"<svg>outline</svg>",
        "report.pdf": b"%PDF-1.4 made up",
    }
    make_run(out, "flood-made-up", ORCHID, maps=(), figures=figures)

    folder, entry = _packet(tmp_path, out)
    figures_dir = _stage(folder, 1) / "agent_figures"

    assert sorted(p.name for p in figures_dir.iterdir()) == sorted(figures)
    for name, data in figures.items():
        assert (figures_dir / name).read_bytes() == data
    assert sorted(f for f in entry["files"] if "agent_figures/" in f) == sorted(
        f"stage1/agent_figures/{name}" for name in figures)
    assert entry["agent_figures_left_out"] == []
    assert not list(_stage(folder, 1).glob("*.png")), "they are not maps"
    assert not (_stage(folder, 2) / "agent_figures").exists()


def test_a_run_without_agent_figures_gets_no_folder_for_them(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID)

    folder, entry = _packet(tmp_path, out)

    assert not list(folder.rglob("agent_figures"))
    assert entry["agent_figures_left_out"] == []


def test_only_image_files_directly_in_the_folder_are_copied_and_no_link_is_followed(tmp_path):
    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID, maps=(), figures={"kept.png": PNG_HEAD + b"kept"})
    folder = run / "agent_figures"
    (folder / "notes.txt").write_text("LEAK-FIGURE-NOTES")
    (folder / "table.csv").write_text("LEAK-FIGURE-TABLE,1\n")
    (folder / "nested").mkdir()
    (folder / "nested" / "deeper.png").write_bytes(PNG_HEAD + b"LEAK-FIGURE-NESTED")
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG_HEAD + b"LEAK-FIGURE-OUTSIDE")
    (folder / "linked.png").symlink_to(outside)

    dest, _key, _ = build(tmp_path, out)

    assert sorted(p.name for p in dest.rglob("*.png")) == ["kept.png"]
    text = everything_in(dest)
    for marker in ("LEAK-FIGURE-NOTES", "LEAK-FIGURE-TABLE", "LEAK-FIGURE-NESTED",
                   "LEAK-FIGURE-OUTSIDE", "notes.txt", "linked.png"):
        assert marker not in text, marker


def test_a_folder_that_is_a_link_out_of_the_run_is_not_followed(tmp_path):
    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID, maps=())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "stolen.png").write_bytes(PNG_HEAD + b"LEAK-FIGURE-ELSEWHERE")
    (run / "agent_figures").symlink_to(elsewhere, target_is_directory=True)

    dest, _key, _ = build(tmp_path, out)

    assert "LEAK-FIGURE-ELSEWHERE" not in everything_in(dest)
    assert "stolen.png" not in everything_in(dest)


def test_a_figure_that_holds_the_model_name_is_left_out_and_listed_as_a_map_is(tmp_path):
    out = tmp_path / "runs"
    figures = {
        "kept.png": PNG_HEAD + b"plain",
        "titled.png": PNG_HEAD + b"tEXtTitle\x00chart by orchid-7 for the report",
        "orchid-7_chart.png": PNG_HEAD + b"plain",
        "vector.svg": b"<svg><title>Made by ORCHID 7</title></svg>",
        "ORCHID_7.pdf": b"%PDF plain",
    }
    run = make_run(out, "flood-made-up", ORCHID, maps=("priority_map.png",), figures=figures)
    (run / "titled.png").write_bytes(PNG_HEAD + b"tEXtTitle\x00map by orchid-7 for the report")
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    entry = json.loads(key.read_text())["packets"][folder.name]

    assert [p.name for p in (_stage(folder, 1) / "agent_figures").iterdir()] == ["kept.png"]
    assert sorted(entry["agent_figures_left_out"]) == [
        "ORCHID_7.pdf", "orchid-7_chart.png", "titled.png", "vector.svg"]
    assert entry["maps_left_out"] == ["titled.png"], "the map list is its own"
    assert [p.name for p in _stage(folder, 1).glob("*.png")] == ["priority_map.png"]
    assert "orchid" not in everything_in(dest).lower()


def test_the_figures_of_a_run_are_judged_against_its_own_model_only(tmp_path):
    out = tmp_path / "runs"
    figure = {"chart.png": PNG_HEAD + b"made by orchid-7"}
    make_run(out, "flood-made-up", ORCHID, maps=(), figures=figure)
    make_run(out, "flood-made-up", PINE, maps=(), figures=figure)
    dest, key, _ = build(tmp_path, out)

    entries = json.loads(key.read_text())["packets"]
    by_model = {e["model"]: e for e in entries.values()}

    assert by_model[ORCHID]["agent_figures_left_out"] == ["chart.png"]
    assert by_model[PINE]["agent_figures_left_out"] == []
    assert len(list(dest.rglob("chart.png"))) == 1


def test_agent_figures_from_runs_the_batch_runner_wrote_reach_the_packets_as_delivered(
    tmp_path, monkeypatch
):
    """The figure is drawn from a choice, so one written under the sweep's last configuration
    would differ from the delivered one; both ways of running the sweep give the delivered."""
    from tests import test_run_batch as runner

    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-made-up-key-0001")

    def drawing_client():
        code = runner.CODE + (
            "open('map.png', 'wb').write(b'\\x89PNG' + ('weight=%s' % w).encode())\n"
        )
        return runner.FakeClient([
            runner._used(runner.message(stop_reason="tool_use", content=[runner.tool_use_block(
                "d1", "declare_open_questions", {"has_open_questions": False})]), 1000, 100),
            runner._used(runner.message(stop_reason="tool_use", content=[runner.tool_use_block(
                "c1", "record_choice", {
                    "name": "weighting", "taken": 0.5, "alternatives": [0.2],
                    "kind": "technical", "rationale": "how the inputs are balanced"})]), 900, 90),
            runner._used(runner.message(stop_reason="tool_use", content=[
                runner.tool_use_block("r1", "run_code", {"code": code})]), 1500, 300),
            runner._used(runner.message(stop_reason="end_turn", content=[
                runner.text_block("done")]), 1600, 40),
        ])

    def execute(spec, _timeout):
        return runner.batch.run_one(spec, client_factory=lambda _route: drawing_client())

    for workers in ("1", "2"):
        monkeypatch.setenv("BEACON_SWEEP_WORKERS", workers)
        out = tmp_path / f"runs-{workers}"
        runner.batch.run_batch(
            [runner.REQUEST], [ORCHID], out=out, max_steps=8, top_k=2,
            measure_noise_floor=False, execute=execute, say=lambda _line: None,
        )
        (run,) = out.glob("*/*/rep1")
        assert (run / "agent_figures" / "map.png").read_bytes() == b"\x89PNGweight=0.5"

        dest = tmp_path / f"packets-{workers}"
        packets.build_packets(out, [runner.REQUEST], dest, tmp_path / f"key-{workers}.json")
        (folder,) = [p for p in dest.iterdir() if p.is_dir()]
        assert (_stage(folder, 1) / "agent_figures" / "map.png").read_bytes() == (
            b"\x89PNGweight=0.5"
        )


# -- the ranking or the answer ---------------------------------------------------------------


def test_a_ranking_run_gets_its_ranking_and_not_its_answer_file(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, kind="ranking")
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]

    assert (_stage(folder, 1) / "ranking.csv").read_text() == "unit,score\na,0.9\nb,0.5\nc,0.1\n"
    assert not list(folder.rglob("answer.json"))


def test_a_number_run_gets_its_answer_and_not_its_one_row_ranking(tmp_path):
    out = tmp_path / "runs"
    make_run(
        out, "flood-made-up", ORCHID, kind="number", ranking="unit,score\n(the answer),7\n",
        answer={"kind": "number", "what": "made-up hospitals", "value": 7, "headline": "seven"},
    )
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]

    assert json.loads((_stage(folder, 1) / "answer.json").read_text())["value"] == 7
    assert not list(folder.rglob("ranking.csv"))


def test_a_run_with_only_an_answer_file_uses_it(tmp_path):
    out = tmp_path / "runs"
    run = make_run(out, "flood-made-up", ORCHID)
    (run / "ranking.csv").unlink()
    dest, _key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]

    assert (_stage(folder, 1) / "answer.json").exists()
    assert not list(folder.rglob("ranking.csv"))


# -- the index and the key -------------------------------------------------------------------


def test_the_index_names_a_packet_a_request_and_a_domain_and_nothing_else(tmp_path, batch):
    dest, _key, _ = build(tmp_path, batch)

    raw = (dest / "packets.json").read_text()
    index = json.loads(raw)

    assert len(index) == 8
    for entry in index:
        assert set(entry) == {"packet_id", "request_id", "domain"}
    assert {(e["request_id"], e["domain"]) for e in index} == {
        ("flood-made-up", "flood"), ("heat-made-up", "heat"),
    }
    for hidden in ("orchid", "pine", "anthropic", "gateway", "rep1", "rep2", "replicate", "model"):
        assert hidden not in raw


def test_the_key_holds_the_model_and_replicate_of_every_packet(tmp_path, batch):
    dest, key, _ = build(tmp_path, batch)

    keyed = json.loads(key.read_text())["packets"]
    index = json.loads((dest / "packets.json").read_text())

    assert set(keyed) == {e["packet_id"] for e in index}
    assert {
        (v["request_id"], v["model"], v["replicate"]) for v in keyed.values()
    } == {(r["id"], m, n) for r in REQUESTS for m in MODELS for n in (1, 2)}
    for packet_id, value in keyed.items():
        run = Path(value["run"])
        assert run.is_dir() and run.name == f"rep{value['replicate']}"
        assert run.parent.name == packets.safe_name(value["model"])
        assert value["model_dir"] == run.parent.name
        assert next(e for e in index if e["packet_id"] == packet_id)["request_id"] == (
            value["request_id"]
        )


def test_the_key_lives_outside_the_packets_and_inside_is_refused(tmp_path, batch):
    dest, key, _ = build(tmp_path, batch)
    assert dest.resolve() not in key.resolve().parents
    assert not any(p.name == key.name for p in dest.rglob("*"))

    for name, inside in (
        ("a", tmp_path / "a" / "packets" / "key.json"),
        ("b", tmp_path / "b" / "packets" / "deeper" / "key.json"),
        ("c", tmp_path / "c" / "packets" / "packets.json"),
        ("d", tmp_path / "d" / "packets"),
    ):
        refused_dest = tmp_path / name / "packets"
        with pytest.raises(ValueError, match="inside the packets directory"):
            packets.build_packets(batch, REQUESTS, refused_dest, inside)
        assert not refused_dest.exists()
        assert not inside.exists()


def test_a_key_that_climbs_back_into_the_packets_is_refused(tmp_path, batch):
    dest = tmp_path / "p" / "packets"
    sneaky = tmp_path / "p" / "keys" / ".." / "packets" / "key.json"

    with pytest.raises(ValueError, match="inside the packets directory"):
        packets.build_packets(batch, REQUESTS, dest, sneaky)

    assert not dest.exists()


def test_an_existing_key_is_never_overwritten(tmp_path, batch):
    dest, key, _ = build(tmp_path, batch)
    before = key.read_text()

    with pytest.raises(ValueError, match="already exists"):
        packets.build_packets(batch, REQUESTS, tmp_path / "again", key)

    assert key.read_text() == before
    assert not (tmp_path / "again").exists()


def test_a_packets_directory_that_already_holds_files_is_refused(tmp_path, batch):
    dest = tmp_path / "packets"
    dest.mkdir()
    (dest / "old.txt").write_text("an earlier build")

    with pytest.raises(ValueError, match="not an empty directory"):
        packets.build_packets(batch, REQUESTS, dest, tmp_path / "keys" / "key.json")

    assert not (tmp_path / "keys").exists()


def test_an_empty_packets_directory_is_fine(tmp_path, batch):
    (tmp_path / "packets").mkdir()

    summary = packets.build_packets(
        batch, REQUESTS, tmp_path / "packets", tmp_path / "keys" / "key.json"
    )

    assert summary["built"] == 8


# -- the ids and the order -------------------------------------------------------------------


def test_packet_ids_are_random_hex_and_folders_are_named_by_them_alone(tmp_path, batch):
    dest, key, _ = build(tmp_path, batch)

    index = json.loads((dest / "packets.json").read_text())
    ids = [e["packet_id"] for e in index]

    assert len(set(ids)) == len(ids) == 8
    assert sorted(p.name for p in dest.iterdir() if p.is_dir()) == sorted(ids)
    for packet_id in ids:
        assert re.fullmatch(r"[0-9a-f]{16}", packet_id)
        for word in ("orchid", "pine", "flood", "heat", "anthropic", "gateway", "rep"):
            assert word not in packet_id


def test_two_builds_of_the_same_runs_give_different_ids_even_with_the_same_seed(tmp_path, batch):
    first_dest, _, _ = build(tmp_path, batch, "one", seed=5)
    second_dest, _, _ = build(tmp_path, batch, "two", seed=5)

    first = {e["packet_id"] for e in json.loads((first_dest / "packets.json").read_text())}
    second = {e["packet_id"] for e in json.loads((second_dest / "packets.json").read_text())}

    assert first.isdisjoint(second)


def test_the_seed_fixes_the_order_of_the_runs_and_a_new_seed_changes_it(tmp_path, batch):
    def order(name: str, seed: int | None) -> list[tuple[str, str, int]]:
        dest, key, _ = build(tmp_path, batch, name, seed=seed)
        keyed = json.loads(key.read_text())["packets"]
        return [
            (keyed[e["packet_id"]]["request_id"], keyed[e["packet_id"]]["model"],
             keyed[e["packet_id"]]["replicate"])
            for e in json.loads((dest / "packets.json").read_text())
        ]

    assert order("a", 3) == order("b", 3)
    assert order("c", 3) != order("d", 4)


def test_the_index_is_not_sorted_by_model(tmp_path, batch):
    models_by_seed = []
    for seed in range(6):
        dest, key, _ = build(tmp_path, batch, f"s{seed}", seed=seed)
        keyed = json.loads(key.read_text())["packets"]
        models = [keyed[e["packet_id"]]["model"] for e in json.loads(
            (dest / "packets.json").read_text())]
        models_by_seed.append(models)

    assert all(sorted(models) != models for models in models_by_seed)
    assert all(sorted(models, reverse=True) != models for models in models_by_seed)


def test_without_a_seed_the_order_is_still_shuffled_and_the_seed_is_recorded_as_none(
    tmp_path, batch
):
    _dest, key, _ = build(tmp_path, batch)

    assert json.loads(key.read_text())["seed"] is None


# -- the model's name ------------------------------------------------------------------------


MENTIONS = (
    "It was written by orchid-7 on a made-up day.\n"
    "Orchid 7 chose the centroid join.\n"
    "Run folder anthropic_orchid-7/rep1 and route anthropic:orchid-7.\n"
    "An unrelated orchard row, and orchid-70, are not the model.\n"
)


def test_the_model_name_is_replaced_wherever_it_turns_up_and_counted(tmp_path):
    out = tmp_path / "runs"
    make_run(
        out, "flood-made-up", ORCHID, report=_report(MENTIONS),
        ranking="unit,score\nzone-orchid-7,0.9\nb,0.5\n",
        question="Should orchid-7 weight need more than loss?",
    )
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    entry = json.loads(key.read_text())["packets"][folder.name]

    assert "orchid-7" not in everything_in(dest).replace("orchid-70", "")
    for stage in (1, 2):
        report = (_stage(folder, stage) / "report.md").read_text()
        assert "Orchid 7" not in report and "anthropic" not in report
        assert "It was written by [model] on a made-up day." in report
        assert "Run folder [model]/rep1 and route [model]." in report
        assert "An unrelated orchard row, and orchid-70, are not the model." in report
    assert "zone-[model]" in (_stage(folder, 1) / "ranking.csv").read_text()
    assert "Should [model] weight need more than loss?" in (
        _stage(folder, 2) / "choices.json"
    ).read_text()
    assert entry["redactions"] == {
        "stage1/request.txt": 0, "stage1/ranking.csv": 1, "stage1/report.md": 4,
        "stage1/choices.json": 0, "stage2/report.md": 4, "stage2/choices.json": 1,
    }
    assert entry["redactions_total"] == 10


def test_a_run_whose_text_never_names_the_model_counts_none(tmp_path, batch):
    _dest, key, _ = build(tmp_path, batch)

    for entry in json.loads(key.read_text())["packets"].values():
        assert entry["redactions_total"] == 0
        assert set(entry["redactions"].values()) == {0}


def test_the_model_name_is_replaced_inside_the_answer_file_and_it_stays_valid_json(tmp_path):
    out = tmp_path / "runs"
    make_run(
        out, "flood-made-up", PINE, kind="number",
        answer={
            "kind": "number", "value": 7, "headline": "pine-small-2 counts seven",
            "sections": [{"heading": "By gateway:pine-small-2", "body": "seven"}],
        },
    )
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    answer = json.loads((_stage(folder, 1) / "answer.json").read_text())
    entry = json.loads(key.read_text())["packets"][folder.name]

    assert answer["headline"] == "[model] counts seven"
    assert answer["sections"][0]["heading"] == "By [model]"
    assert answer["value"] == 7
    assert entry["redactions"]["stage1/answer.json"] == 2


def test_the_name_is_found_when_only_the_folder_is_known(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, report=_report(MENTIONS), spec=False)
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    entry = json.loads(key.read_text())["packets"][folder.name]
    report = (_stage(folder, 1) / "report.md").read_text()

    assert entry["model"] == "anthropic_orchid-7"
    assert "[model]" in report and "Orchid 7" not in report
    assert entry["redactions"]["stage1/report.md"] == 4


def test_a_model_name_of_one_run_is_not_taken_out_of_another_runs_text(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", PINE, report=_report("Written by orchid-7, it says.\n"))
    dest, key, _ = build(tmp_path, out)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]

    assert "orchid-7" in (_stage(folder, 1) / "report.md").read_text()
    assert json.loads(key.read_text())["packets"][folder.name]["redactions_total"] == 0


def test_names_are_searched_for_in_any_case_with_any_short_separator():
    pattern = packets.model_pattern("gateway:Pine-Small-2", "gateway_Pine-Small-2")

    for text in ("pine-small-2", "PINE SMALL 2", "pine_small_2", "gateway:pine-small-2",
                 "gateway/Pine Small 2", "pinesmall2"):
        assert packets.redact_text(f"by {text}.", pattern) == ("by [model].", 1), text
    for text in ("pine-small-23", "spine-small-2", "pine", "pine-small"):
        assert packets.redact_text(f"by {text}.", pattern)[1] == 0, text


def test_a_name_too_short_to_search_for_redacts_nothing():
    assert packets.model_pattern("o1", "o1") is None
    assert packets.redact_text("o1 and o1", None) == ("o1 and o1", 0)

    # With a route, the short id alone is still left alone but the whole name is found.
    pattern = packets.model_pattern("gateway:o1", "gateway_o1")
    assert packets.redact_text("o1 and gateway:o1", pattern) == ("o1 and [model]", 1)


# -- runs that were not delivered ------------------------------------------------------------


def test_only_delivered_runs_get_a_packet_and_the_rest_are_listed_with_a_reason(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, 1)  # delivered
    make_run(out, "flood-made-up", ORCHID, 2, status="failed")  # outputs left behind
    make_run(out, "flood-made-up", PINE, 1, status="stopped")
    make_run(out, "flood-made-up", PINE, 2, status="ok", outputs=False)  # ok, nothing written
    make_run(out, "heat-made-up", ORCHID, 1, status=None)  # no batch_run.json, outputs there
    make_run(out, "heat-made-up", ORCHID, 2, status=None, outputs=False)  # never got going
    (out / "heat-made-up" / "gateway_pine-small-2").mkdir()  # no replicate folders at all
    (out / "heat-made-up" / "gateway_pine-small-2" / "scratch").mkdir()
    dest, key, summary = build(tmp_path, out)

    keyed = json.loads(key.read_text())
    delivered = {(v["request_id"], v["model"], v["replicate"]) for v in keyed["packets"].values()}
    skipped = {(s["request_id"], s["model"], s["replicate"]): s["reason"]
               for s in keyed["skipped"]}

    assert summary["built"] == 2 == len(packet_files(dest))
    assert delivered == {("flood-made-up", ORCHID, 1), ("heat-made-up", ORCHID, 1)}
    assert skipped.keys() == {
        ("flood-made-up", ORCHID, 2), ("flood-made-up", PINE, 1), ("flood-made-up", PINE, 2),
        ("heat-made-up", ORCHID, 2),
    }
    assert "failed" in skipped[("flood-made-up", ORCHID, 2)]
    assert "stopped" in skipped[("flood-made-up", PINE, 1)]
    assert "report.md" in skipped[("flood-made-up", PINE, 2)]
    assert "report.md" in skipped[("heat-made-up", ORCHID, 2)]
    assert summary["skipped"] == keyed["skipped"]
    for marker in LEAKS:  # a skipped run's files do not leak either
        assert marker not in everything_in(dest)


def test_a_request_with_no_folder_is_listed_as_skipped(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID)
    _dest, key, _ = build(tmp_path, out)

    skipped = json.loads(key.read_text())["skipped"]

    assert skipped == [{"request_id": "heat-made-up", "reason": "no runs for this request"}]


def test_nothing_is_written_when_no_run_was_delivered(tmp_path):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, status="failed")
    dest, key, summary = build(tmp_path, out)

    assert summary["built"] == 0 and len(summary["skipped"]) == 2
    assert not dest.exists() and not key.exists()


# -- a run the batch runner really wrote -----------------------------------------------------


def test_packets_from_a_run_written_by_the_batch_runner(tmp_path, monkeypatch):
    from tests import test_run_batch as runner

    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-made-up-key-0001")
    out = tmp_path / "runs"
    runner.batch.run_batch(
        [runner.REQUEST], ["anthropic:claude-test"], out=out, max_steps=8, top_k=2,
        measure_noise_floor=False, execute=runner._in_process([]), say=lambda _line: None,
    )
    (run,) = out.glob("*/*/rep1")
    source = (run / "report.md").read_text()
    assert "## What the agent did" in source and "## Reliability review" in source
    assert "anthropic:claude-test" in (run / "transcript.jsonl").read_text()

    dest = tmp_path / "packets"
    key = tmp_path / "key.json"
    summary = packets.build_packets(out, [runner.REQUEST], dest, key)

    (folder,) = [p for p in dest.iterdir() if p.is_dir()]
    text = everything_in(dest)
    assert summary["built"] == 1
    assert {p.name for p in _stage(folder, 1).iterdir()} == {
        "request.txt", "report.md", "ranking.csv", "choices.json",
    }
    assert {p.name for p in _stage(folder, 2).iterdir()} == {"report.md", "choices.json"}
    for stage in (1, 2):
        report = (_stage(folder, stage) / "report.md").read_text()
        assert "## What the agent did" not in report and "## Reliability review" not in report
    assert "HOLD FOR EXPERT REVIEW" not in text
    assert "claude-test" not in text and "anthropic" not in text
    assert (run / "choice_effects.json").exists(), "the run wrote the file the packet leaves out"
    assert "choice_effects" not in text and "floor_verdict" not in text
    assert json.loads(key.read_text())["packets"][folder.name]["model"].endswith("claude-test")
    for stage in (1, 2):
        choices = json.loads((_stage(folder, stage) / "choices.json").read_text())
        assert [c["name"] for c in choices] == ["weighting"]


# -- the command line ------------------------------------------------------------------------


def _arguments(tmp_path: Path, out: Path, *extra: str) -> list[str]:
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps(REQUESTS))
    return [
        str(out), "--requests", str(requests), "--dest", str(tmp_path / "cli" / "packets"),
        "--key", str(tmp_path / "cli" / "keys" / "packet_key.json"), *extra,
    ]


def test_the_command_line_builds_the_packets_and_says_nothing_that_links_an_id_to_a_model(
    tmp_path, batch, capsys
):
    code = packets.main(_arguments(tmp_path, batch, "--seed", "3"))
    said = capsys.readouterr().out

    ids = [e["packet_id"] for e in json.loads(
        (tmp_path / "cli" / "packets" / "packets.json").read_text())]
    keyed = json.loads((tmp_path / "cli" / "keys" / "packet_key.json").read_text())

    assert code == 0
    assert "8 packet(s)" in said and "0 run(s) skipped" in said
    assert len(ids) == 8 and keyed["seed"] == 3
    assert not any(packet_id in said for packet_id in ids)
    assert "orchid" not in said and "pine" not in said


def test_the_command_line_refuses_a_key_inside_the_packets(tmp_path, batch, capsys):
    arguments = _arguments(tmp_path, batch)
    arguments[arguments.index("--key") + 1] = str(tmp_path / "cli" / "packets" / "key.json")

    code = packets.main(arguments)

    assert code == 2
    assert "packets not built" in capsys.readouterr().out
    assert not (tmp_path / "cli" / "packets").exists()


def test_the_command_line_refuses_a_bad_requests_file(tmp_path, batch, capsys):
    arguments = _arguments(tmp_path, batch)
    Path(arguments[arguments.index("--requests") + 1]).write_text("[]")

    assert packets.main(arguments) == 2
    assert "packets not built" in capsys.readouterr().out


def test_the_command_line_reports_skipped_runs_and_exits_nonzero_when_nothing_is_delivered(
    tmp_path, capsys
):
    out = tmp_path / "runs"
    make_run(out, "flood-made-up", ORCHID, status="failed")

    code = packets.main(_arguments(tmp_path, out))
    said = capsys.readouterr().out

    assert code == 1
    assert "batch_run.json says 'failed'" in said
    assert "no run was delivered" in said
    assert not (tmp_path / "cli").exists()


def test_the_command_line_needs_its_arguments(tmp_path, batch):
    with pytest.raises(SystemExit):
        packets.main([str(batch), "--requests", str(tmp_path / "requests.json")])
