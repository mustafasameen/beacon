"""Packets into page documents: what each document holds, what is refused, what is never read.

Every packet here is invented and written in the layout make_label_packets.py leaves: a
packets.json index and, per packet, stage1/ and stage2/ folders.
"""

from __future__ import annotations

import builtins
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "packets_to_db.py"


def _load():
    spec = importlib.util.spec_from_file_location("packets_to_db", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["packets_to_db"] = module
    spec.loader.exec_module(module)
    return module


convert = _load()

PNG = b"\x89PNG\r\n\x1a\nmade-up"
REPORT = "# Made-up report\n\nUnit a | leads, with **bold** text.\n"
STAGE2_REPORT = REPORT + "\n## How stable the answer is\n\nMade-up stability.\n"
CHOICES1 = [{"name": "weight", "taken": 0.5, "alternatives": [0.2, 0.8]}]
CHOICES2 = [{"name": "weight", "kind": "value", "taken": 0.5, "alternatives": [0.2, 0.8],
             "question": "How much should made-up need count?"}]
RANKING = 'unit,score\na,0.9100\n"b, with a comma",0.5\nc,1e-3\n'


def make_packet(dest: Path, packet_id: str, *, number: bool = False, figures=("chart.png",),
                maps=("priority_map.png",), stage2_maps=("priority_map.png",
                                                         "alternatives_weight.png"),
                report: str = REPORT) -> Path:
    first, second = dest / packet_id / "stage1", dest / packet_id / "stage2"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "request.txt").write_text("rank three made-up units\n")
    (first / "report.md").write_text(report)
    if number:
        (first / "answer.json").write_text(json.dumps(
            {"kind": "number", "value": 7, "what": "made-up clinics", "headline": "seven"}))
    else:
        (first / "ranking.csv").write_text(RANKING)
    (first / "choices.json").write_text(json.dumps(CHOICES1))
    for name in maps:
        (first / name).write_bytes(PNG)
    if figures:
        (first / "agent_figures").mkdir()
        for name in figures:
            (first / "agent_figures" / name).write_bytes(PNG)
    (second / "report.md").write_text(STAGE2_REPORT)
    (second / "choices.json").write_text(json.dumps(CHOICES2))
    for name in stage2_maps:
        (second / name).write_bytes(PNG)
    return dest / packet_id


def make_dest(tmp_path: Path, entries: list[dict]) -> Path:
    dest = tmp_path / "packets"
    dest.mkdir(exist_ok=True)
    (dest / "packets.json").write_text(json.dumps(entries))
    return dest


def run(dest: Path, out: Path) -> tuple[int, list[dict], list[dict], str]:
    captured = io.StringIO()
    stdout, sys.stdout = sys.stdout, captured
    try:
        code = convert.main([str(dest), "--out", str(out)])
    finally:
        sys.stdout = stdout
    docs = json.loads((out / "db_docs.json").read_text()) if (out / "db_docs.json").exists() else []
    images = json.loads((out / "images.json").read_text()) if (out / "images.json").exists() else []
    return code, docs, images, captured.getvalue()


def by_path(docs: list[dict]) -> dict[str, dict]:
    return {doc["path"]: doc["data"] for doc in docs}


def test_a_ranking_packet_becomes_its_two_documents(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": "a1b2", "request_id": "r1", "domain": "flood"}])
    make_packet(dest, "a1b2")

    code, docs, images, _ = run(dest, tmp_path / "out")

    assert code == 0
    found = by_path(docs)
    assert set(found) == {"packets/a1b2", "packets/a1b2/stages/stage2"}
    packet = found["packets/a1b2"]
    assert packet["packet_id"] == "a1b2" and packet["domain"] == "flood"
    first = packet["stage1"]
    assert first["request"] == "rank three made-up units"
    assert first["report_md"] == REPORT, "the report is copied verbatim"
    assert first["choices"] == CHOICES1
    assert first["answer"] == {
        "kind": "ranking", "columns": ["unit", "score"],
        "rows": [["a", "0.9100"], ["b, with a comma", "0.5"], ["c", "1e-3"]],
    }
    assert first["images"] == [
        {"title": "priority_map.png", "url": "asset:a1b2/stage1/priority_map.png"},
        {"title": "agent_figures/chart.png", "url": "asset:a1b2/stage1/agent_figures/chart.png"},
    ]
    second = found["packets/a1b2/stages/stage2"]
    assert second == {
        "report_md": STAGE2_REPORT,
        "choices": CHOICES2,
        "images": [
            {"title": "alternatives_weight.png",
             "url": "asset:a1b2/stage2/alternatives_weight.png"},
            {"title": "priority_map.png", "url": "asset:a1b2/stage2/priority_map.png"},
        ],
    }
    assert "request_id" not in json.dumps(docs)
    assert [(i["stage"], i["title"]) for i in images] == [
        ("stage1", "priority_map.png"), ("stage1", "agent_figures/chart.png"),
        ("stage2", "alternatives_weight.png"), ("stage2", "priority_map.png"),
    ]
    for image in images:
        assert Path(image["path"]).read_bytes() == PNG
        assert image["placeholder"].startswith(f"asset:a1b2/{image['stage']}/")


def test_a_number_packet_carries_its_value_and_what_it_counts(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": "c3", "request_id": "r", "domain": "heat"}])
    make_packet(dest, "c3", number=True, figures=(), maps=())

    code, docs, images, _ = run(dest, tmp_path / "out")

    assert code == 0
    first = by_path(docs)["packets/c3"]["stage1"]
    assert first["answer"] == {"kind": "number", "value": 7, "what": "made-up clinics"}
    assert first["images"] == []
    assert [i["stage"] for i in images] == ["stage2", "stage2"]


def test_every_document_sits_at_an_even_path_the_storage_accepts(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": f"p{i}", "domain": "flood"} for i in range(3)])
    for i in range(3):
        make_packet(dest, f"p{i}")

    _code, docs, _images, _ = run(dest, tmp_path / "out")

    assert len(docs) == 6
    for doc in docs:
        segments = doc["path"].split("/")
        assert len(segments) % 2 == 0, doc["path"]
        assert all(re.fullmatch(r"[A-Za-z0-9_\-.~:@+]+", s) for s in segments)
        assert isinstance(doc["data"], dict)


def test_a_document_over_200_kib_is_refused_with_its_packet_and_reported(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": "big", "domain": "flood"},
                                {"packet_id": "small", "domain": "flood"}])
    make_packet(dest, "big", report="x" * (201 * 1024))
    make_packet(dest, "small")

    code, docs, images, said = run(dest, tmp_path / "out")

    assert code == 1
    assert {doc["path"] for doc in docs} == {"packets/small", "packets/small/stages/stage2"}
    assert all(image["packet_id"] == "small" for image in images)
    assert "refused big" in said and "200 KiB limit" in said


def test_a_packet_with_missing_files_is_refused_and_the_rest_converted(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": "gone", "domain": "flood"},
                                {"packet_id": "half", "domain": "flood"},
                                {"packet_id": "fine", "domain": "flood"}])
    make_packet(dest, "half")
    (dest / "half" / "stage2" / "report.md").unlink()
    make_packet(dest, "fine")

    code, docs, _images, said = run(dest, tmp_path / "out")

    assert code == 1
    assert {doc["path"] for doc in docs} == {"packets/fine", "packets/fine/stages/stage2"}
    assert "refused gone" in said and "refused half" in said


def test_an_id_that_is_not_one_path_segment_is_refused(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": "../escape", "domain": "flood"},
                                {"packet_id": "a/b", "domain": "flood"}])

    code, docs, _images, said = run(dest, tmp_path / "out")

    assert code == 1 and docs == []
    assert said.count("cannot be a storage path segment") == 2


def test_a_folder_without_an_index_writes_nothing(tmp_path):
    (tmp_path / "empty").mkdir()

    code, docs, images, said = run(tmp_path / "empty", tmp_path / "out")

    assert code == 2 and docs == [] and images == []
    assert "packets.json" in said
    assert not (tmp_path / "out").exists()


def test_a_link_out_of_the_packets_folder_is_not_followed(tmp_path):
    dest = make_dest(tmp_path, [{"packet_id": "p1", "domain": "flood"}])
    make_packet(dest, "p1", figures=())
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"LEAK-OUTSIDE")
    (dest / "p1" / "stage1" / "linked.png").symlink_to(outside)

    _code, docs, images, _ = run(dest, tmp_path / "out")

    assert "linked.png" not in json.dumps(docs)
    assert all("outside" not in image["path"] for image in images)


def test_the_key_file_is_never_opened(tmp_path, monkeypatch):
    keys = tmp_path / "keys"
    keys.mkdir()
    key = keys / "packet_key.json"
    key.write_text(json.dumps({"packets": {"p1": {"model": "LEAK-MODEL-NAME"}}}))
    dest = make_dest(tmp_path, [{"packet_id": "p1", "domain": "flood"}])
    make_packet(dest, "p1")
    opened: list[Path] = []
    real_open = builtins.open
    real_read_text, real_read_bytes = Path.read_text, Path.read_bytes

    def track_open(file, *args, **kwargs):
        opened.append(Path(file).resolve())
        return real_open(file, *args, **kwargs)

    def track_read_text(self, *args, **kwargs):
        opened.append(self.resolve())
        return real_read_text(self, *args, **kwargs)

    def track_read_bytes(self, *args, **kwargs):
        opened.append(self.resolve())
        return real_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", track_open)
    monkeypatch.setattr(Path, "read_text", track_read_text)
    monkeypatch.setattr(Path, "read_bytes", track_read_bytes)

    code, docs, images, _ = run(dest, tmp_path / "out")

    reads = [p for p in opened if p.name not in ("db_docs.json", "images.json")]
    assert code == 0 and reads
    assert all(dest.resolve() in p.parents for p in reads), reads
    assert key.resolve() not in opened
    text = json.dumps(docs) + json.dumps(images)
    assert "LEAK-MODEL-NAME" not in text


def test_the_command_takes_no_key_argument():
    source = SCRIPT.read_text()
    assert "--key" not in source
    with pytest.raises(SystemExit):
        convert.main(["somewhere", "--out", "elsewhere", "--key", "k.json"])
