"""Turn a folder of labelling packets into the documents the labelling page reads.

    python labelling/packets_to_db.py PACKETS_DIR --out OUT_DIR

``PACKETS_DIR`` is the ``--dest`` folder of ``make_label_packets.py``: a ``packets.json`` index
of ``{packet_id, request_id, domain}`` and one folder per packet holding ``stage1/`` and
``stage2/``. Only that folder is read. The key file, which maps packets to models, is never
opened: nothing here takes its path, and every file read is inside ``PACKETS_DIR``.

Two files are written to ``OUT_DIR``:

* ``db_docs.json``, a list of ``{"path", "data"}``. For each packet, ``packets/<id>`` holds the
  packet id, its domain and stage 1: the request, the report's markdown and the recorded choices
  as the packet has them, the answer (``ranking.csv`` parsed to its columns and rows, every cell
  kept as the text it was, or the one number from ``answer.json``) and the images. Stage 2, at
  ``packets/<id>/stages/stage2``, holds the stage-2 report, its choices and its images.
* ``images.json``, a list of ``{packet_id, stage, title, path, placeholder}`` for every image
  to upload. In ``db_docs.json`` each image's ``url`` is that placeholder,
  ``asset:<packet id>/<stage>/<file>``, to be replaced by the uploaded file's url.

A document over 200 KiB is refused, and so is any packet whose files are missing or cannot be
read; a refused packet is left out whole, both of its documents, and listed on the screen. The
exit status is 0 when every packet was converted, 1 when some were refused and 2 when the
folder itself cannot be used.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

INDEX_NAME = "packets.json"
#: The largest document written, in bytes of its JSON.
MAX_DOC_BYTES = 200 * 1024
#: A path segment the page's storage accepts.
SEGMENT = re.compile(r"^[A-Za-z0-9_\-.~:@+]+$")
#: The image files a stage may hold.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg", ".pdf")
STAGE1, STAGE2 = "stage1", "stage2"


class Refused(Exception):
    """A packet that cannot be converted, and why."""


def _inside(root: Path, path: Path) -> bool:
    return root in path.resolve().parents and not path.is_symlink() and path.is_file()


def _text(root: Path, path: Path) -> str:
    if not _inside(root, path):
        raise Refused(f"{path.relative_to(root.parent)} is missing")
    return path.read_text(encoding="utf-8")


def _json(root: Path, path: Path) -> Any:
    try:
        return json.loads(_text(root, path))
    except json.JSONDecodeError as exc:
        raise Refused(f"{path.name} is not valid JSON: {exc}") from exc


def ranking(text: str) -> dict[str, Any]:
    """The ranking as its columns and its rows, each cell the text the CSV held."""
    table = list(csv.reader(io.StringIO(text)))
    if not table:
        raise Refused("ranking.csv is empty")
    return {"kind": "ranking", "columns": table[0], "rows": table[1:]}


def answer(root: Path, stage: Path) -> dict[str, Any]:
    if _inside(root, stage / "ranking.csv"):
        return ranking(_text(root, stage / "ranking.csv"))
    data = _json(root, stage / "answer.json")
    if not isinstance(data, dict) or data.get("kind") != "number":
        raise Refused("stage 1 has no ranking.csv and its answer.json is not a single number")
    return {"kind": "number", "value": data.get("value"), "what": data.get("what", "")}


def images(root: Path, packet_id: str, stage_name: str, stage: Path) -> list[dict[str, Any]]:
    """The stage's image files, maps first, then the agent's figures, each under its path."""
    found = sorted(p for p in stage.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    figures = stage / "agent_figures"
    if figures.is_dir() and not figures.is_symlink():
        found += sorted(p for p in figures.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    out = []
    for path in found:
        if not _inside(root, path):
            continue
        name = path.relative_to(stage).as_posix()
        out.append({
            "packet_id": packet_id,
            "stage": stage_name,
            "title": name,
            "path": str(path.resolve()),
            "placeholder": f"asset:{packet_id}/{stage_name}/{name}",
        })
    return out


def choices(root: Path, stage: Path) -> list[Any]:
    path = stage / "choices.json"
    if not _inside(root, path):
        return []
    data = _json(root, path)
    if not isinstance(data, list):
        raise Refused(f"{stage.name}/choices.json is not a list")
    return data


def size_of(data: Any) -> int:
    return len(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def convert(root: Path, entry: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict]]:
    """The two documents of one packet and its images, or :class:`Refused`."""
    packet_id = str(entry.get("packet_id", ""))
    if not SEGMENT.fullmatch(packet_id) or packet_id in (".", ".."):
        raise Refused(f"packet id {packet_id!r} cannot be a storage path segment")
    folder = root / packet_id
    first, second = folder / STAGE1, folder / STAGE2
    for stage in (first, second):
        if not stage.is_dir() or stage.is_symlink() or root not in stage.resolve().parents:
            raise Refused(f"{packet_id}/{stage.name} is missing")
    first_images = images(root, packet_id, STAGE1, first)
    second_images = images(root, packet_id, STAGE2, second)
    request = _text(root, first / "request.txt")
    packet = {
        "packet_id": packet_id,
        "domain": entry.get("domain", ""),
        "stage1": {
            "request": request.removesuffix("\n"),
            "report_md": _text(root, first / "report.md"),
            "answer": answer(root, first),
            "choices": choices(root, first),
            "images": [{"title": i["title"], "url": i["placeholder"]} for i in first_images],
        },
    }
    stage2 = {
        "report_md": _text(root, second / "report.md"),
        "choices": choices(root, second),
        "images": [{"title": i["title"], "url": i["placeholder"]} for i in second_images],
    }
    docs = [
        {"path": f"packets/{packet_id}", "data": packet},
        {"path": f"packets/{packet_id}/stages/stage2", "data": stage2},
    ]
    for doc in docs:
        size = size_of(doc["data"])
        if size > MAX_DOC_BYTES:
            raise Refused(
                f"{doc['path']} would be {size / 1024:.0f} KiB, over the {MAX_DOC_BYTES // 1024} "
                "KiB limit"
            )
    return docs, first_images + second_images


def convert_all(packets_dir: Path) -> tuple[list[dict], list[dict], list[dict[str, str]]]:
    """Every packet's documents and images, and the packets refused with their reasons."""
    root = Path(packets_dir).resolve()
    index_path = root / INDEX_NAME
    if not index_path.is_file():
        raise ValueError(f"{root} has no {INDEX_NAME}; give the folder make_label_packets wrote")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index, list):
        raise ValueError(f"{INDEX_NAME} must be a list of packets")  # noqa: TRY004
    docs: list[dict] = []
    uploads: list[dict] = []
    refused: list[dict[str, str]] = []
    for entry in index:
        entry = entry if isinstance(entry, dict) else {}
        try:
            packet_docs, packet_images = convert(root, entry)
        except Refused as exc:
            refused.append({"packet_id": str(entry.get("packet_id", "")), "reason": str(exc)})
            continue
        docs += packet_docs
        uploads += packet_images
    return docs, uploads, refused


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("packets_dir", type=Path, metavar="PACKETS_DIR")
    parser.add_argument("--out", type=Path, required=True, help="where to write the two files")
    args = parser.parse_args(argv)
    try:
        docs, uploads, refused = convert_all(args.packets_dir)
    except (OSError, ValueError) as exc:
        print(f"nothing written: {exc}")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "db_docs.json").write_text(json.dumps(docs, indent=2, ensure_ascii=False))
    (args.out / "images.json").write_text(json.dumps(uploads, indent=2, ensure_ascii=False))
    for item in refused:
        print(f"refused {item['packet_id'] or '(no id)'}: {item['reason']}")
    print(f"{len(docs)} document(s) and {len(uploads)} image(s) written to {args.out}; "
          f"{len(refused)} packet(s) refused")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
