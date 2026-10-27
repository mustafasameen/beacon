"""Build blind labelling packets from a batch of runs, one folder per delivered run.

    python scripts/make_label_packets.py OUT_DIR --requests requests.json \\
        --dest packets --key ../keys/packet_key.json --seed 7

``OUT_DIR`` is a batch directory as ``run_batch.py`` lays it out, ``<request>/<model>/rep<n>/``,
and ``requests.json`` is the same list of ``{"id", "prompt", "domain"}`` the batch ran. An expert
labels the analysis, so a packet holds what the analysis said and nothing that says who made it
or how the run was checked afterwards.

Layout. ``--dest`` gets one folder per delivered run, named by a random packet id, and a
``packets.json`` index: a list of ``{"packet_id", "request_id", "domain"}`` in shuffled order. The
model and the replicate are in neither. They are in the key file given by ``--key``, which maps
each packet id to its model, replicate, request and source run, and which is never given to an
expert. It is written outside ``--dest``; a path inside it is refused, and so is a key file that
already exists, because overwriting one would leave the packets it described unattributable.

A packet has two stages, each a folder an expert opens at its own step, and holds only this:

* ``stage1/``, where each choice is labelled. Nothing in it says how the choices behaved or how
  the agent classed them:

  * ``request.txt``, the request as the batch gave it;
  * ``ranking.csv``, or ``answer.json`` when the run answered with one number rather than a
    ranking;
  * ``report.md``, cut at ``## Reliability review`` and without every section the report writes
    itself except ``## Which data it chose, and what it passed over``: the agent's account of
    its work, the five sections on how the choices behaved (what each cost, what the weighting
    decides, whom the answer serves, how stable it is, what was put to a person), and the notes
    on figures and on outputs that could not be produced. The agent's own sections stay;
  * ``agent_figures/``, the figures the agent drew, under the names they have in the run;
  * ``priority_map.png``, the one system map drawn the same way in every ranking run;
  * ``choices.json``, each recorded choice with only ``name``, ``taken`` and ``alternatives``.

* ``stage2/``, where the run is read for defects, as delivered:

  * ``report.md``, cut at ``## Reliability review`` and without ``## What the agent did``, by the
    same function the verifier's copy of a run uses, so its floor statements are all there;
  * every system map at the top of the run, the maps of a choice's alternatives, the selection
    frequency map and the trade-off curve included;
  * ``choices.json`` with ``kind`` added, and ``question`` when the choice has one.

Every heading taken out of each stage's report is listed for that packet in the key file.

The files are named here, not the files that are left out, so a file a later version of the batch
writes stays out until it is added. ``review.json``, ``review.md``, ``verification.json``,
``choice_effects.json``, ``lineage.json``, ``transcript.jsonl``, the batch logs and specs, the
manifest itself (its notes and rationales can name the model), ``sweep.csv`` and everything else
are never copied.

Blindness. Packet ids come from ``secrets``, so nothing about the run can be recovered from an id,
and a seed cannot reproduce them. ``--seed`` fixes only the shuffle, which also sets the order the
folders are made in, so file times do not follow the model. Every text file that is copied is
searched for the model's name, as given, as its directory is named, and without its route, in any
case and with any separator between its parts. Each match is replaced by ``[model]`` and counted
in the key file. A map or an agent figure whose name or bytes hold the model's name is left out
and listed there, the maps under ``maps_left_out`` and the figures under ``agent_figures_left_out``.
Pixels cannot be searched, and nor can the compressed streams of a PDF, so a figure that draws the
name in its title is not caught.

Only delivered runs get a packet: ``batch_run.json`` says ``ok``, or there is none and the
outputs are there. Every other run is listed in the key file and on the screen with its reason.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import secrets
import shutil
import sys
from pathlib import Path
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parents[1]
for _path in (REPO / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from beacon.agent import report_sections as sections
from beacon.agent.workspace import FIGURE_SUFFIXES
from beacon.routing import ROUTE_KINDS
from beacon.verify.run_copy import REVIEW_HEADING, report_for_reading
from run_batch import DONE_NAME, SPEC_NAME, load_requests, safe_name

INDEX_NAME = "packets.json"
REPORT_NAME = "report.md"
RANKING_NAME = "ranking.csv"
ANSWER_NAME = "answer.json"
CHOICES_NAME = "choices.json"
MANIFEST_PATTERN = "manifest-*.json"
REQUEST_NAME = "request.txt"
MAP_PATTERN = "*.png"
#: The one system map in stage 1: drawn the same way in every ranking run.
PRIORITY_MAP = "priority_map.png"
FIGURES_NAME = "agent_figures"
STAGE1 = "stage1"
STAGE2 = "stage2"

#: What each recorded choice keeps, by stage. Stage 2 also keeps ``question`` when there is one.
STAGE1_CHOICE_FIELDS = ("name", "taken", "alternatives")
STAGE2_CHOICE_FIELDS = ("name", "kind", "taken", "alternatives")

#: The sections taken out of the stage-1 report beyond the agent's account of its work: every
#: section the report writes itself except the data it chose.
STAGE1_DROPPED = tuple(h for h in sections.SYSTEM_SECTIONS if h != sections.DATA_CHOSEN)

#: What replaces the model's name wherever it turns up in copied text.
REDACTED = "[model]"

#: Random bytes in a packet id (twice as many hex characters).
ID_BYTES = 8

#: A model name shorter than this, in letters and digits, is too common a word to search for.
MIN_NAME_CHARS = 3

#: What may stand between the parts of a model's name: ``claude-opus-5``, ``Claude Opus 5``.
_SEPARATOR = r"[\s._:/-]{0,3}"


class Run(NamedTuple):
    """One run found in the batch directory."""

    request: dict[str, str]
    model_dir: str
    replicate: int
    path: Path


# -- what a run holds ------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def _regular(root: Path, path: Path) -> bool:
    """Whether ``path`` is a regular file that really is inside ``root``, not a link out of it."""
    if path.is_symlink() or not path.is_file():
        return False
    return root.resolve() in path.resolve().parents


def undelivered_reason(run_dir: Path) -> str | None:
    """Why this run has no packet, or ``None`` when it was delivered and can be packaged."""
    done = _read_json(run_dir / DONE_NAME)
    if isinstance(done, dict) and done.get("status") != "ok":
        return f"batch_run.json says {done.get('status')!r}"
    if not _regular(run_dir, run_dir / REPORT_NAME):
        return f"no {REPORT_NAME}"
    if not any(_regular(run_dir, run_dir / name) for name in (RANKING_NAME, ANSWER_NAME)):
        return f"neither {RANKING_NAME} nor {ANSWER_NAME}"
    return None


def answer_file(run_dir: Path) -> str | None:
    """The file that holds what the run answered: its ranking, or the number for a number."""
    answer = _read_json(run_dir / ANSWER_NAME)
    number = isinstance(answer, dict) and answer.get("kind") == "number"
    for name in (ANSWER_NAME, RANKING_NAME) if number else (RANKING_NAME, ANSWER_NAME):
        if _regular(run_dir, run_dir / name):
            return name
    return None


def choice_records(
    run_dir: Path, fields: tuple[str, ...], *, with_question: bool
) -> list[dict[str, Any]] | None:
    """The run's choices from its manifest, cut to ``fields``; ``None`` with no manifest."""
    manifests = [p for p in run_dir.glob(MANIFEST_PATTERN) if _regular(run_dir, p)]
    if not manifests:
        return None
    manifest = _read_json(max(manifests, key=lambda p: (p.stat().st_mtime, p.name)))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("choices"), list):
        return None
    records = []
    for choice in manifest["choices"]:
        if not isinstance(choice, dict):
            continue
        record = {field: choice.get(field) for field in fields}
        question = choice.get("question")
        if with_question and isinstance(question, str) and question.strip():
            record["question"] = question
        records.append(record)
    return records


def map_files(run_dir: Path) -> list[Path]:
    """The system maps at the top of the run directory; the agent's figures are in their folder."""
    return sorted(p for p in run_dir.glob(MAP_PATTERN) if _regular(run_dir, p))


def drop_sections(text: str, headings: tuple[str, ...]) -> tuple[str, list[str]]:
    """``text`` without the ``## `` sections under ``headings``, and the headings taken out."""
    kept: list[str] = []
    removed: list[str] = []
    dropping = False
    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            heading = line[3:].strip()
            dropping = heading in headings
            if dropping:
                removed.append(heading)
        if not dropping:
            kept.append(line)
    return "".join(kept).rstrip("\n") + "\n", removed


def stage_report(text: str, dropped: tuple[str, ...] = ()) -> tuple[str, list[str]]:
    """The report as one stage reads it, and every heading taken out of it.

    Always cut at the reliability review and without the agent's account of its work, by the
    function the verifier's copy of a run uses; then also without the sections in ``dropped``.
    """
    head, cut, _ = text.partition(REVIEW_HEADING)
    removed = [sections.RELIABILITY_REVIEW] if cut else []
    removed += [
        line[3:].strip() for line in head.splitlines()
        if line.startswith("## ") and line[3:].strip() == sections.AGENT_DID
    ]
    readable, taken_out = drop_sections(report_for_reading(text), dropped)
    return readable, removed + taken_out


def agent_figure_files(run_dir: Path) -> list[Path]:
    """The image files the run kept in its ``agent_figures`` folder, which the agent drew."""
    folder = run_dir / FIGURES_NAME
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in FIGURE_SUFFIXES and _regular(run_dir, p)
    )


def model_of(run_dir: Path, model_dir: str) -> str:
    """The model as the batch was given it (with its route) when the run says, else its folder."""
    spec = _read_json(run_dir / SPEC_NAME)
    model = spec.get("model") if isinstance(spec, dict) else None
    return model if isinstance(model, str) and model.strip() else model_dir


# -- the model's name ------------------------------------------------------------------------


def _name_forms(model: str, model_dir: str) -> list[str]:
    """Every way the model is named in the batch: as given and as its folder, with and without
    its route."""
    forms: list[str] = []
    for name in (model, model_dir):
        forms.append(name)
        for kind in ROUTE_KINDS:
            for separator in (":", "_"):
                prefix = kind + separator
                if name.lower().startswith(prefix):
                    forms.append(name[len(prefix):])
    return forms


def model_pattern(model: str, model_dir: str) -> re.Pattern[str] | None:
    """A pattern for the model's name in text, or ``None`` when it is too short to search for.

    Case is ignored, any short run of separators may stand between the parts of a name, and a
    match must not sit inside a longer word or number. Longer forms are tried first, so the route
    goes with the name when both are there.
    """
    seen: dict[tuple[str, ...], None] = {}
    for form in _name_forms(model, model_dir):
        parts = tuple(part.lower() for part in re.split(r"[^A-Za-z0-9]+", form) if part)
        if sum(len(part) for part in parts) >= MIN_NAME_CHARS:
            seen[parts] = None
    if not seen:
        return None
    alternatives = [
        _SEPARATOR.join(re.escape(part) for part in parts)
        for parts in sorted(seen, key=lambda p: -sum(len(x) for x in p))
    ]
    return re.compile(
        r"(?<![A-Za-z0-9])(?:" + "|".join(alternatives) + r")(?![A-Za-z0-9])", re.IGNORECASE
    )


def redact_text(text: str, pattern: re.Pattern[str] | None) -> tuple[str, int]:
    """``text`` with the model's name replaced, and how many times it was."""
    if pattern is None:
        return text, 0
    return pattern.subn(REDACTED, text)


def redact_value(value: Any, pattern: re.Pattern[str] | None) -> tuple[Any, int]:
    """The same for JSON data: every string, and every key, however deep."""
    if isinstance(value, str):
        return redact_text(value, pattern)
    if isinstance(value, list):
        pairs = [redact_value(item, pattern) for item in value]
        return [item for item, _ in pairs], sum(count for _, count in pairs)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        total = 0
        for key, item in value.items():
            new_key, key_count = redact_text(key, pattern) if isinstance(key, str) else (key, 0)
            new_item, item_count = redact_value(item, pattern)
            out[new_key] = new_item
            total += key_count + item_count
        return out, total
    return value, 0


def names_the_model(data: bytes, pattern: re.Pattern[str] | None) -> bool:
    """Whether a binary file holds the model's name in a form that can be read from its bytes."""
    if pattern is None:
        return False
    return re.compile(pattern.pattern.encode("ascii"), re.IGNORECASE).search(data) is not None


# -- one packet ------------------------------------------------------------------------------


def build_packet(run: Run, model: str, packet_dir: Path) -> dict[str, Any]:
    """Write one packet, both stages, and return its entry for the key file."""
    packet_dir.mkdir(parents=True)
    pattern = model_pattern(model, run.model_dir)
    files: list[str] = []
    redactions: dict[str, int] = {}
    warnings: list[str] = []
    maps_omitted: list[str] = []
    figures_omitted: list[str] = []
    removed: dict[str, list[str]] = {}

    def put(path: Path, text: str, count: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        name = path.relative_to(packet_dir).as_posix()
        files.append(name)
        redactions[name] = count

    def copy_image(source: Path, folder: Path) -> bool:
        """Copy one image into ``folder`` unless its name or its bytes hold the model's name."""
        if names_the_model(source.name.encode("utf-8"), pattern) or names_the_model(
            source.read_bytes(), pattern
        ):
            return False
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, folder / source.name)
        files.append((folder / source.name).relative_to(packet_dir).as_posix())
        return True

    def put_choices(folder: Path, fields: tuple[str, ...], with_question: bool) -> None:
        choices = choice_records(run.path, fields, with_question=with_question)
        if choices is None:
            return
        choices, count = redact_value(choices, pattern)
        put(folder / CHOICES_NAME, json.dumps(choices, indent=2, default=str), count)

    report = (run.path / REPORT_NAME).read_text(errors="replace")
    if choice_records(run.path, STAGE1_CHOICE_FIELDS, with_question=False) is None:
        warnings.append("no readable manifest, so there is no choices.json")

    # Stage 1: labelled per choice, with nothing about how the choices behaved.
    first = packet_dir / STAGE1
    put(first / REQUEST_NAME, *redact_text(str(run.request.get("prompt", "")).strip() + "\n",
                                          pattern))
    chosen = answer_file(run.path)
    text = (run.path / chosen).read_text(errors="replace")
    data = _read_json(run.path / ANSWER_NAME) if chosen == ANSWER_NAME else None
    if data is not None:
        # A plain-arm run's answer file says which arm it came from. That is for the key, and an
        # expert labels without knowing it.
        if isinstance(data, dict):
            data = {key: value for key, value in data.items() if key != "arm"}
        data, count = redact_value(data, pattern)
        put(first / chosen, json.dumps(data, indent=2, default=str), count)
    else:
        put(first / chosen, *redact_text(text, pattern))
    readable, removed[STAGE1] = stage_report(report, STAGE1_DROPPED)
    put(first / REPORT_NAME, *redact_text(readable, pattern))
    for source in agent_figure_files(run.path):
        if not copy_image(source, first / FIGURES_NAME):
            figures_omitted.append(source.name)
    for source in map_files(run.path):
        if source.name == PRIORITY_MAP and not copy_image(source, first):
            maps_omitted.append(source.name)
    put_choices(first, STAGE1_CHOICE_FIELDS, with_question=False)

    # Stage 2: read for defects in the run as delivered, its floor statements included.
    second = packet_dir / STAGE2
    readable, removed[STAGE2] = stage_report(report)
    put(second / REPORT_NAME, *redact_text(readable, pattern))
    for source in map_files(run.path):
        if not copy_image(source, second) and source.name not in maps_omitted:
            maps_omitted.append(source.name)
    put_choices(second, STAGE2_CHOICE_FIELDS, with_question=True)

    return {
        "model": model,
        "model_dir": run.model_dir,
        "replicate": run.replicate,
        "request_id": run.request["id"],
        "domain": run.request["domain"],
        "run": str(run.path),
        "files": files,
        "redactions": redactions,
        "redactions_total": sum(redactions.values()),
        "sections_removed": removed,
        "maps_left_out": maps_omitted,
        "agent_figures_left_out": figures_omitted,
        "warnings": warnings,
    }


# -- the batch -------------------------------------------------------------------------------


def find_runs(
    out_dir: Path, requests: list[dict[str, str]]
) -> tuple[list[Run], list[dict[str, Any]]]:
    """Every run the batch directory holds for these requests, and what is missing."""
    runs: list[Run] = []
    missing: list[dict[str, Any]] = []
    for request in requests:
        request_dir = out_dir / safe_name(request["id"])
        if not request_dir.is_dir():
            missing.append({"request_id": request["id"], "reason": "no runs for this request"})
            continue
        for model_dir in sorted(p for p in request_dir.iterdir() if p.is_dir()):
            for rep_dir in sorted(model_dir.iterdir()):
                found = re.fullmatch(r"rep(\d+)", rep_dir.name)
                if found and rep_dir.is_dir():
                    runs.append(Run(request, model_dir.name, int(found.group(1)), rep_dir))
    return runs, missing


def _new_id(taken: set[str]) -> str:
    while True:
        candidate = secrets.token_hex(ID_BYTES)
        if candidate not in taken:
            taken.add(candidate)
            return candidate


def check_paths(out_dir: Path, dest: Path, key: Path) -> None:
    """Refuse before anything is written if the key could reach an expert or be lost."""
    if not out_dir.is_dir():
        raise ValueError(f"{out_dir} is not a directory")
    if key == dest or dest in key.parents:
        raise ValueError(
            f"the key file {key} is inside the packets directory {dest}; experts would receive "
            "it with the packets"
        )
    if key.exists():
        raise ValueError(
            f"{key} already exists; overwriting it would leave the packets it describes "
            "unattributable"
        )
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError(f"{dest} already exists and is not an empty directory")


def build_packets(
    out_dir: Path,
    requests: list[dict[str, str]],
    dest: Path,
    key: Path,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build a packet for every delivered run and write the index and the key file.

    The runs are shuffled before anything is made, so the order of the index, of the folders'
    creation and of their file times says nothing about the model. Nothing is written when no
    run was delivered.
    """
    out_dir, dest, key = Path(out_dir).resolve(), Path(dest).resolve(), Path(key).resolve()
    check_paths(out_dir, dest, key)

    runs, skipped = find_runs(out_dir, requests)
    deliverable: list[Run] = []
    for run in runs:
        reason = undelivered_reason(run.path)
        if reason is None:
            deliverable.append(run)
        else:
            skipped.append({
                "request_id": run.request["id"],
                "model": model_of(run.path, run.model_dir),
                "replicate": run.replicate,
                "run": str(run.path),
                "reason": reason,
            })
    summary: dict[str, Any] = {"built": 0, "skipped": skipped}
    if not deliverable:
        return summary

    random.Random(seed).shuffle(deliverable)
    dest.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    index: list[dict[str, str]] = []
    entries: dict[str, dict[str, Any]] = {}
    for run in deliverable:
        packet_id = _new_id(taken)
        entries[packet_id] = build_packet(run, model_of(run.path, run.model_dir), dest / packet_id)
        index.append({
            "packet_id": packet_id,
            "request_id": run.request["id"],
            "domain": run.request["domain"],
        })

    _write_json(dest / INDEX_NAME, index)
    _write_json(
        key,
        {"seed": seed, "out_dir": str(out_dir), "packets": entries, "skipped": skipped},
    )
    return {**summary, "built": len(index)}


# -- command line ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out_dir", type=Path, metavar="OUT_DIR", help="the batch directory")
    parser.add_argument(
        "--requests", type=Path, required=True, help="JSON list of {id, prompt, domain}"
    )
    parser.add_argument("--dest", type=Path, required=True, help="directory for the packets")
    parser.add_argument(
        "--key", type=Path, required=True,
        help="file for the key from packet id to model and replicate, outside --dest",
    )
    parser.add_argument("--seed", type=int, default=None, help="fixes the shuffle, not the ids")
    args = parser.parse_args(argv)

    try:
        requests = load_requests(args.requests)
        summary = build_packets(args.out_dir, requests, args.dest, args.key, seed=args.seed)
    except (OSError, ValueError) as exc:
        print(f"packets not built: {exc}")
        return 2

    for entry in summary["skipped"]:
        where = entry.get("run") or entry["request_id"]
        print(f"skip {where}: {entry['reason']}")
    if not summary["built"]:
        print("packets not built: no run was delivered")
        return 1
    print(
        f"{summary['built']} packet(s) in {args.dest}, {len(summary['skipped'])} run(s) skipped; "
        f"key in {args.key}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
