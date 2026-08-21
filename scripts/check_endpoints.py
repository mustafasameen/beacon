#!/usr/bin/env python3
"""Probe every source beacon.sources has registered and report whether it is live.

Probes through the real fetch path, not a separate implementation of it: for each
registered source this builds one shared :class:`~beacon.manifest.Manifest`, constructs the
source, and calls :meth:`~beacon.sources.base.Source.fetch` with the class's own declared
:attr:`~beacon.sources.base.Source.probe_params`. Body validation, retry with backoff, cache
fallback and manifest recording all happen inside ``fetch()`` itself, exactly as they do when
the pipeline runs; this script does not re-check status codes or body shape on its own,
because a checker with its own separate liveness logic tests something other than what
actually runs.

Runs to completion even when individual sources fail or time out. A source that raises while
being constructed (``census_acs`` without ``CENSUS_API_KEY`` is the expected case) never
reaches ``fetch()``, so that failure is recorded onto the manifest in the same shape a fetch
failure would be, rather than stopping the run.

Usage:
    python3 scripts/check_endpoints.py [--json PATH] [--timeout SECONDS]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

# Make `beacon` importable when this script is run directly, without requiring the
# caller to have set PYTHONPATH or installed the package first.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from beacon.manifest import Fetch, Manifest  # noqa: E402


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """Print a plain fixed-width table. No colour, no box drawing, safe to pipe."""
    widths = [len(str(h)) for h in headers]
    str_rows = [[str(cell) for cell in row] for row in rows]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths))

    print(fmt(list(headers)))
    print("  ".join("-" * w for w in widths))
    for row in str_rows:
        print(fmt(row))


def _truncate(text: str, limit: int = 68) -> str:
    """Keep the table readable in a terminal.

    An error body can run to several hundred characters, which widens the column past any
    sane terminal and makes every other row unreadable. The full text is preserved in the
    JSON written by --json, so nothing is lost by shortening it here.
    """
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "\u2026"


def _detail(fetch: Fetch) -> str:
    """One line summarising a ``Fetch``: what a person needs to judge liveness at a glance."""
    if fetch.ok:
        bits = [f"{fetch.n_records} record(s)" if fetch.n_records is not None else "ok"]
        if fetch.from_cache:
            bits.append("served from cache")
        if fetch.attempts > 1:
            bits.append(f"{fetch.attempts} attempts")
        return "; ".join(bits)
    return fetch.error or "failed"


from beacon.probe import probe_all  # single implementation, shared with the cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe every registered beacon source for liveness and write a JSON report."
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the JSON report to this path",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        metavar="N",
        help="per-source request timeout in seconds (default: 10.0)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        import beacon.sources  # noqa: F401 -- side effect: registers every source on import
    except Exception as exc:  # noqa: BLE001 -- report, never a raw traceback
        print(f"beacon.sources is not available: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    manifest = Manifest(prompt="scripts/check_endpoints.py")
    probe_all(manifest, timeout=args.timeout)

    if not manifest.fetches:
        print("no sources registered", file=sys.stderr)
        return 0

    rows = [
        [f.source, "yes" if f.ok else "no", _truncate(_detail(f)), f"{f.seconds:.2f}"]
        for f in manifest.fetches
    ]
    _print_table(["name", "live", "detail", "seconds"], rows)

    n_live = sum(1 for f in manifest.fetches if f.ok)
    print()
    print(f"{n_live}/{len(manifest.fetches)} live", file=sys.stderr)

    if args.json_path is not None:
        report = [
            {
                "name": f.source,
                "live": f.ok,
                "detail": _detail(f),
                "seconds": f.seconds,
                "url": f.url,
                "http_status": f.http_status,
                "n_records": f.n_records,
                "from_cache": f.from_cache,
                "attempts": f.attempts,
                "optional": f.optional,
            }
            for f in manifest.fetches
        ]
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(report, indent=2))
        print(f"wrote {len(report)} result(s) to {args.json_path}", file=sys.stderr)

    return 0 if n_live == len(manifest.fetches) else 1


if __name__ == "__main__":
    sys.exit(main())
