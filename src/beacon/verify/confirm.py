"""A contradiction is a finding only once deterministic code has reproduced it.

The checker's ``contradicted`` verdict names the probe it relied on and quotes its evidence.
Here that probe is run again, by this code and not by a model, on a fresh copy of the run built
from the allow-list. The verdict is confirmed when the probe runs, every quote is found again (in
the probe's new output, or on the file line it cites), and at least one quote comes from the
probe's output, so the contradiction rests on something the probe computed. Anything less and the
verdict is kept in the record but is not a finding.

An audit finding needs none of this: the audit is deterministic code already.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from beacon.sandbox import ExecutionSandbox
from beacon.verify.checker import PROBE_TIMEOUT, Check
from beacon.verify.run_copy import copy_run


@dataclass
class Confirmation:
    confirmed: bool
    reason: str
    stdout: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def confirm(check: Check, run_dir: Path, *, timeout: float = PROBE_TIMEOUT) -> Confirmation:
    if check.verdict != "contradicted":
        return Confirmation(False, "only a contradiction needs confirming")
    if not check.probe_code:
        return Confirmation(False, "the verdict names no probe, so there is nothing to re-run")
    quotes = [e for e in check.evidence if str(e.get("quote") or "").strip()]
    if not quotes:
        return Confirmation(False, "the verdict quotes no evidence")

    with tempfile.TemporaryDirectory(prefix="beacon-confirm-") as scratch:
        fresh = copy_run(Path(run_dir), Path(scratch) / "run")
        with ExecutionSandbox(timeout=timeout, workdir=fresh) as sandbox:
            result = sandbox.run(check.probe_code)
        stdout = result.stdout
        if not result.ok:
            return Confirmation(False, "the probe did not run on a fresh copy", stdout[-2000:])
        from_probe = 0
        for item in quotes:
            quote = _squash(item["quote"])
            if quote in _squash(stdout):
                from_probe += 1
            elif not _on_line(fresh, item.get("file"), item.get("line"), quote):
                return Confirmation(
                    False, f"{item['quote']!r} was not reproduced on a fresh copy", stdout[-2000:]
                )
    if from_probe == 0:
        return Confirmation(
            False, "none of the quoted evidence came from the probe's output", stdout[-2000:]
        )
    return Confirmation(True, "the probe reproduced the quoted evidence", stdout[-2000:])


def _on_line(root: Path, file: Any, line: Any, quote: str) -> bool:
    if not isinstance(file, str) or file == "probe" or not isinstance(line, int):
        return False
    path = (root / file).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        return False
    lines = path.read_text(errors="replace").splitlines()
    return 1 <= line <= len(lines) and quote in _squash(lines[line - 1])


def _squash(text: Any) -> str:
    return " ".join(str(text).split())
