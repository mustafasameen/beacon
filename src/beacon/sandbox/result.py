"""The record of one sandboxed execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExecutionResult:
    """Everything a caller needs to know about one run of one piece of code.

    ``code`` is included so a single :class:`ExecutionResult` is a self-contained run
    record: a manifest entry or a log line built from this object does not need to reach
    back into the caller's state to know what was actually executed, which matters most
    exactly when things went wrong and the caller wants to know what was tried.

    ``artifacts`` lists files that were newly present in the sandbox's working directory
    after the run and were not there before it, as absolute paths. A file the code
    overwrote rather than created is not distinguished from one that was already there;
    this dataclass does not attempt content-level change detection.
    """

    ok: bool
    stdout: str
    stderr: str
    returncode: int
    seconds: float
    timed_out: bool
    artifacts: list[Path] = field(default_factory=list)
    code: str = ""
