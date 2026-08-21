"""A code-execution sandbox for LLM-generated geospatial analysis code.

Runs untrusted-in-the-sense-of-unreviewed Python source in a fresh, resource-limited
subprocess per call. See ``core.py`` for the full threat model, ``limits.py`` for exactly
which resource limits macOS honours, ``network.py`` for what the network guard does and
does not stop, and ``policy.py`` for what the import allowlist does and does not stop.
None of those documents should be summarised more optimistically than they read.
"""

from __future__ import annotations

from beacon.sandbox.core import MAX_REPAIR_ATTEMPTS, ExecutionSandbox, run_with_repair
from beacon.sandbox.policy import ALLOWED_IMPORTS, BLOCKED_IMPORTS
from beacon.sandbox.result import ExecutionResult

__all__ = [
    "ALLOWED_IMPORTS",
    "BLOCKED_IMPORTS",
    "MAX_REPAIR_ATTEMPTS",
    "ExecutionResult",
    "ExecutionSandbox",
    "run_with_repair",
]
