"""The bounded LLM decision points inside beacon's otherwise-deterministic pipeline.

:class:`~beacon.agent.runtime.AgentRuntime` is constructed fresh, with a small tool surface,
at each point a stage needs a model decision; the stages themselves stay deterministic
around it. See ``runtime.py`` for why the loop is kept short and bounded, and ``tools.py``
for the tool surface it dispatches to.
"""

from __future__ import annotations

from beacon.agent.runtime import AgentResult, AgentRuntime, AgentRuntimeError, ToolCallRecord
from beacon.agent.tools import ToolError, ToolSpec

__all__ = [
    "AgentResult",
    "AgentRuntime",
    "AgentRuntimeError",
    "ToolCallRecord",
    "ToolError",
    "ToolSpec",
]
