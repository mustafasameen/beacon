"""The agent that plans and runs the analysis, and the tools it is given.

:class:`~beacon.agent.runtime.AgentRuntime` drives one bounded tool-use loop; the analysis it
runs inside that loop is composed by the model rather than laid out in advance. See ``runtime.py``
for why the tool surface is kept small and the step count bounded, and ``tools.py`` for the
surface itself. What the agent decides is recorded on the manifest by the tools, so the run can
afterwards be replayed under the alternatives it did not take.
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
