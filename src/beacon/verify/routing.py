"""Which model each verifier role uses, and where its requests go.

The model is ``BEACON_VERIFIER_MODEL`` when set, and otherwise the model the analyst ran with,
as the run's own transcript header records it, so a run is verified by the model that produced
it unless someone chooses otherwise. Only the header's model name is read; the conversation
below it is never opened.

Routing follows the batch runner's rule. A model whose name starts with ``claude-`` goes to the
Anthropic API directly with ``ANTHROPIC_API_KEY``, never through a base URL set in the
environment; every other model goes to ``BEACON_BASE_URL`` with ``BEACON_API_KEY``. Keys are
read from the environment and are never printed or written.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beacon import config

#: Anthropic's own endpoint, named so a gateway set in the environment is never used for it.
ANTHROPIC_API = "https://api.anthropic.com"

ROLES = ("claims", "checker")


@dataclass(frozen=True)
class Route:
    model: str
    base_url: str
    key_variable: str


def route_for(model: str) -> Route:
    if model.startswith("claude-"):
        return Route(model, ANTHROPIC_API, "ANTHROPIC_API_KEY")
    return Route(model, os.environ.get("BEACON_BASE_URL", "").strip(), "BEACON_API_KEY")


def make_client(route: Route) -> Any:
    import anthropic

    key = os.environ.get(route.key_variable, "").strip()
    return anthropic.Anthropic(api_key=key, base_url=route.base_url)


def model_for(role: str, run_dir: Path, chosen: str | None = None) -> str:
    """The model for one role: the one chosen, else the verifier variable, else the analyst's."""
    if role not in ROLES:
        raise ValueError(f"unknown verifier role {role!r}; the roles are {', '.join(ROLES)}")
    config.load_env()
    return (
        chosen
        or os.environ.get("BEACON_VERIFIER_MODEL", "").strip()
        or analyst_model(run_dir)
        or config.model()
    )


def analyst_model(run_dir: Path) -> str | None:
    """The model named in the first line of the run's transcript, and nothing else from it."""
    path = Path(run_dir) / "transcript.jsonl"
    try:
        with open(path) as handle:
            header = json.loads(handle.readline())
    except (OSError, ValueError):
        return None
    model = header.get("model") if isinstance(header, dict) else None
    return str(model) if model else None
