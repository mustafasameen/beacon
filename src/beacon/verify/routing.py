"""Which model each verifier role uses, and where its requests go.

The model is ``BEACON_VERIFIER_MODEL`` when set, and otherwise the model the analyst ran with,
as the run's own transcript header records it, so a run is verified by the model that produced
it unless someone chooses otherwise. Only the header's model name is read; the conversation
below it is never opened.

Models are named with their route, ``anthropic:<id>`` or ``gateway:<id>``, and routed by
:mod:`beacon.routing`. A run made by the batch runner records its model that way. A run made by
``beacon run`` records the bare name it sent, and is routed the way that command routed it: to
the gateway when ``BEACON_BASE_URL`` is set, to Anthropic otherwise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from beacon import config
from beacon.routing import ANTHROPIC_API, ROUTE_KINDS, Route, make_client, route_for

__all__ = ["ANTHROPIC_API", "ROLES", "Route", "analyst_model", "make_client", "model_for",
           "route_for"]

ROLES = ("claims", "checker")


def model_for(role: str, run_dir: Path, chosen: str | None = None) -> str:
    """The model for one role, with its route: the one chosen, else the verifier variable, else
    the analyst's."""
    if role not in ROLES:
        raise ValueError(f"unknown verifier role {role!r}; the roles are {', '.join(ROLES)}")
    config.load_env()
    name = (
        chosen
        or os.environ.get("BEACON_VERIFIER_MODEL", "").strip()
        or analyst_model(run_dir)
        or config.model()
    )
    return with_route(name)


def with_route(name: str) -> str:
    """``name`` with its route, adding the one ``beacon run`` would have used when it has none."""
    if name.partition(":")[0] in ROUTE_KINDS:
        return name
    return f"gateway:{name}" if config.base_url() else f"anthropic:{name}"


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
