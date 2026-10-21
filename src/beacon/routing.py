"""Where a model's requests go, the client that sends them, and keeping keys out of records.

A model is named with its route. ``anthropic:<id>`` is called on the Anthropic API directly with
``ANTHROPIC_API_KEY``; ``gateway:<id>`` goes to ``BEACON_BASE_URL`` with ``BEACON_API_KEY``. The
route is never inferred from the name, because gateways publish names of their own that look
like Anthropic's.

A client is built with its key, its endpoint and an empty auth token given explicitly, and with
every ``ANTHROPIC_*`` variable out of its sight while it reads its settings, so nothing in the
environment can redirect it or add a credential to it. Keys are read from the environment and
are never printed or written; :func:`redact` takes anything key-shaped out of text that is.
"""

from __future__ import annotations

import contextlib
import os
import re
from dataclasses import dataclass
from typing import Any, Iterator

#: Anthropic's own endpoint, given explicitly so nothing in the environment can replace it.
ANTHROPIC_API = "https://api.anthropic.com"

ROUTE_KINDS = ("anthropic", "gateway")


@dataclass(frozen=True)
class Route:
    """Where one model's requests go, and which environment variable holds the key."""

    #: The model as given, with its route: ``anthropic:<id>`` or ``gateway:<id>``.
    spec: str
    kind: str
    #: The id sent to the endpoint.
    model: str
    base_url: str
    key_variable: str
    #: The variable the base URL came from, or ``None`` for Anthropic's own endpoint.
    base_url_variable: str | None


def route_for(spec: str) -> Route:
    kind, separator, model = str(spec).partition(":")
    if not separator or kind not in ROUTE_KINDS or not model.strip():
        raise ValueError(
            f"{spec!r} does not name a route: write 'anthropic:<id>' for the Anthropic API or "
            "'gateway:<id>' for BEACON_BASE_URL. Gateways publish names that look like "
            "Anthropic's, so the route is never guessed from the name."
        )
    model = model.strip()
    if kind == "anthropic":
        return Route(spec, kind, model, ANTHROPIC_API, "ANTHROPIC_API_KEY", None)
    base_url = os.environ.get("BEACON_BASE_URL", "").strip()
    return Route(spec, kind, model, base_url, "BEACON_API_KEY", "BEACON_BASE_URL")


def missing_settings(specs: list[str]) -> list[str]:
    """The environment variables these models need and do not have. Names only, never values."""
    missing: set[str] = set()
    for spec in specs:
        route = route_for(spec)
        if not os.environ.get(route.key_variable, "").strip():
            missing.add(route.key_variable)
        if route.base_url_variable and not route.base_url:
            missing.add(route.base_url_variable)
    return sorted(missing)


@contextlib.contextmanager
def _without_anthropic_environment() -> Iterator[None]:
    """Hide every ``ANTHROPIC_*`` variable while a client is built, then put them back.

    The SDK reads a base URL and an auth token from the environment whenever they are not given,
    and an explicit ``None`` counts as not given. So passing them is not enough: the variables
    have to be out of sight while the client reads its settings.
    """
    names = [name for name in os.environ if name.startswith("ANTHROPIC_")]
    saved = {name: os.environ.pop(name) for name in names}
    try:
        yield
    finally:
        os.environ.update(saved)


def make_client(route: Route) -> Any:
    """A client for this route: its key, its endpoint and no auth token, all given explicitly."""
    import anthropic

    key = os.environ.get(route.key_variable, "").strip()
    with _without_anthropic_environment():
        return anthropic.Anthropic(api_key=key, base_url=route.base_url, auth_token=None)


def child_environment(route: Route) -> dict[str, str]:
    """The environment a process for this route starts with: no ``ANTHROPIC_*`` it does not need."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    if route.kind == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    return env


#: Text shaped like a credential, whatever variable it came from.
_KEY_SHAPES = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)\b(api[_-]?key|x-api-key|auth[_-]?token|access[_-]?token|token|secret|password)"
        r"(\s*[:=]\s*)(['\"]?)[^\s'\",;&]{6,}"
    ),
    re.compile(r"\b[A-Za-z0-9_-]{40,}\b"),
)

#: Environment variables whose values are redacted wherever they appear.
_SECRET_NAMES = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)


def redact(text: Any) -> Any:
    """``text`` with anything key-shaped, and any secret from the environment, replaced."""
    if not isinstance(text, str) or not text:
        return text
    out = text
    for name, value in os.environ.items():
        if value and len(value) >= 8 and _SECRET_NAMES.search(name):
            out = out.replace(value, "[redacted]")
    out = _KEY_SHAPES[0].sub("[redacted]", out)
    out = _KEY_SHAPES[1].sub("Bearer [redacted]", out)
    out = _KEY_SHAPES[2].sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[redacted]", out)
    return _KEY_SHAPES[3].sub("[redacted]", out)
