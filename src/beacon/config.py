"""Where the model, the key and the endpoint come from, in one place.

Three settings decide who answers: which model, which credential, and which endpoint. Before
this module they were resolved in four places with two different defaults -- ``beacon run``
used one model and the chat UI another, and only the UI honoured ``BEACON_MODEL`` at all, so
setting it did nothing for half the system.

Each setting reads a ``BEACON_`` variable first and falls back to the Anthropic SDK's own name.
Both work, deliberately: the SDK names are what an existing environment already has set, and the
``BEACON_`` names let someone point this system somewhere else without disturbing whatever else
on their machine reads ``ANTHROPIC_API_KEY``.

Nothing here validates the values. A wrong key or an unreachable endpoint is the endpoint's
error to report, and it says more than a guess made locally would.
"""

from __future__ import annotations

import os

#: Used when nothing names a model. This was the CLI's default; the chat UI had drifted to a
#: smaller one, and unifying on that would have quietly downgraded every run. The work here is
#: multi-step -- read a handbook, write code, read a traceback, fix it -- which is where the
#: gap between tiers shows. Undated on purpose: an undated alias keeps working as the model
#: behind it is updated, and a dated one silently pins a run to an older release.
DEFAULT_MODEL = "claude-opus-5"


def _first(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def model() -> str:
    """The model to run. ``BEACON_MODEL``, else the default.

    A gateway usually publishes its own names for models rather than the vendor's, so this is
    free text and is never rewritten. Whatever is set here is what gets sent.
    """
    return _first("BEACON_MODEL") or DEFAULT_MODEL


def api_key() -> str | None:
    """The credential. ``BEACON_API_KEY``, else ``ANTHROPIC_API_KEY``, else nothing."""
    return _first("BEACON_API_KEY", "ANTHROPIC_API_KEY")


def base_url() -> str | None:
    """The endpoint, when it is not Anthropic's own.

    ``BEACON_BASE_URL``, else ``ANTHROPIC_BASE_URL``. Anything serving the Anthropic Messages
    API works -- a proxy, a university or company gateway, a local server -- because that is
    the API this system speaks, whoever made the model behind it.
    """
    return _first("BEACON_BASE_URL", "ANTHROPIC_BASE_URL")


def missing_key_hint() -> str:
    """What to tell someone whose run cannot start, naming both spellings."""
    return (
        "No API key is set. Put BEACON_API_KEY (or ANTHROPIC_API_KEY) in your .env, and "
        "BEACON_BASE_URL plus BEACON_MODEL as well if you are going through a gateway. "
        "See .env.example for both setups."
    )
