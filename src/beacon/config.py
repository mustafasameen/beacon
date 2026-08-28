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
from pathlib import Path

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
    load_env()
    return _first("BEACON_MODEL") or DEFAULT_MODEL


#: ``.env`` is what the README tells a reader to create, so it has to be read here. Without this
#: the file is written, ignored, and the run reports a missing credential while the credential
#: sits on disk beside the code. Values already exported win, because an operator who set one
#: deliberately in their shell should not be silently overridden by a file.
_LOADED = False


def load_env() -> None:
    """Read ``.env`` from the working directory or any parent, once per process.

    Called at every entry point rather than only from the model accessors below. Those cover the
    credential and the model name, which is what the 23 Aug fix was about; but the file holds
    other things -- ``CENSUS_API_KEY`` among them -- and a command that needs no model never
    called an accessor, so it never read the file. ``beacon check`` then reported a source dead
    while its key sat on disk beside the code, which is the same defect one level out.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True

    for directory in (Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[2]):
        candidate = directory / ".env"
        if not candidate.is_file():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name, value = name.strip(), value.strip().strip('"').strip("'")
            if name and name not in os.environ:
                os.environ[name] = value
        return


def api_key() -> str | None:
    """The credential. ``BEACON_API_KEY``, else ``ANTHROPIC_API_KEY``, else nothing."""
    load_env()
    return _first("BEACON_API_KEY", "ANTHROPIC_API_KEY")


def base_url() -> str | None:
    """The endpoint, when it is not Anthropic's own.

    ``BEACON_BASE_URL``, else ``ANTHROPIC_BASE_URL``. Anything serving the Anthropic Messages
    API works -- a proxy, a university or company gateway, a local server -- because that is
    the API this system speaks, whoever made the model behind it.
    """
    load_env()
    return _first("BEACON_BASE_URL", "ANTHROPIC_BASE_URL")


#: Kept beside the code rather than in a temporary directory, because the point of the cache is
#: to survive between runs, and a fetch that cost four minutes is worth keeping across a reboot.
DEFAULT_CACHE_DIR = "cache"

#: How old a cached payload may be and still be served instead of re-fetching. A day, because
#: every source here publishes on an annual or slower cycle -- tract boundaries, the NRI, the
#: SVI -- so a payload from this morning and one fetched now are the same payload. The active
#: hazard feeds (storms, fire perimeters) are the exception and a run that needs them live
#: should set this to 0, which restores the cache to what it was before: a fallback used only
#: when the live service has already failed.
DEFAULT_CACHE_MAX_AGE = 86400.0


def cache_dir() -> Path | None:
    """Where fetched payloads are kept between runs, or ``None`` to keep none.

    ``BEACON_CACHE_DIR`` names a directory; ``off`` disables the cache entirely. The default
    sits at the repository root so it is the same directory whichever subdirectory a command
    was started from -- a cache keyed on the working directory is a cache that misses every
    time someone runs from somewhere else.
    """
    load_env()
    raw = os.environ.get("BEACON_CACHE_DIR", "").strip()
    if raw.lower() in {"off", "none", "no", "0"}:
        return None
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[2] / DEFAULT_CACHE_DIR


def cache_max_age() -> float:
    """Seconds a cached payload stays fresh enough to serve. ``BEACON_CACHE_TTL``, else a day.

    Zero means never serve from cache ahead of the network, which is the right setting for a
    measurement run: the paper reports how often these services fail, and a run that answered
    from disk did not measure that.
    """
    load_env()
    raw = os.environ.get("BEACON_CACHE_TTL", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            return DEFAULT_CACHE_MAX_AGE
    return DEFAULT_CACHE_MAX_AGE


def missing_key_hint() -> str:
    """What to tell someone whose run cannot start, naming both spellings."""
    return (
        "No API key is set. Put BEACON_API_KEY (or ANTHROPIC_API_KEY) in your .env, and "
        "BEACON_BASE_URL plus BEACON_MODEL as well if you are going through a gateway. "
        "See .env.example for both setups."
    )
