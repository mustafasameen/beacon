"""Put the repository root on the import path for the test suite.

`tests/test_analyst.py` imports fixtures from `tests.test_agent`, which resolves only when the
root is importable. Until now that happened by accident: pytest infers a rootdir and inserts it,
and the inference changed the moment an unrelated directory appeared at the top level, taking a
cross-test import down with it. Stating it here makes the suite depend on something written down
rather than on what else happens to be lying in the folder.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    """Skip live-network tests unless they are asked for.

    The ``network`` marker was registered in pyproject.toml and nothing ever acted on it, so
    every test carrying it ran against live public endpoints by default -- a clean clone took
    minutes instead of seconds and could fail on someone else's outage rather than on this
    code. The suite already had the intended behaviour elsewhere, spelled as an explicit
    ``skipif`` on the same variable; this makes the marker mean the same thing.
    """
    if os.environ.get("BEACON_RUN_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(
        reason="network test skipped by default; set BEACON_RUN_NETWORK_TESTS=1 to run"
    )
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _neutral_environment(monkeypatch):
    """Run every test against a clean configuration, whatever the developer's .env holds.

    Importing the chat UI pulls in chainlit, which calls ``load_dotenv()`` -- so a local .env
    reaches the test process and the suite starts depending on whose machine it runs on. One
    assertion about the default model passed here and failed on a machine whose .env named a
    gateway's model, which is the kind of failure that wastes an afternoon and teaches nothing.
    Tests that care about these values set them explicitly.
    """
    for name in (
        "BEACON_MODEL",
        "BEACON_API_KEY",
        "BEACON_BASE_URL",
        "BEACON_MAX_CONFIGURATIONS",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
