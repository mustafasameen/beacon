"""Put the repository root on the import path for the test suite.

`tests/test_analyst.py` imports fixtures from `tests.test_agent`, which resolves only when the
root is importable. Until now that happened by accident: pytest infers a rootdir and inserts it,
and the inference changed the moment an unrelated directory appeared at the top level, taking a
cross-test import down with it. Stating it here makes the suite depend on something written down
rather than on what else happens to be lying in the folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
