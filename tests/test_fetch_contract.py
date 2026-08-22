"""Every caller of ``Source.fetch`` must handle the failure it can return.

``fetch`` returns ``Payload | None`` -- ``None`` when acquisition failed after its retries. That
signature makes correctness a matter of every caller remembering to check, and a caller that
forgets does not crash at the call: it carries a ``None`` forward and fails somewhere else, on a
line that has nothing to do with the source that was down.

Changing the contract to raise would be the stronger fix and is a pass across thirteen sources
and every stage that consumes them. Until then the invariant is enforced here rather than
remembered, which is the same reason the other standing audits in this suite exist.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

#: A call whose result is deliberately discarded because the manifest is the record being made.
#: Listed explicitly: an exemption that has to be written down is one somebody has thought about.
DISCARDS_RESULT_ON_PURPOSE = {
    # Probes every source for liveness. The Fetch record on the manifest IS the result,
    # and one unusable source must not stop the rest of the check.
    ("probe.py", "probe_all"),
}

GUARDS = ("_require_payload", "is None", "is not None")


def _functions_with_fetch_calls():
    """Yield (path, function name, source text) for every function that calls fetch."""
    for path in sorted(pathlib.Path("src/beacon").rglob("*.py")):
        text = path.read_text()
        if ".fetch(" not in text and ".fetch_all(" not in text:
            continue
        tree = ast.parse(text)
        lines = text.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
            calls = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in ("fetch", "fetch_all")
                for sub in ast.walk(node)
            )
            if calls:
                yield path, node.name, body


def test_the_audit_finds_the_call_sites_it_is_meant_to_check():
    """Check the checker: an audit that silently matches nothing always passes."""
    found = list(_functions_with_fetch_calls())

    assert len(found) >= 2, f"expected the real call sites, found {len(found)}"
    assert any("toolbelt" in str(p) for p, _, _ in found), (
        "the agent's own fetch path must be among the audited call sites"
    )


@pytest.mark.parametrize(
    ("path", "function", "body"),
    [(p, n, b) for p, n, b in _functions_with_fetch_calls()],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_every_fetch_result_is_checked_before_it_is_used(path, function, body):
    if (path.name, function) in DISCARDS_RESULT_ON_PURPOSE:
        pytest.skip("discards the payload deliberately; the manifest record is the result")
    if "def fetch" in body.split("\n")[0]:
        pytest.skip("the definition itself, not a caller")

    assert any(guard in body for guard in GUARDS), (
        f"{path}:{function} calls fetch and never checks whether it came back. "
        "A None carried forward fails on a line that has nothing to do with the source "
        "that was down."
    )
