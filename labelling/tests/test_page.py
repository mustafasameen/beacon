"""The labelling page's source: how it reaches storage, what it loads, and how it is themed.

The headless flow lives in mock_flow.cjs and runs from test_mock_flow below when Node and
Playwright are installed; it is skipped otherwise, and these checks of the source still run.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LABELLING = HERE.parent
PAGE = (LABELLING / "index.html").read_text(encoding="utf-8")
SCRIPT = PAGE[PAGE.index("<script>\n(function"):]


def _builder():
    spec = importlib.util.spec_from_file_location("build_mock", LABELLING / "build_mock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_storage_is_reached_only_through_claude_use():
    assert 'claude.use("db")' in SCRIPT and 'claude.use("user")' in SCRIPT
    assert not re.search(r"claude\.(db|user|room|artifact)\b", SCRIPT)
    assert "localStorage" not in SCRIPT and "sessionStorage" not in SCRIPT


def test_the_page_writes_only_under_the_viewers_own_labels():
    writes = re.findall(r"\.doc\(`([^`]+)`\)\.set\(|\.doc\(([^)]+)\)\.set\(", SCRIPT)
    targets = [a or b for a, b in writes]
    assert targets, "the page writes its labels"
    for target in targets:
        assert target.startswith(("labels/${page.uid}", "this.path", "${this.path}/")), target
    assert "this.path = `labels/${page.uid}/packets/${pid}`" in SCRIPT
    assert "${this.path}/history/${at}" in SCRIPT


def test_stage_two_is_read_in_one_place_only_after_the_lock():
    reads = [m.start() for m in re.finditer(r"/stages/stage2", SCRIPT)]
    assert len(reads) == 1
    guard = SCRIPT.rindex("if (!this.label.stage1.locked_at) return;", 0, reads[0])
    assert SCRIPT.rindex("async openStage2()", 0, reads[0]) < guard


def test_markup_enters_the_page_only_through_the_sanitiser():
    assignments = [m.start() for m in re.finditer(r"\.innerHTML\s*=", SCRIPT)]
    assert len(assignments) == 1
    line = SCRIPT[assignments[0]:SCRIPT.index("\n", assignments[0])]
    assert "purify.sanitize(" in line
    assert "insertAdjacentHTML" not in SCRIPT and "outerHTML" not in SCRIPT
    assert "document.write" not in SCRIPT


def test_no_browser_dialog_is_used():
    for call in ("alert(", "confirm(", "prompt("):
        assert not re.search(rf"(?<![\w.]){re.escape(call)}", SCRIPT), call


def test_libraries_come_from_cdnjs_at_exact_versions():
    sources = re.findall(r'<script src="([^"]+)"', PAGE)
    assert sources == [
        "https://cdnjs.cloudflare.com/ajax/libs/marked/4.3.0/marked.min.js",
        "https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.0.6/purify.min.js",
    ]
    assert "<link" not in PAGE, "no external stylesheet"


def test_the_page_is_content_for_the_publish_skeleton():
    assert PAGE.startswith("<title>Packet Labelling</title>")
    for tag in ("<!doctype", "<html", "<head", "<body"):
        assert tag not in PAGE.lower()
    assert '<meta name="claude:viewport-fit-sides" content="cover">' in PAGE
    assert "padding-left: max(16px, env(safe-area-inset-left, 0px));" in PAGE
    assert "padding-right: max(16px, env(safe-area-inset-right, 0px));" in PAGE


def test_the_palette_is_tokens_with_both_themes():
    root = PAGE[PAGE.index(":root {"):PAGE.index("}", PAGE.index(":root {"))]
    for colour in ("#FAF9F7", "#17181C", "#5F6474", "#7A1120", "#D8DBE3"):
        assert colour in root, colour
    assert '@media (prefers-color-scheme: dark) {\n    :root:not([data-theme="light"])' in PAGE
    assert ':root[data-theme="dark"]' in PAGE
    assert "background: var(--paper);" in PAGE
    assert "box-shadow" not in PAGE


def test_mock_html_is_built_from_the_current_page():
    built = _builder().build()
    assert (LABELLING / "mock.html").read_text(encoding="utf-8") == built, (
        "mock.html is out of date: run python labelling/build_mock.py"
    )
    assert PAGE in built


def _playwright_node() -> tuple[str, dict[str, str]] | None:
    node = shutil.which("node")
    npm = shutil.which("npm")
    if not node or not npm:
        return None
    root = subprocess.run([npm, "root", "-g"], capture_output=True, text=True,
                          check=False).stdout.strip()
    if not root or not (Path(root) / "playwright").exists():
        return None
    env = {**os.environ, "NODE_PATH": root}
    return node, env


def test_mock_flow_in_a_headless_browser():
    found = _playwright_node()
    if found is None:
        pytest.skip("Node with Playwright is not installed here")
    node, env = found
    result = subprocess.run([node, str(HERE / "mock_flow.cjs")], capture_output=True,
                            text=True, env=env, timeout=900, check=False)
    sys.stdout.write(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
