"""Tests for beacon.sandbox.

Run with `PYTHONPATH=src python3 -m pytest tests/test_sandbox.py -q` from the repo root.
Plain pytest, no real network access required anywhere here: the import-policy tests for
``socket`` check whether the name is importable, not whether a connection succeeds.

Timeout-based tests use a one-to-two-second timeout, per the instruction that the suite
should stay fast; the process-cleanliness tests add only a small, fixed grace period on
top of that for teardown to finish, not additional waiting on the sandboxed process itself.
"""

from __future__ import annotations

import subprocess
import time

import pytest

from beacon.manifest import Manifest
from beacon.sandbox import ExecutionResult, ExecutionSandbox, run_with_repair
from beacon.sandbox.core import _BOOTSTRAP_SCRIPT
from beacon.sandbox.policy import BLOCKED_IMPORTS, check_import

# -- basic execution ------------------------------------------------------------------


def test_hello_world_runs_and_captures_stdout():
    with ExecutionSandbox(timeout=10) as sandbox:
        result = sandbox.run("print('hello world')")
    assert isinstance(result, ExecutionResult)
    assert result.ok is True
    assert result.stdout == "hello world\n"
    assert result.returncode == 0
    assert result.timed_out is False
    assert result.code == "print('hello world')"


def test_syntax_error_is_a_clean_failure_not_a_parent_exception():
    # If the parent tried to compile submitted code itself, this would raise SyntaxError
    # out of sandbox.run() and this test would error rather than exercise any assertion.
    with ExecutionSandbox(timeout=10) as sandbox:
        result = sandbox.run("def broken(:\n    pass\n")
    assert result.ok is False
    assert result.returncode != 0
    assert result.timed_out is False
    assert "SyntaxError" in result.stderr


def test_unhandled_exception_is_a_clean_failure():
    with ExecutionSandbox(timeout=10) as sandbox:
        result = sandbox.run("raise ValueError('boom')")
    assert result.ok is False
    assert "ValueError: boom" in result.stderr


# -- timeouts (kept to one to two seconds) ---------------------------------------------


def test_infinite_loop_is_killed_at_wall_clock_timeout():
    with ExecutionSandbox(timeout=1.0) as sandbox:
        start = time.monotonic()
        result = sandbox.run("while True:\n    pass\n")
        elapsed = time.monotonic() - start
    assert result.timed_out is True
    assert result.ok is False
    assert elapsed < 5.0  # well above the 1s timeout, well below "the suite hung"


def test_memory_hog_is_killed_not_the_test_process():
    # RLIMIT_AS does not stop this on macOS (see limits.py); the wall-clock timeout is
    # the mechanism that actually bounds it there. The property under test is that this
    # test process is still here to make the assertion below, whichever mechanism fired.
    with ExecutionSandbox(timeout=1.5, max_memory_mb=256) as sandbox:
        result = sandbox.run(
            "data = []\n"
            "while True:\n"
            "    data.append(bytearray(50 * 1024 * 1024))\n"
        )
    assert result.ok is False
    assert result.returncode != 0


def test_timeout_kill_leaves_no_lingering_process():
    with ExecutionSandbox(timeout=1.0) as sandbox:
        result = sandbox.run("import time\ntime.sleep(30)\n")
    assert result.timed_out is True

    # Poll to a deadline rather than sleeping a fixed grace period and asserting once. The
    # property under test is that no sandbox process survives the kill, not that the operating
    # system reaps it within any particular number of milliseconds. A single fixed sleep makes
    # this fail under load, which is exactly when the suite is most likely to be running, and a
    # test that fails for reasons unrelated to its subject teaches everyone to rerun it.
    deadline = time.monotonic() + 10.0
    lingering = "unchecked"
    while time.monotonic() < deadline:
        check = subprocess.run(
            ["pgrep", "-f", str(_BOOTSTRAP_SCRIPT)], capture_output=True, text=True
        )
        lingering = check.stdout.strip()
        if not lingering:
            break
        time.sleep(0.1)
    assert lingering == "", f"lingering sandbox process(es) after 10s: {lingering!r}"


# -- output truncation ------------------------------------------------------------------


def test_output_over_cap_is_truncated_with_head_and_tail():
    with ExecutionSandbox(timeout=10, max_output_bytes=1000) as sandbox:
        result = sandbox.run(
            "print('HEAD_MARKER', end='')\n"
            "print('x' * 5000, end='')\n"
            "print('TAIL_MARKER', end='')\n"
        )
    assert result.ok is True
    assert result.stdout.startswith("HEAD_MARKER")
    assert result.stdout.endswith("TAIL_MARKER")
    assert "truncated" in result.stdout
    assert len(result.stdout) < 5000


def test_output_under_cap_is_returned_exactly():
    with ExecutionSandbox(timeout=10, max_output_bytes=1_000_000) as sandbox:
        result = sandbox.run("print('short output')")
    assert result.stdout == "short output\n"
    assert "truncated" not in result.stdout


# -- artifacts and working-directory lifecycle -------------------------------------------


def test_file_written_by_code_appears_in_artifacts():
    with ExecutionSandbox(timeout=10) as sandbox:
        result = sandbox.run(
            "from pathlib import Path\nPath('output.txt').write_text('data')\n"
        )
        assert result.ok is True
        assert len(result.artifacts) == 1
        assert result.artifacts[0].name == "output.txt"
        assert result.artifacts[0].read_text() == "data"


def test_working_directory_is_removed_on_exit():
    with ExecutionSandbox(timeout=10) as sandbox:
        workdir = sandbox.workdir
        assert workdir.exists()
    assert not workdir.exists()


def test_run_outside_context_manager_raises():
    sandbox = ExecutionSandbox(timeout=10)
    with pytest.raises(RuntimeError):
        sandbox.run("print('nope')")


# -- import policy ------------------------------------------------------------------------


def test_check_import_allows_a_listed_module():
    check_import("json")  # must not raise


def test_check_import_rejects_module_not_on_allowlist():
    with pytest.raises(ImportError):
        check_import("some_totally_unlisted_module")


@pytest.mark.parametrize("module", sorted(BLOCKED_IMPORTS))
def test_check_import_rejects_each_default_blocked_module(module):
    with pytest.raises(ImportError):
        check_import(module)


def test_blocked_import_fails_inside_the_sandbox():
    with ExecutionSandbox(timeout=10) as sandbox:
        result = sandbox.run("import subprocess\nprint('should not print')\n")
    assert result.ok is False
    assert "subprocess" in result.stderr
    assert "should not print" not in result.stdout


def test_allowed_stdlib_import_succeeds():
    with ExecutionSandbox(timeout=10) as sandbox:
        result = sandbox.run(
            "import json, math, statistics\n"
            "print(json.dumps({'pi': round(math.pi, 2)}))\n"
        )
    assert result.ok is True
    assert "3.14" in result.stdout


def test_allowed_geospatial_import_succeeds():
    with ExecutionSandbox(timeout=20) as sandbox:
        result = sandbox.run(
            "import geopandas as gpd\n"
            "from shapely.geometry import Point\n"
            "gdf = gpd.GeoDataFrame({'a': [1]}, geometry=[Point(0, 0)], crs='EPSG:4326')\n"
            "print(len(gdf))\n"
        )
    assert result.ok is True, result.stderr
    assert result.stdout.strip() == "1"


def test_allow_network_lifts_the_socket_import_block():
    with ExecutionSandbox(timeout=10, allow_network=False) as sandbox:
        blocked = sandbox.run("import socket\n")
    assert blocked.ok is False

    with ExecutionSandbox(timeout=10, allow_network=True) as sandbox:
        allowed = sandbox.run("import socket\nprint('ok')\n")
    assert allowed.ok is True

    # allow_network is specifically about network, not about process/filesystem escape:
    # subprocess stays blocked either way.
    with ExecutionSandbox(timeout=10, allow_network=True) as sandbox:
        still_blocked = sandbox.run("import subprocess\n")
    assert still_blocked.ok is False


# -- run_with_repair ------------------------------------------------------------------------


def test_run_with_repair_stops_at_max_attempts():
    repair_calls = []

    def never_fixes(code: str, result: ExecutionResult) -> str:
        repair_calls.append(code)
        return code  # keeps returning the same broken code

    with ExecutionSandbox(timeout=10) as sandbox:
        result = run_with_repair(
            sandbox, "raise ValueError('always broken')", never_fixes, max_attempts=3
        )
    assert result.ok is False
    # repair is called after attempts 1 and 2, but not after the 3rd and last attempt
    assert len(repair_calls) == 2


def test_run_with_repair_succeeds_partway_through():
    repair_calls = []

    def fix(code: str, result: ExecutionResult) -> str:
        repair_calls.append(code)
        return "print('fixed')"

    with ExecutionSandbox(timeout=10) as sandbox:
        result = run_with_repair(
            sandbox, "raise ValueError('broken')", fix, max_attempts=5
        )
    assert result.ok is True
    assert result.stdout.strip() == "fixed"
    assert len(repair_calls) == 1  # fixed after the first failure; no need to keep trying


def test_run_with_repair_records_every_attempt_on_manifest():
    manifest = Manifest(prompt="test run_with_repair")

    def fix(code: str, result: ExecutionResult) -> str:
        return "print('ok')"

    with ExecutionSandbox(timeout=10) as sandbox:
        run_with_repair(
            sandbox, "raise ValueError()", fix, max_attempts=2, manifest=manifest
        )
    assert len(manifest.notes) == 2
    assert "attempt 1/2" in manifest.notes[0]
    assert "attempt 2/2" in manifest.notes[1]


def test_run_with_repair_rejects_out_of_range_max_attempts():
    with ExecutionSandbox(timeout=10) as sandbox:
        with pytest.raises(ValueError):
            run_with_repair(sandbox, "print(1)", lambda c, r: c, max_attempts=11)
        with pytest.raises(ValueError):
            run_with_repair(sandbox, "print(1)", lambda c, r: c, max_attempts=0)


def test_the_computation_libraries_the_analysis_needs_are_importable(tmp_path):
    """Reachability, not installation. These were installed and off the allowlist, so whole
    categories of question -- access to a hospital, egress, service coverage -- were
    inexpressible: none of them can be answered without a graph."""
    from beacon.sandbox import ExecutionSandbox

    code = (
        "import networkx as nx, scipy.spatial as sp, rasterstats, numpy as np\n"
        "g = nx.Graph(); g.add_edge('a','b',weight=3); g.add_edge('b','c',weight=4)\n"
        "print('path', nx.shortest_path_length(g,'a','c',weight='weight'))\n"
        "print('near', round(float(sp.cKDTree(np.array([[0,0],[3,4]])).query([[0,0]])[0][0]), 1))\n"
    )
    with ExecutionSandbox(timeout=120, workdir=tmp_path) as sandbox:
        result = sandbox.run(code)

    assert result.ok, result.stderr
    assert "path 7" in result.stdout
    assert "near 0.0" in result.stdout


def test_what_the_policy_holds_back_is_still_held_back(tmp_path):
    """Check the checker: widening the allowlist must not have widened it generally."""
    from beacon.sandbox import ExecutionSandbox

    for blocked, reason in (
        ("subprocess", "external programs"),
        ("socket", "network connections"),
        ("ctypes", "native code"),
    ):
        with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
            result = sandbox.run(f"import {blocked}\n")
        assert not result.ok, f"{blocked} must stay blocked"
        # Named modules say why, rather than only that they are absent: the reason is what
        # tells the agent to solve the problem differently instead of trying a synonym.
        assert reason in result.stderr, f"{blocked} must say why it is blocked"

    with ExecutionSandbox(timeout=60, workdir=tmp_path) as sandbox:
        unlisted = sandbox.run("import pykrige\n")
    assert not unlisted.ok
    assert "allowlist" in unlisted.stderr


# -- process limit on Linux -----------------------------------------------------------


def test_the_process_limit_on_linux_is_the_users_tasks_plus_headroom(monkeypatch):
    """Linux counts every thread the user holds on the machine against RLIMIT_NPROC, so a fixed
    64 left a child on a busy node unable to start the threads a parquet read needs."""
    from beacon.sandbox import limits

    monkeypatch.setattr(limits.sys, "platform", "linux")
    monkeypatch.setattr(limits, "_user_task_count", lambda: 102)
    assert limits._nproc_limit() == 102 + limits.NPROC_HEADROOM
    assert limits._nproc_limit() > 102  # headroom above the user's current tasks, absent a lower hard limit


def test_the_process_limit_falls_back_to_the_hard_limit_without_proc(monkeypatch):
    import resource

    from beacon.sandbox import limits

    monkeypatch.setattr(limits.sys, "platform", "linux")
    monkeypatch.setattr(limits, "_user_task_count", lambda: None)
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (4096, 8192))
    assert limits._nproc_limit() == 8192  # the system's own bound, not a fixed 64 that starves a busy node
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (4096, resource.RLIM_INFINITY))
    assert limits._nproc_limit() == limits.NPROC_LIMIT
    monkeypatch.setattr(limits.sys, "platform", "darwin")
    monkeypatch.setattr(limits, "_user_task_count", lambda: 102)
    assert limits._nproc_limit() == limits.NPROC_LIMIT


def test_the_process_limit_never_exceeds_the_hard_limit(monkeypatch):
    import resource

    from beacon.sandbox import limits

    monkeypatch.setattr(limits.sys, "platform", "linux")
    monkeypatch.setattr(limits, "_user_task_count", lambda: 10_000)
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (4096, 4096))
    assert limits._nproc_limit() == 4096
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (4096, resource.RLIM_INFINITY))
    assert limits._nproc_limit() == 10_000 + limits.NPROC_HEADROOM


def test_an_unlistable_proc_gives_no_count(monkeypatch):
    from beacon.sandbox import limits

    class _Proc:
        def __init__(self, *_):
            pass

        def is_dir(self):
            return True

        def iterdir(self):
            raise PermissionError("/proc")

    monkeypatch.setattr(limits, "Path", _Proc)
    assert limits._user_task_count() is None


def test_a_child_without_its_process_limit_does_not_start_on_linux(monkeypatch):
    """A refused RLIMIT_NPROC is skipped elsewhere, but on Linux it is the fork-loop bound."""
    import resource

    from beacon.sandbox import limits

    def _refuse(which, value):
        raise OSError("refused")

    monkeypatch.setattr(limits.sys, "platform", "linux")
    monkeypatch.setattr(limits, "_user_task_count", lambda: 100)
    monkeypatch.setattr(limits.resource, "setrlimit", _refuse)  # nothing is applied to this process
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (resource.RLIM_INFINITY,) * 2)
    preexec = limits.build_preexec_fn(timeout=5, max_memory_mb=512)
    with pytest.raises(OSError, match="RLIMIT_NPROC"):
        preexec()
    # a finite soft limit over an unlimited hard one is not the bound: the child could raise its soft limit again
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (512, resource.RLIM_INFINITY))
    with pytest.raises(OSError, match="RLIMIT_NPROC"):
        preexec()
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (100 + limits.NPROC_HEADROOM,) * 2)
    preexec()  # in place (here inherited): the child starts
    monkeypatch.setattr(limits.sys, "platform", "darwin")
    monkeypatch.setattr(limits.resource, "getrlimit", lambda which: (resource.RLIM_INFINITY,) * 2)
    limits.build_preexec_fn(timeout=5, max_memory_mb=512)()  # elsewhere a refused limit is skipped


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="Linux counts threads")
def test_the_old_fixed_limit_starves_a_parquet_read_while_the_user_holds_many_threads(tmp_path, monkeypatch):
    """Negative control for the test below: under the old fixed 64 the same read does not finish."""
    import threading

    import pandas as pd

    from beacon.sandbox import limits

    monkeypatch.setattr(limits, "_nproc_limit", lambda: limits.NPROC_LIMIT)
    pd.DataFrame({"a": range(50)}).to_parquet(tmp_path / "t.parquet")
    stop = threading.Event()
    held = [threading.Thread(target=stop.wait, daemon=True) for _ in range(100)]
    for thread in held:
        thread.start()
    try:
        with ExecutionSandbox(timeout=10, workdir=tmp_path) as sandbox:
            result = sandbox.run("import pandas as pd\nprint(len(pd.read_parquet('t.parquet')))\n")
    finally:
        stop.set()
    assert not result.ok


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="Linux counts threads")
def test_a_parquet_read_runs_while_the_user_holds_many_threads(tmp_path):
    """The defect itself: with more of the user's tasks on the machine than the old fixed limit,
    the child waited in the read until the timeout instead of reading the file."""
    import threading

    import pandas as pd

    pd.DataFrame({"a": range(50)}).to_parquet(tmp_path / "t.parquet")
    stop = threading.Event()
    held = [threading.Thread(target=stop.wait, daemon=True) for _ in range(100)]
    for thread in held:
        thread.start()
    try:
        with ExecutionSandbox(timeout=30, workdir=tmp_path) as sandbox:
            result = sandbox.run("import pandas as pd\nprint(len(pd.read_parquet('t.parquet')))\n")
    finally:
        stop.set()
    assert result.ok, result.stderr
    assert "50" in result.stdout
