"""Resource limits applied in the child, and what macOS actually does with them.

Every limit below is applied through ``resource.setrlimit`` inside a ``preexec_fn``,
called by ``subprocess.Popen`` in the forked child after ``fork()`` and before ``exec()``,
so the limits are in place before the sandboxed interpreter's first line runs. What
follows is what was actually observed running this code on Darwin 25.5.0 (macOS,
Python 3.12.7), not a general claim about POSIX or about macOS versions not tested here.

**RLIMIT_CPU: enforced.** Setting it and exceeding it were both confirmed directly: a
child given a one-second CPU limit and a tight ``while True`` loop was killed by SIGXCPU
(signal 24 on Darwin) within about five milliseconds of the limit, with no handler
installed. This is a real, working limit on this platform.

**RLIMIT_FSIZE: enforced.** A child given a one-megabyte file-size limit and told to write
ten megabytes to a single file received a catchable ``OSError: [Errno 27] File too large``
from the ``write`` call, and the file was truncated at exactly the limit. No SIGXFSZ was
observed terminating the process for this write pattern; the limit surfaced as an ordinary
Python exception instead, which is more useful to a caller than an uncaught signal would
be.

**RLIMIT_NPROC: enforced, but not the way it reads.** The constant exists on this platform
(it does not on every POSIX system, hence the ``hasattr`` guard below) and setting it does
change fork behaviour: a child given a soft limit of 16 had its very first ``fork()``
call fail with ``BlockingIOError: [Errno 35] Resource temporarily unavailable``. The catch
is what "16" turned out to mean. On Darwin, RLIMIT_NPROC counts processes for the real
user ID system-wide, not processes in the sandboxed child's own subtree, and an ordinary
interactive desktop session for one user routinely has several hundred processes already
running before the sandbox starts anything. A limit chosen without accounting for that
ambient count can -- and in the test that produced the number above, did -- leave zero
headroom, so in practice this makes any ``fork()`` by the sandboxed child fail immediately
on a typical desktop rather than allowing some bounded number of children. That is an
acceptable outcome for this sandbox's threat model, since none of the libraries on the
import allowlist need to fork, but it means this limit should be read as "forking is
generally unavailable to the child," not "the child may fork up to N times."

**RLIMIT_AS (address space) and RLIMIT_DATA: not enforceable here at all, not merely
unenforced.** A preexec_fn that assumes RLIMIT_AS behaves the way it does on Linux gets no
protection here, and nothing announces that silently. On this platform, calling
``resource.setrlimit(resource.RLIMIT_AS, (n, n))``
for any tested ``n`` from 50 MB to 4 GB raises ``ValueError: current limit exceeds maximum
limit`` -- not because the requested value is unreasonable, but because Darwin's
``<sys/resource.h>`` defines ``RLIMIT_AS`` as the same numeric resource as ``RLIMIT_RSS``,
and the XNU kernel's ``setrlimit`` rejects setting that resource to a custom value at all,
independent of what the value is (confirmed with a raw ``ctypes`` call to ``setrlimit``:
errno 22, EINVAL, not a Python-level check). ``RLIMIT_DATA`` fails the identical way for
the identical reason: modern CPython's large allocations go through ``mmap``, which
``RLIMIT_DATA`` was never able to bound in the first place, but on this platform it cannot
even be set to try. Each ``setrlimit`` call below is therefore wrapped individually, so
one limit the kernel refuses does not take the others down with it -- an earlier,
unguarded version of this code made the entire ``subprocess.Popen`` call fail with
"Exception occurred in preexec_fn" the moment it tried to set RLIMIT_AS, which would have
silently prevented the sandbox from launching any child at all.

The practical consequence: ``max_memory_mb`` is not enforced as a hard memory ceiling on
macOS. The wall-clock timeout (see ``core.py``) is the actual backstop against a memory
hog on this platform -- a script that keeps allocating is killed once it exceeds
``timeout``, not once it exceeds ``max_memory_mb``. RLIMIT_AS is still attempted here,
both because it is free to try and because it may do real work on a Linux reviewer's
machine, where the same resource number is not aliased this way; macOS is where this
package was built and tested, and this docstring makes no claim about platforms it was
not run on.

**RLIMIT_NPROC on Linux: counts threads, so a fixed number starves the child.** Linux checks
the limit against every task (process or thread) the real user holds on the machine, at each
``clone``, threads included. Observed on a HiPerGator compute node (Linux, Python 3.12.15,
pyarrow 26): with the user's task count at 102, a child under a fixed limit of 64 could not
start any thread, and ``pandas.read_parquet`` did not fail but waited until the timeout
(``<jemalloc>: arena 0 background thread creation failed (11)``). With the count at 2 the same
child read the file in 0.3 s, and raising only this limit fixed the loaded case; RLIMIT_AS at
2 GB was not involved. The count rises whenever the same user runs another job on the node or
the sweep runs several workers, so the failure depended on where a job landed. On Linux the
limit is therefore the user's current task count plus ``NPROC_HEADROOM``, which still bounds a
runaway ``fork`` loop without depending on what else the user is running. When ``/proc`` cannot
be read the count is unknown, and the limit is the current hard limit (else the fixed number):
the system's own bound, not a guess that could starve the child again. The count is taken in
the parent, so it races other jobs of the same user starting or ending threads; the headroom is
what absorbs that. Because this limit is what stops a fork loop on Linux, a child that cannot
be given it does not start (see ``_require_nproc``); elsewhere a refused limit is skipped.
"""

from __future__ import annotations

import math
import os
import resource
import sys
from collections.abc import Callable
from pathlib import Path

#: Soft cap on additional processes the child's real user may hold, applied through
#: RLIMIT_NPROC when the platform defines it. Deliberately modest rather than tuned to a
#: particular workload: see the module docstring for why this is a per-user, system-wide
#: count on macOS rather than a count scoped to the child, which makes the exact number
#: mostly moot in practice.
NPROC_LIMIT = 64

#: On Linux, tasks the child may add above what the user already holds on the machine (see the
#: module docstring). Large enough for the threads pyarrow, jemalloc and the sweep's other
#: workers start at the same time; small enough to stop a fork loop well before the node does.
NPROC_HEADROOM = 1024

#: Names checked with getattr rather than imported directly, because RLIMIT_NPROC is not
#: guaranteed to exist on every POSIX platform this module might someday run on, and a
#: missing attribute should be treated the same as an attribute that exists but cannot be
#: set to a useful value: skip it, apply the rest.
_LIMIT_NAMES = ("RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_FSIZE", "RLIMIT_NPROC")


def build_preexec_fn(*, timeout: float, max_memory_mb: int) -> Callable[[], None]:
    """Build the function ``subprocess.Popen`` calls in the child before it execs.

    ``timeout`` sets the CPU-time ceiling one second above itself, not equal to it,
    deliberately: the wall-clock watchdog in ``core.py`` is the primary, general-purpose
    kill mechanism, since it also catches a child that is sleeping or blocked on I/O and
    therefore burning no CPU time at all, which RLIMIT_CPU by definition cannot. Setting
    RLIMIT_CPU slightly later makes it a redundant backstop for the CPU-bound case
    specifically -- in place in case the watchdog thread itself is ever starved -- rather
    than a second, competing timeout with its own, different deadline.
    """
    cpu_seconds = max(1, math.ceil(timeout) + 1)
    memory_bytes = max(0, max_memory_mb) * 1024 * 1024
    limit_values = {
        "RLIMIT_CPU": cpu_seconds,
        "RLIMIT_AS": memory_bytes,
        "RLIMIT_FSIZE": memory_bytes,
        "RLIMIT_NPROC": _nproc_limit(),
    }
    linux = sys.platform.startswith("linux")

    def _preexec() -> None:
        for name in _LIMIT_NAMES:
            _try_setrlimit(name, limit_values[name])
        if linux:
            _require_nproc(limit_values["RLIMIT_NPROC"])

    return _preexec


def _user_task_count() -> int | None:
    """Tasks (processes and their threads) the current user holds, from ``/proc``; None without it."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    uid, count = os.getuid(), 0
    try:
        entries = list(proc.iterdir())
    except OSError:
        return None  # /proc exists but cannot be listed: the count is unknown, not zero
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid == uid:
                count += len(os.listdir(entry / "task"))
        except OSError:
            continue  # the process ended while it was being counted
    return count


def _nproc_limit() -> int:
    """RLIMIT_NPROC for the child: fixed on macOS, relative to the user's tasks on Linux.

    Computed in the parent, when the preexec function is built, because counting reads
    ``/proc`` and the forked child should do as little as possible before it execs. Never above
    the current hard limit, which the child could not be given anyway.
    """
    if not sys.platform.startswith("linux"):
        return NPROC_LIMIT
    which = getattr(resource, "RLIMIT_NPROC", None)
    hard = resource.getrlimit(which)[1] if which is not None else resource.RLIM_INFINITY
    tasks = _user_task_count()
    if tasks is None:
        return NPROC_LIMIT if hard == resource.RLIM_INFINITY else hard
    value = tasks + NPROC_HEADROOM
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    return value


def _require_nproc(value: int) -> None:
    """Stop the child if, after the limits were applied, its process limit is not in place.

    ``_try_setrlimit`` swallows a refusal so that a limit macOS rejects never stops the child.
    On Linux this limit is what bounds a fork loop, and lowering it is always permitted, so a
    soft or hard limit that is still unlimited (or above ``value``) means the bound is missing;
    the hard limit counts too, because a child may raise its own soft limit up to it. Raising
    here makes ``subprocess.Popen`` fail ("Exception occurred in preexec_fn") instead of
    starting a child without it.
    """
    which = getattr(resource, "RLIMIT_NPROC", None)
    soft, hard = resource.getrlimit(which) if which is not None else (resource.RLIM_INFINITY,) * 2
    for limit in (soft, hard):
        if limit == resource.RLIM_INFINITY or limit > value:
            raise OSError(f"RLIMIT_NPROC is {soft} (hard {hard}), not at most the {value} the sandbox sets")


def _try_setrlimit(name: str, value: int) -> None:
    """Apply one named limit, swallowing both "unknown on this platform" and "rejected
    by the kernel" so that a limit macOS will not honour never prevents the others --
    or the child itself -- from starting. See the module docstring for which of the
    four named limits fall into which category on macOS.
    """
    which = getattr(resource, name, None)
    if which is None:
        return
    try:
        resource.setrlimit(which, (value, value))
    except (ValueError, OSError):
        pass
