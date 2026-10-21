"""Network containment for the sandboxed child, and exactly what was verified.

No system in the survey this design responds to names its isolation technology, and two
of the six run generated code with no isolation at all. The instruction that produced this
module was explicit: do not claim network isolation that has not been demonstrated, and if
the honest answer is a soft guard, say so plainly. What follows is the demonstration, not
just the claim.

**What was tested, and against what baseline.** This development machine has working
outbound internet: an unsandboxed ``socket.create_connection(("1.1.1.1", 443))`` succeeds,
and an unsandboxed ``socket.getaddrinfo("example.com", 80)`` resolves a real address. Both
were re-run wrapped in ``sandbox-exec -f <profile>`` with the profile below, which allows
everything by default and denies only the ``network*`` operation category. Under that
wrapper, the connect call raised ``PermissionError: [Errno 1] Operation not permitted``
and the DNS lookup raised ``socket.gaierror: [Errno 8] nodename nor servname provided, or
not known`` -- against the same machine that, moments earlier and without the wrapper,
reached both successfully. The connect test used a real local listener (a loopback socket
this test bound and accepted on), not merely a closed port, so the failure is not just "no
such server." A `python3` interpreter starts normally under the same profile, and a
process-group kill (see ``core.py``) was confirmed to still reach a Python process running
underneath the `sandbox-exec` wrapper, so combining this with the timeout mechanism does
not orphan anything.

**What this mechanism is.** ``sandbox-exec`` is a macOS system binary that applies an
Apple Sandbox (Seatbelt) profile to a command via ``sandbox_init``, enforced by the kernel,
not by Python. That is why it stops a raw ``ctypes``-level syscall the same way it stops
`socket.connect`: the enforcement point is below every Python-level guard in this package,
including the import policy in ``policy.py``. It is also, as of current macOS releases,
undocumented and marked deprecated by Apple; the binary is still present and behaves as
described on Darwin 25.5.0, but nothing here should be read as a claim that Apple will
keep shipping it.

**What was not tested.** UNIX domain sockets were not exercised and may or may not fall
under the same ``network*`` denial (they are local IPC, not network, in most sandbox
vocabularies, so this profile probably does not touch them -- "probably" because it was
not checked). Inbound bind/listen was not separately tested, only outbound connect and
address resolution. No claim is made about UDP beyond what DNS resolution exercises.

**The fallback, and why it is honestly weaker.** When ``sandbox-exec`` is not on PATH --
plausible on a non-macOS POSIX system, or a future macOS that drops it -- this module
returns the command unmodified, and the only network guard left is the import-level block
on the ``socket`` module in ``policy.py``. That is a soft guard in the fullest sense: it
stops code that does ``import socket`` and nothing more determined than that. It does not
stop a raw syscall through ``ctypes`` (also blocked for direct import, but reachable
however any other import-hook bypass is reachable -- see ``policy.py``), and it does not
stop ``os.system("curl ...")``, since ``os`` is on the import allowlist and this package
does not intercept individual functions within an allowed module. Concretely: on a
machine without ``sandbox-exec``, ``allow_network=False`` should be read as "well-behaved
code will not reach the network," not as "the network is unreachable."
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

#: Allows every sandbox operation by default and denies only network operations -- not a
#: general-purpose confinement profile. A deny-by-default profile would also have to grant
#: back every file the Python interpreter itself needs to start (its own shared libraries,
#: the standard library, site-packages, /dev/urandom, and more), and getting that list
#: wrong fails closed in the wrong place: the interpreter would not start at all, or would
#: need overly broad file grants that undermine the point. Restricting the profile to the
#: one thing this module claims to do keeps the claim checkable.
_DENY_NETWORK_PROFILE = "(version 1)\n(allow default)\n(deny network*)\n"

_PROFILE_FILENAME = "beacon-deny-network.sb"


def sandbox_exec_available() -> bool:
    """True when the macOS ``sandbox-exec`` binary is on PATH.

    Checked fresh each call rather than cached at import time, since it is cheap and this
    package should not bake in a stale answer if it is ever imported before PATH is fully
    configured.
    """
    return shutil.which("sandbox-exec") is not None


def file_isolation_available() -> bool:
    """True when the operating system can confine a run's file access, which here is macOS.

    Elsewhere the only file guard is the Python-level one the bootstrap installs (see
    ``_bootstrap.py``), which code that reaches files through native libraries is not stopped by.
    """
    return sandbox_exec_available()


#: Where a person's own files live on macOS: home directories, mounted volumes, and the temporary
#: directories other programs share. A confined run reads none of it except the roots it is given.
_PROTECTED_ROOTS = ("/Users", "/Volumes", "/private/tmp", "/private/var/folders")


def confinement_profile(
    *, allow_network: bool, read_roots: list[str], write_roots: list[str]
) -> str:
    """A Seatbelt profile that keeps a run out of the user's files.

    Reading file contents where a person's own data lives (:data:`_PROTECTED_ROOTS` and the home
    directory) is denied, writing is denied everywhere, and both are granted back under the given
    roots. System files stay readable: the interpreter and its native libraries read from many
    places across the system before any code runs, and an allow-list of them aborts the
    interpreter at start. Roots are resolved first, because the kernel matches real paths
    (``/var/folders`` is ``/private/var/folders``).
    """
    def real(roots: list[str]) -> list[str]:
        return sorted({os.path.realpath(root) for root in roots if root})

    def rules(roots: list[str], literals: tuple[str, ...] = ()) -> str:
        quoted = [f'(subpath "{_escape(root)}")' for root in roots]
        return " ".join(quoted + [f'(literal "{path}")' for path in literals])

    protected = real([*_PROTECTED_ROOTS, os.path.expanduser("~")])
    lines = ["(version 1)", "(allow default)"]
    if not allow_network:
        lines.append("(deny network*)")
    lines += [
        f"(deny file-read-data {rules(protected)})",
        '(deny file-write* (subpath "/"))',
    ]
    reads = real([*read_roots, *write_roots])
    if reads:
        lines.append(f"(allow file-read-data {rules(reads)})")
    lines.append(f"(allow file-write* {rules(real(write_roots), ('/dev/null',))})")
    return "\n".join(lines) + "\n"


def _escape(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def wrap_for_sandbox(
    command: list[str],
    *,
    allow_network: bool,
    scratch_dir: Path,
    read_roots: list[str] | None = None,
    write_roots: list[str] | None = None,
) -> list[str]:
    """Prefix ``command`` with ``sandbox-exec`` for the network guard and, when roots are
    given, for file confinement. Unchanged when ``sandbox-exec`` is unavailable or there is
    nothing to deny."""
    confine = read_roots is not None or write_roots is not None
    if allow_network and not confine:
        return command
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        return command
    profile_path = scratch_dir / _PROFILE_FILENAME
    profile = (
        confinement_profile(
            allow_network=allow_network,
            read_roots=list(read_roots or []),
            write_roots=list(write_roots or []),
        )
        if confine
        else _DENY_NETWORK_PROFILE
    )
    profile_path.write_text(profile, encoding="utf-8")
    return [sandbox_exec, "-f", str(profile_path), *command]


def wrap_for_network_guard(
    command: list[str], *, allow_network: bool, scratch_dir: Path
) -> list[str]:
    """Prefix ``command`` with the ``sandbox-exec`` network-deny wrapper when applicable.

    Returns ``command`` unchanged when ``allow_network`` is true, or when
    ``sandbox-exec`` is unavailable -- in the latter case silently, because the caller
    (``ExecutionSandbox``) and this module's own docstring are where that fallback is
    documented, not an exception raised on every run on a platform without it.

    ``scratch_dir`` is the caller's per-run scratch directory, not the sandbox's public
    working directory; the profile file written there is removed with the rest of that
    scratch directory once the run finishes, and never appears in ``ExecutionResult``
    artifacts.
    """
    if allow_network:
        return command
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec is None:
        return command
    profile_path = scratch_dir / _PROFILE_FILENAME
    profile_path.write_text(_DENY_NETWORK_PROFILE, encoding="utf-8")
    return [sandbox_exec, "-f", str(profile_path), *command]
