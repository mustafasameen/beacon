"""The import allowlist, and what it is and is not able to enforce.

This is a guard against an agent going wrong, not a defence against a hostile attacker
who controls the code and is trying to defeat it. GISclaw reports that telling a small
model in the prompt not to use a forbidden import failed repeatedly; the conclusion drawn
there is that sandbox-level enforcement is a necessary complement to prompt-level
constraints for resource-constrained models. This module is that enforcement, applied in
the child process at the moment of import rather than requested of the model. It is not
more than that, and the rest of this docstring is about exactly where it stops.

**What is checked.** ``install_guard`` returns a ``__builtins__`` mapping, used only for
the globals dictionary that the submitted code is executed with, whose ``__import__``
consults :func:`check_import` before deferring to the real one. Only imports written
directly in the submitted code are checked. A statement inside an already-imported,
allowed library runs with that library's own, untouched builtins and is not affected --
deliberately: pyproj and rasterio both import ``ctypes`` and ``socket`` internally (to
load PROJ's native library and, in some builds, to support network-enabled grid fetching)
as part of working at all, confirmed by import-tracing this package's own dependency set,
so a policy that also blocked those modules for library-internal use would fail the
"allowed import succeeds" case, not just the "blocked import fails" one. A naive
``sys.meta_path`` finder is worse, not better: once an allowed library has imported
``socket`` for its own purposes, ``socket`` sits in ``sys.modules``, and a meta-path finder
is never even consulted for a later `import socket` because the interpreter returns the
cached module before any finder runs. That
approach was tried and measured to leak during development of this module; overriding
``__import__`` for the submitted code's own globals does not have that failure mode,
because the check happens before the cache is consulted, not instead of a finder that the
cache can route around.

**What is not checked, stated concretely:**

- ``importlib.import_module`` and ``__import__`` called through any name other than the
  one bound in the submitted code's own globals bypass this entirely, since they do not
  go through the overridden builtin.
- ``sys`` is on the allowlist, and submitted code that imports it can reach
  ``sys.modules['builtins'].__import__``, which is the real, unmodified import function --
  this policy only replaces a copy of the builtins mapping, not the ``builtins`` module
  itself. This is a real, demonstrated bypass, not a hypothetical one.
- ``ctypes`` is blocked for direct import, but any allowed library that exposes a ctypes
  handle through its own public API would hand submitted code a way to reach native code
  without importing ctypes itself. No allowed library in the default stack is known to do
  this; it has not been exhaustively checked against every version of every library.
- This module restricts which top-level modules may be imported. It does not restrict
  what the builtin ``open`` can read or write -- filesystem confinement is not part of
  what this policy provides. ``RLIMIT_FSIZE`` (see ``limits.py``) bounds how large a file
  the sandbox can write; nothing here bounds where.
- ``os`` is on the allowlist because ordinary path and directory handling needs it and
  ``pathlib`` does not cover every case. ``os.system``, ``os.popen``, and ``os.posix_spawn``
  give submitted code subprocess-equivalent power without ever importing the ``subprocess``
  module this policy blocks. This is a known, accepted gap, not an oversight: closing it
  would mean either blocking ``os`` outright, which breaks routine path handling for a
  module that is legitimate the overwhelming majority of the time it is used, or
  attribute-level interception of a module this policy does let through, which this package
  does not attempt anywhere and would not be able to guarantee for the same reasons
  ``__import__`` interception itself is not adversary-proof.

Anyone relying on this module to contain a user who is actively trying to escape it is
relying on it for something it does not do.
"""

from __future__ import annotations

import builtins

#: The geospatial and numeric stack, this package's own modules, and standard-library
#: modules that are pure computation, data structures, text handling, or time handling --
#: none of which carry ambient authority over the network, other processes, or native
#: code the way the modules in BLOCKED_IMPORTS do.
ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        # The geospatial and numeric stack the analysis code is built on.
        "geopandas",
        "shapely",
        "pyproj",
        "rasterio",
        "numpy",
        "pandas",
        "matplotlib",
        # Computation the analysis genuinely needs and could not otherwise reach. Each is
        # already an installed dependency and each is pure computation -- no network, no
        # subprocess, no native-code handle beyond what numpy and rasterio already carry --
        # so they sit in the same class as the stack above rather than widening what this
        # policy is holding back.
        #
        # Without them the agent cannot answer whole categories of question the challenge
        # names. networkx is the sharpest: nothing about access to a hospital, egress from a
        # neighbourhood, or service coverage is expressible without a graph. scipy carries
        # spatial indexing and interpolation; rasterstats is the zonal machinery the
        # deterministic path already uses and the agent could only reach through a tool.
        "scipy",
        "networkx",
        "rasterstats",
        # This package's own modules.
        "beacon",
        # The workspace helper this run staged into the sandbox's own working directory: it is
        # how generated code finds the layers that were fetched for it and hands a ranking back
        # (see beacon.agent.workspace). Written by this package into a directory the sandbox
        # owns, so allowing it by name grants no reach the working directory does not already
        # give -- unlike a general filesystem import, which is what leaving it off would push
        # generated code towards.
        "beacon_ws",
        # Standard library.
        "json",
        "math",
        "statistics",
        "pathlib",
        "collections",
        "itertools",
        "functools",
        "operator",
        "re",
        "string",
        "textwrap",
        "datetime",
        "time",
        "decimal",
        "enum",
        "dataclasses",
        "typing",
        "copy",
        "random",
        "uuid",
        "io",
        "csv",
        "warnings",
        "logging",
        "traceback",
        "contextlib",
        "os",
        "sys",
    }
)

#: Blocked by name because each is a direct, common route out of the working directory:
#: to another program, to the network, to bulk filesystem operations, or to native code
#: that bypasses every other guard this package has. See the network guard (network.py)
#: for the separate, stronger mechanism that actually constrains network access; the
#: ``socket`` entry here is a secondary, easily-bypassed layer on top of that, not the
#: primary one.
BLOCKED_IMPORTS: dict[str, str] = {
    "subprocess": "spawns arbitrary external programs",
    "socket": "opens raw network connections; see beacon.sandbox.network for the real guard",
    "shutil": "bulk filesystem operations (copy, move, delete) that reach outside the workdir",
    "ctypes": "calls arbitrary native code and raw system calls, bypassing every guard here",
}


#: The one entry in BLOCKED_IMPORTS that exists specifically to stop network access
#: rather than process/filesystem/native-code escape, and so the one entry that
#: ``allow_network=True`` should lift -- otherwise that constructor parameter would grant
#: network access at the ``sandbox-exec`` layer (see network.py) while the import policy
#: went on refusing the only stdlib module that could use it, which would make the
#: parameter meaningless for its own stated purpose.
_NETWORK_GATED_IMPORT = "socket"


def check_import(name: str, *, allow_network: bool = False) -> None:
    """Raise ``ImportError`` if the top-level package of ``name`` is not permitted.

    ``name`` is exactly what ``__import__`` receives: for ``import a.b.c`` or
    ``from a.b import c`` alike, only the first component (``a``) determines the
    decision, matching ordinary Python import semantics where importing a submodule
    requires being able to import its parent package.

    ``allow_network`` mirrors :class:`~beacon.sandbox.core.ExecutionSandbox`'s
    constructor argument of the same name and lifts only :data:`_NETWORK_GATED_IMPORT`;
    every other entry in ``BLOCKED_IMPORTS`` is about process or filesystem escape, not
    network access, and stays blocked regardless of this flag.
    """
    top = name.split(".", 1)[0]
    if allow_network and top == _NETWORK_GATED_IMPORT:
        return
    if top in BLOCKED_IMPORTS:
        raise ImportError(
            f"import of {top!r} is blocked by the sandbox import policy: "
            f"{BLOCKED_IMPORTS[top]}"
        )
    if top not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {top!r} is not on the sandbox's import allowlist")


def install_guard(*, allow_network: bool = False) -> dict[str, object]:
    """Return a ``__builtins__`` mapping whose ``__import__`` enforces the policy.

    Intended for exactly one use: as the ``"__builtins__"`` entry of the globals
    dictionary that submitted code is executed with (see ``_bootstrap.py``). It is a copy
    of the real builtins with one name replaced, so everything else submitted code can do
    with builtins is unaffected.
    """
    guarded = dict(builtins.__dict__)
    real_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        check_import(name, allow_network=allow_network)
        return real_import(name, globals, locals, fromlist, level)

    guarded["__import__"] = guarded_import
    return guarded
