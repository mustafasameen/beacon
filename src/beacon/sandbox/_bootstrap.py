"""Child-side entry point: installs the import guard, then runs the submitted code.

Invoked as a plain script -- ``python -u _bootstrap.py <program-path>`` -- never imported.
It is the only code that runs in the sandboxed child before the submitted code does, and
it does exactly one job: refuse imports the policy does not permit. Resource limits and
the network guard are already in effect by the time this file's first line executes --
applied by the parent through ``preexec_fn`` and, when active, the ``sandbox-exec``
wrapper, both of which take hold before this process image even exists -- so this script
does not repeat them.

The program's source is read from a file rather than embedded in this script or passed on
the command line, so that arbitrary source text (arbitrary bytes, quoting, length) never
has to survive shell or argv encoding; it only has to survive being written to and read
back from a file, which is unconditionally safe.
"""

from __future__ import annotations

import os
import sys


def _configure_import_path() -> None:
    """Put beacon's own ``src`` directory on ``sys.path`` explicitly.

    Relying on the inherited ``PYTHONPATH`` environment variable alone is fragile here:
    the child's working directory is the sandbox's private temp directory, not the repo
    root, and a relative ``PYTHONPATH`` entry resolves against the current working
    directory at import time, not against wherever it was set. The parent passes the
    already-resolved absolute path in ``BEACON_SRC_DIR`` specifically so this does not
    depend on that resolution happening to line up.
    """
    src_dir = os.environ.get("BEACON_SRC_DIR")
    if src_dir and src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    # The sandbox's own working directory, which is this child's cwd. It holds the layers this
    # run staged and the ``beacon_ws`` helper that finds them (see beacon.agent.workspace), and
    # it is not otherwise importable: the program is executed through this bootstrap rather than
    # run as a script, so Python never adds its directory to sys.path on our behalf. Without
    # this, generated code cannot import the one module written for it to use, and would be
    # pushed towards opening paths by hand instead.
    workdir = os.getcwd()
    if workdir not in sys.path:
        sys.path.insert(0, workdir)


def _run(program_path: str) -> int:
    try:
        with open(program_path, encoding="utf-8") as handle:
            source = handle.read()
    except OSError as exc:
        print(f"beacon sandbox: could not read program file: {exc}", file=sys.stderr)
        return 1

    try:
        code_obj = compile(source, "<sandboxed>", "exec")
    except SyntaxError:
        import traceback

        traceback.print_exc()
        return 1

    from beacon.sandbox.policy import install_guard

    if os.environ.get("BEACON_CONFINE_FILES") == "1":
        _confine_opens(
            os.environ.get("BEACON_READ_ROOTS", ""), os.environ.get("BEACON_WRITE_ROOTS", "")
        )

    allow_network = os.environ.get("BEACON_ALLOW_NETWORK") == "1"
    sandbox_globals: dict[str, object] = {
        "__name__": "__main__",
        "__builtins__": install_guard(allow_network=allow_network),
        "__file__": program_path,
    }

    try:
        exec(code_obj, sandbox_globals)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(str(code), file=sys.stderr)
        return 1
    except BaseException:
        import traceback

        traceback.print_exc()
        return 1
    return 0


def _confine_opens(read_roots: str, write_roots: str) -> None:
    """Refuse every Python-level ``open`` outside the run's own roots.

    An audit hook, so it sees ``open``, ``io.open`` and ``os.open`` alike, and it cannot be
    removed once installed. It does not see files a native library opens by itself, which is
    why it is not called isolation: the operating-system profile is, where there is one.
    """
    def real(paths: str) -> list[str]:
        return [os.path.realpath(p) for p in paths.split(os.pathsep) if p]

    reads, writes = real(read_roots), real(write_roots)

    def inside(path: str, roots: list[str]) -> bool:
        return any(path == root or path.startswith(root.rstrip(os.sep) + os.sep) for root in roots)

    writing_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def hook(event: str, args: tuple) -> None:
        if event != "open" or not args or args[0] is None or isinstance(args[0], int):
            return
        path = os.path.realpath(os.path.join(os.getcwd(), os.fsdecode(args[0])))
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
            flags & writing_flags
        )
        if not inside(path, writes if writing else reads + writes):
            action = "write" if writing else "read"
            raise PermissionError(f"beacon sandbox: {path} is outside what this run may {action}")

    sys.addaudithook(hook)


def main() -> int:
    _configure_import_path()
    if len(sys.argv) != 2:
        print("beacon sandbox: expected exactly one program path argument", file=sys.stderr)
        return 1
    return _run(sys.argv[1])


if __name__ == "__main__":
    _exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(_exit_code)
