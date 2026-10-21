"""File confinement on macOS, exercised for real: these tests run only where sandbox-exec exists.

A probe must be able to start the interpreter, load the geospatial stack, read and write its own
copy of a run, and draw a figure; it must not read or write anything in the places a person's own
files live. The second half checks the operating-system layer alone, without the Python-level
guard, because native code (numpy, GDAL) reads files without passing through ``open``.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from beacon.sandbox.network import file_isolation_available, wrap_for_sandbox
from beacon.verify.checker import run_probe

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or not file_isolation_available(),
    reason="file confinement is enforced by the operating system only on macOS",
)


@pytest.fixture
def run_copy(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "ranking.csv").write_text("unit,score\na,1.0\nb,2.0\n")
    return run


@pytest.fixture
def outside_file():
    with tempfile.TemporaryDirectory(prefix="beacon-outside-") as other:
        path = Path(other) / "private.txt"
        path.write_text("not for the probe")
        yield path


def _ran(result) -> bool:
    return result["ok"] and "OK" in result["stdout"]


def test_a_probe_starts_reads_its_copy_and_draws(run_copy):
    code = (
        "import pandas as pd, geopandas, matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "assert pd.read_csv('ranking.csv').score.sum() == 3.0\n"
        "plt.plot([1, 2]); plt.savefig('figure.png')\n"
        "open('note.txt', 'w').write('x')\n"
        "print('OK')\n"
    )
    assert _ran(run_probe(code, run_copy, timeout=120))


def test_a_probe_cannot_read_or_write_outside_its_copy(run_copy, outside_file):
    read = run_probe(f"open({str(outside_file)!r}).read(); print('OK')", run_copy, timeout=60)
    write = run_probe(
        f"open({str(outside_file.parent / 'escaped.txt')!r}, 'w').write('x'); print('OK')",
        run_copy, timeout=60,
    )
    assert not _ran(read)
    assert not _ran(write)
    assert not (outside_file.parent / "escaped.txt").exists()


def test_the_operating_system_blocks_native_reads_without_the_python_guard(tmp_path, outside_file):
    work = tmp_path / "work"
    work.mkdir()
    code = (
        "import numpy as np\n"
        f"np.fromfile({str(outside_file)!r}, dtype='uint8', count=4)\n"
        "print('OK')\n"
    )
    command = wrap_for_sandbox(
        [sys.executable, "-c", code], allow_network=False, scratch_dir=tmp_path,
        read_roots=[sys.prefix, *sys.path[1:]], write_roots=[str(work)],
    )
    result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=120)
    assert result.returncode != 0
    assert "OK" not in result.stdout
