"""`open_hdf5` tests that time a process: run in the serial pass of ``poe test``.

`tests/conftest.py` marks this file ``serial`` (SERIAL_FILES), so no pytest-xdist worker competes
for the CPU while an orphan spins out its CPU limit or a round trip is timed.
"""

import io
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Final

import h5py
import numpy as np

from spectrafit.reading import HyperslabOptions, Index, Span, open_hdf5
from spectrafit.reading import hdf5 as entry

_SLACK_S: Final = 2.0
_ORPHAN_DEADLINE_S: Final = 3


def test_a_script_without_a_main_guard_runs_once_with_one_child(tmp_path: Path) -> None:
    """No re-import of an unguarded script (no multiprocessing spawn).

    The script counts its own runs in a file and the children it starts by wrapping
    `subprocess.Popen`, so the test needs no ``pgrep``, which a minimal image may lack.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(8.0))
    (tmp_path / "f.h5").write_bytes(buffer.getvalue())
    runs = tmp_path / "runs"
    script = tmp_path / "script.py"
    script.write_text(
        "import subprocess, sys\n"
        "open(sys.argv[2], 'a').write('x')\n"
        "starts = []\n"
        "original = subprocess.Popen.__init__\n"
        "def counted(self, args, *rest, **options):\n"
        "    if 'spectrafit.reading._hdf5_child' in list(args):\n"
        "        starts.append(args)\n"
        "    original(self, args, *rest, **options)\n"
        "subprocess.Popen.__init__ = counted\n"
        "from spectrafit.reading import HyperslabOptions, Span, open_hdf5\n"
        "handle = open_hdf5(open(sys.argv[1], 'rb').read(), path='f.h5')\n"
        "handle.data_explain()\n"
        "options = HyperslabOptions(dataset='/y', selection=(Span(),), value_unit='1')\n"
        "handle.read_hyperslab(options)\n"
        "sys.exit(0 if len(starts) == 1 else 3)\n"
    )
    done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, str(script), str(tmp_path / "f.h5"), str(runs)],
        capture_output=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode()
    assert runs.read_text() == "x"


def test_a_small_hyperslab_round_trip_stays_within_the_interactive_budget() -> None:
    """The median round trip of one 2 048-point line is below `HDF5_INTERACTIVE_S`.

    The budget is a chosen constant, not a measurement; this test only checks it holds here.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.zeros((64, 2048)), chunks=(1, 2048), compression="gzip")
    options = HyperslabOptions(dataset="/y", selection=(Index(at=5), Span()), value_unit="1")
    with open_hdf5(buffer.getvalue(), path="f.h5") as handle:
        handle.read_hyperslab(options)
        times: list[float] = []
        for _ in range(21):
            started = time.perf_counter()
            handle.read_hyperslab(options)
            times.append(time.perf_counter() - started)
    assert statistics.median(times) < entry.HDF5_INTERACTIVE_S
