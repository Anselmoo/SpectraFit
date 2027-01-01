"""The adapters never import KiMoPack or skultrafast; `import spectrafit` loads no h5py.

A fresh interpreter blocks every import of ``kimopack``, ``KiMoPack`` and ``skultrafast`` with a
finder that raises `ModuleNotFoundError`, as if the packages were not installed, then imports
`spectrafit`, reads one file of every format and lists the modules it holds. The block makes
"not installed" true whatever the test environment contains; the module list shows that nothing
named like them was tried either way. The same run shows that h5py, which the HDF5 adapter needs
and the default install does not have, is never imported in the caller, not even when an HDF5
file is read: that read runs in the child process of `open_hdf5`.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict
from tests.timeresolved_fixtures import AXIS, DELAYS, VALUES, hdf5_frame, matrix_text

pytestmark = []

_SCRIPT: Final = """
import json
import sys
from importlib.abc import MetaPathFinder

BLOCKED = ("kimopack", "skultrafast")


class Block(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0].lower() in BLOCKED:
            raise ModuleNotFoundError("blocked: " + name)
        return None


def named():
    return sorted(m for m in sys.modules if m.split(".")[0].lower() in BLOCKED)


sys.meta_path.insert(0, Block())
import spectrafit
from spectrafit.reading import (
    KimopackHdf5Options, MatrixUnits, TimeResolvedOptions,
    read_kimopack_hdf5, read_kimopack_sia, read_skultrafast,
)

units = MatrixUnits(axis_unit="nm", delay_unit="ps", value_unit="mOD")
after_import = {"named": named(), "h5py": "h5py" in sys.modules}
text = TimeResolvedOptions(units=units)
sia = read_kimopack_sia(open(sys.argv[1], "rb").read(), path="a.SIA", options=text)
skul = read_skultrafast(open(sys.argv[2], "rb").read(), path="a.txt", options=text)
after_text = {"named": named(), "h5py": "h5py" in sys.modules}
hdf5 = read_kimopack_hdf5(
    open(sys.argv[3], "rb").read(), path="a.hdf5", options=KimopackHdf5Options(units=units)
)
print(json.dumps({
    "signals": [len(sia.signals), len(skul.signals), len(hdf5.signals)],
    "after_import": after_import,
    "after_text": after_text,
    "after_hdf5": {"named": named(), "h5py": "h5py" in sys.modules},
}))
"""


class _Modules(BaseModel):
    """The module names of one moment of the child run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    named: list[str]
    h5py: bool


class _Run(BaseModel):
    """What the child run reports."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signals: list[int]
    after_import: _Modules
    after_text: _Modules
    after_hdf5: _Modules


@pytest.fixture(name="run", scope="module")
def _run(tmp_path_factory: pytest.TempPathFactory) -> _Run:
    folder = tmp_path_factory.mktemp("files")
    files = (
        (folder / "a.SIA", matrix_text(AXIS, DELAYS, VALUES)),
        (folder / "a.txt", matrix_text(AXIS, DELAYS, VALUES)),
        (folder / "a.hdf5", hdf5_frame(AXIS, DELAYS, VALUES)),
    )
    for file, raw in files:
        file.write_bytes(raw)
    done = subprocess.run(  # noqa: S603  # the interpreter of this run and a fixed script
        [sys.executable, "-I", "-c", _SCRIPT, *(str(file) for file, _ in files)],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(folder),
    )
    assert done.returncode == 0, done.stderr
    return _Run.model_validate(json.loads(done.stdout))


def test_the_files_are_read_with_both_packages_blocked(run: _Run) -> None:
    assert run.signals == [DELAYS.size] * 3


def test_no_module_of_either_package_is_imported_or_tried(run: _Run) -> None:
    assert run.after_import.named == []
    assert run.after_text.named == []
    assert run.after_hdf5.named == []


def test_h5py_is_never_imported_in_the_caller(run: _Run) -> None:
    assert not run.after_import.h5py
    assert not run.after_text.h5py
    assert not run.after_hdf5.h5py


def test_the_blocking_finder_really_blocks() -> None:
    probe = (
        "import sys\n"
        "from importlib.abc import MetaPathFinder\n"
        "class B(MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0].lower() == 'skultrafast':\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, B())\n"
        "try:\n"
        "    import skultrafast\n"
        "except ModuleNotFoundError:\n"
        "    print('blocked')\n"
    )
    done = subprocess.run(  # noqa: S603  # the interpreter of this run and a fixed script
        [sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=False
    )
    assert done.stdout.strip() == "blocked"
