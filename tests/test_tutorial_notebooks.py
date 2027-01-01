"""Every tutorial notebook runs top to bottom, seeded, on data it generates itself.

The tutorials are the ``*.ipynb`` files below `TUTORIALS`, at any depth. The repository has no
notebook runner (no nbclient or ipykernel in the lock), so a notebook's code cells run in order
with ``exec`` in one namespace, as a kernel would, in an empty working folder of their own. What a
kernel would show is the run's output: per cell, the text printed to standard output followed by
the ``repr`` of a last expression that is not None. The working folder's path is replaced by a
placeholder, so two runs in two folders compare equal.

A file read counts when an ``open`` audit event names it with a mode or flags that do not write.
Reads of the installed interpreter, its packages and the ``spectrafit`` package itself are code
and metadata, not data, and are left out. A read of a file that the same run wrote earlier, or
renamed a written file onto (a project's store writes a temporary file and replaces the final
name with it), is a signal the notebook generated, wherever it lies; every other read is
foreign. A notebook passes when no cell raises, it has no foreign read, and a second run in a
fresh folder gives the same output. Reads by C extensions that bypass Python's ``open``, by
child processes and by other threads are not seen.
"""

import ast
import contextlib
import functools
import io
import json
import os
import site
import sys
import sysconfig
from collections.abc import Generator, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

import spectrafit
from spectrafit.synthetic.spec import SyntheticSignal

pytestmark = [pytest.mark.structural]

TUTORIALS: Final = Path(__file__).resolve().parent.parent / "docs" / "tutorials"
"""The folder of the tutorial notebooks."""

WORKDIR_PLACEHOLDER: Final = "<workdir>"
"""Stands for the run's working folder in the compared output."""

_WRITE_FLAGS: Final = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


class _Opens(BaseModel):
    """The files one run wrote and read, in order.

    Attributes:
        written (list[Path]): Every file the run opened for writing or renamed a written file
            onto, anywhere, absolute and resolved, in order; a project's store writes a
            temporary file and renames it onto its final name.
        reads (list[Path]): Every file opened for reading only, absolute and resolved.
        foreign (list[Path]): Every read of a file the run had not written before, outside
            the interpreter, its packages and the ``spectrafit`` package.
    """

    model_config = ConfigDict(extra="forbid")

    written: list[Path] = []
    reads: list[Path] = []
    foreign: list[Path] = []


class TutorialRun(BaseModel):
    """What one run of a notebook showed and read.

    Attributes:
        outputs (tuple[str, ...]): One entry per code cell: its printed text, then the repr of
            its last expression unless that is None; the working folder as `WORKDIR_PLACEHOLDER`.
        foreign_reads (tuple[str, ...]): The foreign reads, as `_Opens.foreign` defines them.
        generated (tuple[str, ...]): The files the run wrote, relative to its working folder.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    outputs: tuple[str, ...]
    foreign_reads: tuple[str, ...]
    generated: tuple[str, ...]


_ACTIVE: ContextVar[_Opens | None] = ContextVar("tutorial_opens", default=None)


def _code_roots() -> tuple[Path, ...]:
    """List the folders whose files are code or metadata, never tutorial data.

    Returns:
        tuple[Path, ...]: The interpreter prefixes, the site and stdlib folders and the folder
            of the ``spectrafit`` package, resolved.
    """
    folders = {
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        *site.getsitepackages(),
        *sysconfig.get_paths().values(),
        str(Path(spectrafit.__file__).parent),
    }
    return tuple(sorted({Path(folder).resolve() for folder in folders}))


_CODE_ROOTS: Final = _code_roots()


def _writes(mode: object, flags: object) -> bool:
    """Tell whether an ``open`` audit event opens for writing.

    Args:
        mode (object): The event's mode: a string for the builtin ``open``, None for ``os.open``.
        flags (object): The event's flags: the ``os.open`` flags, or derived flags.

    Returns:
        bool: True for a mode with ``w``, ``a``, ``x`` or ``+``, or flags with a write bit.
    """
    if isinstance(mode, str):
        return any(letter in mode for letter in "wax+")
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _record_open(path: Path, opens: _Opens, *, writing: bool) -> None:
    """Record one open and judge a read.

    Args:
        path (Path): The opened file, absolute and resolved.
        opens (_Opens): The run's record, updated in place.
        writing (bool): True when the file is opened for writing.
    """
    if writing:
        opens.written.append(path)
        return
    opens.reads.append(path)
    if path not in opens.written and not any(path.is_relative_to(root) for root in _CODE_ROOTS):
        opens.foreign.append(path)


def _record_rename(source: Path, target: Path, opens: _Opens) -> None:
    """Make the target of a rename written when its source was.

    Args:
        source (Path): The renamed file, absolute and resolved.
        target (Path): Its new name, absolute and resolved.
        opens (_Opens): The run's record, updated in place.
    """
    if source in opens.written:
        opens.written.append(target)


def _resolved(raw: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> Path:
    """Make an audited path absolute against the current working folder, and resolve it.

    Args:
        raw (str | bytes | os.PathLike[str] | os.PathLike[bytes]): The path as the event gave it.

    Returns:
        Path: The resolved absolute path.
    """
    path = Path(os.fsdecode(raw))
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def _audit(event: str, args: tuple[object, ...]) -> None:
    """Record the files the active run opens and renames; other events and runs are ignored.

    ``os.replace`` raises the ``os.rename`` event too. A file descriptor in place of a path
    names no file and is ignored.

    Args:
        event (str): The audit event name.
        args (tuple[object, ...]): For ``open`` the path, mode and flags; for ``os.rename`` the
            source and the target first.
    """
    active = _ACTIVE.get()
    if active is None:
        return
    paths = [arg for arg in args[:2] if isinstance(arg, str | bytes | os.PathLike)]
    if event == "open" and paths and args[0] is paths[0]:
        _record_open(_resolved(paths[0]), active, writing=_writes(args[1], args[2]))
    elif event == "os.rename" and len(paths) == 2:
        _record_rename(_resolved(paths[0]), _resolved(paths[1]), active)


@functools.cache
def _install_hook() -> None:
    """Add the audit hook once per process, on the first run; it cannot be removed again."""
    sys.addaudithook(_audit)


class _Cell(BaseModel):
    """One cell of a saved notebook, as far as the runner reads it.

    Attributes:
        cell_type (str): ``code``, ``markdown`` or ``raw``.
        source (str | list[str]): The source, one string or its lines.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    cell_type: str
    source: str | list[str]


class _SavedNotebook(BaseModel):
    """A saved notebook, as far as the runner reads it.

    Attributes:
        cells (list[_Cell]): The cells, in order.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    cells: list[_Cell]


def _code_cells(notebook: Path) -> list[str]:
    """Read a notebook's code cells, in order.

    Args:
        notebook (Path): The ``.ipynb`` file.

    Returns:
        list[str]: The source of each code cell.
    """
    saved = _SavedNotebook.model_validate_json(notebook.read_text(encoding="utf-8"))
    return [
        cell.source if isinstance(cell.source, str) else "".join(cell.source)
        for cell in saved.cells
        if cell.cell_type == "code"
    ]


def _run_cell(source: str, label: str, namespace: dict[str, object]) -> str:
    """Run one code cell as a kernel does and return what it would show.

    Args:
        source (str): The cell's code.
        label (str): The file name used in tracebacks.
        namespace (dict[str, object]): The notebook's globals, shared by every cell.

    Returns:
        str: The printed text, then the repr of the last expression unless it is None.
    """
    tree = ast.parse(source, filename=label)
    last = tree.body[-1] if tree.body else None
    if isinstance(last, ast.Expr):
        tree.body.pop()
    else:
        last = None
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(tree, label, "exec"), namespace)  # noqa: S102  # the tutorial's own cell, as a kernel runs it
        value = (
            None
            if last is None
            else eval(compile(ast.Expression(last.value), label, "eval"), namespace)  # noqa: S307  # the cell's last expression, as a kernel shows it
        )
    return printed.getvalue() + ("" if value is None else repr(value))


@contextlib.contextmanager
def _watching(workdir: Path) -> Generator[_Opens]:
    """Record the files opened while the block runs, with ``workdir`` as working folder.

    Args:
        workdir (Path): The run's working folder.

    Yields:
        _Opens: The record, filled while the block runs.
    """
    _install_hook()
    opens = _Opens()
    previous = Path.cwd()
    os.chdir(workdir)
    token = _ACTIVE.set(opens)
    try:
        yield opens
    finally:
        _ACTIVE.reset(token)
        os.chdir(previous)


def run_tutorial(notebook: Path, workdir: Path) -> TutorialRun:
    """Run every code cell of a notebook in order, in an empty working folder.

    Args:
        notebook (Path): The ``.ipynb`` file.
        workdir (Path): An empty folder; the notebook's working folder.

    Returns:
        TutorialRun: What it showed, what it read from outside its own output, what it wrote.

    Raises:
        Exception: Whatever a cell raises, with a note naming the notebook and the cell.
    """  # noqa: DOC502  # the cell's own exception, passed on with a note
    cells = _code_cells(notebook)
    namespace: dict[str, object] = {"__name__": "__main__"}
    outputs: list[str] = []
    with _watching(workdir) as opens:
        for number, source in enumerate(cells, start=1):
            label = f"{notebook.name}:cell {number}"
            try:
                outputs.append(_run_cell(source, label, namespace))
            except Exception as error:
                error.add_note(f"tutorial {notebook.name} failed in code cell {number}")
                raise
    place = str(workdir.resolve())
    root = workdir.resolve()
    return TutorialRun(
        outputs=tuple(output.replace(place, WORKDIR_PLACEHOLDER) for output in outputs),
        foreign_reads=tuple(str(path) for path in opens.foreign),
        generated=tuple(
            sorted(
                {str(path.relative_to(root)) for path in opens.written if path.is_relative_to(root)}
            )
        ),
    )


def tutorials(root: Path) -> tuple[Path, ...]:
    """List the tutorial notebooks below a folder.

    Args:
        root (Path): The tutorials folder, `TUTORIALS` for the repository's own.

    Returns:
        tuple[Path, ...]: Every ``*.ipynb`` below ``root`` at any depth, sorted; empty when there
            is none or the folder does not exist.
    """
    return tuple(sorted(root.rglob("*.ipynb")))


def _check(notebook: Path, folder: Path) -> list[str]:
    """Run a notebook twice in fresh folders and list what it does wrong.

    Args:
        notebook (Path): The notebook.
        folder (Path): A new folder that will hold the two working folders.

    Returns:
        list[str]: One line per problem: a foreign read, or outputs that differ.
    """
    first_folder, second_folder = folder / "first", folder / "second"
    first_folder.mkdir(parents=True)
    second_folder.mkdir()
    first = run_tutorial(notebook, first_folder)
    second = run_tutorial(notebook, second_folder)
    problems = [f"{notebook.name} reads {path}" for path in first.foreign_reads]
    if first.outputs != second.outputs:
        problems.append(f"{notebook.name}: a second run gives other outputs")
    return problems


def check_tutorials(root: Path, folder: Path) -> list[str]:
    """Run every tutorial below a folder twice and list what they do wrong.

    Args:
        root (Path): The tutorials folder.
        folder (Path): A folder for the working folders, one subfolder per notebook.

    Returns:
        list[str]: Every problem of every notebook, in notebook order.
    """
    problems: list[str] = []
    for number, notebook in enumerate(tutorials(root)):
        problems.extend(_check(notebook, folder / str(number)))
    return problems


def _notebook(folder: Path, name: str, cells: Sequence[str]) -> Path:
    """Write a minimal Jupyter notebook of code cells, as Jupyter saves it.

    Args:
        folder (Path): Where to write it.
        name (str): The file name.
        cells (Sequence[str]): The source of each code cell.

    Returns:
        Path: The written notebook.
    """
    document = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# A tutorial\n"]},
            *(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": source.splitlines(keepends=True),
                }
                for source in cells
            ),
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = folder / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


_GENERATE: Final = """\
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.synthetic import generate
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

spec = SyntheticSpec(
    axis=AxisGrid(lo=0.0, hi=1.0, n=5, unit="eV"),
    model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),)),
    noise=GaussianNoise(sigma=0.1),
    seed=7,
    value_unit="a.u.",
)
signal = generate(spec)
"""

_SAVE_AND_READ: Final = """\
from pathlib import Path
from spectrafit.synthetic.spec import SyntheticSignal

Path("signal.json").write_text(signal.model_dump_json(), encoding="utf-8")
again = SyntheticSignal.model_validate_json(Path("signal.json").read_text(encoding="utf-8"))
print(Path("signal.json").resolve())
again.values
"""


def test_every_tutorial_runs_seeded_on_generated_data_only(tmp_path: Path) -> None:
    """Run every tutorial twice; an empty tutorials folder fails instead of passing."""
    assert tutorials(TUTORIALS)
    assert check_tutorials(TUTORIALS, tmp_path) == []


def test_the_check_runs_every_notebook_below_the_folder_at_any_depth(tmp_path: Path) -> None:
    root = tmp_path / "tutorials"
    (root / "b" / "c").mkdir(parents=True)
    _notebook(root, "a.ipynb", [_GENERATE, _SAVE_AND_READ])
    (tmp_path / "data.csv").write_text("1\n", encoding="utf-8")
    reading = f"from pathlib import Path\nPath({str(tmp_path / 'data.csv')!r}).read_text()"
    _notebook(root / "b" / "c", "deep.ipynb", [reading])
    _notebook(root / "b", "notes.txt", ["1"])
    assert [path.name for path in tutorials(root)] == ["a.ipynb", "deep.ipynb"]
    problems = check_tutorials(root, tmp_path / "work")
    assert problems == [f"deep.ipynb reads {(tmp_path / 'data.csv').resolve()}"]
    assert tutorials(tmp_path / "missing") == ()


def test_a_seeded_notebook_on_its_own_signal_passes_twice_alike(tmp_path: Path) -> None:
    notebook = _notebook(tmp_path, "good.ipynb", [_GENERATE, _SAVE_AND_READ])
    (tmp_path / "work").mkdir()
    run = run_tutorial(notebook, tmp_path / "work")
    assert run.foreign_reads == ()
    assert run.generated == ("signal.json",)
    printed, shown = run.outputs[1].split("\n", 1)
    assert printed == f"{WORKDIR_PLACEHOLDER}/signal.json"
    namespace: dict[str, object] = {}
    exec(_GENERATE, namespace)  # noqa: S102  # the same cell, run here as the expected value
    signal = namespace["signal"]
    assert isinstance(signal, SyntheticSignal)
    assert shown == repr(signal.values)
    assert run.outputs[0] == ""
    assert _check(notebook, tmp_path / "work") == []


def test_a_cell_that_raises_names_the_notebook_and_the_cell(tmp_path: Path) -> None:
    notebook = _notebook(tmp_path, "broken.ipynb", ["x = 1", "x / 0", "y = 2"])
    (tmp_path / "work").mkdir()
    with pytest.raises(ZeroDivisionError) as raised:
        run_tutorial(notebook, tmp_path / "work")
    assert raised.value.__notes__ == ["tutorial broken.ipynb failed in code cell 2"]


def test_a_read_of_a_file_the_notebook_did_not_generate_is_foreign(tmp_path: Path) -> None:
    outside = tmp_path / "measured.csv"
    outside.write_text("1,2\n", encoding="utf-8")
    (tmp_path / "work").mkdir()
    planted = tmp_path / "work" / "planted.csv"
    planted.write_text("3,4\n", encoding="utf-8")
    cells = [
        f"from pathlib import Path\nPath({str(outside)!r}).read_text(encoding='utf-8')",
        "Path('planted.csv').read_text(encoding='utf-8')",
        "Path('own.csv').write_text('5', encoding='utf-8')",
        "Path('own.csv').read_text(encoding='utf-8')",
    ]
    notebook = _notebook(tmp_path, "reads.ipynb", cells)
    run = run_tutorial(notebook, tmp_path / "work")
    assert run.foreign_reads == (str(outside.resolve()), str(planted.resolve()))
    assert run.outputs == ("'1,2\\n'", "'3,4\\n'", "1", "'5'")
    assert run.generated == ("own.csv",)


def test_an_unseeded_draw_makes_the_second_run_differ(tmp_path: Path) -> None:
    cells = ["import numpy as np", "float(np.random.default_rng().standard_normal())"]
    notebook = _notebook(tmp_path, "unseeded.ipynb", cells)
    assert _check(notebook, tmp_path) == ["unseeded.ipynb: a second run gives other outputs"]


def test_a_low_level_open_for_writing_counts_as_generated(tmp_path: Path) -> None:
    cells = [
        "import os",
        "fd = os.open('raw.bin', os.O_WRONLY | os.O_CREAT); os.write(fd, b'1'); os.close(fd)",
        "fd = os.open('raw.bin', os.O_RDONLY); data = os.read(fd, 1); os.close(fd); data",
    ]
    notebook = _notebook(tmp_path, "low.ipynb", cells)
    (tmp_path / "work").mkdir()
    run = run_tutorial(notebook, tmp_path / "work")
    assert (run.foreign_reads, run.generated, run.outputs[-1]) == ((), ("raw.bin",), "b'1'")


def test_a_file_renamed_into_place_or_written_outside_the_folder_is_generated(
    tmp_path: Path,
) -> None:
    cells = [
        "import os, tempfile\nfrom pathlib import Path",
        "Path('part.tmp').write_text('6', encoding='utf-8'); os.replace('part.tmp', 'final.txt')",
        "Path('final.txt').read_text(encoding='utf-8')",
        "elsewhere = Path(tempfile.mkdtemp()) / 'store.txt'; elsewhere.write_text('7')",
        "elsewhere.read_text()",
        f"os.rename({str(tmp_path / 'measured.csv')!r}, 'moved.csv')",
        "Path('moved.csv').read_text()",
    ]
    (tmp_path / "measured.csv").write_text("8", encoding="utf-8")
    notebook = _notebook(tmp_path, "store.ipynb", cells)
    (tmp_path / "work").mkdir()
    run = run_tutorial(notebook, tmp_path / "work")
    moved = str((tmp_path / "work" / "moved.csv").resolve())
    assert run.foreign_reads == (moved,)
    assert run.outputs[2::2] == ("'6'", "'7'", "'8'")
    assert run.generated == ("final.txt", "part.tmp")
