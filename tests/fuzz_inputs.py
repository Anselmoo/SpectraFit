"""What every reader fuzz test shares: kept seeds, edits of them, and the watch on writes.

`edited` changes a file of ``tests/fuzz-seeds/<reader>/`` at random places.
`isolated` runs one example with fresh working and temporary directories and fails it if the
reader leaves, changes or removes anything there.
"""

import functools
import gc
import os
import tempfile
from collections.abc import Callable, Generator
from contextlib import chdir, contextmanager
from pathlib import Path
from typing import Final

from hypothesis import strategies as st

SEED_ROOT: Final = Path(__file__).parent / "fuzz-seeds"
_EDITS: Final = ("flip", "insert", "delete", "truncate", "duplicate", "token")
_TOKENS: Final = (
    b"1" * 5000,
    b"[" * 3000 + b"]" * 3000,
    b'{"a":' * 3000,
    b"{a=" * 3000,
    b"1e999",
    b"-1e999",
    b'"\\ud800"',
    b"\xff\xfe",
    b"\x00",
    b"null",
    b"nan",
    b'"',
    b"\n",
    b"http://[::1",
    b"../",
    b"x" * 140_000,
)
"""Texts that broke a parser once or sit at one of its limits: an integer of more digits than
`int` converts, nesting beyond the recursion limit, a cell over the csv limit."""

type Tree = dict[str, tuple[int, bytes]]


def seeds(reader: str) -> tuple[bytes, ...]:
    """Read the kept seeds of a reader.

    Args:
        reader (str): Its folder under ``tests/fuzz-seeds/``.

    Returns:
        tuple[bytes, ...]: The files' bytes in name order, at least one.
    """
    found = tuple(path.read_bytes() for path in sorted((SEED_ROOT / reader).iterdir()))
    assert found, f"no seed for {reader}"
    return found


def seed_files(*readers: str) -> tuple[Path, ...]:
    """Return the kept seed files of some readers, one test case each.

    `poe fuzz` replays each file as it is in a test named ``test_seed_replays_in_poe_fuzz``;
    `tests/test_reader_inventory.py` compares those cases with the files.

    Args:
        readers (str): Folders under ``tests/fuzz-seeds/``.

    Returns:
        tuple[Path, ...]: The files, folder by folder in name order, at least one.
    """
    found = tuple(path for reader in readers for path in sorted((SEED_ROOT / reader).iterdir()))
    assert found, f"no seed for {readers}"
    return found


def seed_id(path: Path) -> str:
    """Return the case id of one seed file, ``folder/file``."""
    return f"{path.parent.name}/{path.name}"


@st.composite
def edited(draw: st.DrawFn, bases: tuple[bytes, ...]) -> bytes:
    """Pick a seed and apply 1 to 8 random edits.

    Args:
        draw (st.DrawFn): Given by Hypothesis.
        bases (tuple[bytes, ...]): The seeds.

    Returns:
        bytes: The edited bytes.
    """
    data = bytearray(draw(st.sampled_from(bases)))
    for _ in range(draw(st.integers(1, 8))):
        at = draw(st.integers(0, len(data)))
        match draw(st.sampled_from(_EDITS)):
            case "flip" if at < len(data):
                data[at] ^= draw(st.integers(1, 255))
            case "insert":
                data[at:at] = draw(st.binary(min_size=1, max_size=8))
            case "delete":
                del data[at : at + draw(st.integers(1, 8))]
            case "truncate":
                del data[at:]
            case "duplicate":
                data[at:at] = data[at : at + draw(st.integers(1, 64))]
            case _:
                end = at + draw(st.integers(0, 8))
                data[at:end] = draw(st.sampled_from(_TOKENS))
    return bytes(data)


def tree(root: Path) -> Tree:
    """Record every path below a folder.

    Args:
        root (Path): The folder.

    Returns:
        Tree: Relative path to the time of the last write and the bytes; a folder has neither,
            since a temporary file made and removed in it changes its time.
    """
    return {
        path.relative_to(root).as_posix(): (path.stat().st_mtime_ns, path.read_bytes())
        if path.is_file()
        else (0, b"")
        for path in root.rglob("*")
    }


@contextmanager
def unchanged(root: Path) -> Generator[None]:
    """Fail when the block changes anything below a folder, also when the block raises.

    Args:
        root (Path): The folder.

    Yields:
        None: While the folder is watched.
    """
    before = tree(root)
    try:
        yield
    finally:
        after = tree(root)
        names = before.keys() | after.keys()
        changed = {name for name in names if before.get(name) != after.get(name)}
        assert changed == set(), f"the reader changed {sorted(changed)}"


@contextmanager
def _fresh_folders() -> Generator[Path]:
    """Make a working and a temporary directory of this process, and of its children.

    Yields:
        Path: The folder that holds both.
    """
    variable, before = "TMPDIR", tempfile.tempdir
    given = os.environ.get(variable)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        for name in ("work", "temp"):
            (root / name).mkdir()
        try:
            tempfile.tempdir = os.environ[variable] = str(root / "temp")
            with chdir(root / "work"):
                yield root
        finally:
            tempfile.tempdir = before
            if given is None:
                del os.environ[variable]
            else:
                os.environ[variable] = given


@contextmanager
def no_collection() -> Generator[None]:
    """Hold back the cyclic garbage collector while a reader runs.

    Input nested beyond the recursion limit leaves no stack for the finalizers of objects that
    other tests left behind, and pytest cannot even name them then. Outside the block they run
    with a full stack, so a real leak still fails with its cause.

    Yields:
        None: While the collector waits.
    """
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


def isolated[**P, R](check: Callable[P, R]) -> Callable[P, R]:
    """Run a check so that a file it leaves in its working or temporary directory fails it.

    Args:
        check (Callable[P, R]): Reads one input. The files it makes for the reader belong in
            a `tempfile.TemporaryDirectory`, watched with `unchanged` during the read.

    Returns:
        Callable[P, R]: The same check, watched, with what it returns.
    """

    @functools.wraps(check)
    def watched(*args: P.args, **kwargs: P.kwargs) -> R:
        with _fresh_folders() as root, unchanged(root), no_collection():
            return check(*args, **kwargs)

    return watched
