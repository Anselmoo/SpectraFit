"""A project whose state folder holds a named pipe is refused at once.

An archive keeps a named pipe, and opening one for reading waits for a writer that never comes:
``.spectrafit/project.json`` as a pipe stopped every open of the project, the MCP server's too.
Each call runs in a child process with a time limit, since a hang is the fault.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from spectrafit.project.session import (
    STATE_FOLDER,
    ProjectBindingError,
    init_project,
    open_project,
)
from spectrafit.steps.paths import PathPolicy

pytestmark = [
    pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes"),
]

_CHILD: Final = """\
import sys
from pathlib import Path

from spectrafit.errors import SpectraFitError
from spectrafit.project.session import init_project, open_project
from spectrafit.steps.paths import PathPolicy

try:
    if sys.argv[1] == "init":
        init_project(Path(sys.argv[2]))
    else:
        open_project(Path(sys.argv[2]), policy=PathPolicy.STRICT)
except SpectraFitError as error:
    print(error)
"""


def _call(name: str, root: Path) -> str:
    done = subprocess.run(  # noqa: S603  # the interpreter of this run and a fixed script
        [sys.executable, "-c", _CHILD, name, str(root)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return done.stdout


@pytest.mark.parametrize("call", ["init", "open"])
@pytest.mark.parametrize("name", ["project.json", "operations.jsonl", "refs/pipe"])
def test_a_named_pipe_in_the_state_folder_is_refused_and_named(
    tmp_path: Path, call: str, name: str
) -> None:
    init_project(tmp_path)
    pipe = tmp_path / STATE_FOLDER / name
    pipe.parent.mkdir(exist_ok=True)
    pipe.unlink(missing_ok=True)
    os.mkfifo(pipe)
    assert _call(call, tmp_path) == (
        f"'{STATE_FOLDER}/{name}' is neither a file nor a folder. "
        "Next step: remove it, or restore the file from a backup.\n"
    )


def test_a_named_pipe_among_the_step_files_of_an_alpha_project_is_refused(tmp_path: Path) -> None:
    plans = tmp_path / STATE_FOLDER / "plans"
    plans.mkdir(parents=True)
    os.mkfifo(plans / f"{'ab' * 32}.json")
    assert f"the step file {'ab' * 32}.json is no regular file" in _call("init", tmp_path)


def test_a_socket_is_refused_like_a_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    init_project(tmp_path)
    monkeypatch.chdir(tmp_path / STATE_FOLDER)  # the path of a socket is short on every system
    with socket.socket(socket.AF_UNIX) as opened:
        opened.bind("s")
        with pytest.raises(ProjectBindingError, match="s' is neither a file nor a folder"):
            open_project(tmp_path, policy=PathPolicy.STRICT)


def test_plain_files_and_folders_pass(tmp_path: Path) -> None:
    init_project(tmp_path)
    folder = tmp_path / STATE_FOLDER / "refs" / "deeper"
    folder.mkdir(parents=True)
    (folder / "note.txt").write_text("x", encoding="utf-8")
    open_project(tmp_path, policy=PathPolicy.STRICT)


_OBJECT_CHILD: Final = """\
import sys
from pathlib import Path

from spectrafit.project import REGISTRY, RawSignal, SourceFile, content_hash
from spectrafit.project.store import ObjectStore, StoreError

signal = RawSignal(
    source=SourceFile(path="a.txt", sha256="sha256:" + "0" * 64),
    axis_unit="eV",
    value_unit="counts",
    axis=[1.0, 2.0],
    values=[1.0, 2.0],
)
store = ObjectStore(root=Path(sys.argv[2]))
if sys.argv[1] == "id":
    print(store.put(signal))
elif sys.argv[1] == "type":
    print(store.stored_type(content_hash(signal)))
else:
    try:
        if sys.argv[1] == "put":
            store.put(signal)
        else:
            store.get(RawSignal, content_hash(signal), REGISTRY)
    except StoreError as error:
        print(error)
"""


def _object_call(name: str, root: Path) -> str:
    done = subprocess.run(  # noqa: S603  # the interpreter of this run and a fixed script
        [sys.executable, "-c", _OBJECT_CHILD, name, str(root)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return done.stdout


@pytest.mark.parametrize("linked", [False, True])
def test_a_named_pipe_in_place_of_an_object_never_stops_the_program(
    tmp_path: Path, *, linked: bool
) -> None:
    _object_call("id", tmp_path)
    (stored,) = (path for path in tmp_path.rglob("*") if path.is_file())
    stored.unlink()
    if linked:
        os.mkfifo(tmp_path / "elsewhere")
        stored.symlink_to(tmp_path / "elsewhere")
    else:
        os.mkfifo(stored)
    assert "a named pipe, not a file" in _object_call("put", tmp_path)
    assert "a named pipe, not a file" in _object_call("get", tmp_path)
    assert _object_call("type", tmp_path) == "None\n"
