"""The process of a background run: ``python -I -m spectrafit.mcp._run_worker <folder>``.

It reads the `RunRequest` in the folder, runs the view of that step with the handler the blocking
tool would have, and leaves one of two files there, whole or not at all: the output as JSON, or the
error a client may read. Standard input is the line to the server: it ends when the server does, and
then this process stops with everything it started.
"""

import os
import shutil
import signal
import sys
import threading
from pathlib import Path

from spectrafit.errors import SpectraFitError, terminal_traceback, warnings_on_stderr
from spectrafit.mcp._generator import _view_handler
from spectrafit.mcp._runs import ERROR_FILE, OUTPUT_FILE, REQUEST_FILE, RunRequest
from spectrafit.project.recipe import step_class
from spectrafit.project.session import open_project
from spectrafit.project.settings import apply_log_level
from spectrafit.project.store import temporary_beside
from spectrafit.steps.paths import PathPolicy


def run_request(folder: Path) -> None:
    """Run the step of a request and write its output or its error.

    Args:
        folder (Path): The folder of the run.
    """
    try:
        request = RunRequest.model_validate_json((folder / REQUEST_FILE).read_bytes())
        step_cls = step_class(request.kind)
        root = request.project
        project = None if root is None else open_project(root, policy=PathPolicy.STRICT)
        apply_log_level(root, quiet=True)
        step = step_cls.model_validate(request.parameters)
        output = _view_handler(step_cls, request.kind, project)(step)
        _write(folder / OUTPUT_FILE, output.model_dump_json())
    except SpectraFitError as error:
        _write(folder / ERROR_FILE, str(error))
    except Exception as error:  # noqa: BLE001  # the process boundary: the client gets the class only
        _write(folder / ERROR_FILE, f"the step stopped with an unexpected {type(error).__name__}")
        sys.stderr.write(terminal_traceback(error))


def _write(path: Path, text: str) -> None:
    part = temporary_beside(path)
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def _stop_with_the_server(folder: Path) -> None:
    """Wait for the end of standard input, then remove the folder and kill this process group.

    Args:
        folder (Path): The folder of the run, which a killed server leaves behind.
    """
    while os.read(sys.stdin.fileno(), 1):
        pass
    shutil.rmtree(folder, ignore_errors=True)
    if sys.platform != "win32" and os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(1)


def main(folder: Path) -> None:
    """Run one request, and stop at once when the server ends.

    Args:
        folder (Path): The folder of the run.
    """
    threading.Thread(target=_stop_with_the_server, args=(folder,), daemon=True).start()
    with warnings_on_stderr():
        run_request(folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
