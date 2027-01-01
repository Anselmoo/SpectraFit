"""The library writes nothing to the terminal.

The report hook of `tests/conftest.py` checks every test; here it
is shown to fail a planted write, run by a pytest of its own on a copy of the library.

A program that imports the library sees none of its log records until it sets up `logging`: the
package gives its logger a `logging.NullHandler`. The programs of the package, ``sf`` and
``python -m spectrafit.mcp``, show the warnings on standard error.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Final

import pytest

from spectrafit.errors import warnings_on_stderr

pytestmark = [pytest.mark.structural]
"""Ruff and a copy of the tree: inside mutmut's copy the tree is mutated."""

REPO: Final = Path(__file__).resolve().parents[1]
CLI_ADAPTER: Final = "src/spectrafit/cli/_adapter.py"
RATCHET: Final = REPO / "tests" / "terminal-ratchet.toml"
MOST_FILES: Final = 47
MOST_TESTS: Final = 19
"""The rows of the ratchet. Lower them when a row goes; never raise them."""


def _run(*argv: str, cwd: Path, path: Path | None = None) -> "subprocess.CompletedProcess[str]":
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")}
    if path is not None:
        env["PYTHONPATH"] = str(path)
    return subprocess.run(  # noqa: S603  fixed argv
        argv, cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def test_ruff_finds_no_print_in_src() -> None:
    ruff = str(Path(sys.executable).parent / "ruff")
    done = _run(ruff, "check", "--no-cache", "--ignore-noqa", "--select", "T20", "src", cwd=REPO)
    assert done.returncode == 0, done.stdout


def test_no_file_below_src_may_print_but_the_cli_adapter() -> None:
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    ignores = config["tool"]["ruff"]["lint"]["per-file-ignores"]
    printing = [
        pattern
        for pattern, codes in ignores.items()
        if pattern.startswith("src/") and any(str(code).startswith("T2") for code in codes)
    ]
    assert printing in ([], [CLI_ADAPTER])


_PLANTED_TEST: Final = """\
from spectrafit import errors


def test_calls_the_library() -> None:
    errors.shorten("x")
"""


@pytest.mark.parametrize(
    ("planted", "code"),
    [("", 0), ('sys.stdout.write("x")', 1), ('sys.stderr.write("x")', 1), ("os.write(1, b'x')", 1)],
    ids=["silent", "stdout", "stderr", "descriptor"],
)
def test_a_planted_write_in_a_library_function_fails_the_test(
    tmp_path: Path, planted: str, code: int
) -> None:
    shutil.copytree(
        REPO / "src" / "spectrafit",
        tmp_path / "src" / "spectrafit",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    (tmp_path / "tests").mkdir()
    shutil.copy(REPO / "tests" / "conftest.py", tmp_path / "tests")
    shutil.copy(RATCHET, tmp_path / "tests")
    (tmp_path / "tests" / "test_planted.py").write_text(_PLANTED_TEST, encoding="utf-8")
    if planted:
        module = tmp_path / "src" / "spectrafit" / "errors.py"
        source = module.read_text(encoding="utf-8")
        head = "def shorten("
        start = source.index('"""\n', source.index('"""', source.index(head)) + 3) + 4
        module.write_text(
            f"{source[:start]}    import os, sys\n    {planted}\n{source[start:]}", encoding="utf-8"
        )
    done = _run(
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "tests/test_planted.py",
        cwd=tmp_path,
        path=tmp_path / "src",
    )
    assert done.returncode == code, done.stdout
    assert ("library code logs" in done.stdout) is bool(code)


_WARNS: Final = "import logging; logging.getLogger('spectrafit.x').warning('low %s', 'counts')"
"""A library module that warns."""


def test_the_package_logger_has_one_null_handler() -> None:
    code = (
        "import json, logging, spectrafit\n"
        "handlers = logging.getLogger('spectrafit').handlers\n"
        "print(json.dumps([type(h).__module__ + '.' + type(h).__name__ for h in handlers]))"
    )
    done = _run(sys.executable, "-I", "-c", code, cwd=REPO)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["logging.NullHandler"]


def test_a_library_warning_is_silent_until_the_program_sets_up_logging() -> None:
    silent = _run(sys.executable, "-I", "-c", f"import spectrafit; {_WARNS}", cwd=REPO)
    assert (silent.returncode, silent.stdout, silent.stderr) == (0, "", "")
    code = f"import logging, spectrafit; logging.basicConfig(format='%(message)s'); {_WARNS}"
    asked = _run(sys.executable, "-I", "-c", code, cwd=REPO)
    assert (asked.returncode, asked.stdout, asked.stderr) == (0, "", "low counts\n")


def _project_with_a_torn_log(tmp_path: Path) -> Path:
    root = tmp_path / "p"
    root.mkdir()
    made = _run(sys.executable, "-I", "-m", "spectrafit", "project", "init", str(root), cwd=REPO)
    assert made.returncode == 0, made.stderr
    (root / ".spectrafit" / "operations.jsonl").write_bytes(b'{"torn')
    return root


def test_sf_shows_a_library_warning_on_standard_error(tmp_path: Path) -> None:
    root = _project_with_a_torn_log(tmp_path)
    argv = ("-I", "-m", "spectrafit", "project", "run-states", "--project", str(root))
    done = _run(sys.executable, *argv, cwd=REPO)
    assert done.returncode == 0, done.stderr
    assert "left out a torn last line" in done.stderr
    assert "torn last line" not in done.stdout


def test_the_mcp_program_shows_a_library_warning_on_standard_error() -> None:
    code = (
        "import logging, runpy, spectrafit.mcp\n"
        f"def serve():\n    {_WARNS}\n"
        "spectrafit.mcp.serve = serve\n"
        "runpy.run_module('spectrafit.mcp', run_name='__main__')"
    )
    done = _run(sys.executable, "-I", "-c", code, cwd=REPO)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "low counts\n")


def _bare_logging(monkeypatch: pytest.MonkeyPatch) -> logging.Logger:
    """Take the handlers of pytest and of other tests away, as in a fresh process.

    A plain function, not a fixture: pytest adds its handlers again when the test body starts.

    Args:
        monkeypatch (pytest.MonkeyPatch): Puts them back.

    Returns:
        logging.Logger: The package's logger with its one NullHandler.
    """
    logger = logging.getLogger("spectrafit")
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    monkeypatch.setattr(logger, "handlers", [logging.NullHandler()])
    return logger


def test_the_handler_of_a_program_takes_warnings_only_and_goes_away(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bare_logging = _bare_logging(monkeypatch)
    before = list(bare_logging.handlers)
    with warnings_on_stderr():
        bare_logging.info("quiet")
        bare_logging.warning("loud")
        with warnings_on_stderr():
            bare_logging.error("once")
    assert bare_logging.handlers == before
    bare_logging.warning("after")
    with pytest.raises(KeyError), warnings_on_stderr():
        raise KeyError
    assert bare_logging.handlers == before
    assert capsys.readouterr() == ("", "loud\nonce\n")


@pytest.mark.parametrize("name", ["", "spectrafit"])
def test_a_program_that_set_up_logging_gets_no_second_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    bare_logging = _bare_logging(monkeypatch)
    logging.getLogger(name or None).addHandler(logging.StreamHandler(sys.stderr))
    with warnings_on_stderr():
        bare_logging.warning("loud")
    assert capsys.readouterr() == ("", "loud\n")
