"""`sf --version`: the version of SpectraFit and of spectrafit-core, one line each."""

import importlib.metadata
import json
import subprocess
import sys

import pytest

from spectrafit.cli import main
from spectrafit.fitting._core import CoreEngine

CORE = "spectrafit-core"


def test_the_version_is_one_line_for_spectrafit_and_one_for_the_core(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["--version"])
    shown = capsys.readouterr()
    assert (code, shown.err) == (0, "")
    assert shown.out == (
        f"SpectraFit {importlib.metadata.version('SpectraFit')}\n"
        f"{CORE} {importlib.metadata.version(CORE)}\n"
    )


def test_the_core_version_is_the_one_a_fit_records() -> None:
    assert CoreEngine().info.version == importlib.metadata.version(CORE)


def test_without_the_core_the_version_still_answers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    found = importlib.metadata.version

    def version(name: str) -> str:
        if name == CORE:
            raise importlib.metadata.PackageNotFoundError(name)
        return found(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == f"{CORE} is not installed"


@pytest.mark.structural
def test_the_version_imports_no_unit_and_no_core() -> None:
    probe = (
        "import contextlib, io, json, sys\n"
        "from spectrafit.cli import main\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    code = main(['--version'])\n"
        "heavy = ('spectrafit_core', 'spectrafit.fitting', 'spectrafit.project', 'numpy')\n"
        "print(json.dumps([code, [m for m in heavy if m in sys.modules]]))\n"
    )
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert json.loads(done.stdout) == [0, []]


def test_the_help_of_sf_names_the_version_option(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    assert "--version" in capsys.readouterr().out
