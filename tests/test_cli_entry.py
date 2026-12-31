"""The console script `sf` runs the Typer app, and `import spectrafit` stays free of it.

Typer is a runtime dependency imported only by `spectrafit/cli/_adapter.py`. A fresh
interpreter that imports `spectrafit` must load no typer, click or rich; `sf --help` and a
command's ``--help`` must load no unit module (timing not measured here).
"""

import inspect
import json
import os
import shutil
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Final

import pytest
import typer

from spectrafit import cli
from spectrafit.cli import _adapter
from spectrafit.cli import _exit_codes as codes

REPO: Final = Path(__file__).resolve().parents[1]
CLI_DEPENDENCIES: Final = ("typer", "typer._click", "click", "rich", "shellingham")
pytestmark = pytest.mark.structural
"""Import footprints and the build files: inside mutmut's copy every module imports mutmut."""

UNIT_MODULES: Final = (
    "matplotlib",
    "fastmcp",
    "numpy",
    "spectrafit.report",
    "spectrafit.prep",
    "spectrafit.fitting",
    "spectrafit.model",
)


def _scripts() -> dict[str, str]:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert isinstance(project, dict)
    scripts = project["scripts"]
    assert isinstance(scripts, dict)
    return {str(name): str(target) for name, target in scripts.items()}


def test_exactly_one_console_script_runs_the_typer_app() -> None:
    assert _scripts() == {"sf": "spectrafit.cli:main"}
    assert cli.main is _adapter.main
    assert isinstance(cli.app, typer.Typer)
    assert inspect.signature(cli.main).return_annotation in {int, "int"}


def test_the_installed_distribution_declares_only_sf() -> None:
    names = sorted(
        entry.name
        for entry in metadata.entry_points(group="console_scripts")
        if entry.dist is not None and entry.dist.name == "SpectraFit"
    )
    assert names == ["sf"]


def _loaded_after(code: str) -> list[str]:
    """Run code in a fresh interpreter and list the watched modules it loaded.

    Args:
        code (str): Python statements; stdout is discarded.

    Returns:
        list[str]: The watched module names present in `sys.modules` afterwards.
    """
    watched = (*CLI_DEPENDENCIES, *UNIT_MODULES)
    probe = (
        "import contextlib, io, json, sys\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        + "".join(f"    {line}\n" for line in code.splitlines())
        + f"print(json.dumps(sorted(m for m in {watched!r} if m in sys.modules)))\n"
    )
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert isinstance(found, list)
    return [str(name) for name in found]


def test_importing_spectrafit_loads_no_cli_dependency() -> None:
    loaded = _loaded_after(
        "import spectrafit\n"
        "hasattr(spectrafit, '__wrapped__')\n"
        "hasattr(spectrafit, 'fitting')\n"
        "from spectrafit import errors"
    )
    assert [name for name in loaded if name in CLI_DEPENDENCIES] == []
    assert [name for name in loaded if name in UNIT_MODULES] == []


@pytest.mark.parametrize(
    "args", [["--help"], ["report", "build-report", "--help"]], ids=["sf", "command"]
)
def test_help_loads_no_unit_module(args: list[str]) -> None:
    loaded = _loaded_after(f"from spectrafit.cli import main\nmain({args!r})")
    assert "typer" in loaded
    assert [name for name in loaded if name in UNIT_MODULES] == []


def test_python_dash_m_spectrafit_runs_the_cli() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "spectrafit", "--help"], capture_output=True, text=True, check=False
    )
    assert done.returncode == codes.OK
    assert done.stdout.startswith("Usage: sf ")


_UNIT_WALK: Final = (
    "import importlib, json, pkgutil, sys\n"
    "from spectrafit.steps import UNIT_PACKAGE\n"
    "for package in UNIT_PACKAGE.values():\n"
    "    root = importlib.import_module('spectrafit.' + package)\n"
    "    for info in pkgutil.walk_packages(root.__path__, root.__name__ + '.'):\n"
    "        if not info.name.endswith('__main__'):\n"
    "            importlib.import_module(info.name)\n"
    f"print(json.dumps(sorted(m for m in {CLI_DEPENDENCIES!r} if m in sys.modules)))\n"
)


def _cli_dependencies_of_the_units(source: Path) -> list[str]:
    """Import every module of the eight unit packages in a fresh interpreter.

    Args:
        source (Path): The folder that holds the `spectrafit` package to import; it comes
            first on the module path, before the installed one.

    Returns:
        list[str]: The CLI dependencies in `sys.modules` afterwards.
    """
    env = {**os.environ, "PYTHONPATH": str(source)}
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-c", _UNIT_WALK], capture_output=True, text=True, check=True, env=env
    )
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert isinstance(found, list)
    return [str(name) for name in found]


def test_no_module_of_a_unit_package_loads_a_cli_dependency() -> None:
    assert _cli_dependencies_of_the_units(REPO / "src") == []


@pytest.mark.parametrize("name", ["rich", "shellingham", "typer._click"])
def test_a_unit_module_that_loads_a_cli_dependency_at_run_time_is_caught(
    tmp_path: Path, name: str
) -> None:
    shutil.copytree(
        REPO / "src" / "spectrafit",
        tmp_path / "spectrafit",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    planted = tmp_path / "spectrafit" / "prep" / "mask.py"
    planted.write_text(
        planted.read_text(encoding="utf-8")
        + f"\nimport importlib\nimportlib.import_module({name!r})\n",
        encoding="utf-8",
    )
    assert name in _cli_dependencies_of_the_units(tmp_path)


def test_the_app_runs_outside_typer_standalone_mode(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--no-such-option"]) == codes.USAGE
    assert capsys.readouterr().err.startswith("Usage error: ")


def _ruff(folder: Path, *args: str) -> "subprocess.CompletedProcess[str]":
    ruff = str(Path(sys.executable).parent / "ruff")
    return subprocess.run(  # noqa: S603  fixed argv
        [ruff, "check", "--no-cache", *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ruff_finds_no_banned_import_in_src() -> None:
    done = _ruff(REPO, "--select", "TID251", "src")
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize("name", ["argparse", "click"])
def test_a_planted_parser_import_is_banned(tmp_path: Path, name: str) -> None:
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    for package in ("prep", "fitting"):
        folder = tmp_path / "src" / "spectrafit" / package
        folder.mkdir(parents=True)
        (folder / "planted.py").write_text(f'"""Planted."""\n\nimport {name}\n', encoding="utf-8")
    done = _ruff(tmp_path, "--select", "TID251", "--output-format", "concise", "src")
    assert done.returncode != 0
    flagged = sorted(line.split(":")[0] for line in done.stdout.splitlines() if "planted" in line)
    assert flagged == ["src/spectrafit/fitting/planted.py", "src/spectrafit/prep/planted.py"]


@pytest.mark.parametrize(
    "args",
    [
        ["project", "--help"],
        ["project"],
        ["--debug", "project", "--help"],
        ["report", "build-report", "--help"],
        ["--help"],
    ],
    ids=" ".join,
)
def test_a_help_and_a_cached_command_use_the_cached_application(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    def tripwire() -> tuple[()]:
        pytest.fail("the unit modules would be imported")

    monkeypatch.setattr(_adapter, "registered_steps", tripwire)
    assert _adapter._application_for(args) is _adapter.app  # noqa: SLF001  the choice is the subject


def test_a_command_the_cache_does_not_list_builds_the_application_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[bool] = []

    def none_registered() -> tuple[()]:
        asked.append(True)
        return ()

    monkeypatch.setattr(_adapter, "registered_steps", none_registered)
    assert _adapter._application_for(["project", "planted"]) is not _adapter.app  # noqa: SLF001  the choice is the subject
    assert asked == [True]
