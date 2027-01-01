"""The `sf` script, its start-up cost and its generated command table.

`sf --help` and `sf <group> --help` answer fast and import no heavy library. The tests run
the installed console script and compare the checked-in command table with the registered steps.

A wall time stored on one machine says nothing about another, so what is held to a limit of 10 %
here is the number of modules `sf --help` loads, which does not depend on the machine.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Final

import pytest

from spectrafit.cli._commands import COMMAND_ALIASES, command_entry
from spectrafit.cli._manifest import MANIFEST
from spectrafit.steps import UNITS, registered_steps

pytestmark = [pytest.mark.structural]
"""Import footprints and wall time: inside mutmut's copy every module imports mutmut."""

REPO: Final = Path(__file__).resolve().parents[1]
STALE_CHECK: Final = "python -m tools.gen_doors --check"
HEAVY: Final = ("matplotlib", "h5py", "pdfplumber", "arviz", "fastmcp")
GROUPS: Final = sorted(
    {
        *UNITS,
        "config",
        *(w for w, a in COMMAND_ALIASES.items() if a is not None and not isinstance(a, str)),
    }
)
RUNS: Final = 20
BUDGET_S: Final = 1.0
"""The budget for the median start, in seconds."""
BASELINE_MODULES: Final = 290
"""The modules in `sys.modules` after `sf --help`, with those of the interpreter."""


def _within_ten_percent(count: int, baseline: int) -> bool:
    """Say whether a count is at most 10 % above its baseline.

    Args:
        count (int): The new count.
        baseline (int): The stored one.

    Returns:
        bool: True up to and including 1.1 times the baseline.
    """
    return 10 * count <= 11 * baseline


@pytest.mark.parametrize(
    "args", [["--help"], *([group, "--help"] for group in GROUPS)], ids=" ".join
)
def test_a_help_imports_no_heavy_library(args: list[str]) -> None:
    probe = (
        "import contextlib, io, json, sys\n"
        "from spectrafit.cli import main\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        f"    code = main({args!r})\n"
        f"print(json.dumps([code, [m for m in {HEAVY!r} if m in sys.modules]]))\n"
    )
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert json.loads(done.stdout.splitlines()[-1]) == [0, []]


def test_the_median_start_of_sf_help_is_within_the_budget() -> None:
    script = Path(sys.executable).parent / "sf"
    times: list[float] = []
    for _ in range(RUNS):
        start = time.perf_counter()
        subprocess.run([str(script), "--help"], capture_output=True, check=True)  # noqa: S603  fixed argv
        times.append(time.perf_counter() - start)
    assert statistics.median(times) <= BUDGET_S, sorted(times)


@pytest.mark.parametrize(
    ("count", "within"), [(0, True), (99, True), (110, True), (111, False)], ids=str
)
def test_the_limit_is_ten_percent_above_the_baseline(count: int, *, within: bool) -> None:
    assert _within_ten_percent(count, 100) is within


def test_sf_help_loads_at_most_ten_percent_more_modules_than_the_baseline() -> None:
    probe = (
        "import contextlib, io, sys\n"
        "from spectrafit.cli import main\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    main(['--help'])\n"
        "print(len(sys.modules))\n"
    )
    env = {name: value for name, value in os.environ.items() if not name.startswith("COV")}
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=env
    )
    count = int(done.stdout)
    assert _within_ten_percent(count, BASELINE_MODULES), count


def test_the_distribution_installs_exactly_the_console_script_sf() -> None:
    probe = (
        "import importlib.metadata as m; "
        "print(sorted(e.name for e in m.entry_points(group='console_scripts') "
        "if e.dist.name == 'SpectraFit'))"
    )
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert done.stdout == "['sf']\n"


def test_the_command_table_equals_the_registered_steps() -> None:
    expected = {step.kind: command_entry(step) for step in registered_steps()}
    assert {entry.kind: entry for entry in MANIFEST} == expected
    assert len(MANIFEST) == len(expected)


def test_poe_lint_checks_the_command_table() -> None:
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert STALE_CHECK in config["tool"]["poe"]["tasks"]["lint"]["sequence"]


def _stale_check(root: Path) -> "subprocess.CompletedProcess[str]":
    """Run the command of `poe lint` on a copy of the tree, with the copy's package.

    Args:
        root (Path): The folder of the copy.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    env = {name: value for name, value in os.environ.items() if not name.startswith("COV")}
    env["PYTHONPATH"] = str(root / "src")
    return subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, *STALE_CHECK.split()[1:]],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_stale_command_table_fails_the_check(tmp_path: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__")
    for folder in ("src", "tools", "docs"):
        shutil.copytree(REPO / folder, tmp_path / folder, ignore=ignore)
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    current = _stale_check(tmp_path)
    assert current.returncode == 0, current.stderr
    table = tmp_path / "src" / "spectrafit" / "cli" / "_manifest.py"
    source = table.read_text(encoding="utf-8")
    stale = source.replace('command="', 'command="stale-', 1)
    assert stale != source
    table.write_text(stale, encoding="utf-8")
    done = _stale_check(tmp_path)
    assert done.returncode != 0
    assert "_manifest.py is stale" in done.stderr
