"""The distribution and the repository rules: version, one package, coverage floor, linters.

The tests read `pyproject.toml` and run the locked `uv`, `ruff`, `ty` and `coverage`, each on
the repository or on a planted copy in a temporary folder.
"""

import os
import re
import shutil
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Final

import pytest
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, TypeAdapter

import spectrafit

pytestmark = []

REPO: Final = Path(__file__).resolve().parents[1]
BIN: Final = Path(sys.executable).parent
"""The folder of the locked environment's `ruff`, `ty` and `coverage`."""
COVERAGE_FLOOR: Final = 95


class _Report(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    fail_under: int


class _Coverage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    report: _Report


class _Lint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    select: tuple[str, ...]


class _Ruff(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    lint: _Lint


class _TyRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    all: str


class _TySource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    include: tuple[str, ...]


class _Ty(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    rules: _TyRules
    src: _TySource


class _IniOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    testpaths: tuple[str, ...]
    doctest_optionflags: str


class _Pytest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    ini_options: _IniOptions


class _Task(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    cmd: str = ""
    sequence: tuple[str | dict[str, str], ...] = ()
    ignore_fail: str | bool = False


class _Poe(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    tasks: dict[str, _Task]


class _Tool(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    coverage: _Coverage
    ruff: _Ruff
    ty: _Ty
    pytest: _Pytest
    poe: _Poe


class _Pyproject(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    tool: _Tool


def _text() -> str:
    return (REPO / "pyproject.toml").read_text(encoding="utf-8")


def _tool() -> _Tool:
    return _Pyproject.model_validate(tomllib.loads(_text())).tool


def _run(*argv: str, cwd: Path) -> "subprocess.CompletedProcess[str]":
    """Run a command without the variables a parent pytest or coverage run leaves behind.

    Args:
        *argv (str): The program and its arguments.
        cwd (Path): The working directory.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("COV_", "COVERAGE_", "PYTEST_"))
    }
    return subprocess.run(  # noqa: S603  fixed argv
        argv, cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def test_version_is_normalised_pep440_of_2_0_0_or_2_1_0() -> None:
    # rrt writes the semver spelling (2.0.0-alpha.1) into pyproject.toml;
    # the built metadata must carry the PEP 440 normal form (2.0.0a1).
    parsed = Version(spectrafit.__version__)
    assert str(parsed) == spectrafit.__version__
    assert parsed.release in {(2, 0, 0), (2, 1, 0)}


def test_version_matches_distribution_metadata() -> None:
    assert version("SpectraFit") == spectrafit.__version__


@pytest.mark.structural
def test_only_the_root_declares_a_project() -> None:
    git = shutil.which("git")
    assert git is not None
    listed = _run(git, "ls-files", "pyproject.toml", "*/pyproject.toml", cwd=REPO)
    declaring = [
        name
        for name in listed.stdout.splitlines()
        if "project" in tomllib.loads((REPO / name).read_text(encoding="utf-8"))
    ]
    assert declaring == ["pyproject.toml"]


@pytest.mark.structural
@pytest.mark.parametrize(
    ("statements", "covered", "code"),
    [(20, 19, 0), (20, 18, 2), (75, 71, 2)],
    ids=["95", "90", "94.67"],
)
def test_coverage_report_fails_below_the_floor(
    tmp_path: Path, statements: int, covered: int, code: int
) -> None:
    """A module of `statements` statements under the repository's coverage configuration."""
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    package = tmp_path / "tools"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    ran = covered - 2  # the `def` line and the call are statements that always run
    body = "".join(f"x{i} = {i}\n" for i in range(ran))
    unrun = "".join(f"    y{i} = {i}\n" for i in range(statements - covered))
    (package / "planted.py").write_text(f"{body}def f():\n{unrun}\n\nx = f\n", encoding="utf-8")
    coverage = str(BIN / "coverage")
    ran_it = _run(coverage, "run", "-m", "tools.planted", cwd=tmp_path)
    assert ran_it.returncode == 0, ran_it.stderr
    report = _run(coverage, "report", cwd=tmp_path)
    assert report.returncode == code, report.stdout


_IGNORE_HEADER: Final = re.compile(r"^\[tool\.ruff\.lint(\.(extend-)?per-file-ignores)?\]$")
_PLAIN_LIST_KEY: Final = re.compile(r"^(extend-)?ignore\s*=")


def _unjustified_ignores(text: str) -> list[str]:
    """List the ruff ignore entries without a comment on their line or the line above.

    Args:
        text (str): The text of a `pyproject.toml`.

    Returns:
        list[str]: ``<line number>: <entry>`` of each unjustified entry.
    """
    found: list[str] = []
    table = ""
    inside = False
    previous = ""
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if line.startswith("["):
            table = line if _IGNORE_HEADER.match(line) else ""
        opens = bool(table) and (
            "per-file-ignores" in table or _PLAIN_LIST_KEY.match(line) is not None
        )
        if opens and "=" in line:
            inside = True
            line = line.split("=", 1)[1].strip()
        if inside:
            entries, _, comment = line.partition("#")
            justified = bool(comment.strip()) or previous.startswith("#")
            if not justified:
                found += [f"{number}: {code}" for code in re.findall(r'"([A-Z]+\d*)"', entries)]
            inside = "]" not in entries
        previous = raw.strip()
    return found


@pytest.mark.structural
def test_every_ruff_ignore_is_justified() -> None:
    text = _text()
    assert _unjustified_ignores(text) == []
    planted = text.replace("ignore = [\n", 'ignore = [\n\n    "E501",\n', 1)
    assert [entry.partition(": ")[2] for entry in _unjustified_ignores(planted)] == ["E501"]


@pytest.mark.parametrize(
    ("toml", "flagged"),
    [
        ('[tool.ruff.lint]\nignore = ["A001"]\n', 1),
        ('[tool.ruff.lint]\n# why\nignore = ["A001"]\n', 0),
        ('[tool.ruff.lint]\nignore = ["A001"]  # why\n', 0),
        ('[tool.ruff.lint]\nignore = [\n    "A001",  # why\n    "A002",\n]\n', 1),
        ('[tool.ruff.lint.per-file-ignores]\n"x.py" = [\n    "A001",\n]\n', 1),
        ('[tool.ruff.lint.per-file-ignores]\n"x.py" = ["A001", "A002"]\n', 2),
        ('[tool.ruff.lint]\nselect = ["ALL"]\n', 0),
        ('[tool.other]\nignore = ["A001"]\n', 0),
    ],
)
def test_the_justification_reader_finds_every_uncommented_entry(toml: str, flagged: int) -> None:
    assert len(_unjustified_ignores(toml)) == flagged


def _planted_src(tmp_path: Path, module: str) -> Path:
    """Copy `src` and the project file, and plant one module into the copied package.

    Args:
        tmp_path (Path): The folder of the copy.
        module (str): The source of the planted module.

    Returns:
        Path: The planted module.
    """
    shutil.copy(REPO / "pyproject.toml", tmp_path)
    shutil.copytree(REPO / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    planted = tmp_path / "src" / "spectrafit" / "planted.py"
    planted.write_text(module, encoding="utf-8")
    return planted


class _RuffFinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    code: str


def _ruff_codes(planted: Path, cwd: Path) -> tuple[int, set[str]]:
    """Run `ruff check` with the project's configuration on one planted module.

    Args:
        planted (Path): The module.
        cwd (Path): The folder with the copied `pyproject.toml`.

    Returns:
        tuple[int, set[str]]: The exit code and the codes of the rules that found something.
    """
    ruff = (str(BIN / "ruff"), "check", "--no-cache", "--output-format", "json")
    done = _run(*ruff, str(planted), cwd=cwd)
    findings = TypeAdapter(tuple[_RuffFinding, ...]).validate_json(done.stdout)
    return done.returncode, {finding.code for finding in findings}


@pytest.mark.structural
def test_ty_fails_on_a_planted_error(tmp_path: Path) -> None:
    """A type error in a module of a copy of `src` fails `ty check`; ruff does not see it."""
    typed = '"""Planted."""\n\n\ndef f() -> int:\n    """Return one."""\n    return {}\n'
    planted = _planted_src(tmp_path, typed.format("1"))
    ty = (str(BIN / "ty"), "check", "--python", sys.prefix, "src")
    assert _run(*ty, cwd=tmp_path).returncode == 0
    planted.write_text(typed.format('"no"'), encoding="utf-8")
    done = _run(*ty, cwd=tmp_path)
    assert done.returncode == 1
    assert "planted.py" in done.stdout


@pytest.mark.structural
def test_poe_test_collects_the_doctests_of_src() -> None:
    """The doctests run as the last step of `poe test`, in a pytest process of their own.

    `poe doctest` stands in the place of `src` in `testpaths`, so mutmut and the
    parallel passes collect no examples.
    """
    tool = _tool()
    assert tool.poe.tasks["test"].sequence[-1] == {"ref": "doctest"}
    command = tool.poe.tasks["doctest"].cmd.split()
    assert command[0] == "pytest"
    assert "--doctest-modules" in command
    assert command[-1] == "src/spectrafit"


BREAK: Final = "no v1 configuration, option name, output file or Python call works in 2.0"
PIN: Final = "pins `SpectraFit<2`"


def _release_notes(changelog: str) -> list[str]:
    """Give the `[2.0.0a1]` and `[2.1.0]` sections of a changelog, else its `[Unreleased]` one.

    The first is what a user of version 1 meets first in public, the second the first finished
    version 2. Any other section, such as `[2.1.0b1]`, stands for neither.

    Args:
        changelog (str): The text of the changelog.

    Returns:
        list[str]: The sections; empty when there is none of the three.
    """
    parts = re.split(r"^## +", changelog, flags=re.MULTILINE)[1:]
    sections: dict[str, str] = {
        str(part).split("]")[0].removeprefix("["): str(part) for part in parts
    }
    released = [sections[name] for name in ("2.0.0a1", "2.1.0") if name in sections]
    return released or [sections[name] for name in ("Unreleased",) if name in sections]


def _states_break_with_pin(changelog: str) -> bool:
    """Tell whether every section of the release notes states the break with v1 and the pin.

    Args:
        changelog (str): The text of the changelog.

    Returns:
        bool: Whether there is a section and both stand in each.
    """
    notes = [" ".join(section.split()) for section in _release_notes(changelog)]
    return bool(notes) and all(BREAK in text and PIN in text for text in notes)


@pytest.mark.parametrize(
    ("changelog", "passes"),
    [
        (f"## [Unreleased]\n\n- {BREAK}; whoever needs v1\n  {PIN}.\n", True),
        (f"## [Unreleased]\n\n- {BREAK}.\n", False),
        (f"## [Unreleased]\n\n- Whoever needs v1 {PIN}.\n", False),
        (f"## [Unreleased]\n\n- {BREAK}; whoever needs v1 pins `SpectraFit<2.1`.\n", False),
        (f"## [2.0.0a1] - 2027-01-01\n\n- {BREAK}; v1 {PIN}.\n\n## [1.5.2]\n", True),
        (f"## [Unreleased]\n\n- {BREAK}; v1 {PIN}.\n\n## [2.0.0a1]\n\n- Done.\n", False),
        (f"## [2.1.0]\n\n- Done.\n\n## [2.0.0a1]\n\n- {BREAK}; v1 {PIN}.\n", False),
        (f"## [Unreleased]\n\n- New.\n\n## [2.0.0a1]\n\n- {BREAK}; v1 {PIN}.\n", True),
        (f"## [2.1.0b1]\n\n- {BREAK}; v1 {PIN}.\n", False),
        (f"## [Unreleased]\n\n- New.\n\n## [1.5.2]\n\n- {BREAK}; v1 {PIN}.\n", False),
        ("", False),
    ],
)
def test_the_release_notes_check_on_planted_texts(changelog: str, *, passes: bool) -> None:
    assert _states_break_with_pin(changelog) is passes


def test_the_release_notes_state_the_break_with_v1_and_the_pin() -> None:
    """Before the release the text stands in the `[Unreleased]` section."""
    assert _states_break_with_pin((REPO / "CHANGELOG.md").read_text(encoding="utf-8"))
