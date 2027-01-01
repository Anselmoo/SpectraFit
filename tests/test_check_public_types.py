"""`pyright --verifytypes` on the names that are fixed from 2.1.0b1, the first beta, on.

The tool runs on this repository and on a copy with planted functions; the locked pyright is a
development dependency that the wheel does not name and that loads nothing when it runs.
"""

import os
import shutil
import subprocess
import sys
import tomllib
import venv
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, Field

import spectrafit as sf
from spectrafit import modules
from tools.check_public_types import (
    Completeness,
    Diagnostic,
    Symbol,
    TypeReport,
    environment,
    exported,
    fixed_names,
    judge,
    main,
    problem,
    run_pyright,
)

pytestmark = [pytest.mark.structural]

REPO: Final = Path(__file__).resolve().parents[1]
PYTHON: Final = Path(sys.executable)
PACKAGES: Final = ("pyright", "nodejs-wheel-binaries")
RETURN: Final = 'Return type is partially unknown\n  Return type is "X"'
PARAMETER: Final = 'Type of parameter "x" is partially unknown\n  Parameter type is "X"'
MISSING: Final = 'Type annotation for parameter "x" is missing'
NO_RETURN: Final = "Return type annotation is missing"
INFERRED: Final = "Type is missing type annotation and could be inferred differently"


NO_PACKAGE: Final = """{
    "generalDiagnostics": [{"message": "No py.typed file found"}],
    "typeCompleteness": {"packageRootDirectory": "", "symbols": []}
}"""


def _symbol(name: str, state: str, *messages: str) -> Symbol:
    return Symbol(
        name=name,
        isTypeKnown=state == "known",
        isTypeAmbiguous=state == "ambiguous",
        diagnostics=tuple(Diagnostic(message=message) for message in messages),
    )


def test_every_fixed_name_has_a_known_type(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    fixed = len(sf.__all__) - 1 + len(modules.__all__)
    assert capsys.readouterr().out == f"{fixed} fixed names: {fixed} known, 0 failed\n"


def test_the_fixed_names_are_the_exported_ones() -> None:
    public = [f"spectrafit.{name}" for name in sf.__all__ if name != "__version__"]
    public += [f"spectrafit.modules.{name}" for name in modules.__all__]
    assert list(fixed_names(REPO / "src" / "spectrafit")) == public
    assert exported("x = 1\n") == ()


def _environment_with(package: Path, folder: Path) -> Path:
    """Make an environment that holds a package of its own and the locked dependencies.

    Args:
        package (Path): The package to copy.
        folder (Path): Where the environment goes.

    Returns:
        Path: The copied package; the interpreter is ``folder / "bin" / "python"``.
    """
    venv.create(folder, with_pip=False, symlinks=True)
    [site] = folder.glob("lib/python*/site-packages")
    locked = Path(pytest.__file__).parents[1]
    (site / "locked.pth").write_text(f"{locked}\n", encoding="utf-8")
    copy = site / package.name
    shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__"))
    return copy


def test_a_planted_function_without_annotations_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fixed name without annotations fails; the same function below a submodule does not."""
    copy = _environment_with(REPO / "src" / "spectrafit", tmp_path / "env")
    bare = '\n\ndef planted(x):\n    """Return x."""\n    return x\n'
    door, below = copy / "__init__.py", copy / "steps" / "files.py"
    below.write_text(below.read_text(encoding="utf-8") + bare, encoding="utf-8")
    python = ["--python", str(tmp_path / "env" / "bin" / "python")]
    assert main(python) == 0, capsys.readouterr().out
    source = door.read_text(encoding="utf-8")
    listed = source.replace("__all__ = [", '__all__ = [\n    "planted",', 1)
    assert listed != source
    door.write_text(listed + bare, encoding="utf-8")
    capsys.readouterr()
    assert main(python) == 1
    found = [line for line in capsys.readouterr().out.splitlines() if line.startswith("spectrafit")]
    assert found == [f"spectrafit.planted: unknown or partially unknown; {MISSING}; {NO_RETURN}"]


@pytest.mark.parametrize(
    ("symbol", "why"),
    [
        (_symbol("a", "known"), None),
        (_symbol("a", "ambiguous"), "ambiguous"),
        (
            _symbol("a", "ambiguous", RETURN, PARAMETER),
            'ambiguous; Return type is partially unknown; Type of parameter "x" is partially',
        ),
        (_symbol("a", "ambiguous", INFERRED), f"ambiguous; {INFERRED}"),
        (
            _symbol("a", "ambiguous", RETURN, INFERRED),
            "ambiguous; Return type is partially unknown",
        ),
        (_symbol("a", "unknown", MISSING), f"unknown or partially unknown; {MISSING}"),
        (_symbol("a", "unknown", RETURN), "unknown or partially unknown; Return type is"),
        (_symbol("a", "unknown"), "unknown or partially unknown"),
        (None, "not in pyright's report"),
    ],
    ids=[
        "known",
        "ambiguous class",
        "ambiguous through its types",
        "ambiguous itself",
        "ambiguous both ways",
        "bare",
        "partially unknown",
        "unknown class",
        "not reported",
    ],
)
def test_only_a_known_type_passes(symbol: Symbol | None, why: str | None) -> None:
    found = problem(symbol)
    if why is None:
        assert found is None
    else:
        assert found is not None
        assert found.startswith(why)


def test_each_failing_name_is_named_once() -> None:
    report = TypeReport(
        typeCompleteness=Completeness(
            packageRootDirectory="/x", symbols=(_symbol("a", "known"), _symbol("b", "unknown"))
        )
    )
    assert judge(report, ["a", "b", "c"]) == (
        "b: unknown or partially unknown",
        "c: not in pyright's report",
    )


@pytest.mark.parametrize(
    ("stdout", "reason"),
    [
        ("", "pyright gave no report (exit 3): node broke"),
        (
            NO_PACKAGE,
            "pyright did not read spectrafit: No py.typed file found",
        ),
    ],
    ids=["no output", "no package"],
)
def test_without_a_report_the_check_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stdout: str, reason: str
) -> None:
    def broken(
        arguments: list[str], python: Path, cwd: Path | None = None
    ) -> "subprocess.CompletedProcess[str]":
        del python, cwd
        return subprocess.CompletedProcess(arguments, 3, stdout, "node broke")

    monkeypatch.setattr("tools.check_public_types.run_pyright", broken)
    assert main([]) == 2
    assert capsys.readouterr().err == f"{reason}\n"


def test_pyright_runs_from_the_locked_wheels_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No download: nothing reaches the cache, and a variable that asks for another is dropped."""
    for name in ("HOME", "XDG_CACHE_HOME", "PYRIGHT_PYTHON_CACHE_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PYRIGHT_PYTHON_FORCE_VERSION", "1.1.400")
    monkeypatch.setenv("PYRIGHT_PYTHON_NODEJS_WHEEL", "0")
    done = run_pyright(["--version"], PYTHON)
    assert (done.returncode, done.stdout) == (0, f"pyright {version('pyright')}\n"), done.stderr
    assert list(tmp_path.iterdir()) == []
    given = {name for name in environment(PYTHON, os.environ) if "PYRIGHT" in name}
    assert given == {"PYRIGHT_PYTHON_IGNORE_WARNINGS"}


class _File(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    hash: str


class _Package(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    version: str
    wheels: tuple[_File, ...] = ()


class _Lock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    packages: tuple[_Package, ...] = Field(alias="package")


def test_the_lock_pins_pyright_and_its_node_by_hash() -> None:
    lock = _Lock.model_validate(tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8")))
    locked = {package.name: package for package in lock.packages if package.name in PACKAGES}
    assert sorted(locked) == sorted(PACKAGES)
    for name, package in locked.items():
        assert package.version == version(name)
        assert package.wheels
        assert all(wheel.hash.startswith("sha256:") for wheel in package.wheels)


def test_the_wheel_does_not_name_pyright(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None
    subprocess.run(  # noqa: S603  fixed argv
        [uv, "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=REPO,
        capture_output=True,
        check=True,
    )
    [path] = tmp_path.glob("*.whl")
    with zipfile.ZipFile(path) as wheel:
        [name] = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = wheel.read(name).decode("utf-8").lower()
        assert not [n for n in wheel.namelist() if "pyright" in n or "nodejs" in n]
    head = metadata.partition("\n\n")[0]
    assert "requires-dist: pydantic" in head
    assert "pyright" not in head
    assert "nodejs" not in head
