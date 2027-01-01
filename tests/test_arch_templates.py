"""Every `rrt arch new` kind renders code that passes the repository's own gates.

`rrt arch new --check-templates` (in `poe lint`) only renders and compiles. Here each kind is
rendered into a copy of the repository and the rendered files face what a hand-written file
faces: `rrt arch check --strict`, ruff, the docstring, `Any` and dataclass scanners, the
model-config ratchet, the error-hierarchy test and their own tests. The copy comes first on
PYTHONPATH, so the editable install cannot shadow it.
"""

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

REPO = Path(__file__).resolve().parents[1]
BIN = Path(sys.executable).parent
#: Repository tests that cover every model and every exception class of a tree.
TREE_TESTS = ("tests/test_model_config.py", "tests/test_error_hierarchy.py")
#: Files the unit-bound kinds render into the `model` unit for the name `example`.
RENDERED_SRC = (
    "src/spectrafit/model/errors.py",
    "src/spectrafit/model/example.py",
    "src/spectrafit/model/example_input.py",
)
RENDERED_TESTS = (
    "tests/test_mcp_model_example.py",
    "tests/test_model_errors.py",
    "tests/test_model_example.py",
    "tests/test_model_example_input.py",
)
#: Red on purpose until the next steps of the kinds are done (test-first): the error
#: hierarchy pins its classes by name, and a step needs its summary and its `run`.
RED_UNTIL_WRITTEN = (
    "tests/test_error_hierarchy.py::test_the_scan_finds_every_defined_exception",
    "tests/test_model_example.py::test_the_step_has_a_one_sentence_summary",
    "tests/test_model_example.py::test_the_step_runs",
)
_FAILED = re.compile(r"^FAILED (\S+)", re.MULTILINE)
_SUMMARY = re.compile(r"(\d+) passed")


def _copy(tmp_path: Path) -> Path:
    """Copy what the gates need into a fresh directory.

    Args:
        tmp_path (Path): Empty directory to copy into.

    Returns:
        Path: The copy's root.
    """
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy2(REPO / "pyproject.toml", root / "pyproject.toml")
    ignore = shutil.ignore_patterns("__pycache__")
    for name in ("src", "tools", ".rrt"):
        shutil.copytree(REPO / name, root / name, ignore=ignore)
    (root / "tests").mkdir()
    for name in ("conftest.py", "terminal-ratchet.toml", *(Path(test).name for test in TREE_TESTS)):
        shutil.copy2(REPO / "tests" / name, root / "tests" / name)
    return root


def _run(root: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run a command of this environment in the copy, with the copy first on PYTHONPATH.

    Args:
        root (Path): Root of the copy; also the working directory.
        *argv (str): Program name in the venv's bin directory, then its arguments.

    Returns:
        subprocess.CompletedProcess[str]: The finished process with captured output.
    """
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)]),
        "PYTHONUTF8": "1",  # the output of `rrt` has signs a Windows code page lacks
    }
    return subprocess.run(  # noqa: S603  # fixed argv from this venv
        [str(BIN / argv[0]), *argv[1:]],
        cwd=root,
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def _new(root: Path, kind: str, name: str, unit: str | None = None) -> None:
    """Render one kind into the copy and require success.

    Args:
        root (Path): Root of the copy.
        kind (str): Template kind under `.rrt/templates/`.
        name (str): Name passed to `rrt arch new`.
        unit (str | None): Unit for a unit-bound kind.
    """
    extra = ["--unit", unit] if unit is not None else []
    result = _run(root, "rrt", "arch", "new", kind, name, *extra, "--root", str(root))
    assert result.returncode == 0, result.stdout + result.stderr


def _assert_ok(result: subprocess.CompletedProcess[str]) -> None:
    """Require a zero exit and show the output otherwise.

    Args:
        result (subprocess.CompletedProcess[str]): The finished process.
    """
    assert result.returncode == 0, result.stdout + result.stderr


def _pytest(root: Path, tests: Sequence[str]) -> tuple[list[str], int]:
    """Run pytest in the copy.

    Args:
        root (Path): Root of the copy.
        tests (Sequence[str]): Test paths relative to the copy.

    Returns:
        tuple[list[str], int]: Sorted ids of the failed tests and the number that passed.
    """
    result = _run(root, "python", "-m", "pytest", "-p", "no:cacheprovider", "-q", *tests)
    passed = _SUMMARY.search(result.stdout)
    return sorted(_FAILED.findall(result.stdout)), int(passed[1]) if passed else 0


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Render every unit-bound kind into the `model` unit of one copy.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Source of the module's temp directory.

    Returns:
        Path: Root of the copy holding the rendered files.
    """
    root = _copy(tmp_path_factory.mktemp("kinds"))
    _new(root, "step", "example", "model")
    _new(root, "mcp_tool", "example", "model")
    _new(root, "wire_model", "example_input", "model")
    _new(root, "error", "example", "model")
    return root


def test_the_self_test_passes_for_every_kind() -> None:
    result = _run(REPO, "rrt", "arch", "new", "--check-templates", "--root", str(REPO))
    _assert_ok(result)
    assert "5 kind(s) ok" in result.stdout


def test_rendered_files_raise_no_architecture_finding(rendered: Path) -> None:
    _assert_ok(_run(rendered, "rrt", "arch", "check", "--strict", "--root", str(rendered)))


def test_rendered_files_pass_ruff(rendered: Path) -> None:
    files = [*RENDERED_SRC, *RENDERED_TESTS]
    _assert_ok(_run(rendered, "ruff", "check", "--no-cache", *files))
    _assert_ok(_run(rendered, "ruff", "format", "--check", "--no-cache", *files))


def test_rendered_files_pass_ty(rendered: Path) -> None:
    files = [*RENDERED_SRC, *RENDERED_TESTS]
    _assert_ok(_run(rendered, "ty", "check", "--python", sys.executable, *files))


def test_rendered_files_pass_the_repository_scanners(rendered: Path) -> None:
    _assert_ok(_run(rendered, "python", "-m", "tools.check_docstrings", "src"))
    _assert_ok(_run(rendered, "python", "-m", "tools.check_no_any", "src", "tests"))
    _assert_ok(_run(rendered, "python", "-m", "tools.check_no_dataclass", "src", "tests"))


def test_rendered_code_passes_the_tree_tests_and_its_own(rendered: Path) -> None:
    failed, passed = _pytest(rendered, [*TREE_TESTS, *RENDERED_TESTS])
    assert failed == list(RED_UNTIL_WRITTEN)
    assert passed > 0


def test_the_error_kind_refuses_to_overwrite_errors_py(rendered: Path) -> None:
    errors = rendered / "src" / "spectrafit" / "model" / "errors.py"
    before = errors.read_bytes()
    argv = ("rrt", "arch", "new", "error", "other", "--unit", "model", "--root", str(rendered))
    result = _run(rendered, *argv)
    assert result.returncode == 1
    assert "'src/spectrafit/model/errors.py' already exists" in result.stdout + result.stderr
    assert errors.read_bytes() == before


_IMPORTED_BY_HIGHER_UNITS: Final[dict[str, frozenset[str]]] = {
    "assess": frozenset({"audit.py", "profile.py"})
}
"""Step-free modules of a unit package that a higher unit imports; `_unscaffold` keeps them."""


def _unscaffold(root: Path, unit: str) -> None:
    """Put a copy back into the state before its unit package was scaffolded.

    The modules of the unit package are removed, the unit leaves `layers` and the baseline
    accepts its `missing-unit` finding, which is the state `rrt arch new unit` documents its next
    steps for. Its subpackages stay: higher units import them (report imports the assess lenses),
    and so do the modules of `_IMPORTED_BY_HIGHER_UNITS` (report imports the audit, not its
    step, and the coverage gate the profile intervals);
    the template renders only the package's own `__init__.py`. The unit test of the template
    needs a name from the closed `Unit` list, so a unit that exists is reset instead of a made-up
    name being rendered.

    Args:
        root (Path): Root of the copy.
        unit (str): A declared activity unit with no steps of its own.
    """
    package = root / "src" / "spectrafit" / unit
    kept = _IMPORTED_BY_HIGHER_UNITS.get(unit, frozenset())
    for entry in package.iterdir():
        if not (entry / "__init__.py").is_file() and entry.name not in kept:
            shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    pyproject = root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    placed = f'    "{unit}",\n'
    assert text.count(placed) == 1
    pyproject.write_text(text.replace(placed, ""), encoding="utf-8")
    baseline = root / ".rrt" / "architecture.baseline.toml"
    text = baseline.read_text(encoding="utf-8")
    assert "findings = []" in text
    accepted = f'findings = ["missing-unit:src/spectrafit/{unit}"]'
    baseline.write_text(text.replace("findings = []", accepted), encoding="utf-8")


def test_a_rendered_unit_lists_its_remaining_steps_as_findings(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    _unscaffold(root, "assess")
    _new(root, "unit", "assess")
    failed, passed = _pytest(root, ["tests/test_unit_assess.py"])
    assert (failed, passed) == ([], 2)
    files = ["src/spectrafit/assess/__init__.py", "tests/test_unit_assess.py"]
    _assert_ok(_run(root, "ruff", "check", "--no-cache", *files))
    _assert_ok(_run(root, "ruff", "format", "--check", "--no-cache", *files))
    _assert_ok(_run(root, "ty", "check", "--python", sys.executable, *files))
    _assert_ok(_run(root, "python", "-m", "tools.check_docstrings", "src"))
    result = _run(root, "rrt", "arch", "check", "--strict", "--root", str(root))
    assert result.returncode == 1
    for finding in (
        "[new] missing-file:src/spectrafit/assess/README.md",
        "[new] unplaced:src/spectrafit/assess",
        "[stale] missing-unit:src/spectrafit/assess",
    ):
        assert finding in result.stdout
