"""The import contract holds on the tree and breaks on a planted violation.

`lint-imports` runs as a subprocess on a temporary copy of `src/` with only the
`[tool.importlinter]` tables of pyproject.toml. The copy comes first on PYTHONPATH, so the
editable `spectrafit` install cannot shadow it; one test proves that. Each plant adds one
`fastmcp`, `spectrafit_core`, `typer`, `click`, `rich` or `shellingham` import to a copy and
must break its contract.
`rrt arch check` holds the layer order, with its
plants in tests/test_arch_check.py.
"""

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = []

REPO = Path(__file__).resolve().parents[1]
PACKAGE = "spectrafit"
#: Packages that are doors: the library must not import them.
DOORS = frozenset({"mcp", "cli"})

FASTMCP_CONTRACT = "fastmcp only in the MCP adapter"
CORE_CONTRACT = "spectrafit_core only in the fit engine adapter"
TYPER_CONTRACT = "typer, click, rich and shellingham only in the CLI adapter"
WIDGET_CONTRACT = "anywidget, ipywidgets and traitlets only in the two widgets"

_HEADER = re.compile(r"^\[\[?([^\]]+)\]\]?\s*$")
_RESULT = re.compile(r"^(?P<name>.+?) (?P<status>KEPT|BROKEN)\b", re.MULTILINE)


def _importlinter_text() -> str:
    """Return the `[tool.importlinter]` tables of pyproject.toml, comments included.

    Returns:
        str: The text of every table whose header starts with `tool.importlinter`.
    """
    kept: list[str] = []
    inside = False
    for line in (REPO / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        header = _HEADER.match(line)
        if header is not None:
            inside = header.group(1).startswith("tool.importlinter")
        if inside:
            kept.append(line)
    return "\n".join(kept) + "\n"


def _env(root: Path) -> dict[str, str]:
    """Environment that puts the copy of `src/` before every installed package.

    Args:
        root (Path): The temporary workspace holding `src/`.

    Returns:
        dict[str, str]: The process environment with PYTHONPATH set to the copy.
    """
    return {**os.environ, "PYTHONPATH": str(root / "src")}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Copy `src/` and the import-linter tables into a temporary workspace.

    Args:
        tmp_path (Path): The test's temporary directory.

    Returns:
        Path: The workspace root.
    """
    shutil.copytree(REPO / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "pyproject.toml").write_text(_importlinter_text(), encoding="utf-8")
    return tmp_path


def _lint(root: Path) -> subprocess.CompletedProcess[str]:
    """Run `lint-imports` in the workspace without a cache.

    Args:
        root (Path): The workspace root, used as the working directory.

    Returns:
        subprocess.CompletedProcess[str]: The finished process with captured text output.
    """
    executable = Path(sys.executable).parent / "lint-imports"
    return subprocess.run(  # noqa: S603 - fixed argv, executable from this interpreter's bin
        [str(executable), "--no-cache"],
        cwd=root,
        env=_env(root),
        capture_output=True,
        text=True,
        check=False,
    )


def _statuses(output: str) -> dict[str, str]:
    """Map each contract name in `lint-imports` output to KEPT or BROKEN.

    Args:
        output (str): Standard output of `lint-imports`.

    Returns:
        dict[str, str]: Contract name to status.
    """
    return {m.group("name"): m.group("status") for m in _RESULT.finditer(output)}


def test_workspace_copy_shadows_installed_package(workspace: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import spectrafit; print(spectrafit.__file__)"],
        cwd=workspace,
        env=_env(workspace),
        capture_output=True,
        text=True,
        check=True,
    )

    assert Path(result.stdout.strip()).is_relative_to(workspace / "src")


def test_untouched_copy_keeps_every_contract(workspace: Path) -> None:
    result = _lint(workspace)

    assert result.returncode == 0, result.stdout
    assert _statuses(result.stdout) == {
        FASTMCP_CONTRACT: "KEPT",
        CORE_CONTRACT: "KEPT",
        TYPER_CONTRACT: "KEPT",
        WIDGET_CONTRACT: "KEPT",
    }


@pytest.mark.parametrize(
    ("target", "line", "broken"),
    [
        ("project/hashing.py", "import fastmcp", FASTMCP_CONTRACT),
        ("mcp/_generator.py", "import fastmcp", FASTMCP_CONTRACT),
        ("fitting/engine.py", "import spectrafit_core", CORE_CONTRACT),
        ("model/components.py", "from spectrafit_core import fit", CORE_CONTRACT),
        ("report/build_step.py", "import typer", TYPER_CONTRACT),
        ("cli/_commands.py", "import typer", TYPER_CONTRACT),
        ("cli/_exit_codes.py", "import click", TYPER_CONTRACT),
        ("_facade.py", "from typer import Typer", TYPER_CONTRACT),
        ("prep/mask.py", "import rich", TYPER_CONTRACT),
        ("reading/columns.py", "from shellingham import detect_shell", TYPER_CONTRACT),
        ("cli/_adapter.py", "import rich", TYPER_CONTRACT),
        ("project/promote.py", "import anywidget", WIDGET_CONTRACT),
        ("_facade.py", "import ipywidgets", WIDGET_CONTRACT),
        ("project/promote_display.py", "import ipywidgets", WIDGET_CONTRACT),
        ("show/mpl.py", "import anywidget", WIDGET_CONTRACT),
        ("show/widget.py", "import ipywidgets", WIDGET_CONTRACT),
    ],
)
def test_plant_breaks_exactly_its_contract(
    workspace: Path, target: str, line: str, broken: str
) -> None:
    path = workspace / "src" / PACKAGE / target
    path.write_text(path.read_text(encoding="utf-8") + f"\n{line}\n", encoding="utf-8")

    _assert_only_broken(_lint(workspace), broken)


def _assert_only_broken(result: subprocess.CompletedProcess[str], broken: str) -> None:
    """Assert that `lint-imports` failed with exactly one broken contract.

    Args:
        result (subprocess.CompletedProcess[str]): The finished `lint-imports` run.
        broken (str): Name of the one contract that must be broken.
    """
    assert result.returncode != 0
    statuses = _statuses(result.stdout)
    assert statuses.pop(broken) == "BROKEN", result.stdout
    assert [name for name, status in statuses.items() if status != "KEPT"] == [], result.stdout


def _imported_modules(tree: ast.Module) -> frozenset[str]:
    """Every dotted name a module imports, `from a import b` counted as `a` and `a.b`.

    Args:
        tree (ast.Module): The parsed module.

    Returns:
        frozenset[str]: The imported dotted names.
    """
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return frozenset(found)


@pytest.mark.parametrize("module", ["__init__.py", "_facade.py"])
def test_root_module_imports_no_door(module: str) -> None:
    tree = ast.parse((REPO / "src" / PACKAGE / module).read_text(encoding="utf-8"))
    doors = tuple(f"{PACKAGE}.{door}" for door in DOORS)

    imported = _imported_modules(tree)

    assert not [name for name in imported if name.startswith(doors)]


def test_imported_modules_sees_both_import_forms() -> None:
    tree = ast.parse("import spectrafit.mcp\nfrom spectrafit import cli\n")

    assert _imported_modules(tree) == {
        "spectrafit.mcp",
        "spectrafit",
        "spectrafit.cli",
    }
