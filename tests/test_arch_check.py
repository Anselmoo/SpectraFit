"""`rrt arch check` holds on the tree and breaks on a planted violation.

The architecture skeleton of `[tool.rrt.architecture]` runs in `poe lint` and is the only
layer check. Each plant below changes one copy of `src/` and must produce exactly one
new finding of the expected kind: a door, unit or sibling imported against the layer order,
the import shapes an ast walk can miss (relative, under `TYPE_CHECKING`, inside a function, a
chain through the root package), transitive chains, an undeclared package and a missing
README.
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
RRT = Path(sys.executable).with_name("rrt")
_NEW = re.compile(r"\[new\] (?P<id>(?P<kind>[a-z-]+):\S+(?: -> \S+)?)")


def _copy(tmp_path: Path) -> Path:
    """Copy pyproject.toml, `src/` and `.rrt/` into a fresh directory.

    Args:
        tmp_path (Path): Empty directory to copy into.

    Returns:
        Path: The copy's root.
    """
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy2(REPO / "pyproject.toml", root / "pyproject.toml")
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(REPO / "src", root / "src", ignore=ignore)
    shutil.copytree(REPO / ".rrt", root / ".rrt", ignore=ignore)
    return root


def _check(root: Path) -> tuple[int, list[tuple[str, str]]]:
    """Run `rrt arch check --strict` on a copy.

    Args:
        root (Path): Root of the copy.

    Returns:
        tuple[int, list[tuple[str, str]]]: Exit code and the (kind, id) of every new finding.
    """
    result = subprocess.run(  # noqa: S603  # fixed argv, the venv's own rrt
        [str(RRT), "arch", "check", "--strict", "--root", str(root)],
        env={**os.environ, "PYTHONUTF8": "1"},  # its output has signs a Windows code page lacks
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    found = [(str(match["kind"]), str(match["id"])) for match in _NEW.finditer(result.stdout)]
    return result.returncode, found


def _append(path: Path, text: str) -> None:
    """Append source text to a file of the copy.

    Args:
        path (Path): File to extend.
        text (str): Text to append after a newline.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + text)


def test_the_tree_passes_against_its_baseline(tmp_path: Path) -> None:
    assert _check(_copy(tmp_path)) == (0, [])


@pytest.mark.parametrize(
    ("target", "text", "edge"),
    [
        pytest.param(
            "schema/version.py",
            "from spectrafit.mcp import serve\n",
            "schema/version.py -> src/spectrafit/mcp/__init__.py",
            id="door-from-foundation",
        ),
        pytest.param(
            "schema/canonical.py",
            "import spectrafit.project.store\n",
            "schema/canonical.py -> src/spectrafit/project/store.py",
            id="unit-from-foundation",
        ),
        pytest.param(
            "project/store.py",
            "import spectrafit.model\n",
            "project/store.py -> src/spectrafit/model/__init__.py",
            id="independent-siblings",
        ),
        pytest.param(
            "schema/version.py",
            "from ..mcp import serve\n",
            "schema/version.py -> src/spectrafit/mcp/__init__.py",
            id="relative-import",
        ),
        pytest.param(
            "steps/__init__.py",
            "import typing\nif typing.TYPE_CHECKING:\n    from spectrafit.mcp import serve\n",
            "steps/__init__.py -> src/spectrafit/mcp/__init__.py",
            id="type-checking-import",
        ),
        pytest.param(
            "errors.py",
            "def _late() -> None:\n    import spectrafit.mcp\n",
            "errors.py -> src/spectrafit/mcp/__init__.py",
            id="function-local-import",
        ),
    ],
)
def test_a_planted_import_breaks_the_layers(
    tmp_path: Path, target: str, text: str, edge: str
) -> None:
    root = _copy(tmp_path)
    _append(root / "src" / "spectrafit" / target, text)
    assert _check(root) == (1, [("layer-import", f"layer-import:src/spectrafit/{edge}")])


def test_a_chain_through_the_root_package_breaks_the_layers(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    package = root / "src" / "spectrafit"
    _append(package / "__init__.py", "from spectrafit import mcp\n")
    _append(package / "schema" / "version.py", "import spectrafit\n")
    source = "src/spectrafit/schema/version.py"
    # The root package imports the generated facade, whose functions import their step modules, so
    # the chain reaches all of them.
    reached = {
        "src/spectrafit/mcp/__init__.py",
        *_facade_imports(package),
    }
    edges = {f"{source} -> {path}" for path in reached}
    # `sf watch` calls the public facade, so in this copy it reaches the planted import as well.
    edges.add("src/spectrafit/cli/watch.py -> src/spectrafit/mcp/__init__.py")
    assert _check(root) == (1, sorted(("layer-import", f"layer-import:{e}") for e in edges))


def _facade_imports(package: Path) -> set[str]:
    """Return the file of every `spectrafit` module the generated facade imports above `schema`.

    `spectrafit.errors`, the root of the error hierarchy, is left out: every layer may import
    it, so a chain from `schema` that reaches it breaks no layer.

    Args:
        package (Path): The `spectrafit` package folder of the copy.

    Returns:
        set[str]: Repository-relative paths of those modules, a package as its `__init__.py`.
    """
    tree = ast.parse((package / "_facade.py").read_text(encoding="utf-8"))
    modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("spectrafit.")
        and node.module != "spectrafit.errors"
    }
    found: set[str] = set()
    for module in modules:
        relative = Path(*module.split("."))
        file = relative.with_suffix(".py")
        found.add(f"src/{file if (package.parent / file).exists() else relative / '__init__.py'}")
    return found


@pytest.mark.parametrize(
    ("legal", "illegal", "edge"),
    [
        pytest.param(
            ("schema/version.py", "import spectrafit.errors\n"),
            ("errors.py", "def _late() -> None:\n    import spectrafit.model\n"),
            "errors.py -> src/spectrafit/model/__init__.py",
            id="upward-through-a-lower-layer",
        ),
        pytest.param(
            ("model/expression_check.py", "import spectrafit.steps\n"),
            ("steps/__init__.py", "def _late() -> None:\n    import spectrafit.project.store\n"),
            "steps/__init__.py -> src/spectrafit/project/store.py",
            id="sibling-through-a-lower-layer",
        ),
    ],
)
def test_a_transitive_chain_is_caught_at_its_one_illegal_edge(
    tmp_path: Path, legal: tuple[str, str], illegal: tuple[str, str], edge: str
) -> None:
    """A chain A -> B -> C across three placed packages with one illegal hop.

    import-linter reports the chain A -> C; rrt checks single imports. Because every package is
    placed in a layer, a chain that climbs a layer or joins two independent siblings must
    contain one illegal import, and rrt reports exactly that one.
    """
    root = _copy(tmp_path)
    for target, text in (legal, illegal):
        _append(root / "src" / "spectrafit" / target, text)
    assert _check(root) == (1, [("layer-import", f"layer-import:src/spectrafit/{edge}")])


def test_an_undeclared_package_is_reported(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    (root / "src" / "spectrafit" / "newunit").mkdir()
    (root / "src" / "spectrafit" / "newunit" / "__init__.py").touch()
    assert _check(root) == (1, [("undeclared", "undeclared:src/spectrafit/newunit")])


def test_a_missing_readme_is_reported(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    (root / "src" / "spectrafit" / "schema" / "README.md").unlink()
    assert _check(root) == (1, [("missing-file", "missing-file:src/spectrafit/schema/README.md")])
