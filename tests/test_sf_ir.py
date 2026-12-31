"""The own minimal IR sf-ir: node kinds, op table and the no-CAS rule."""

import email
import json
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from spectrafit.model.ir import NodeKind

REPO = Path(__file__).resolve().parents[1]
ARRAY_API_VERSION = "2023.12"
CAS_PACKAGES = ("sympy", "pytensor", "symbolica", "evalexpr")

IMPORT_ALL = """
import importlib, json, pkgutil, sys
import spectrafit
names = ["spectrafit"]
for info in pkgutil.walk_packages(spectrafit.__path__, "spectrafit."):
    if not any(part.startswith("_") for part in info.name.split(".")):
        importlib.import_module(info.name)
        names.append(info.name)
print(json.dumps({"imported": names, "loaded": sorted({m.split(".")[0] for m in sys.modules})}))
"""


def test_the_ir_has_exactly_four_node_kinds() -> None:
    """The node-kind type has the four members param, axis, const, op and no other."""
    assert [kind.value for kind in NodeKind] == ["param", "axis", "const", "op"]
    assert len(NodeKind) == 4


def _requirement_names(requirements: list[str]) -> set[str]:
    """Return the normalised distribution names of a list of requirement strings.

    Args:
        requirements (list[str]): PEP 508 requirement strings.

    Returns:
        set[str]: Lower-case names with ``_`` and ``.`` folded to ``-``.
    """
    pattern = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")
    found = (pattern.match(item) for item in requirements)
    return {re.sub(r"[-_.]+", "-", match.group()).lower() for match in found if match}


def _built_wheel_requirements(out_dir: Path) -> list[str]:
    """Build the wheel of this repository and return the Requires-Dist lines of its METADATA.

    Args:
        out_dir (Path): Empty directory that receives the wheel.

    Returns:
        list[str]: Every Requires-Dist value, extras markers included.
    """
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv is required to build the wheel")
    subprocess.run(  # noqa: S603  fixed argv, uv resolved from PATH above
        [uv, "build", "--quiet", "--wheel", "--out-dir", str(out_dir), str(REPO)],
        check=True,
        capture_output=True,
    )
    (wheel,) = out_dir.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        (member,) = (n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        message = email.message_from_bytes(archive.read(member))
    return message.get_all("Requires-Dist") or []


def _groups_naming(name: str, groups: dict[str, list[str | dict[str, str]]]) -> set[str]:
    """Return the dependency groups of pyproject whose requirement strings name a package.

    Args:
        name (str): Normalised distribution name.
        groups (dict[str, list[str | dict[str, str]]]): The ``dependency-groups`` table.

    Returns:
        set[str]: Group names that list the package directly.
    """
    return {
        group
        for group, items in groups.items()
        if name in _requirement_names([item for item in items if isinstance(item, str)])
    }


def test_no_cas_is_a_runtime_dependency(tmp_path: Path) -> None:
    """No CAS is in the built wheel's Requires-Dist or in sys.modules; SymPy is test-only."""
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    declared = _built_wheel_requirements(tmp_path)
    assert declared
    assert any("extra ==" in item for item in declared)
    assert _requirement_names(declared).isdisjoint(CAS_PACKAGES)
    project = pyproject["project"]
    extras = [item for items in project["optional-dependencies"].values() for item in items]
    assert _requirement_names([*project["dependencies"], *extras]).isdisjoint(CAS_PACKAGES)
    groups = pyproject["dependency-groups"]
    assert _groups_naming("sympy", groups) == {"dev"}
    assert not any(_groups_naming(name, groups) for name in CAS_PACKAGES[1:])

    run = subprocess.run(  # noqa: S603  fixed interpreter and a constant script
        [sys.executable, "-I", "-c", IMPORT_ALL],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
    )
    report = json.loads(run.stdout.splitlines()[-1])
    assert "spectrafit.model.ir" in report["imported"]
    assert set(report["loaded"]).isdisjoint(CAS_PACKAGES)
