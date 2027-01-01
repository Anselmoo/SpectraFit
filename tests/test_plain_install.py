"""An installation without any extra finds every step and can set up and open a project.

The development environment holds the packages of all extras, so a module that imports one of
them too early does not show there. These tests run in a fresh interpreter that refuses them.
"""

import subprocess
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from spectrafit.steps import registered_steps

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "spectrafit"


REFUSE = """
import sys

BLOCKED = frozenset(sys.argv[1].split(","))


class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, Refuse())
"""
LIST_STEPS = """
from spectrafit.steps import registered_steps

print("\\n".join(step.kind for step in registered_steps()))
"""
USE_PROJECT = """
from pathlib import Path

from spectrafit.cli import app, run_cli

folder = Path(sys.argv[2])
folder.mkdir()
assert run_cli(app, ["project", "init", str(folder)]) == 0
(folder / "scan.csv").write_text("energy,signal\\n1,2\\n2,3\\n3,5\\n")
table = '{"table": {"delimiter": ",", "header_rows": 1}, "axis_unit": "eV", "value_unit": "a"}'
read = ["read", "read", "--path", "scan.csv", "--options", table, "--yes"]
assert run_cli(app, [*read, "--project", str(folder)]) == 0
"""


def _packages_of_extras() -> frozenset[str]:
    """List the packages that only an extra installs.

    Returns:
        frozenset[str]: Their import names.
    """
    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    base = {canonicalize_name(Requirement(line).name) for line in project["dependencies"]}
    extras = {
        canonicalize_name(Requirement(line).name)
        for lines in project["optional-dependencies"].values()
        for line in lines
    }
    names = {
        module
        for module, owners in packages_distributions().items()
        if {canonicalize_name(owner) for owner in owners} & (extras - base)
    }
    return frozenset(names | {"h5py"})


def _run(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  # fixed interpreter and code
        [sys.executable, "-c", REFUSE + code, ",".join(sorted(_packages_of_extras())), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=100,
    )


def test_the_blocked_packages_are_those_of_the_extras() -> None:
    blocked = _packages_of_extras()
    assert {"pdfminer", "pdfplumber", "h5py", "scipy", "polars", "pyarrow", "marimo"} <= blocked
    assert not {"numpy", "pydantic", "spectrafit_core"} & blocked


def test_every_step_is_found_without_the_extras() -> None:
    done = _run(LIST_STEPS)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [step.kind for step in registered_steps()]


def test_a_project_can_be_set_up_and_a_table_read_without_the_extras(tmp_path: Path) -> None:
    done = _run(USE_PROJECT, str(tmp_path / "project"))
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.structural
def test_no_internal_module_registers_a_step() -> None:
    """The step discovery leaves internal modules out, so a step there would be lost."""
    internal = [
        path
        for path in PACKAGE.rglob("_*.py")
        if path.name != "__init__.py" and "@register_step" in path.read_text(encoding="utf-8")
    ]
    assert internal == []
