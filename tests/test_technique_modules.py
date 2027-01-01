"""A technique module sits above the eight units and registers no step.

The number of modules is not fixed, so these tests judge every module that exists and every
place a new one could be put. A technique module is what fills the contract of
`spectrafit.modules`, so `rrt arch check --strict` catches a misplaced one: it reports
an import of that contract from a unit, and a package or file outside the declared units. The step
scan reports a step registered by a module. A file of the model unit such as `model/mossbauer.py`
holds model components, no technique module.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

from spectrafit.modules import module_entries
from spectrafit.steps import UNITS

pytestmark = [
    # the tests read a copy of the source tree; inside mutants/ that is the mutated one
    pytest.mark.structural,
]

REPO: Final = Path(__file__).resolve().parents[1]
RRT: Final = Path(sys.executable).with_name("rrt")
_NEW: Final = re.compile(r"\[new\] (?P<id>[a-z-]+:\S+(?: -> \S+)?)")

MODULE: Final = """
from spectrafit.modules.contract import TechniqueModule

SLOTS = TechniqueModule
"""
"""A planted module that uses the module contract, as every registered one must."""

STEP: Final = """
from pydantic import BaseModel

from spectrafit.steps import Step, register_step


@register_step
class XpsShift(Step):
    unit = "prepare"
    kind = "xps_shift_planted"
    summary = "A step planted in a technique module."
    output_model = BaseModel
"""

STEPS_OF_MODULES: Final = """
import json
from spectrafit.modules import module_entries
from spectrafit.steps import registered_steps

module_entries()
own = [s.kind for s in registered_steps() if s.__module__.startswith("spectrafit.modules")]
print(json.dumps({"steps": len(registered_steps()), "own": own}))
"""


class _Architecture(BaseModel):
    """The part of `[tool.rrt.architecture]` these tests read.

    Attributes:
        layers (tuple[str, ...]): The layers from high to low, peers joined by `|`.
    """

    model_config = ConfigDict(frozen=True)

    layers: tuple[str, ...]


class _Steps(BaseModel):
    """What the step scan found in a fresh process.

    Attributes:
        steps (int): The number of registered steps.
        own (tuple[str, ...]): The kinds of those a technique module registered.
    """

    model_config = ConfigDict(frozen=True)

    steps: int
    own: tuple[str, ...]


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """Copy `pyproject.toml`, `src/` and `.rrt/` into a fresh directory.

    Returns:
        Path: The root of the copy.
    """
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copy2(REPO / "pyproject.toml", tmp_path / "pyproject.toml")
    for name in ("src", ".rrt"):
        shutil.copytree(REPO / name, tmp_path / name, ignore=ignore)
    return tmp_path


def _arch(root: Path) -> tuple[int, list[str]]:
    """Run `rrt arch check --strict` on a copy.

    Returns:
        tuple[int, list[str]]: The exit code and the id of every new finding.
    """
    run = subprocess.run(  # noqa: S603  # fixed argv, the venv's own rrt
        [str(RRT), "arch", "check", "--strict", "--root", str(root)],
        env={**os.environ, "PYTHONUTF8": "1"},  # its output has signs a Windows code page lacks
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    return run.returncode, [str(match["id"]) for match in _NEW.finditer(run.stdout)]


def _steps_of_modules(root: Path) -> _Steps:
    """Load every step and every technique module of a copy in a fresh process.

    Returns:
        _Steps: The number of steps, and the kinds a technique module registered.
    """
    run = subprocess.run(  # noqa: S603  # this interpreter on the text above
        [sys.executable, "-c", STEPS_OF_MODULES],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    return _Steps.model_validate(json.loads(run.stdout))


def _plant(root: Path, target: str, text: str) -> None:
    """Write a new module file into the package of a copy, with its folder and README."""
    path = root / "src" / "spectrafit" / target
    if not path.parent.exists():
        path.parent.mkdir()
        (path.parent / "README.md").write_text("# planted\n", encoding="utf-8")
    path.write_text(text, encoding="utf-8")


def test_the_modules_layer_is_above_every_activity_unit() -> None:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    table = _Architecture.model_validate(data["tool"]["rrt"]["architecture"])
    level = {
        name.strip(): number
        for number, layer in enumerate(table.layers)
        for name in layer.split("|")
    }
    assert set(UNITS) <= set(level)
    assert all(level["modules"] < level[unit] for unit in UNITS)


def test_every_technique_module_that_exists_is_a_file_of_the_modules_package(copy: Path) -> None:
    package = copy / "src" / "spectrafit"
    names = [entry.name for entry in module_entries()]
    assert names
    assert [name for name in names if not (package / "modules" / f"{name}.py").is_file()] == []
    assert _arch(copy) == (0, [])


@pytest.mark.parametrize(
    ("target", "text", "found"),
    [
        pytest.param(
            "fitting/xps.py",
            MODULE,
            ["layer-import:src/spectrafit/fitting/xps.py -> src/spectrafit/modules/contract.py"],
            id="in-a-unit",
        ),
        pytest.param("xps/__init__.py", MODULE, ["undeclared:src/spectrafit/xps"], id="package"),
        pytest.param("xps.py", MODULE, ["undeclared:src/spectrafit/xps.py"], id="root-file"),
        pytest.param("modules/xps.py", MODULE, [], id="in-its-place"),
    ],
)
def test_a_new_technique_module_is_caught_unless_it_is_in_its_place(
    copy: Path, target: str, text: str, found: list[str]
) -> None:
    _plant(copy, target, text)
    assert _arch(copy) == (1 if found else 0, found)


def test_no_technique_module_registers_a_step_and_a_planted_one_is_caught(copy: Path) -> None:
    clean = _steps_of_modules(copy)
    assert clean.steps > 0
    assert clean.own == ()
    _plant(copy, "modules/xps.py", STEP)
    assert _steps_of_modules(copy) == _Steps(steps=clean.steps + 1, own=("xps_shift_planted",))
