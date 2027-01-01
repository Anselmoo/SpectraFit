"""A step registered in one new module reaches every door without another edit.

The planted step is a PrepStep in a module that exists only in a temporary folder; importing it is
the only thing that happens. Four probes then ask each door the way a user does: `sf prepare
<command> --help`, the tool list of the MCP server, a recipe in TOML and `sf.<kind>`. The same
probes run with one door made blind to the step, so a door that lacks a step is seen to fail.

The TOML door is the recipe, whose steps are checked against the
registry. The closed PrepStep union of `spectrafit.prep.union` is a different reader
and does not take a planted step.

So a new filter needs one file and one test. A filter of the package also adds a name to
`tests/golden/api/public_names.txt` and a case to the numerics golden; both are recorded snapshots,
which this rule does not count.
"""

import asyncio
import importlib
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest
from fastmcp import Client

import spectrafit as sf
from spectrafit.cli import main
from spectrafit.mcp import build_server
from spectrafit.project.recipe_views import RecipeViewError, _parse
from spectrafit.steps import Step, registered_steps

KIND: Final = "planted_door_probe"
MODULE: Final = "planted_door_probe_module"
SOURCE: Final = f'''\
"""A filter planted by tests/test_door_coverage.py."""

from typing import ClassVar, Literal, override

from pydantic import BaseModel

from spectrafit.prep.base import PrepPreview
from spectrafit.project.hashing import ContentHash
from spectrafit.steps import Door, FetchDocument, Step, Unit, register_step


@register_step
class PlantedFilter(Step):
    """A filter that no door knows by name."""

    unit: ClassVar[Unit] = "prepare"
    kind = "{KIND}"
    summary = "A planted filter."
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    step: Literal["{KIND}"] = "{KIND}"
    source: ContentHash
    strength: float = 2.0

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        raise NotImplementedError
'''
RECIPE: Final = f"""\
version = 1

[steps.planted]
kind = "{KIND}"
inputs = ["sha256:{"ab" * 32}"]
strength = 3.5
"""


def _in_cli(capsys: pytest.CaptureFixture[str]) -> bool:
    code = main(["prepare", KIND.replace("_", "-"), "--help"])
    return code == 0 and "--strength" in capsys.readouterr().out


def _in_mcp(capsys: pytest.CaptureFixture[str]) -> bool:
    del capsys

    async def schemas() -> dict[str, str]:
        async with Client(build_server()) as client:
            return {tool.name: str(tool.input_schema) for tool in await client.list_tools()}

    listed = asyncio.run(schemas())
    return all("strength" in listed.get(f"prep_{KIND}{end}", "") for end in ("", "_commit"))


def _in_recipe_toml(capsys: pytest.CaptureFixture[str]) -> bool:
    del capsys
    try:
        (step,) = _parse(RECIPE).steps
    except RecipeViewError:
        return False
    return (step.kind, step.parameters["strength"]) == (KIND, 3.5)


def _in_facade(capsys: pytest.CaptureFixture[str]) -> bool:
    del capsys
    return callable(getattr(sf, KIND, None))


DOORS: Final[Mapping[str, Callable[[pytest.CaptureFixture[str]], bool]]] = {
    "cli": _in_cli,
    "mcp": _in_mcp,
    "recipe-toml": _in_recipe_toml,
    "facade": _in_facade,
}
"""Door to the probe that tells whether the planted step and its own field are reachable there."""

READS: Final[Mapping[str, str]] = {
    "cli": "spectrafit.cli._adapter.registered_steps",
    "mcp": "spectrafit.mcp._adapter.registered_steps",
    "recipe-toml": "spectrafit.project.recipe.registered_steps",
    "facade": "spectrafit.steps.registered_steps",
}
"""Door to the name through which it reads the registry; the facade imports it when asked."""


def doors_without_the_step(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Ask every door for the planted step.

    Args:
        capsys (pytest.CaptureFixture[str]): Reads what the command line prints.

    Returns:
        list[str]: The doors that lack it.
    """
    return [door for door, has_step in DOORS.items() if not has_step(capsys)]


def _isolate_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a planted step register into a copy of the registry that goes away after the test.

    Args:
        monkeypatch (pytest.MonkeyPatch): Puts the registry back.
    """
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {s.kind: s for s in registered_steps()})


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> type[Step]:
    """Write the one module of the planted filter and import it.

    Args:
        tmp_path (Path): The folder of the module.
        monkeypatch (pytest.MonkeyPatch): Makes the folder importable for the test only.

    Returns:
        type[Step]: The planted class.
    """
    _isolate_registry(monkeypatch)
    (tmp_path / f"{MODULE}.py").write_text(SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    module = importlib.import_module(MODULE)
    monkeypatch.delitem(sys.modules, MODULE)
    step_cls = module.PlantedFilter
    assert issubclass(step_cls, Step)
    return step_cls


def test_a_planted_step_reaches_every_door(
    planted: type[Step], capsys: pytest.CaptureFixture[str]
) -> None:
    assert planted in registered_steps()
    assert doors_without_the_step(capsys) == []


def test_no_door_has_the_step_before_its_module_is_imported(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert doors_without_the_step(capsys) == list(DOORS)


@pytest.mark.parametrize("blind", sorted(DOORS))
@pytest.mark.usefixtures("planted")
def test_a_door_that_lacks_the_planted_step_is_named(
    blind: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    others = tuple(step_cls for step_cls in registered_steps() if step_cls.kind != KIND)
    monkeypatch.setattr(READS[blind], lambda: others)
    assert doors_without_the_step(capsys) == [blind]
