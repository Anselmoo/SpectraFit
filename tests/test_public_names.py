"""No public name of the library contains `hypothesis`.

The domain term is Claim. The walk below collects every public name of `spectrafit`: the public
modules, their public members, the public attributes and model fields of their public classes,
the kinds of the registered steps, the names of the generated MCP tools and the committed API
snapshot. A name defined by the testing library `hypothesis` itself is not ours and is skipped.
The scan is also run on planted violations, so it can fail.
"""

import enum
import importlib
import inspect
import pkgutil
import types
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar, Final

import pytest
from pydantic import BaseModel

import spectrafit
from spectrafit.mcp._generator import generate_tools
from spectrafit.project.approval import ApprovalGate
from spectrafit.steps import Step, Unit, registered_steps

BANNED: Final = "hypothesis"
SNAPSHOT: Final = Path(__file__).resolve().parent / "golden" / "api" / "public_names.txt"


def _is_public_module(name: str) -> bool:
    return not any(part.startswith("_") for part in name.split("."))


def _modules() -> list[types.ModuleType]:
    """Import `spectrafit` and every public module below it.

    Returns:
        list[types.ModuleType]: The package, then each module whose path has no private part.
    """
    infos = pkgutil.walk_packages(spectrafit.__path__, "spectrafit.")
    return [
        spectrafit,
        *(importlib.import_module(info.name) for info in infos if _is_public_module(info.name)),
    ]


def _from_testing_library(member: object) -> bool:
    module = getattr(member, "__module__", None)
    return bool(isinstance(module, str) and module.split(".")[0] == BANNED)


def _class_names(owner: str, cls: type) -> Iterator[str]:
    attributes = {*dir(cls), *getattr(cls, "model_fields", {})}
    if issubclass(cls, enum.Enum):
        attributes.update(cls.__members__)
    for attribute in sorted(attributes):
        if not attribute.startswith("_"):
            yield f"{owner}.{attribute}"


def _module_names(module: types.ModuleType) -> Iterator[str]:
    """Yield the dotted public names of one module and of its public classes."""
    yield module.__name__
    declared = getattr(module, "__all__", None)
    for name, member in sorted(vars(module).items()):
        if name.startswith("_") or (declared is not None and name not in declared):
            continue
        if _from_testing_library(member) or isinstance(member, types.ModuleType):
            continue
        dotted = f"{module.__name__}.{name}"
        yield dotted
        if inspect.isclass(member) and member.__module__.split(".")[0] == "spectrafit":
            yield from _class_names(dotted, member)


def _library_names(steps: tuple[type[Step], ...]) -> list[str]:
    names: list[str] = []
    for module in _modules():
        names.extend(_module_names(module))
    names.extend(f"step.{cls.kind}" for cls in steps)
    tools = generate_tools(steps, project=None, gate=ApprovalGate())
    names.extend(f"tool.{tool.name}" for tool in tools)
    names.extend(f"snapshot.{line}" for line in SNAPSHOT.read_text().splitlines())
    return names


def _offending(names: list[str]) -> list[str]:
    return sorted({name for name in names if BANNED in name.lower()})


def test_no_public_name_contains_hypothesis() -> None:
    names = _library_names(registered_steps())
    assert len(names) > 200  # the walk really covered the library, not an empty package
    assert any(name.startswith("tool.") for name in names)
    assert _offending(names) == []


def test_the_scan_finds_a_planted_module_member() -> None:
    module = types.ModuleType("spectrafit.planted")
    vars(module)["hypothesis_test"] = lambda: None
    assert _offending(list(_module_names(module))) == ["spectrafit.planted.hypothesis_test"]


def test_the_scan_finds_a_planted_class_attribute_and_model_field() -> None:
    class Planted(BaseModel):
        Hypothesis_value: int = 0

        def run_hypothesis(self) -> None:
            """A planted method."""

    module = types.ModuleType("spectrafit.planted")
    Planted.__module__ = "spectrafit.planted"
    vars(module)["Planted"] = Planted
    assert _offending(list(_module_names(module))) == [
        "spectrafit.planted.Planted.Hypothesis_value",
        "spectrafit.planted.Planted.run_hypothesis",
    ]


def test_the_scan_finds_a_planted_step_kind_and_its_tool_names() -> None:
    class _Out(BaseModel):
        pass

    class PlantedStep(Step):
        unit: ClassVar[Unit] = "read"
        kind: ClassVar[str] = "hypothesis_tester"
        summary: ClassVar[str] = "A planted step."
        output_model: ClassVar[type[BaseModel]] = _Out

    names = _library_names((*registered_steps(), PlantedStep))
    assert _offending(names) == [
        "step.hypothesis_tester",
        "tool.read_hypothesis_tester",
        "tool.read_hypothesis_tester_commit",
    ]


def test_a_name_from_the_testing_library_is_not_ours() -> None:
    module = types.ModuleType("spectrafit.planted")
    vars(module)["hypothesis_given"] = pytest.approx
    assert _offending(list(_module_names(module))) == ["spectrafit.planted.hypothesis_given"]
    vars(module)["hypothesis_given"] = importlib.import_module("hypothesis").given
    assert _offending(list(_module_names(module))) == []
