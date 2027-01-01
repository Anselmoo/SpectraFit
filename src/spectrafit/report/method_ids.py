"""The method ids the installed code carries, with one-line summaries.

A module is a method by a module-level `METHOD_ID` string, a class by a `METHOD_ID` in its own
body. This reader imports the packages that hold methods and collects the markers.
"""

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from types import ModuleType
from typing import Final

from pydantic import BaseModel, ConfigDict

METHOD_PACKAGES: Final[tuple[str, ...]] = (
    "spectrafit.reading",
    "spectrafit.prep",
    "spectrafit.model",
    "spectrafit.fitting",
    "spectrafit.assess",
    "spectrafit.show",
    "spectrafit.report",
    "spectrafit.project",
    "spectrafit.synthetic",
)
"""The packages whose modules may mark a method."""


class MethodEntry(BaseModel):
    """One method the installed code implements.

    Attributes:
        method_id (str): The method id.
        implementation (str): The module, or `module:Class`, that carries the marker.
        summary (str): The first line of its docstring.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_id: str
    implementation: str
    summary: str


def _first_line(doc: str | None) -> str:
    lines = (doc or "").strip().splitlines()
    return lines[0] if lines else ""


def _modules() -> tuple[ModuleType, ...]:
    for package in METHOD_PACKAGES:
        spec = importlib.util.find_spec(package)
        if spec is None or spec.submodule_search_locations is None:
            continue
        importlib.import_module(package)
        for info in pkgutil.walk_packages(spec.submodule_search_locations, f"{package}."):
            importlib.import_module(info.name)
    names = sorted(
        name
        for name in sys.modules
        if any(name == p or name.startswith(f"{p}.") for p in METHOD_PACKAGES)
    )
    return tuple(sys.modules[name] for name in names)


def _markers(module: ModuleType) -> list[MethodEntry]:
    found: list[MethodEntry] = []
    marker = vars(module).get("METHOD_ID")
    if isinstance(marker, str):
        found.append(
            MethodEntry(
                method_id=marker,
                implementation=module.__name__,
                summary=_first_line(module.__doc__),
            )
        )
    for _, cls in inspect.getmembers(module, inspect.isclass):
        marker = vars(cls).get("METHOD_ID")
        if cls.__module__ == module.__name__ and isinstance(marker, str):
            found.append(
                MethodEntry(
                    method_id=marker,
                    implementation=f"{module.__name__}:{cls.__qualname__}",
                    summary=_first_line(cls.__doc__),
                )
            )
    return found


def method_ids() -> tuple[MethodEntry, ...]:
    """List every method marker in the installed code, sorted by id.

    Returns:
        tuple[MethodEntry, ...]: One entry per marker.
    """
    entries = [entry for module in _modules() for entry in _markers(module)]
    return tuple(sorted(entries, key=lambda entry: entry.method_id))
