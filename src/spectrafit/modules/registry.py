"""The registry of technique modules.

A module file calls `register_module` once when it is imported. `registered_modules` imports
every file of this package first, so the modules SpectraFit ships are always listed; a module of
another package is listed once that package was imported. The name of a shipped module is the name
of its file and is reserved: whoever registers it first, the shipped module has it.
"""

import importlib
import pkgutil
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.model.templates.library import add_module_templates
from spectrafit.modules.contract import (
    ModuleContractError,
    SlotEntry,
    TechniqueModule,
    slot_entries,
    slot_problem,
)
from spectrafit.modules.examples import check_example

_REGISTRY: Final[dict[str, TechniqueModule]] = {}


class ModuleNameClashError(SpectraFitError, ValueError):
    """Another registered module has the name already."""


class UnknownModuleError(SpectraFitError, LookupError):
    """No registered module has the name."""


class ModuleEntry(BaseModel):
    """One installed module in a listing.

    Attributes:
        name (str): The technique.
        title (str): Its name for a reader.
        slots (tuple[SlotEntry, ...]): The six slots, empty ones included.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    title: str
    slots: tuple[SlotEntry, ...]


def _shipped(name: str | None = None) -> None:
    """Import the files of this package, so that the modules in them are registered.

    Args:
        name (str | None): Only the file of this name, if there is one; None for all files.
    """
    package = __name__.rpartition(".")[0]
    for found in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if name in {None, found.name}:
            importlib.import_module(f"{package}.{found.name}")


def _rebuilt(value: object) -> object:
    """Validate every model in a field value again, from the innermost outwards.

    Args:
        value (object): A field value: a model, a tuple of values, or plain data.

    Returns:
        object: The same value with each model checked.
    """
    if isinstance(value, BaseModel):
        return _revalidated(value)
    return tuple(_rebuilt(item) for item in value) if isinstance(value, tuple) else value


def _revalidated[M: BaseModel](model: M) -> M:
    """Validate a model and every model inside it again.

    ``revalidate_instances`` reaches one level, so a nested ``model_copy`` would keep an invalid
    value. Only the fields that were set are passed on, as some models tell unset from None.

    Args:
        model (M): The model.

    Returns:
        M: The model itself when nothing in it changes, else the corrected one.
    """
    given = {
        name: _rebuilt(getattr(model, name))
        for name in type(model).model_fields
        if name in model.model_fields_set
    }
    checked = type(model).model_validate(given)
    return model if checked == model else checked


def register_module(module: TechniqueModule) -> TechniqueModule:
    """Add a module that meets the contract to the registry; refuse any other.

    The module and every entry in it are validated again, since ``model_copy`` and
    ``model_construct`` skip validation, and each example is read and prepared once. The module's
    templates then resolve by name. A refused module leaves the registry and the template library
    as they were.

    Args:
        module (TechniqueModule): The module.

    Returns:
        TechniqueModule: The registered module.

    Raises:
        ModuleContractError: If the kernels slot is empty or a filled slot does not fit; the
            error names the slot.
        ModuleNameClashError: If the name is taken, also by a shipped module not loaded yet.
        TemplateNameClashError: If another module has a different template of the same name.
        ValidationError: If a value in the module is invalid.
    """  # noqa: DOC502  # raised by add_module_templates and Pydantic
    checked = _revalidated(module)
    found = slot_problem(checked)
    if found is not None:
        raise ModuleContractError(checked.name, found.slot, found.problem, found.next_step)
    _shipped(checked.name)
    if checked.name in _REGISTRY:
        problem = f"a module {checked.name} is already registered"
        raise ModuleNameClashError(problem, "give the module another name")
    for example in checked.example_data:
        check_example(checked, example)
    add_module_templates(checked.starting_values)
    _REGISTRY[checked.name] = checked
    return checked


def registered_modules() -> tuple[TechniqueModule, ...]:
    """Import the modules SpectraFit ships and list every registered one.

    Returns:
        tuple[TechniqueModule, ...]: Sorted by name.
    """
    _shipped()
    return tuple(_REGISTRY[name] for name in sorted(_REGISTRY))


def module_entries() -> tuple[ModuleEntry, ...]:
    """List each installed module with its six slots.

    Returns:
        tuple[ModuleEntry, ...]: Sorted by name.
    """
    return tuple(
        ModuleEntry(name=module.name, title=module.title, slots=slot_entries(module))
        for module in registered_modules()
    )


def technique_module(name: str) -> TechniqueModule:
    """Find an installed module by name.

    Args:
        name (str): The technique, e.g. ``xas``.

    Returns:
        TechniqueModule: The module.

    Raises:
        UnknownModuleError: If no module has the name.
    """
    modules = {module.name: module for module in registered_modules()}
    if name not in modules:
        problem = f"no technique module {shorten(name)} is installed"
        raise UnknownModuleError(problem, f"use one of {', '.join(modules)}")
    return modules[name]
