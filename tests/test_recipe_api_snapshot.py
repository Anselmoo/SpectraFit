"""The recipe API has no list form, no `.then()` chain and no `@prep.recipe` decorator.

A recipe is an explicit DAG of typed steps: people call the typed functions of the notebook,
which record the lineage, and programs write the stored step list. The three other notations must
not come in by accident, so this module pins two things:

* a committed snapshot of the public names of `spectrafit`, `spectrafit.prep` and
  `spectrafit.project` (`tests/golden/api/public_names.txt`); a new public name is a reviewed
  change of that file, and
* the exact banned set below, which is checked on the real packages and, as a control, on
  planted ones.

`spectrafit.project.recipe` is the lineage `Recipe` (a DAG model with `roots` and `steps`); it
is a module of the project unit and not the decorator. What is banned is a *callable* named
`recipe` in `spectrafit` or in `spectrafit.prep` (that is `@prep.recipe`), not that module.
"""

import importlib
import inspect
import pkgutil
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ValidationError

import spectrafit
import spectrafit.prep
import spectrafit.project
from spectrafit.project.recipe import Recipe
from spectrafit.schema import Document
from spectrafit.steps import registered_steps

SNAPSHOT = Path(__file__).resolve().parent / "golden" / "api" / "public_names.txt"
PACKAGES: Final = ("spectrafit", "spectrafit.prep", "spectrafit.project")

#: A method that chains signal, document or step values: `signal.then(step)`.
BANNED_CHAIN_METHODS: Final = frozenset({"then", "__rshift__"})
#: A constructor that builds a recipe from a list of steps instead of the explicit DAG.
BANNED_LIST_CONSTRUCTORS: Final = frozenset(
    {"from_list", "from_steps", "from_sequence", "from_chain", "from_pipeline"}
)
#: The decorator name: `@prep.recipe` (a callable named so in `spectrafit` or `spectrafit.prep`).
BANNED_DECORATOR: Final = "recipe"


def _public_names(package: types.ModuleType) -> list[str]:
    """Name the public API of a package: its `__all__`, else its non-module public attributes.

    A submodule is left out because importing it elsewhere adds it as an attribute, so the
    names would depend on test order; submodules are scanned by `_walk` instead.

    Args:
        package (types.ModuleType): The package.

    Returns:
        list[str]: The sorted names.
    """
    declared = getattr(package, "__all__", None)
    if declared is not None:
        return sorted(declared)
    return sorted(
        name
        for name, member in vars(package).items()
        if not name.startswith("_") and not isinstance(member, types.ModuleType)
    )


def _walk(package: types.ModuleType) -> Iterator[types.ModuleType]:
    """Yield a package and every module below it, imported.

    Args:
        package (types.ModuleType): The package.

    Yields:
        types.ModuleType: The package, then each module below it.
    """
    yield package
    for info in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
        yield importlib.import_module(info.name)


def _rendered() -> str:
    lines: list[str] = []
    for name in PACKAGES:
        lines.append(f"[{name}]")
        lines.extend(_public_names(importlib.import_module(name)))
    return "\n".join(lines) + "\n"


def _classes(modules: list[types.ModuleType]) -> set[type]:
    """Collect the classes the recipe API exposes: any public class, not only models.

    Args:
        modules (list[types.ModuleType]): Modules whose public classes of `spectrafit` count.

    Returns:
        set[type]: Those classes, the registered steps and the document types.
    """
    found: set[type] = set(registered_steps())
    pending: list[type] = list(Document.__subclasses__())
    while pending:
        cls = pending.pop()
        found.add(cls)
        pending.extend(cls.__subclasses__())
    for module in modules:
        found.update(
            member
            for name, member in inspect.getmembers(module, inspect.isclass)
            if not name.startswith("_") and member.__module__.split(".")[0] == "spectrafit"
        )
    return found


def _banned_hits(modules: list[types.ModuleType], classes: set[type]) -> list[str]:
    """List every banned name in the modules and classes; empty means clean.

    Args:
        modules (list[types.ModuleType]): Modules scanned for a callable named `recipe` and for
            a module-level function that chains or builds a recipe from a list.
        classes (set[type]): Classes scanned for a chain method or a list constructor.

    Returns:
        list[str]: The sorted dotted names found.
    """
    hits: list[str] = []
    for module in modules:
        name = module.__name__
        is_prep_or_root = name in {"spectrafit", "spectrafit.prep"} or name.startswith(
            "spectrafit.prep."
        )
        decorator = getattr(module, BANNED_DECORATOR, None)
        # the project unit's `recipe` is a module, so there only a callable counts
        if decorator is not None and (is_prep_or_root or callable(decorator)):
            hits.append(f"{name}.{BANNED_DECORATOR}")
        hits.extend(
            f"{name}.{function}"
            for function in sorted(
                (BANNED_CHAIN_METHODS | BANNED_LIST_CONSTRUCTORS) & vars(module).keys()
            )
            if callable(vars(module)[function])
        )
    for cls in classes:
        owned = {*dir(cls), *getattr(cls, "model_fields", {})}
        hits.extend(
            f"{cls.__module__}.{cls.__qualname__}.{banned}"
            for banned in sorted((BANNED_CHAIN_METHODS | BANNED_LIST_CONSTRUCTORS) & owned)
        )
    return sorted(hits)


def _real_modules() -> list[types.ModuleType]:
    return [spectrafit, *_walk(spectrafit.prep), *_walk(spectrafit.project)]


def test_the_public_names_equal_the_committed_snapshot() -> None:
    committed = SNAPSHOT.read_text(encoding="utf-8")
    assert _rendered() == committed, (
        f"the public names of {', '.join(PACKAGES)} changed; review the diff against "
        f"{SNAPSHOT.relative_to(SNAPSHOT.parents[2])} and edit that file by hand "
        "(a new name must not be a list form, a `.then()` chain or `@prep.recipe`)"
    )


def test_a_stray_package_attribute_does_not_enter_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool that injects a public name into a package leaves the snapshot unchanged.

    mutmut's trampoline adds `MutantDict` to every module of its mutants tree; with no
    `__all__` the fallback scan of `vars(package)` would report it and fail every mutation run.
    Each package in `PACKAGES` therefore declares `__all__`.
    """
    for name in PACKAGES:
        monkeypatch.setattr(
            importlib.import_module(name), "StrayInjectedName", object(), raising=False
        )
    assert _rendered() == SNAPSHOT.read_text(encoding="utf-8")


def test_the_snapshot_names_no_banned_name() -> None:
    banned = BANNED_CHAIN_METHODS | BANNED_LIST_CONSTRUCTORS | {BANNED_DECORATOR}
    names = set(SNAPSHOT.read_text(encoding="utf-8").splitlines())
    assert names.isdisjoint(banned)


def test_no_banned_name_exists_in_the_public_api() -> None:
    modules = _real_modules()
    assert _banned_hits(modules, _classes(modules)) == []


def test_the_project_recipe_module_is_the_lineage_dag_not_the_decorator() -> None:
    project_recipe = importlib.import_module("spectrafit.project.recipe")
    assert isinstance(project_recipe, types.ModuleType)
    assert not callable(project_recipe)
    assert {"roots", "steps"} <= set(Recipe.model_fields)
    assert not hasattr(spectrafit.prep, BANNED_DECORATOR)
    assert not hasattr(spectrafit, BANNED_DECORATOR)


def test_a_bare_list_is_no_recipe() -> None:
    with pytest.raises(ValidationError):
        Recipe.model_validate([{"kind": "smooth", "parameters": {}, "inputs": []}])
    kinds = {parameter.kind for parameter in inspect.signature(Recipe).parameters.values()}
    assert kinds <= {inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD}


def _planted_modules() -> tuple[list[types.ModuleType], set[type]]:
    modules = [
        types.ModuleType(name)
        for name in ("spectrafit.prep.planted", "spectrafit", "spectrafit.project.planted")
    ]
    for module in modules:
        vars(module)[BANNED_DECORATOR] = lambda: None
    vars(modules[0])["from_steps"] = lambda: None
    vars(modules[2])["then"] = lambda: None

    class Chained(BaseModel):
        def then(self) -> None: ...

    class Listed(BaseModel):
        @classmethod
        def from_list(cls) -> None: ...

    class Plain:
        def then(self) -> None: ...

    return modules, {Chained, Listed, Plain}


def test_the_scan_sees_every_planted_banned_name() -> None:
    modules, classes = _planted_modules()
    hits = _banned_hits(modules, classes)
    assert [hit for hit in hits if hit.endswith(".recipe")] == [
        "spectrafit.prep.planted.recipe",
        "spectrafit.project.planted.recipe",
        "spectrafit.recipe",
    ]
    assert "spectrafit.prep.planted.from_steps" in hits  # a module-level list constructor
    assert "spectrafit.project.planted.then" in hits  # a module-level chain function
    assert any(hit.endswith("Chained.then") for hit in hits)
    assert any(hit.endswith("Listed.from_list") for hit in hits)
    assert any(hit.endswith("Plain.then") for hit in hits)  # a class that is no model
    assert len(hits) == 8


def test_a_public_class_that_is_no_model_is_collected() -> None:
    planted = types.ModuleType("spectrafit.planted")

    class Plain:
        def then(self) -> None: ...

    Plain.__module__ = "spectrafit.planted"
    vars(planted)["Plain"] = Plain
    assert Plain in _classes([planted])
    hits = _banned_hits([planted], _classes([planted]))
    assert len(hits) == 1
    assert hits[0].endswith("Plain.then")


def test_the_scan_leaves_the_project_recipe_module_alone() -> None:
    project = types.ModuleType("spectrafit.project")
    vars(project)["recipe"] = types.ModuleType("spectrafit.project.recipe")
    assert _banned_hits([project], set()) == []
