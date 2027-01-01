"""Manifests declare version ranges, lockfiles hold the exact versions.

Every requirement in pyproject.toml (dependencies, optional extras, dependency groups and build
requirements) and every dependency in package.json has a lower bound
(`>=`) and an upper bound (`<`) and no exact pin; uv.lock and package-lock.json pin the exact
versions and hashes that are installed.
"""

import json
import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from pydantic import BaseModel, ConfigDict, Field

REPO = Path(__file__).resolve().parents[1]
_NPM_RANGE = re.compile(r"^>=\d+(\.\d+){0,2} <\d+(\.\d+){0,2}$")


class _Project(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    dependencies: tuple[str, ...] = ()
    extras: dict[str, tuple[str, ...]] = Field(default_factory=dict, alias="optional-dependencies")


class _BuildSystem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    requires: tuple[str, ...] = ()


class _Pyproject(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    project: _Project
    groups: dict[str, tuple[str, ...]] = Field(default_factory=dict, alias="dependency-groups")
    build_system: _BuildSystem = Field(alias="build-system")


class _PackageJson(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    dependencies: dict[str, str] = Field(default_factory=dict)
    dev: dict[str, str] = Field(default_factory=dict, alias="devDependencies")
    peer: dict[str, str] = Field(default_factory=dict, alias="peerDependencies")
    optional: dict[str, str] = Field(default_factory=dict, alias="optionalDependencies")


EXACT_PIN = "spectrafit-core"
"""The one requirement pinned with ``==``: the core, since another version can move a number."""


def _python_requirements() -> list[str]:
    data = _Pyproject.model_validate(
        tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    )
    return [
        *data.project.dependencies,
        *(item for extra in data.project.extras.values() for item in extra),
        *(item for group in data.groups.values() for item in group),
        *data.build_system.requires,
    ]


def _npm_dependencies() -> dict[str, str]:
    data = _PackageJson.model_validate(
        json.loads((REPO / "package.json").read_text(encoding="utf-8"))
    )
    return {**data.dependencies, **data.dev, **data.peer, **data.optional}


@pytest.mark.parametrize("text", _python_requirements())
def test_python_requirement_is_a_bounded_range(text: str) -> None:
    requirement = Requirement(text)
    operators = sorted(spec.operator for spec in requirement.specifier)
    if requirement.name == EXACT_PIN:
        assert operators == ["=="], f"{text}: the core is pinned exactly"
        return
    assert operators == ["<", ">="], f"{text}: want exactly one '>=' and one '<'"


@pytest.mark.parametrize(("name", "spec"), sorted(_npm_dependencies().items()))
def test_npm_dependency_is_a_bounded_range(name: str, spec: str) -> None:
    assert _NPM_RANGE.match(spec), f"{name}: {spec!r}; want '>=X.Y <Z'"


def test_every_optional_extra_is_range_checked_and_installed_for_the_tests() -> None:
    """An extra is checked by the range test and installed by the dev group, or CI misses it."""
    data = _Pyproject.model_validate(
        tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    )
    extras, dev = data.project.extras, data.groups["dev"]
    assert extras, "an optional extra is declared"
    checked = set(_python_requirements())
    installed = {Requirement(item).name: str(Requirement(item).specifier) for item in dev}
    for name, items in extras.items():
        for item in items:
            requirement = Requirement(item)
            assert item in checked, f"extra {name}: {item} is not range-checked"
            assert installed.get(requirement.name) == str(requirement.specifier), (
                f"extra {name}: {item} is not in the dev group with the same range"
            )


def test_planted_exact_pin_is_rejected() -> None:
    operators = sorted(spec.operator for spec in Requirement("ruff==0.17.4").specifier)
    assert operators != ["<", ">="]
    assert not _NPM_RANGE.match("7.0.2")
    assert not _NPM_RANGE.match("^7.0.2")
