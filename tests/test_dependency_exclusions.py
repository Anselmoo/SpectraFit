"""PyMC and useful-optimizer are in no dependency group of 2.0.

Two inputs are read: `pyproject.toml` (dependencies, optional extras, dependency groups and build
requirements) and `uv.lock` (every locked package, so a transitive dependency counts, and the
root package's own requirements). Names are compared in their canonical form (PEP 503), so
`PyMC`, `pymc` and `useful_optimizer` are caught like their plain spelling. The checks are pure
functions of the text, so the tests also run them on planted bad input and see them fail.
"""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, ConfigDict, Field

REPO = Path(__file__).resolve().parents[1]
PYMC = "pymc"
USEFUL_OPTIMIZER = "useful-optimizer"


class _Include(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    include_group: str = Field(alias="include-group")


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
    groups: dict[str, tuple[str | _Include, ...]] = Field(
        default_factory=dict, alias="dependency-groups"
    )
    build_system: _BuildSystem = Field(alias="build-system", default_factory=_BuildSystem)


class _Ref(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str


class _Metadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    requires_dist: tuple[_Ref, ...] = Field(default=(), alias="requires-dist")
    requires_dev: dict[str, tuple[_Ref, ...]] = Field(default_factory=dict, alias="requires-dev")


class _Package(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    name: str
    dependencies: tuple[_Ref, ...] = ()
    optional: dict[str, tuple[_Ref, ...]] = Field(
        default_factory=dict, alias="optional-dependencies"
    )
    dev: dict[str, tuple[_Ref, ...]] = Field(default_factory=dict, alias="dev-dependencies")
    metadata: _Metadata = Field(default_factory=_Metadata)


class _Lock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    package: tuple[_Package, ...] = ()


def declared_names(pyproject_text: str) -> frozenset[str]:
    """Return the canonical names the manifest requires in any group."""
    data = _Pyproject.model_validate(tomllib.loads(pyproject_text))
    texts = [
        *data.project.dependencies,
        *(item for extra in data.project.extras.values() for item in extra),
        *(item for group in data.groups.values() for item in group if isinstance(item, str)),
        *data.build_system.requires,
    ]
    return frozenset(canonicalize_name(Requirement(text).name) for text in texts)


def locked_names(lock_text: str) -> frozenset[str]:
    """Return the canonical names of every locked package and every requirement it records."""
    names: set[str] = set()
    for package in _Lock.model_validate(tomllib.loads(lock_text)).package:
        names.add(canonicalize_name(package.name))
        refs = [
            *package.dependencies,
            *(ref for group in package.optional.values() for ref in group),
            *(ref for group in package.dev.values() for ref in group),
            *package.metadata.requires_dist,
            *(ref for group in package.metadata.requires_dev.values() for ref in group),
        ]
        names.update(canonicalize_name(ref.name) for ref in refs)
    return frozenset(names)


def _manifest() -> frozenset[str]:
    return declared_names((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _lock() -> frozenset[str]:
    return locked_names((REPO / "uv.lock").read_text(encoding="utf-8"))


def _is_a_real_reading(manifest: frozenset[str], lock: frozenset[str]) -> None:
    """Fail on an empty or truncated reading, which would make "absent" hold for any name."""
    assert {"spectrafit-core", "pydantic", "pytest"} <= manifest
    assert {"spectrafit", "spectrafit-core", "pydantic", "pytest", "numpy", "arviz"} <= lock


def test_pymc_is_in_no_dependency_group_or_lock_entry() -> None:
    manifest, lock = _manifest(), _lock()
    _is_a_real_reading(manifest, lock)
    assert PYMC not in manifest
    assert PYMC not in lock


def test_useful_optimizer_is_in_no_dependency_group_or_lock_entry() -> None:
    manifest, lock = _manifest(), _lock()
    _is_a_real_reading(manifest, lock)
    assert USEFUL_OPTIMIZER not in manifest
    assert USEFUL_OPTIMIZER not in lock


_CLEAN_PYPROJECT = """
[project]
name = "demo"
dependencies = ["numpy>=2,<3"]
[project.optional-dependencies]
extra = ["arviz>=1,<2"]
[dependency-groups]
dev = ["pytest>=9,<10", { include-group = "lint" }]
lint = ["ruff>=0.17,<0.18"]
[build-system]
requires = ["uv_build>=0.13,<0.14"]
"""

_CLEAN_LOCK = """
[[package]]
name = "demo"
version = "1"
dependencies = [{ name = "numpy" }]
[package.metadata]
requires-dist = [{ name = "numpy", specifier = ">=2,<3" }]
[package.metadata.requires-dev]
dev = [{ name = "pytest", specifier = ">=9,<10" }]

[[package]]
name = "numpy"
version = "2"
"""


@pytest.mark.parametrize("name", ["pymc", "PyMC", "useful-optimizer", "Useful_Optimizer"])
def test_the_clean_inputs_pass_and_the_readers_find_what_is_there(name: str) -> None:
    manifest, lock = declared_names(_CLEAN_PYPROJECT), locked_names(_CLEAN_LOCK)
    assert manifest == {"numpy", "arviz", "pytest", "ruff", "uv-build"}
    assert lock == {"demo", "numpy", "pytest"}
    assert canonicalize_name(name) not in manifest | lock


@pytest.mark.parametrize(
    ("where", "old", "new"),
    [
        ("dependencies", 'dependencies = ["numpy>=2,<3"]', 'dependencies = ["PyMC>=5,<6"]'),
        ("extra", '"arviz>=1,<2"', '"pymc>=5,<6"'),
        ("group", '"ruff>=0.17,<0.18"', '"pymc[extras]>=5,<6"'),
        ("build", '"uv_build>=0.13,<0.14"', '"pymc>=5,<6"'),
    ],
)
def test_pymc_in_the_manifest_is_found_in_every_group(where: str, old: str, new: str) -> None:
    assert old in _CLEAN_PYPROJECT, where
    assert PYMC in declared_names(_CLEAN_PYPROJECT.replace(old, new))


@pytest.mark.parametrize("spelling", ["useful-optimizer", "useful_optimizer", "Useful.Optimizer"])
def test_useful_optimizer_in_the_manifest_is_found_in_any_spelling(spelling: str) -> None:
    planted = _CLEAN_PYPROJECT.replace('"numpy>=2,<3"', f'"{spelling}>=1,<2"')
    assert USEFUL_OPTIMIZER in declared_names(planted)


def test_a_forbidden_package_is_found_in_the_lock_as_package_and_as_requirement() -> None:
    as_package = _CLEAN_LOCK + '\n[[package]]\nname = "pymc"\nversion = "5"\n'
    assert PYMC in locked_names(as_package)
    transitive = _CLEAN_LOCK.replace(
        'dependencies = [{ name = "numpy" }]',
        'dependencies = [{ name = "numpy" }, { name = "Useful_Optimizer" }]',
    )
    assert USEFUL_OPTIMIZER in locked_names(transitive)
    dev_only = _CLEAN_LOCK.replace(
        'dev = [{ name = "pytest", specifier = ">=9,<10" }]',
        'dev = [{ name = "pymc", specifier = ">=5,<6" }]',
    )
    assert PYMC in locked_names(dev_only)
    root_requirement = _CLEAN_LOCK.replace(
        'requires-dist = [{ name = "numpy", specifier = ">=2,<3" }]',
        'requires-dist = [{ name = "useful-optimizer", specifier = ">=1,<2" }]',
    )
    assert USEFUL_OPTIMIZER in locked_names(root_requirement)


def test_an_empty_reading_is_refused_by_the_sanity_check() -> None:
    with pytest.raises(AssertionError):
        _is_a_real_reading(frozenset(), frozenset())
