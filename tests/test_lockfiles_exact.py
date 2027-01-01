"""The lockfiles hold exact versions and digests of what the manifests ask for.

`tests/test_dependency_ranges.py` checks the bounded ranges of the
manifests. This file checks ``uv.lock`` and ``package-lock.json``.
"""

import json
import re
import tomllib
from pathlib import Path
from typing import Final

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, ConfigDict, Field

pytestmark = [pytest.mark.structural]

REPO: Final = Path(__file__).resolve().parents[1]
UV_LOCK: Final = (REPO / "uv.lock").read_text(encoding="utf-8")
NPM_LOCK: Final = (REPO / "package-lock.json").read_text(encoding="utf-8")
PYPROJECT: Final = (REPO / "pyproject.toml").read_text(encoding="utf-8")
EXACT: Final = re.compile(r"\d+(?:\.\d+)*[0-9A-Za-z.+-]*")
SHA256: Final = re.compile(r"sha256:[0-9a-f]{64}")
INTEGRITY: Final = re.compile(r"sha512-[A-Za-z0-9+/]{86}==")


class _File(BaseModel):
    hash: str = ""


class _Package(BaseModel):
    name: str
    version: str = ""
    source: dict[str, str]
    sdist: _File | None = None
    wheels: tuple[_File, ...] = ()


class _UvLock(BaseModel):
    package: tuple[_Package, ...] = Field(min_length=1)


class _NpmPackage(BaseModel):
    version: str = ""
    integrity: str = ""


class _NpmLock(BaseModel):
    model_config = ConfigDict(extra="ignore")

    packages: dict[str, _NpmPackage] = Field(min_length=2)


class _Project(BaseModel):
    dependencies: tuple[str, ...] = Field(min_length=1)


def _uv_problems(lock: str, manifest: str) -> list[str]:
    """Name every package of ``uv.lock`` that is not exact, and every requirement it misses.

    Args:
        lock (str): The text of ``uv.lock``.
        manifest (str): The text of ``pyproject.toml``.

    Returns:
        list[str]: One line per problem.
    """
    packages = _UvLock.model_validate(tomllib.loads(lock)).package
    found: list[str] = []
    for package in packages:
        if "registry" not in package.source:
            continue
        files = [*package.wheels, *([package.sdist] if package.sdist is not None else [])]
        if EXACT.fullmatch(package.version) is None:
            found.append(f"{package.name}: no exact version")
        if not files or any(SHA256.fullmatch(file.hash) is None for file in files):
            found.append(f"{package.name}: a file without a sha256")
    versions = {package.name: package.version for package in packages}
    project = _Project.model_validate(tomllib.loads(manifest)["project"])
    for requirement in map(Requirement, project.dependencies):
        version = versions.get(canonicalize_name(requirement.name), "")
        if not version or not requirement.specifier.contains(version, prereleases=True):
            found.append(f"{requirement.name}: the lock has {version or 'nothing'}")
    return found


def _npm_problems(lock: str) -> list[str]:
    """Name every package of ``package-lock.json`` without an exact version and a digest.

    Args:
        lock (str): The text of ``package-lock.json``.

    Returns:
        list[str]: One line per problem.
    """
    packages = _NpmLock.model_validate(json.loads(lock)).packages
    return [
        name
        for name, package in packages.items()
        if name
        and (
            EXACT.fullmatch(package.version) is None
            or INTEGRITY.fullmatch(package.integrity) is None
        )
    ]


def test_uv_lock_holds_exact_versions_and_digests() -> None:
    assert _uv_problems(UV_LOCK, PYPROJECT) == []


def test_package_lock_holds_exact_versions_and_digests() -> None:
    assert _npm_problems(NPM_LOCK) == []


@pytest.mark.parametrize(
    ("pattern", "planted", "said"),
    [
        (r'(name = "numpy"\nversion = )"[^"]+"', r'\1">=2.5"', "numpy: no exact version"),
        (r'(name = "numpy"\nversion = )"[^"]+"', r'\1"1.0"', "numpy: the lock has 1.0"),
        (r'(name = )"rfc8785"(\nversion)', r'\1"other"\2', "rfc8785: the lock has nothing"),
        (r'hash = "sha256:[0-9a-f]+"', 'hash = ""', ": a file without a sha256"),
    ],
)
def test_a_planted_fault_in_uv_lock_is_reported(pattern: str, planted: str, said: str) -> None:
    lock, count = re.subn(pattern, planted, UV_LOCK, count=1)
    assert count == 1
    assert any(problem.endswith(said) for problem in _uv_problems(lock, PYPROJECT))


@pytest.mark.parametrize(
    ("pattern", "planted"),
    [
        (r'("node_modules/esbuild": \{\s*"version": )"[^"]+"', r'\1"^0.28.2"'),
        (r'("node_modules/esbuild": \{[^}]*?"integrity": )"[^"]+"', r'\1"sha1-abc="'),
    ],
)
def test_a_planted_fault_in_package_lock_is_reported(pattern: str, planted: str) -> None:
    lock, count = re.subn(pattern, planted, NPM_LOCK, count=1)
    assert count == 1
    assert _npm_problems(lock) == ["node_modules/esbuild"]
