"""spectrafit-core is one exact release from PyPI, as locked."""

import json
import os
import tomllib
from importlib.metadata import metadata, version
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from pydantic import BaseModel, ConfigDict

EXTERNAL_BUILD_ENV = "SF_EXTERNAL_CORE_BUILD"
external_build_skip = pytest.mark.skipif(
    os.environ.get(EXTERNAL_BUILD_ENV) == "1",
    reason=f"{EXTERNAL_BUILD_ENV}=1: an external build installs another core on purpose",
)

REPO = Path(__file__).resolve().parents[1]
CORE = "spectrafit-core"
CORE_VERSION = "0.2.0a1"
CORE_SHA = "93b394bf01cdf97aa8bdc591b9cac9d95eb18c8c"
# The hashes of the released wheels, in the order macOS x86_64, macOS arm64, Linux aarch64,
# Linux x86_64, Windows x86_64, each for the stable ABI from CPython 3.13 on.
CORE_WHEEL_SHA256 = frozenset(
    {
        "2778c1f58af6b1a0f279c28fa8d14ba1557faf03ff7c2ede794696e1a627fb4c",
        "bf00d0ee85e0681cf2cdd8086b81b2100e1023a6d81ad8d8a0a3e1dd3b4a7b9f",
        "b4d42fff28cb54089b31eb40a9544dc50593d8af2f841ed1ba20c23adeab4bb0",
        "f069c31d7280f7b3879a5e4624d33a3ecff0ecaa9982450f92fa3c71f993ee75",
        "0640dc7893f994c19a1278e77ede3046472675c3f9ebfa11e94d65d76573ac45",
    }
)
# the exact version in pyproject.toml, the hashes in uv.lock
CORE_PIN = f"=={CORE_VERSION}"
INDEX_URL = "https://pypi.org/simple"


class LockedSource(BaseModel):
    """Where uv resolved a package from.

    Attributes:
        registry (str | None): Index URL, or None for a non-registry source.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    registry: str | None = None


class LockedWheel(BaseModel):
    """One wheel file recorded in uv.lock.

    Attributes:
        url (str): Download URL; its last path segment is the wheel file name.
        hash (str): `sha256:<hex>` digest uv checks on install.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    url: str
    hash: str

    @property
    def filename(self) -> str:
        """Wheel file name taken from the URL.

        Returns:
            str: The last path segment of `url`.
        """
        return self.url.rsplit("/", 1)[-1]


class LockedPackage(BaseModel):
    """One `[[package]]` table of uv.lock.

    Attributes:
        name (str): Normalised distribution name.
        version (str): Locked version.
        source (LockedSource): Where the package comes from.
        wheels (tuple[LockedWheel, ...]): Locked wheels; empty for the project itself.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    version: str
    source: LockedSource
    wheels: tuple[LockedWheel, ...] = ()


class Lock(BaseModel):
    """The part of uv.lock these tests read.

    Attributes:
        package (tuple[LockedPackage, ...]): Every locked package.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    package: tuple[LockedPackage, ...]


def _locked_core() -> LockedPackage:
    lock = Lock.model_validate(tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8")))
    (core,) = (p for p in lock.package if p.name == CORE)
    return core


def test_pyproject_pins_core_exactly_and_names_no_index() -> None:
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = [d.split("#")[0].strip() for d in config["project"]["dependencies"]]
    assert f"{CORE}{CORE_PIN}" in dependencies
    uv = config["tool"]["uv"]
    assert "index" not in uv
    assert "sources" not in uv


def test_lock_takes_core_from_pypi_with_the_released_hashes() -> None:
    core = _locked_core()
    assert core.version == CORE_VERSION
    assert core.source.registry == INDEX_URL
    hashes = [w.hash for w in core.wheels]
    assert len(hashes) == len(set(hashes))
    assert set(hashes) == {f"sha256:{digest}" for digest in CORE_WHEEL_SHA256}
    for wheel in core.wheels:
        algorithm, _, digest = wheel.hash.partition(":")
        assert algorithm == "sha256"
        assert len(digest) == 64


def test_lock_covers_ci_linux() -> None:
    names = [wheel.filename for wheel in _locked_core().wheels]
    assert any("cp313" in n and "manylinux" in n and "x86_64" in n for n in names)


def test_lock_covers_macos_arm64() -> None:
    names = [wheel.filename for wheel in _locked_core().wheels]
    assert any("cp313" in n and "macosx" in n and "arm64" in n for n in names)


def test_lock_covers_windows() -> None:
    names = [wheel.filename for wheel in _locked_core().wheels]
    assert any("cp313" in n and "win_amd64" in n for n in names)


def test_no_package_comes_from_another_index() -> None:
    lock = Lock.model_validate(tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8")))
    elsewhere = {p.name for p in lock.package if p.source.registry != INDEX_URL}
    assert elsewhere == {"spectrafit"}


def test_lock_has_wheel_for_this_interpreter() -> None:
    supported = set(sys_tags())
    tags = [parse_wheel_filename(wheel.filename)[3] for wheel in _locked_core().wheels]
    assert any(supported & set(wheel_tags) for wheel_tags in tags)


@external_build_skip
def test_installed_core_is_the_locked_release() -> None:
    import spectrafit_core  # noqa: PLC0415 - import is the check, after the version test

    locked = _locked_core().version
    assert version(CORE) == locked
    assert spectrafit_core.__version__ == locked


@external_build_skip
def test_installed_core_build_sha_is_the_pinned_commit() -> None:
    from spectrafit_core import _core  # noqa: PLC0415 - import is the check

    capabilities = json.loads(_core.capabilities())
    assert capabilities["core_sha"] == CORE_SHA
    sources = [
        entry.partition(", ")[2]
        for entry in metadata(CORE).get_all("Project-URL", [])
        if entry.startswith("Source-Commit, ")
    ]
    assert len(sources) == 1
    assert parse_qs(urlsplit(sources[0]).query)["q"] == [CORE_SHA]
