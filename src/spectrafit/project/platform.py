"""The platform class and the cross-class tolerance: the one definition.

A numeric result is expected to be bit for bit the same within a platform class; across classes the
bound is `RTOL`. The replay verdict (`spectrafit.project.replay_artefact`) and the golden numerics
(``tools/numerics_golden.py``) both read the class and the bound from here, so they cannot disagree
on which machines count as the same.

Platform class (`PlatformFacts.key`): the operating system (with the macOS major version on
darwin, whose Accelerate and libm ship with the OS, and the C library and version on Linux,
whose libm is glibc's), the machine architecture (``aarch64`` is written ``arm64``, ``amd64``
``x86_64``), the NumPy version, the BLAS name and version NumPy was built with, the Python
version, the CPU family and the spectrafit-core build. A lock upgrade of NumPy, of
Python or of spectrafit-core is a new class.

The key starts with its version, `KEY_VERSION`. A key without one names fewer facts. It still
reads: `same_class` compares it by the facts it names.
"""

import math
import platform
import re
import sys
from collections.abc import Mapping
from importlib import metadata
from typing import Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

KEY_VERSION: Final = "v2"
"""Version of the key layout, its first part; it changes with what the key names."""

RTOL: Final = 1e-12
"""Across classes every float may move this much relative to the larger magnitude.

The bound holds for preparation outputs and for the fit cases of ``tools/numerics_golden.py``.
It is relative, so it refuses any difference at zero; `relative_offence` takes a scale for numbers
that can cross zero.
"""


def relative_offence(a: float, b: float, scale: float = 0.0) -> float:
    """Return the difference of two floats in units of the cross-class bound.

    A pair is within the bound iff the result is at most 1. Equal floats give 0, which includes
    the same infinity and ``0.0`` against ``-0.0``; two NaNs give 0 and a NaN against a number
    gives inf. Otherwise an infinity on either side gives inf, and so does a bound
    ``RTOL * max(|a|, |b|)`` that underflows to 0, which only floats of magnitude below about
    2.5e-312 reach. Every other pair gives ``|a - b| / (RTOL * max(|a|, |b|))``: relative to the
    larger magnitude, with no absolute term, so a number that should be zero but is not fails.

    With a ``scale`` the bound is ``RTOL * max(|a|, |b|, scale)``: the absolute term of a replay on
    another class. It lets a number near zero move by what the rounding of its
    neighbours moves it, and changes nothing for a number at least as large as the scale. A value
    that sums n terms of size ``scale`` is rounded, on two machines, to within
    ``2 (n + 1) 2^-53 scale``, which is below ``RTOL * scale`` up to n = 4500.

    Args:
        a (float): One float.
        b (float): The other float.
        scale (float): The size of the data the two floats belong to; finite, 0 or above. 0 leaves
            the bound relative.

    Returns:
        float: 0 or above; inf as described.
    """
    if math.isnan(a) or math.isnan(b):
        return 0.0 if math.isnan(a) and math.isnan(b) else math.inf
    if a == b:
        return 0.0
    bound = RTOL * max(abs(a), abs(b), scale)
    if math.isinf(a) or math.isinf(b) or bound == 0.0:
        return math.inf
    return abs(a - b) / bound


_ARCH: Final = {"aarch64": "arm64", "amd64": "x86_64", "x64": "x86_64"}
_CORE: Final = "spectrafit-core"
_COMMIT: Final = re.compile(r"Source-Commit\s*,.*?([0-9a-f]{12})[0-9a-f]{28}/?")
"""The entry of the core wheel's metadata that names the commit it was built from."""
_KEY: Final = re.compile(
    rf"{KEY_VERSION}-(?P<unversioned>.+)\+py[^+]+\+cpu-[^+]+\+core[^+]+",
)


def _keep(data: object, keys: tuple[str, ...]) -> object:
    """Keep the named keys of a mapping; NumPy's build report holds many more than are read.

    Args:
        data (object): What NumPy reported for one section.
        keys (tuple[str, ...]): The keys the model reads.

    Returns:
        object: A dict of those keys that `data` holds, or `data` itself if it is no mapping.
    """
    if not isinstance(data, Mapping):
        return data
    return {key: data[key] for key in keys if key in data}


class _Blas(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str

    @model_validator(mode="before")
    @classmethod
    def _read(cls, data: object) -> object:
        return _keep(data, ("name", "version"))


class _Build(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    blas: _Blas

    @model_validator(mode="before")
    @classmethod
    def _read(cls, data: object) -> object:
        return _keep(data, ("blas",))


class _Simd(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    found: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _read(cls, data: object) -> object:
        return _keep(data, ("found",))


class _NumpyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    build: _Build = Field(alias="Build Dependencies")
    simd: _Simd = Field(default=_Simd(), alias="SIMD Extensions")

    @model_validator(mode="before")
    @classmethod
    def _read(cls, data: object) -> object:
        return _keep(data, ("Build Dependencies", "SIMD Extensions"))

    def cpu_family(self) -> str:
        """Name the CPU family by the instruction sets NumPy found beyond its baseline.

        These sets choose the kernels of NumPy, of its BLAS and of the C library, so they are the
        part of a CPU that can move a last digit. The report has them on every platform. Two
        makers with the same sets are one family.

        Returns:
            str: E.g. ``x86_v3``, several joined by a dot; ``baseline`` if none was found.
        """
        return ".".join(name.lower() for name in self.simd.found) or "baseline"


def _core_build() -> str:
    """Name the installed spectrafit-core build without importing it.

    Returns:
        str: The distribution version, then a dot and the first 12 digits of the commit where the
            wheel names its ``Source-Commit``. A ``+`` of a local version is written as a dot.
    """
    distribution = metadata.distribution(_CORE)
    urls = distribution.metadata.get_all("Project-URL") or []
    commits = [found[1] for url in urls if (found := _COMMIT.fullmatch(url)) is not None]
    return ".".join([distribution.version.replace("+", "."), *commits[:1]])


class PlatformFacts(BaseModel):
    """What decides the platform class.

    Attributes:
        system (str): `sys.platform`, e.g. ``darwin`` or ``linux``.
        os_release (str): The macOS version on darwin, `platform.release` elsewhere.
        libc (str): C library and version, e.g. ``glibc2.41``; empty where unknown.
        machine (str): `platform.machine`.
        numpy_version (str): `numpy.__version__`.
        blas_name (str): The BLAS NumPy was built with, e.g. ``accelerate``.
        blas_version (str): Its version, ``unknown`` for a system BLAS.
        python_version (str): `platform.python_version`, e.g. ``3.13.13``; a ``+`` of a
            development build is written as a dot.
        cpu_family (str): The instruction sets NumPy found beyond its baseline, e.g. ``x86_v3``.
        core_build (str): Version and commit of the installed spectrafit-core.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    system: str
    os_release: str
    libc: str
    machine: str
    numpy_version: str
    blas_name: str
    blas_version: str
    python_version: str
    cpu_family: str
    core_build: str

    @classmethod
    def current(cls) -> Self:
        """Read the facts of the running interpreter.

        Returns:
            Self: The facts.
        """
        numpy_config = _NumpyConfig.model_validate(np.show_config(mode="dicts"))
        blas = numpy_config.build.blas
        darwin = sys.platform == "darwin"
        library, version = platform.libc_ver()
        return cls(
            system=sys.platform,
            os_release=platform.mac_ver()[0] if darwin else platform.release(),
            libc=f"{library}{version}",
            machine=platform.machine(),
            numpy_version=np.__version__,
            blas_name=blas.name,
            blas_version=blas.version,
            python_version=platform.python_version().replace("+", "."),
            cpu_family=numpy_config.cpu_family(),
            core_build=_core_build(),
        )

    def key(self) -> str:
        """Return the platform class key, see the module docstring.

        The key of the layout before `KEY_VERSION` is a part of it, which `same_class` reads.

        Returns:
            str: E.g. ``v2-darwin27-arm64-numpy2.5.4-accelerate+py3.13.13+cpu-asimddp+core0.2.0``.
        """
        return (
            f"{KEY_VERSION}-{self._unversioned_key()}+py{self.python_version}"
            f"+cpu-{self.cpu_family}+core{self.core_build}"
        )

    def _unversioned_key(self) -> str:
        if self.system == "darwin":
            system = f"darwin{self.os_release.split('.')[0]}"
        elif self.system == "linux" and self.libc:
            system = f"linux-{self.libc}"
        else:
            system = self.system
        machine = self.machine.lower()
        blas = self.blas_name + ("" if self.blas_version == "unknown" else self.blas_version)
        return f"{system}-{_ARCH.get(machine, machine)}-numpy{self.numpy_version}-{blas}"


def platform_class() -> str:
    """Return the platform class key of the running interpreter.

    Returns:
        str: `PlatformFacts.key` of `PlatformFacts.current`.
    """
    return PlatformFacts.current().key()


def same_class(stored: str, now: str) -> bool:
    """Tell whether a stored key names the class of another key, at the detail the stored one has.

    A key without a version names no Python version, CPU family or core build, so it is
    compared without them. A key of another version of the layout names no class of this one.

    Args:
        stored (str): The key a record holds.
        now (str): The key to compare it with, as `platform_class` returns it.

    Returns:
        bool: True if both name one class.

    Examples:
        >>> now = "v2-linux-x86_64-numpy2.5.4-openblas+py3.13.13+cpu-x86_v3+core0.2.0"
        >>> same_class("linux-x86_64-numpy2.5.4-openblas", now)
        True
        >>> same_class(now.replace("3.13.13", "3.14.0"), now)
        False
    """
    if stored == now:
        return True
    found = _KEY.fullmatch(now)
    return found is not None and stored == found["unversioned"]
