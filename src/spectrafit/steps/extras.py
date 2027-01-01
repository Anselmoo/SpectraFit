"""Optional extras a step may need, and whether they are installed.

A step names at most one extra in `Step.requires_extra`. The doors read the same ClassVar: the
MCP door hides the step's tools and names the extra in its status resource; the CLI
and the facade keep the command listed and raise the typed missing-extra error.
Availability is checked with `importlib.util.find_spec`, so checking imports nothing.
"""

import importlib.util
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

type Extra = Literal["arviz", "doe", "hdf5", "image", "marimo", "pdf", "polars", "pyarrow"]
"""The optional extras of `pyproject.toml` that a step can need."""

EXTRA_MODULES: Final[Mapping[Extra, tuple[str, ...]]] = MappingProxyType(
    {
        "arviz": ("arviz", "xarray", "h5netcdf"),
        "doe": ("scipy",),
        "hdf5": ("h5py",),
        "image": ("skimage",),
        "marimo": ("marimo",),
        "pdf": ("pdfplumber", "pdfminer"),
        "polars": ("polars",),
        "pyarrow": ("pyarrow",),
    }
)
"""The top-level modules each extra installs; all must be importable for the extra to count."""


def extra_available(extra: Extra) -> bool:
    """Tell whether every module of an extra can be imported, without importing it.

    Args:
        extra (Extra): The extra.

    Returns:
        bool: True when `find_spec` finds every module of `EXTRA_MODULES[extra]`.
    """
    return all(importlib.util.find_spec(name) is not None for name in EXTRA_MODULES[extra])


def install_hint(extra: Extra) -> str:
    """Give the next step that installs an extra, the one text of every door.

    The CLI and the facade raise it as the next step of the typed missing-extra error; the MCP
    status resource names it for each hidden tool.

    Args:
        extra (Extra): The extra.

    Returns:
        str: ``install the extra: pip install 'spectrafit[<extra>]'``.

    Examples:
        >>> install_hint("hdf5")
        "install the extra: pip install 'spectrafit[hdf5]'"
    """
    return f"install the extra: pip install 'spectrafit[{extra}]'"
