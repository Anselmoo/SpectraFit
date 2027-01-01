"""A synthetic project of 50 spectra with metadata, for the selection tests.

Spectrum ``i`` (0 to 49) is the seeded batch spectrum number ``i`` of `batch_fixtures`, stored as
a `RawSignal` with this metadata, written out as a plain table so the expected sets of the
tests are worked out by hand and not by a query:

- ``sample``: ``FeS`` for 0 to 19, ``CoS`` for 20 to 34, ``NiS`` for 35 to 49; absent for 13;
- ``temperature`` (integer, kelvin): 100, 150, 200, 250, 300 for ``i % 5`` = 0 to 4; absent for 4
  and 40;
- ``beamtime``: ``bt1`` below 25, ``bt2`` from 25; absent for 22; the integer 2024 instead of a
  string for 12 and 33 (the 2 mistyped values);
- ``quality``: ``bad`` for 3, 11, 17, 24, 30, 41, 47; ``marginal`` for 8 and 29; absent for 31;
  ``good`` otherwise.

So 5 spectra lack a field (13, 4, 40, 22, 31) and 2 carry a mistyped value (12, 33).
"""

from pathlib import Path
from typing import Final

import numpy as np
from tests.batch_fixtures import spectrum

from spectrafit.project import REGISTRY, Metadata, MetaItem
from spectrafit.project.labels import record_labels
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.steps.paths import PathPolicy

COUNT: Final = 50
"""Spectra in the project."""

BAD: Final = frozenset({3, 11, 17, 24, 30, 41, 47})
MARGINAL: Final = frozenset({8, 29})
NO_SAMPLE: Final = frozenset({13})
NO_TEMPERATURE: Final = frozenset({4, 40})
NO_BEAMTIME: Final = frozenset({22})
NO_QUALITY: Final = frozenset({31})
MISTYPED_BEAMTIME: Final = frozenset({12, 33})
TEMPERATURES: Final = (100, 150, 200, 250, 300)


def label_of(index: int) -> str:
    """Name spectrum ``index`` the way its label index does.

    Args:
        index (int): The spectrum number.

    Returns:
        str: ``run_<index>``.
    """
    return f"run_{index}"


def _sample(index: int) -> str:
    return "FeS" if index < 20 else "CoS" if index < 35 else "NiS"  # the table above


def _quality(index: int) -> str:
    return "bad" if index in BAD else "marginal" if index in MARGINAL else "good"


def metadata_of(index: int) -> Metadata:
    """Write the metadata of spectrum ``index`` from the table in the module text.

    Args:
        index (int): The spectrum number, 0 to 49.

    Returns:
        Metadata: The items it has; absent fields are left out, mistyped ones are integers.
    """
    items: list[MetaItem] = []
    if index not in NO_SAMPLE:
        items.append(MetaItem(key="sample", value=_sample(index), source="user"))
    if index not in NO_TEMPERATURE:
        items.append(
            MetaItem(key="temperature", value=TEMPERATURES[index % 5], unit="K", source="user")
        )
    if index in MISTYPED_BEAMTIME:
        items.append(MetaItem(key="beamtime", value=2024, source="user"))
    elif index not in NO_BEAMTIME:
        items.append(MetaItem(key="beamtime", value="bt1" if index < 25 else "bt2", source="user"))
    if index not in NO_QUALITY:
        items.append(MetaItem(key="quality", value=_quality(index), source="user"))
    return Metadata.of(items=tuple(items))


def raw_signal(index: int, like: int | None = None) -> RawSignal:
    """Build spectrum ``index`` as a stored signal.

    Args:
        index (int): The spectrum number; it selects the noise seed.
        like (int | None): The number whose metadata the signal carries; None means ``index``.

    Returns:
        RawSignal: The batch spectrum of that number, with its metadata and sigma.
    """
    data = spectrum(index)
    return RawSignal(
        axis=np.array(data.x),
        values=np.array(data.y),
        sigma=None if data.sigma is None else np.array(data.sigma),
        axis_unit="1",
        value_unit="1",
        source=SourceFile(path=f"raw/{label_of(index)}.dat", sha256="sha256:" + "22" * 32),
        metadata=metadata_of(index if like is None else like),
    )


def build_project(
    root: Path, indices: tuple[int, ...] = tuple(range(COUNT))
) -> tuple[ProjectSession, dict[str, int]]:
    """Make a project and store the given spectra, with a label each.

    Args:
        root (Path): An existing empty folder.
        indices (tuple[int, ...]): The spectra to store, in this order.

    Returns:
        tuple[ProjectSession, dict[str, int]]: The bound project and the spectrum number of
            every content id.
    """
    init_project(root)
    project = open_project(root, policy=PathPolicy.LOCATE)
    signals = tuple(raw_signal(index) for index in indices)
    ids = tuple(project.store.put(signal, REGISTRY) for signal in signals)
    record_labels(project, ids, tuple((label_of(index), 1) for index in indices), signals)
    return project, dict(zip(ids, indices, strict=True))


def add_spectrum(project: ProjectSession, index: int, like: int) -> str:
    """Store one more spectrum and label it.

    Args:
        project (ProjectSession): The bound project.
        index (int): The spectrum number.
        like (int): The number whose metadata it carries.

    Returns:
        str: Its content id.
    """
    signal = raw_signal(index, like)
    content_id = project.store.put(signal, REGISTRY)
    record_labels(project, (content_id,), ((label_of(index), 1),), (signal,))
    return content_id
