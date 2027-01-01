"""Signals and a fetcher for the PrepStep tests: small builders, no logic of their own."""

import numpy as np
import numpy.typing as npt

from spectrafit.project import OperationRef, PreparedSignal, RawSignal, SourceFile, content_hash
from spectrafit.schema import Document
from spectrafit.steps import FetchDocument

SOURCE = SourceFile(path="raw/scan.dat", sha256="sha256:" + "22" * 32)
ZERO = "sha256:" + "00" * 32
OPERATION = OperationRef(name="shift_t0", digest=ZERO)

type Floats = npt.ArrayLike


def raw(
    axis: Floats,
    values: Floats,
    sigma: Floats | None = None,
    *,
    axis_unit: str = "eV",
    value_unit: str = "a.u.",
) -> RawSignal:
    """Build a raw signal.

    Args:
        axis (Floats): The axis.
        values (Floats): The values.
        sigma (Floats | None): The uncertainties, or None.
        axis_unit (str): Unit of the axis.
        value_unit (str): Unit of the values.

    Returns:
        RawSignal: The signal.
    """
    return RawSignal(
        axis=np.asarray(axis, dtype=np.float64),
        values=np.asarray(values, dtype=np.float64),
        sigma=None if sigma is None else np.asarray(sigma, dtype=np.float64),
        axis_unit=axis_unit,
        value_unit=value_unit,
        source=SOURCE,
    )


def prepared(  # noqa: PLR0913  # one keyword per stored per-point field
    axis: Floats,
    values: Floats,
    *,
    sigma: Floats | None = None,
    masked: tuple[int, ...] = (),
    n_contrib: tuple[int, ...] = (),
    birge: Floats | None = None,
    axis_unit: str = "eV",
    value_unit: str = "a.u.",
) -> PreparedSignal:
    """Build a prepared signal.

    Args:
        axis (Floats): The axis.
        values (Floats): The values; NaN only at masked points.
        sigma (Floats | None): The uncertainties, NaN only at masked points, or None.
        masked (tuple[int, ...]): The masked indices.
        n_contrib (tuple[int, ...]): Contributions per point, or empty.
        birge (Floats | None): Birge ratio per point, or None.
        axis_unit (str): Unit of the axis.
        value_unit (str): Unit of the values.

    Returns:
        PreparedSignal: The signal.
    """
    return PreparedSignal(
        parents=(ZERO,),
        axis=np.asarray(axis, dtype=np.float64),
        values=np.asarray(values, dtype=np.float64),
        sigma=None if sigma is None else np.asarray(sigma, dtype=np.float64),
        masked=masked,
        n_contrib=n_contrib,
        birge=None if birge is None else np.asarray(birge, dtype=np.float64),
        axis_unit=axis_unit,
        value_unit=value_unit,
        operation=OPERATION,
    )


def fetcher(*signals: Document) -> FetchDocument:
    """Make a `FetchDocument` over documents held in memory.

    Args:
        *signals (BaseModel): The documents; each is found by its content hash.

    Returns:
        FetchDocument: Reads a document by content id.
    """
    table: dict[str, Document] = {content_hash(signal): signal for signal in signals}
    return table.__getitem__
