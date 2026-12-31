"""Text tables and options for the read tests: small builders, no logic of their own."""

from collections.abc import Callable, Iterable

import numpy as np
import numpy.typing as npt
import pytest

from spectrafit.errors import SpectraFitError
from spectrafit.project import RawSignal
from spectrafit.reading.columns import ColumnsOptions

_SEPARATORS = {"whitespace": "  ", ",": ",", ";": ";", "\t": "\t"}


def render(
    rows: Iterable[Iterable[float]],
    *,
    delimiter: str = "whitespace",
    decimal: str = ".",
    head: str = "",
) -> bytes:
    """Write rows of floats as a text table with ``repr`` precision.

    Returns:
        bytes: UTF-8 text, ``head`` first, then one line per row.
    """
    lines = [
        _SEPARATORS[delimiter].join(repr(float(cell)).replace(".", decimal) for cell in row)
        for row in rows
    ]
    return (head + "\n".join(lines) + "\n").encode()


def gaussian(axis: npt.NDArray[np.float64], centre: float, width: float) -> npt.NDArray[np.float64]:
    """Give a unit-height Gaussian on an axis.

    Returns:
        npt.NDArray[np.float64]: The values.
    """
    return np.exp(-0.5 * ((axis - centre) / width) ** 2)


def columns_options(**fields: object) -> ColumnsOptions:
    """Build options with the units every test needs.

    Returns:
        ColumnsOptions: The validated options.
    """
    marks = {
        k: fields.pop(k)
        for k in ("delimiter", "decimal", "comment_prefix", "header_rows")
        if k in fields
    }
    return ColumnsOptions.model_validate(
        {"axis_unit": "eV", "value_unit": "a.u.", "table": marks, **fields}
    )


def same(signal: RawSignal, axis: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> bool:
    """Compare a signal's arrays with the truth exactly.

    Returns:
        bool: True if axis and values are equal.
    """
    return np.array_equal(signal.axis, axis) and np.array_equal(signal.values, values)


def refusal(call: Callable[[], object]) -> tuple[str, str]:
    """Run a call that must raise a `SpectraFitError` and give what the error says.

    Returns:
        tuple[str, str]: The ``problem`` and the ``next_step`` of the error.
    """
    with pytest.raises(SpectraFitError) as caught:
        call()
    return caught.value.problem, caught.value.next_step
