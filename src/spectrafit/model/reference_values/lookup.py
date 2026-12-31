"""Find a reference value by its id."""

from typing import Final

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.model.reference_values.literature import LITERATURE_VALUES
from spectrafit.model.reference_values.moessbauer import MOESSBAUER_VALUES
from spectrafit.model.reference_values.records import ReferenceValue

REFERENCE_VALUES: Final[tuple[ReferenceValue, ...]] = (*MOESSBAUER_VALUES, *LITERATURE_VALUES)
"""Every reference value SpectraFit ships; ids are unique."""

_BY_ID: Final = {record.id: record for record in REFERENCE_VALUES}


class UnknownReferenceValueError(SpectraFitError, LookupError):
    """No shipped reference value has the id; the message names the known ids."""


def reference_value(key: str) -> ReferenceValue:
    """Give the whole record of a reference value, never the bare number.

    Args:
        key (str): The id of the record.

    Returns:
        ReferenceValue: The record with its unit, zero point, sign convention and source.

    Raises:
        UnknownReferenceValueError: If no record has the id.

    Examples:
        >>> pd = reference_value("fe57-source-pd-vs-alpha-fe")
        >>> f"{pd.value} {pd.unit} against {pd.relative_to}"
        '0.19 mm/s against alpha-Fe'
    """
    record = _BY_ID.get(key)
    if record is None:
        problem = f"no reference value has the id {shorten(key)}"
        raise UnknownReferenceValueError(problem, f"use one of these ids: {', '.join(_BY_ID)}")
    return record
