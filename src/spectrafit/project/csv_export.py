"""CSV export of a fitted result in long format, never a formatted value(sigma).

One row per parameter and one per measurement condition; value and sigma are
written with ``repr`` of the float, which reads back to the same number. A missing sigma or
sigma method is an empty cell. Names and units are written as stored.

A parameter carries the reason its sigma is withheld and the held
parameters a shown sigma is conditional on; the two columns ``sigma_withheld`` and
``conditional_on`` carry them, encoded as the batch CSV encodes its ``sigma_withheld`` and
``conditional_on`` cells: the reason as is, the names joined by `CONDITIONAL_SEPARATOR`, an
empty cell for none (and for every condition row). They are the last two columns.
"""

import csv
import io
from typing import Final

from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import stored_id
from spectrafit.project.tiers import ModelledResult, ParameterValue

CSV_COLUMNS: Final = (
    "record",
    "name",
    "value",
    "sigma",
    "sigma_method",
    "unit",
    "provenance",
    "sigma_withheld",
    "conditional_on",
)
"""Columns of the export, in order."""

CONDITIONAL_SEPARATOR: Final = ";"
"""Joins the names of a ``conditional_on`` cell, here and in the batch CSV; no qualified
parameter name contains it."""


def _number(number: float | None) -> str:
    """Write a float with full precision, or an empty cell for None.

    Args:
        number (float | None): The number.

    Returns:
        str: ``repr`` of the float, which reads back to the same float; empty for None.
    """
    return "" if number is None else repr(number)


def _parameter_row(parameter: ParameterValue, provenance: str) -> tuple[str, ...]:
    """Return the row of one fitted parameter.

    Args:
        parameter (ParameterValue): The parameter.
        provenance (str): Content hash of the result it comes from.

    Returns:
        tuple[str, ...]: One cell per column.
    """
    return (
        "parameter",
        parameter.name,
        _number(parameter.value),
        _number(parameter.sigma),
        parameter.sigma_method or "",
        parameter.unit,
        provenance,
        parameter.sigma_withheld or "",
        CONDITIONAL_SEPARATOR.join(parameter.conditional_on),
    )


def _condition_row(condition: Condition, provenance: str) -> tuple[str, ...]:
    """Return the row of one measurement condition.

    Args:
        condition (Condition): The condition.
        provenance (str): Content hash of the result it comes from.

    Returns:
        tuple[str, ...]: One cell per column; the sigma method, reason and mark are empty.
    """
    return (
        "condition",
        condition.name,
        _number(condition.value),
        _number(condition.sigma),
        "",
        condition.unit,
        provenance,
        "",
        "",
    )


def export_parameters_csv(result: ModelledResult) -> str:
    """Write the parameters and conditions of a result as CSV text in long format.

    Args:
        result (ModelledResult): The result.

    Returns:
        str: A header row, then one row per parameter and one per condition, in stored order;
            newline line ends, quoted where a cell needs it. Every row carries the id
            ``result`` is stored under as its provenance (`stored_id`): its content hash, unless
            a migration changed it since.
    """
    provenance = stored_id(result)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for parameter in result.parameters:
        writer.writerow(_parameter_row(parameter, provenance))
    for condition in result.conditions:
        writer.writerow(_condition_row(condition, provenance))
    return buffer.getvalue()
