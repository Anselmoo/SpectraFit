"""Frozen float64 arrays for stored documents.

The dtype comes from this schema, never from the data: a stored axis of ``7000.0`` is
written as ``7000`` (RFC 8785) and read back as an integer, and must still become float64.
"""

import math
from typing import Annotated, Final

import numpy as np
import numpy.typing as npt
from pydantic import Field, PlainSerializer, PlainValidator, WithJsonSchema

_NUMBER_KINDS: Final = "iuf"
"""NumPy dtype kinds accepted from an array: signed, unsigned, float (not bool or complex)."""


def _as_float64(value: object, *, allow_none: bool = False) -> npt.NDArray[np.float64]:
    """Return a fresh float64 copy of a list, tuple or NumPy array of real numbers.

    Lists and tuples are checked element by element: integers beyond int64 (a stored
    ``1e20`` is written as plain digits) would make NumPy pick ``dtype=object``, and a
    string must never be parsed as a number. Python and NumPy integers and floats are
    numbers; ``bool`` and ``np.bool_`` are not. Masked arrays are refused in any form.

    Args:
        value (object): A list or tuple of Python or NumPy ints and floats, or a NumPy
            array of an integer or float dtype that is not a masked array.
        allow_none (bool): Accept ``None`` items of a list or tuple and read them as NaN
            (JSON ``null``).

    Returns:
        npt.NDArray[np.float64]: One-dimensional C-contiguous copy; not yet frozen.

    Raises:
        ValueError: If the value is not such a sequence, is a masked array, holds a
            non-number or a nested sequence, has not exactly one dimension, or an
            integer too large for float64.
    """
    if isinstance(value, np.ma.MaskedArray):
        message = "masked arrays are not accepted; fill or drop the masked values first"
        raise ValueError(message)  # noqa: TRY004  # reported as a validation error
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in _NUMBER_KINDS:
            message = f"expected an array of real numbers, got dtype {value.dtype}"
            raise ValueError(message)
        numbers: object = value
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            if item is None and allow_none:
                continue
            if not isinstance(item, int | float | np.integer | np.floating) or isinstance(
                item, bool
            ):
                message = f"expected a number at index {index}, got {type(item).__name__}"
                raise ValueError(message)  # noqa: TRY004  # reported as a validation error
        numbers = value  # NumPy reads None as NaN in a float64 array
    else:
        message = f"expected a list of numbers or a NumPy array, got {type(value).__name__}"
        raise ValueError(message)  # noqa: TRY004  # reported to the user as a validation error
    try:
        array = np.array(numbers, dtype=np.float64, order="C", copy=True)
    except OverflowError as error:
        message = f"a number is too large for float64: {error}"
        raise ValueError(message) from error
    if array.ndim != 1:
        message = f"expected a one-dimensional array, got {array.ndim} dimensions"
        raise ValueError(message)
    return array


def freeze(array: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a float64 copy that can never be made writeable again.

    The copy is a view on immutable ``bytes``, so ``array.flags.writeable = True``
    raises. ``tobytes`` is the only copy made of a float64 input. Copy, deep copy and
    unpickle of a model give mutable arrays and call this again.

    Args:
        array (npt.NDArray[np.float64]): The values to freeze; not modified.

    Returns:
        npt.NDArray[np.float64]: Read-only one-dimensional float64 array.
    """
    return np.frombuffer(array.astype(np.float64, copy=False).tobytes(), dtype=np.float64)


def _validate(value: object) -> npt.NDArray[np.float64]:
    """Validate and freeze: float64, one-dimensional, finite, read-only.

    Args:
        value (object): A list or tuple of numbers, or a NumPy array.

    Returns:
        npt.NDArray[np.float64]: Read-only C-contiguous copy.

    Raises:
        ValueError: If the value is not a one-dimensional sequence of real numbers or
            holds a non-finite value; the message names the first bad index.
    """
    array = _as_float64(value)
    bad = np.flatnonzero(~np.isfinite(array))
    if bad.size:
        index = int(bad[0])
        message = f"non-finite value {array[index]} at index {index}"
        raise ValueError(message)
    array += 0.0  # turns -0.0 into 0.0, which JCS writes the same; in place, the copy is ours
    return freeze(array)


def _serialise(array: npt.NDArray[np.float64]) -> list[float]:
    """Write an array as a list of Python floats.

    Args:
        array (npt.NDArray[np.float64]): The array to write.

    Returns:
        list[float]: The values in order.
    """
    return [float(item) for item in array]


FrozenArray = Annotated[
    npt.NDArray[np.float64],
    PlainValidator(_validate),
    PlainSerializer(_serialise, return_type=list[float]),
    WithJsonSchema({"type": "array", "items": {"type": "number"}}),
]
"""A read-only, one-dimensional, finite float64 array; stored as a JSON list of numbers."""


def _validate_nullable(value: object) -> npt.NDArray[np.float64]:
    """Validate and freeze an array whose missing points are NaN in memory and null on disk.

    Args:
        value (object): A list or tuple of numbers and ``None``, or a NumPy array; NaN and
            ``None`` both mean "no value at this point".

    Returns:
        npt.NDArray[np.float64]: Read-only C-contiguous copy, NaN where a point has no value.

    Raises:
        ValueError: If the value is not a one-dimensional sequence of real numbers and
            nulls, or holds an infinite value; the message names the first bad index.
    """
    array = _as_float64(value, allow_none=True)
    bad = np.flatnonzero(np.isinf(array))
    if bad.size:
        index = int(bad[0])
        message = f"infinite value {array[index]} at index {index}; mask the point instead"
        raise ValueError(message)
    return freeze(array + 0.0)


def _serialise_nullable(array: npt.NDArray[np.float64]) -> list[float | None]:
    """Write an array as Python floats, with ``None`` for every NaN.

    Args:
        array (npt.NDArray[np.float64]): The array to write.

    Returns:
        list[float | None]: The values in order; ``None`` where the array has no value.
    """
    return [None if math.isnan(item) else float(item) for item in array]


NullableArray = Annotated[
    npt.NDArray[np.float64],
    PlainValidator(_validate_nullable),
    PlainSerializer(_serialise_nullable, return_type=list[float | None]),
    WithJsonSchema({"type": "array", "items": {"type": ["number", "null"]}}),
]
"""A read-only, one-dimensional float64 array whose points may have no value.

NaN in memory and JSON ``null`` on disk; ``+Inf`` and ``-Inf`` are refused, so a point that
cannot be used is masked rather than infinite.
"""


def _is_none(value: object) -> bool:
    """Tell whether an optional field holds nothing.

    Args:
        value (object): The field value.

    Returns:
        bool: True for ``None``.
    """
    return value is None


OptionalFrozenArray = Annotated[FrozenArray | None, Field(exclude_if=_is_none)]
"""An optional `FrozenArray` that is left out of the stored body when it is None.

Use it with `serialise_optional_finite` as the field serializer, and ``= None`` as the
default. Pydantic compares a field with its default when it leaves defaults out
(``exclude_defaults``), and for an array that comparison has no truth value; a field
serializer takes the field out of that comparison, and ``exclude_if`` leaves out ``None``
instead.
"""

OptionalNullableArray = Annotated[NullableArray | None, Field(exclude_if=_is_none)]
"""An optional `NullableArray` that is left out of the stored body when it is None; see
`OptionalFrozenArray`."""

type StoredPoints = Annotated[
    list[float | None], WithJsonSchema({"type": "array", "items": {"type": ["number", "null"]}})
]
"""The stored form of an array that may hold nulls: a JSON list of numbers and nulls."""


type StoredFinitePoints = Annotated[
    list[float], WithJsonSchema({"type": "array", "items": {"type": "number"}})
]
"""The stored form of a finite array: a JSON list of numbers, never null."""


def serialise_optional_finite(array: npt.NDArray[np.float64] | None) -> StoredFinitePoints | None:
    """Write an optional finite array as a list of numbers, or None.

    The field serializer of `OptionalFrozenArray` fields; its schema admits no null point,
    as the model does not.

    Args:
        array (npt.NDArray[np.float64] | None): The array, or None if the field is absent.

    Returns:
        StoredFinitePoints | None: The values in order; None if there is no array.
    """
    return None if array is None else _serialise(array)


def serialise_optional(array: npt.NDArray[np.float64] | None) -> StoredPoints | None:
    """Write an optional array as a list of numbers and nulls, or None.

    The field serializer of `OptionalNullableArray` fields.

    Args:
        array (npt.NDArray[np.float64] | None): The array, or None if the field is absent.

    Returns:
        StoredPoints | None: The values in order, ``None`` where a point has no value; None
            if there is no array.
    """
    return None if array is None else _serialise_nullable(array)
