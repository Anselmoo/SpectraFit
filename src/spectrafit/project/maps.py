r"""The stored map: one spectrum per pixel on a shared axis.

A map is not a list of independent spectra: its rows share one axis and were taken as one
measurement. A pixel is named by one coordinate (the incident energy of a RIXS plane, the
position along a line scan) or by two (x and y of an image). `SignalMap` holds a map as it was
read from a file or as a processing step left it; the parents and the operation tell which.

Two kinds of uncertainty are kept apart. ``sigma`` is the uncertainty of each value and is
independent from one row to the next. ``scale_sigma`` is the relative uncertainty :math:`s_i` of a
factor that all values of row :math:`i` share, such as the elastic-line height they were divided
by: it does not blur the shape of a row, but it does add to the scatter from row to row. A cut
across rows therefore takes :math:`\sigma_i^2 + (y_i s_i)^2`, a cut along one row only
:math:`\sigma_i^2`.
"""

import itertools
from collections.abc import Callable
from typing import ClassVar, Final, Self, override

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    field_serializer,
    field_validator,
    model_validator,
)

from spectrafit.errors import SchemaError, shorten
from spectrafit.project.arrays import (
    FrozenArray,
    NullableArray,
    OptionalFrozenArray,
    StoredFinitePoints,
    serialise_optional_finite,
)
from spectrafit.project.conditions import (
    Condition,
    name_clash,
    one_clean_line,
    require_unique_names,
)
from spectrafit.project.hashing import ContentHash
from spectrafit.project.metadata import MAP_DEFINITION, Metadata
from spectrafit.project.tiers import OperationRef, SourceFile, Tier
from spectrafit.schema import Document, SchemaVer, canonical_json, dump_body

type Plane = npt.NDArray[np.float64]
"""The values or sigmas of a map as one array, pixel by axis point."""
type Flags = npt.NDArray[np.bool_]
"""One flag per value of a map, pixel by axis point."""
type _Reduced = tuple[Callable[[dict[str, JsonValue]], "SignalMap"], tuple[dict[str, JsonValue]]]

_MIN_POINTS: Final = 2  # pixels of a map and points of its axis


class MapCoordinate(BaseModel):
    """One coordinate of every pixel of a map.

    Attributes:
        name (str): What the coordinate is, e.g. ``"incident_energy"``; not empty.
        unit (str): Its unit; not empty, ``"1"`` for a dimensionless one.
        values (FrozenArray): Its value at each pixel, in pixel order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    values: FrozenArray


def _rebuild(body: dict[str, JsonValue]) -> "SignalMap":
    # validate a stored body again, for unpickling
    return SignalMap.model_validate(body)


class SignalMap(Document):
    """A map: one spectrum per pixel, all on one axis.

    Attributes:
        parents (tuple[ContentHash, ...]): The documents it was derived from, distinct; empty
            for a map read from a file.
        source (SourceFile | None): The file it was read from; None for a derived map.
        operation (OperationRef | None): What derived it from its parents; None for a map read
            from a file.
        coordinates (tuple[MapCoordinate, ...]): One or two coordinates per pixel. Pixels rise
            by the first coordinate, then by the second, and none occurs twice.
        axis_name (str): What the shared axis is, e.g. ``"emission_energy"``; not empty.
        axis (FrozenArray): The shared axis, strictly increasing, at least two points.
        axis_unit (str): Unit of the axis; not empty.
        value_unit (str): Unit of the values; not empty.
        values (tuple[NullableArray, ...]): One row per pixel, at least two, each with one value
            per axis point; null (NaN in memory) only where masked.
        sigma (tuple[NullableArray, ...]): Standard uncertainty of each value, positive, in the
            shape of ``values``, null only where masked; empty if the map has none.
        masked (tuple[tuple[int, ...], ...]): Per pixel the ascending indices of the points that
            no fit and no mean uses, their values kept; empty if no point of the map is masked.
        scale_sigma (FrozenArray | None): Per pixel the relative standard uncertainty of a factor
            all its values share, not negative; None if there is none.
        sigma_correlated (bool): Neighbouring values of one row share noise, because a step mixed
            points along the axis; only with ``sigma``.
        conditions (tuple[Condition, ...]): Conditions of the whole map, unique names.
        metadata (Metadata): Typed items and notes of the whole map.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    DOC_TYPE: ClassVar[str] = "signal_map"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    parents: tuple[ContentHash, ...] = ()
    source: SourceFile | None = None
    operation: OperationRef | None = None
    coordinates: tuple[MapCoordinate, ...] = Field(min_length=1, max_length=2)
    axis_name: str = Field(min_length=1)
    axis: FrozenArray
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    values: tuple[NullableArray, ...] = Field(min_length=_MIN_POINTS)
    sigma: tuple[NullableArray, ...] = ()
    masked: tuple[tuple[NonNegativeInt, ...], ...] = ()
    scale_sigma: OptionalFrozenArray = None
    sigma_correlated: bool = False
    conditions: tuple[Condition, ...] = ()
    metadata: Metadata = Metadata()

    @field_serializer("scale_sigma")
    def _store_optional(self, array: npt.NDArray[np.float64] | None) -> StoredFinitePoints | None:
        """Write the optional row uncertainties; see `serialise_optional_finite`.

        Args:
            array (npt.NDArray[np.float64] | None): The field value.

        Returns:
            StoredFinitePoints | None: The stored list, or None if the field is absent.
        """
        return serialise_optional_finite(array)

    @field_validator("conditions")
    @classmethod
    def _unique_conditions(cls, conditions: tuple[Condition, ...]) -> tuple[Condition, ...]:
        """Require unique condition names.

        Args:
            conditions (tuple[Condition, ...]): The conditions as given.

        Returns:
            tuple[Condition, ...]: The same conditions.
        """
        return require_unique_names(conditions)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Check the origin, the grid and the per-point fields, in this order.

        Returns:
            Self: The unchanged model.
        """
        self._check_origin()
        self._check_names()
        self._check_grid()
        self._check_points()
        return self

    def _check_origin(self) -> None:
        """Require either a source file, or parents with their operation and its definition.

        The text of the definition is not compared with the digest: the digest also covers the
        numerics epoch, and a map of a later epoch has to stay readable.

        Raises:
            ValueError: If both or neither are given, only one of parents and operation is, a
                parent occurs twice, or a read map has a definition.
            SchemaError: If a derived map has no definition.
        """
        read = self.source is not None
        if read == bool(self.parents) or read == (self.operation is not None):
            message = "a map has either a source file, or parents and the operation"
            raise ValueError(message)
        if len(set(self.parents)) != len(self.parents):
            message = "a parent occurs twice"
            raise ValueError(message)
        if read and self.metadata.without(MAP_DEFINITION) != self.metadata:
            message = f"a map read from a file has no {MAP_DEFINITION!r}, no operation made it"
            raise ValueError(message)
        if not read and self.metadata.get(MAP_DEFINITION) is None:
            problem = f"a derived map needs the item {MAP_DEFINITION!r} with its parameters"
            raise SchemaError(problem, "make the map again from its parents")

    def _check_names(self) -> None:
        """Require clean names and units, and one name for each of coordinates, axis, conditions.

        A spectrum of the map has its coordinates, and a cut also its axis, as conditions beside
        those of the map, and a table has one column for each. Names that differ only in case or
        in their Unicode form (NFKC) count as equal, as in `with_conditions`.

        Raises:
            SchemaError: If a name or a unit is not one line without outer white space or control
                characters, or two names are equal.
        """
        named = [("coordinate", c.name, c.unit) for c in self.coordinates]
        named.append(("axis", self.axis_name, self.axis_unit))
        named += [("condition", c.name, c.unit) for c in self.conditions]
        texts = [(f"{what} name", name) for what, name, _ in named]
        texts += [(f"{what} unit", unit) for what, _, unit in named]
        for what, text in (*texts, ("value unit", self.value_unit)):
            if not one_clean_line(text):
                problem = (
                    f"the {what} {shorten(text)} is not one line without outer white space or "
                    "control characters"
                )
                raise SchemaError(problem, "strip the text and remove control characters")
        clash = name_clash(name for _, name, _ in named)
        if clash is not None:
            raise SchemaError(*clash)

    def _check_grid(self) -> None:
        """Require a rising axis, rising pixels and one value per pixel and axis point.

        Raises:
            ValueError: If a length differs, the axis is too short or does not rise, or the pixels
                do not rise.
        """
        if self.axis.size < _MIN_POINTS or not np.all(self.axis[1:] > self.axis[:-1]):
            message = f"the axis needs {_MIN_POINTS} or more strictly increasing points"
            raise ValueError(message)
        for name, rows in (("values", self.values), ("sigma", self.sigma)):
            if rows and [row.size for row in rows] != [self.axis.size] * len(self.values):
                message = f"{name} must have {len(self.values)} rows of {self.axis.size} entries"
                raise ValueError(message)
        for coordinate in self.coordinates:
            if coordinate.values.size != len(self.values):
                message = f"{coordinate.name} needs one value per pixel ({len(self.values)})"
                raise ValueError(message)
        pixels = zip(*(c.values.tolist() for c in self.coordinates), strict=True)
        if any(second <= first for first, second in itertools.pairwise(pixels)):
            message = "pixels must rise by their coordinates, none twice"
            raise ValueError(message)

    def _check_points(self) -> None:
        """Check masks and uncertainties against the grid.

        Raises:
            ValueError: If a mask does not fit the grid or is stored though it is empty, a value
                or sigma is missing at an unmasked point, a sigma is not positive, a row
                uncertainty is negative or missing, or ``sigma_correlated`` or ``scale_sigma``
                stands without sigma.
        """
        if self.masked and (len(self.masked) != len(self.values) or not any(self.masked)):
            message = "masked needs one entry per pixel, or none where no point is masked"
            raise ValueError(message)
        for row in self.masked:
            if list(row) != sorted(set(row)) or (row and row[-1] >= self.axis.size):
                message = "masked indices must be ascending, distinct and on the axis"
                raise ValueError(message)
        free = ~self.masked_plane()
        if np.isnan(self.plane()[free]).any():
            message = "a value is null at an unmasked point"
            raise ValueError(message)
        sigma = self.sigma_plane()
        if sigma is None and self.sigma_correlated:
            message = "sigma_correlated is only stored together with sigma"
            raise ValueError(message)
        if sigma is not None and (np.isnan(sigma[free]).any() or (sigma <= 0.0).any()):
            message = "sigma must be positive, and null only at masked points"
            raise ValueError(message)
        scale = self.scale_sigma
        if sigma is None and scale is not None:
            message = "scale_sigma is only stored together with sigma"
            raise ValueError(message)
        if scale is not None and (scale.size != len(self.values) or scale.min() < 0.0):
            message = "scale_sigma needs one value per pixel, not negative"
            raise ValueError(message)

    @property
    def tier(self) -> Tier:
        """The data tier: L0 for a map read from a file, L1 for a derived one.

        Returns:
            Tier: ``"L0"`` or ``"L1"``.
        """
        return "L1" if self.parents else "L0"

    def plane(self) -> Plane:
        """Return the values as one array.

        Returns:
            Plane: A new array, pixel by axis point; NaN where a value is null.
        """
        return np.stack(self.values)

    def sigma_plane(self) -> Plane | None:
        """Return the uncertainties as one array.

        Returns:
            Plane | None: A new array in the shape of `plane`, or None without sigma.
        """
        return np.stack(self.sigma) if self.sigma else None

    def masked_plane(self) -> Flags:
        """Return the mask as one array.

        Returns:
            Flags: A new array in the shape of `plane`, True where a point is masked.
        """
        flags = np.zeros((len(self.values), self.axis.size), dtype=np.bool_)
        for pixel, row in enumerate(self.masked):
            flags[pixel, list(row)] = True
        return flags

    @override
    def __eq__(self, other: object) -> bool:
        """Compare by stored body; arrays have no single truth value.

        Args:
            other (object): The object to compare with.

        Returns:
            bool: True if ``other`` is a map with the same stored body.
        """
        return isinstance(other, SignalMap) and dump_body(self) == dump_body(other)

    @override
    def __hash__(self) -> int:
        """Hash the canonical stored body, consistent with equality.

        Returns:
            int: The hash value.
        """
        return hash(canonical_json(dump_body(self)))

    @override
    def __reduce__(self) -> _Reduced:
        """Pickle as a validated rebuild, so the unpickled arrays are frozen again.

        Returns:
            _Reduced: The rebuild function and the stored body.
        """
        return _rebuild, (dump_body(self),)

    @override
    def __deepcopy__(self, memo: dict[int, object] | None = None) -> Self:
        """Copy through validation, so the new arrays are frozen again.

        Args:
            memo (dict[int, object] | None): Unused; the copy shares nothing.

        Returns:
            Self: An equal map with fresh read-only arrays.
        """
        return type(self).model_validate(dump_body(self))


def masked_rows(flags: Flags) -> tuple[tuple[int, ...], ...]:
    """Turn a mask array into the stored form of `SignalMap`.

    Args:
        flags (Flags): True where a point is masked, pixel by axis point.

    Returns:
        tuple[tuple[int, ...], ...]: The masked indices of each pixel; empty if there are none.
    """
    if not flags.any():
        return ()
    return tuple(tuple(np.flatnonzero(row).tolist()) for row in flags)
