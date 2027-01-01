"""The four data tiers L0 raw, L1 prepared, L2 modelled, L3 derived.

A tier document names its parents by content hash. Which operation produced it is part of
the document, so the revision id follows from parents, operation and parameters. `qc_state`
is not part of any tier; it is recorded as an operation in the log.
"""

import itertools
import unicodedata
from collections import Counter
from collections.abc import Callable
from typing import Annotated, ClassVar, Final, Literal, Self, assert_never, override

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

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.project.arrays import (
    FrozenArray,
    NullableArray,
    OptionalFrozenArray,
    OptionalNullableArray,
    StoredFinitePoints,
    StoredPoints,
    serialise_optional,
    serialise_optional_finite,
)
from spectrafit.project.conditions import (
    FORBIDDEN_CATEGORIES,
    Condition,
    name_clash,
    one_clean_line,
    require_unique_names,
)
from spectrafit.project.hashing import ContentHash
from spectrafit.project.metadata import MAX_SAFE_INTEGER, Metadata
from spectrafit.project.numbers import StatedSigma
from spectrafit.project.uncertainty import (
    Covariance,
    Finite,
    NonNegativeFinite,
    NoSigmaReason,
    PolicySigmaMethod,
    QuantileFamily,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
    quantile_family,
)
from spectrafit.schema import (
    Document,
    MigrationChain,
    MigrationStep,
    SchemaVer,
    canonical_json,
    dump_body,
)
from spectrafit.schema.document import body_field, model_field, reinterprets

type Tier = Literal["L0", "L1", "L2", "L3"]

type SolverName = Literal["lm", "trf"]
"""Solvers a fit can run with; each has its own settings (`fitting.types.FitSettings`)."""

type Signal = RawSignal | PreparedSignal
"""The two signal tiers, which share an axis, values and units."""

type _Reduced = tuple[
    Callable[[type[Signal], dict[str, JsonValue]], Signal],
    tuple[type[Signal], dict[str, JsonValue]],
]

_V1_0_0: SchemaVer = SchemaVer.parse("1-0-0")
_V1_0_1: SchemaVer = SchemaVer.parse("1-0-1")
_V1_0_2: SchemaVer = SchemaVer.parse("1-0-2")
_V1_0_3: SchemaVer = SchemaVer.parse("1-0-3")
_V1_0_4: SchemaVer = SchemaVer.parse("1-0-4")
_V1_0_5: SchemaVer = SchemaVer.parse("1-0-5")
_V1_0_6: SchemaVer = SchemaVer.parse("1-0-6")
_V1_1_0: SchemaVer = SchemaVer.parse("1-1-0")
_V1_1_1: SchemaVer = SchemaVer.parse("1-1-1")
_V1_1_2: SchemaVer = SchemaVer.parse("1-1-2")
_V1_1_3: SchemaVer = SchemaVer.parse("1-1-3")
_V1_1_4: SchemaVer = SchemaVer.parse("1-1-4")
_V1_2_0: SchemaVer = SchemaVer.parse("1-2-0")
_V2_0_0: SchemaVer = SchemaVer.parse("2-0-0")
_V2_0_1: SchemaVer = SchemaVer.parse("2-0-1")
_V2_0_2: SchemaVer = SchemaVer.parse("2-0-2")


def _parameter_field(name: str) -> str:
    return model_field("ParameterValue", name)


_LOOKALIKE_SLASHES: Final = frozenset("\u2044\u2215\u29f8\uff0f")
_RESERVED_STEMS: Final = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{n}" for n in range(10)} | {f"LPT{n}" for n in range(10)}
)


def _check_segment(path: str, segment: str) -> None:
    """Reject a path segment that is not portable.

    Args:
        path (str): The whole path, for the message.
        segment (str): One ``/``-separated segment of it.

    Raises:
        ValueError: If the segment is empty, ``.`` or ``..``, has leading or trailing
            whitespace, ends in ``.``, is ``~``, or has a Windows reserved device stem.
    """
    if segment in {"", ".", ".."}:
        message = f"path {shorten(path)}: segment {shorten(segment)} is empty, '.' or '..'"
        raise ValueError(message)
    if segment != segment.strip():
        message = (
            f"path {shorten(path)}: segment {shorten(segment)} has leading or trailing whitespace"
        )
        raise ValueError(message)
    if segment.endswith("."):
        message = f"path {shorten(path)}: segment {shorten(segment)} ends in a dot"
        raise ValueError(message)
    if segment.split(".", 1)[0].upper() in _RESERVED_STEMS:
        message = (
            f"path {shorten(path)}: segment {shorten(segment)} is a reserved Windows device name"
        )
        raise ValueError(message)


def _check_path(path: str) -> str:
    r"""Check that a source path is portable and project-relative; never rewrites it.

    Args:
        path (str): The path as given.

    Returns:
        str: The same path.

    Raises:
        ValueError: If the path is not in Unicode NFC (the message gives the NFC form),
            is absolute, contains ``:``, ``\\``, a lookalike slash or a control,
            format, surrogate, private-use, unassigned or line/paragraph separator
            character, or has a bad segment (see `_check_segment`), or starts with ``~``
            as its first segment.
    """
    nfc = unicodedata.normalize("NFC", path)
    if nfc != path:
        message = f"path {shorten(path)} is not Unicode NFC; the NFC form is {shorten(nfc)}"
        raise ValueError(message)
    if path.startswith("/"):
        message = f"path {shorten(path)} must be project-relative, not absolute"
        raise ValueError(message)
    for character in path:
        if (
            character in {":", "\\"}
            or character in _LOOKALIKE_SLASHES
            or unicodedata.category(character) in FORBIDDEN_CATEGORIES
        ):
            message = (
                f"path {shorten(path)} contains {character!r} (U+{ord(character):04X}), not allowed"
            )
            raise ValueError(message)
    segments = path.split("/")
    if segments[0] == "~":
        message = f"path {shorten(path)} must not start with '~' (home directory)"
        raise ValueError(message)
    for segment in segments:
        _check_segment(path, segment)
    return path


class SourceFile(BaseModel):
    """A raw file the project read, by project-relative path and content hash.

    Attributes:
        path (str): Project-relative POSIX path in Unicode NFC, never rewritten. Refused:
            absolute paths, ``:``, backslash, lookalike slashes, control, format,
            surrogate, private-use, unassigned and separator characters, empty, ``.``
            and ``..`` segments, segments with outer whitespace or a trailing dot, a
            first segment ``~``, and Windows device names (``CON``, ``aux.txt``, ...).
        sha256 (ContentHash): Content hash of the file's bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    sha256: ContentHash

    @field_validator("path")
    @classmethod
    def _portable(cls, path: str) -> str:
        """Check the path with `_check_path`.

        Args:
            path (str): The path as given.

        Returns:
            str: The same path.
        """
        return _check_path(path)


class OperationRef(BaseModel):
    """The operation that produced a document.

    Attributes:
        name (str): Operation name, e.g. the PrepStep kind.
        digest (ContentHash): Content hash of the operation specification, computed by
            its producer: a PrepStep stores `plan_hash` of its kind and parameters. No
            package or core version is added.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    name: str = Field(min_length=1)
    digest: ContentHash


type SubtractionMethodName = Literal[
    "linear",
    "polynomial",
    "shirley",
    "tougaard",
    "asls",
    "airpls",
    "arpls",
    "modpoly",
    "snip",
    "rolling_ball",
]
"""How a background may have been subtracted statically before SpectraFit read the data: the
closed list of `spectrafit.model.background.SubtractionMethod`, which the model unit
cannot share with this one (sibling units), so a test pins the two lists equal."""


class SubtractionRecord(BaseModel):
    """The stored declaration of a static background subtraction done elsewhere.

    It is declared when the data are read (`spectrafit.reading.ColumnsOptions`), joins the raw
    signal and so its content id, and the prep pump carries it to every prepared signal. The fit
    derives its `DeclaredSubtraction` from the fitted signal, and the stored result keeps a copy
    (`ModelledResult.static_subtraction`). It describes what another program did; SpectraFit
    neither repeats nor checks the subtraction.

    Attributes:
        method (SubtractionMethodName): The subtraction method, from a closed list.
        program (str): The program that subtracted the background; not empty.
        version (str): The version of that program; not empty.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    method: SubtractionMethodName
    program: str = Field(min_length=1)
    version: str = Field(min_length=1)


def _require_distinct(parents: tuple[str, ...]) -> tuple[str, ...]:
    """Require distinct parents; their order is part of the identity.

    Args:
        parents (tuple[str, ...]): The parent hashes as given.

    Returns:
        tuple[str, ...]: The same parents.

    Raises:
        ValueError: If a hash occurs twice.
    """
    duplicates = sorted({parent for parent in parents if parents.count(parent) > 1})
    if duplicates:
        message = f"duplicate parents: {duplicates}"
        raise ValueError(message)
    return parents


def _equal_by_body(document: Document, other: object) -> bool:
    """Compare type and stored body.

    Array fields make the default model equality ambiguous, so the tier documents compare
    by their stored body instead.

    Args:
        document (Document): A tier document.
        other (object): The object to compare with.

    Returns:
        bool: True if ``other`` is the same type with the same stored body.
    """
    return type(document) is type(other) and dump_body(document) == dump_body(other)


def _hash_of_body(document: Document) -> int:
    """Hash type and canonical stored body, consistent with `_equal_by_body`.

    Args:
        document (Document): A tier document.

    Returns:
        int: The hash value.
    """
    return hash((document.DOC_TYPE, canonical_json(dump_body(document))))


def _check_signal_lengths(axis: FrozenArray, values: FrozenArray) -> None:
    """Require equal lengths and at least two points.

    Args:
        axis (FrozenArray): Axis values.
        values (FrozenArray): Signal values.

    Raises:
        ValueError: If the arrays differ in length or hold fewer than two points.
    """
    if axis.shape != values.shape:
        message = f"axis and values must have the same length, got {axis.size} and {values.size}"
        raise ValueError(message)
    if axis.size < 2:  # noqa: PLR2004  # an axis needs two points
        message = f"a signal needs at least 2 points, got {axis.size}"
        raise ValueError(message)


def _first_bad(bad: npt.NDArray[np.bool_]) -> int:
    """Return the first index where a boolean array is true.

    Args:
        bad (npt.NDArray[np.bool_]): A boolean array with at least one true entry.

    Returns:
        int: The lowest true index.
    """
    return int(np.flatnonzero(bad)[0])


def _check_sigma(
    name: str,
    sigma: npt.NDArray[np.float64],
    size: int,
    may_be_null: npt.NDArray[np.bool_],
) -> None:
    """Require one sigma per point, positive where there is one.

    Args:
        name (str): The field name, for messages.
        sigma (npt.NDArray[np.float64]): The sigma array; NaN means no value.
        size (int): The number of points of the signal.
        may_be_null (npt.NDArray[np.bool_]): True at the points that may have no sigma.

    Raises:
        ValueError: If the length differs, a value is not positive, or a point that may not
            have an empty sigma has none.
    """
    if sigma.size != size:
        message = f"{name} must have one entry per point, got {sigma.size} for {size} points"
        raise ValueError(message)
    nulls = np.isnan(sigma)
    missing = nulls & ~may_be_null
    if missing.any():
        message = f"{name} is null at unmasked index {_first_bad(missing)}"
        raise ValueError(message)
    not_positive = ~nulls & (sigma <= 0.0)
    if not_positive.any():
        index = _first_bad(not_positive)
        message = f"{name} must be positive, got {sigma[index]} at index {index}"
        raise ValueError(message)


def _rebuild(model: type[Signal], body: dict[str, JsonValue]) -> Signal:
    """Validate a stored body into a signal document, for unpickling.

    Args:
        model (type[Signal]): The signal document type.
        body (dict[str, JsonValue]): The body as `dump_body` wrote it.

    Returns:
        Signal: The validated document, with fresh read-only arrays.
    """
    return model.model_validate(body)


class RawSignal(Document):
    """L0: a spectrum as read from a raw file, unchanged.

    Attributes:
        parents (tuple[ContentHash, ...]): Always empty.
        axis (FrozenArray): Axis values, at least two points.
        values (FrozenArray): Signal values, one per axis point.
        axis_unit (str): Unit of the axis, e.g. ``"eV"``, ``"1"`` for a dimensionless one; not
            empty.
        value_unit (str): Unit of the values, e.g. ``"counts"``, by the same rule.
        source (SourceFile): The raw file it was read from.
        conditions (tuple[Condition, ...]): Measurement conditions with their uncertainty,
            unique names; empty if none were recorded.
        sigma (FrozenArray | None): Standard uncertainty of each value as the file gave it,
            finite and positive, one per point; None if the file has none.
        metadata (Metadata): Typed items and notes the reader found in the file; empty if none.
        static_subtraction (SubtractionRecord | None): The static background subtraction the
            data passed before they were read, declared at read time; None if none was declared,
            and then the body has no key.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    DOC_TYPE: ClassVar[str] = "raw_signal"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V1_1_0
    TIER: ClassVar[Tier] = "L0"

    parents: tuple[ContentHash, ...] = Field(default=(), max_length=0)
    axis: FrozenArray
    values: FrozenArray
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    source: SourceFile
    conditions: tuple[Condition, ...] = ()
    sigma: OptionalFrozenArray = None
    metadata: Metadata = Metadata()
    static_subtraction: SubtractionRecord | None = None

    @field_serializer("sigma")
    def _store_optional(self, array: npt.NDArray[np.float64] | None) -> StoredFinitePoints | None:
        """Write the optional finite sigma; see `serialise_optional_finite`.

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
    def _check_lengths(self) -> Self:
        """Require equal lengths, at least two points, and a positive sigma per point.

        Returns:
            Self: The unchanged model.
        """
        _check_signal_lengths(self.axis, self.values)
        if self.sigma is not None:
            _check_sigma("sigma", self.sigma, self.values.size, np.zeros(self.values.size, bool))
        return self

    __eq__ = _equal_by_body
    __hash__ = _hash_of_body

    @override
    def __reduce__(self) -> _Reduced:
        """Pickle as a validated rebuild, so the unpickled arrays are frozen again.

        Returns:
            _Reduced: `_rebuild` with this type and the stored body.
        """
        return _rebuild, (type(self), dump_body(self))

    @override
    def __deepcopy__(self, memo: dict[int, object] | None = None) -> Self:
        """Copy through validation, so the new arrays are frozen again.

        Args:
            memo (dict[int, object] | None): Unused; the copy shares nothing.

        Returns:
            Self: An equal document with fresh read-only arrays.
        """
        return type(self).model_validate(dump_body(self))


class ConditionError(SpectraFitError, ValueError):
    """Conditions that cannot be stored together, such as one name given twice."""


def with_conditions(signal: RawSignal, conditions: tuple[Condition, ...]) -> RawSignal:
    """Return a new L0 signal with the conditions known at read time.

    Call it after a reader and before the signal is stored: the conditions become part of the
    L0 document, so its content id covers them. Called on a signal that is already stored, it
    makes a second, different L0 document of the same file; a condition learnt after storing
    can only be kept as a free-text annotation, not as a condition.

    Args:
        signal (RawSignal): A signal as a reader returned it.
        conditions (tuple[Condition, ...]): The conditions to add, e.g. a logbook temperature
            with its sigma.

    Returns:
        RawSignal: A new, validated signal whose conditions are the signal's own (a reader's
            label coordinate) followed by ``conditions``; everything else unchanged. With no
            conditions the result equals ``signal``.

    Raises:
        ConditionError: If a name or unit of any condition on the result is not one line
            without outer white space or control characters (an empty unit is allowed), or
            if two names are the same after NFKC and case folding.

    Examples:
        >>> from spectrafit.project import RawSignal, SourceFile
        >>> raw = RawSignal(
        ...     axis=[1.0, 2.0],
        ...     values=[0.5, 0.25],
        ...     axis_unit="eV",
        ...     value_unit="a.u.",
        ...     source=SourceFile(path="raw/a.dat", sha256="sha256:" + "00" * 32),
        ... )
        >>> from spectrafit.project.conditions import Condition
        >>> t = Condition(name="temperature", value=295.0, sigma=0.5, unit="K")
        >>> with_conditions(raw, (t,)).conditions[0].sigma
        0.5
    """
    joined = (*signal.conditions, *conditions)
    for condition in joined:
        for field, text in (("name", condition.name), ("unit", condition.unit)):
            if not one_clean_line(text):
                problem = (
                    f"the condition {field} {shorten(text)} is not one line without outer "
                    "white space or control characters"
                )
                raise ConditionError(problem, "strip the text and remove control characters")
    clash = name_clash(condition.name for condition in joined)
    if clash is not None:
        raise ConditionError(*clash)
    return type(signal).model_validate({**dump_body(signal), "conditions": joined})


class SubtractionMismatchError(SpectraFitError, ValueError):
    """Declarations of a static subtraction that must agree do not.

    A stored result's copy disagrees with its lineage, or the signals a step joins declare
    different subtractions (or only some declare one).
    """


def declared_subtraction_of(signal: Signal) -> SubtractionRecord | None:
    """Return the static subtraction the lineage of a signal declares.

    A declaration made at read time joins the raw signal, and the prep pump carries it to every
    prepared signal made from it, so the signal itself holds the value of its whole lineage. This
    is the one place the fit, the report and the guards read it; a prep step that subtracts a
    background inside SpectraFit (none does in this version) has to set the same field.

    Args:
        signal (Signal): A raw or prepared signal.

    Returns:
        SubtractionRecord | None: The declaration, or None for none.
    """
    return signal.static_subtraction


def _named(declaration: SubtractionRecord | None) -> str:
    """Name a declaration for a message.

    Args:
        declaration (SubtractionRecord | None): The declaration.

    Returns:
        str: ``none`` or ``<method> by <program> <version>``.
    """
    if declaration is None:
        return "none"
    return f"{declaration.method} by {shorten(declaration.program)} {shorten(declaration.version)}"


def check_subtraction_copy(copy: SubtractionRecord | None, parents: tuple[Signal, ...]) -> None:
    """Refuse a result's copy of the static subtraction that its fitted signals do not declare.

    `ModelledResult.static_subtraction` is a copy kept for direct reading; the lineage is the
    truth. The commit replay, the close and the verification replay call this before
    they compare anything else, so a disagreement is named as such and never read as a fit that
    differs.

    Args:
        copy (SubtractionRecord | None): The result's copy.
        parents (tuple[Signal, ...]): The signals the result was fitted from.

    Raises:
        SubtractionMismatchError: If a parent's `declared_subtraction_of` differs from ``copy``.
    """
    for parent in parents:
        declared = declared_subtraction_of(parent)
        if declared != copy:
            problem = (
                f"the result's static subtraction ({_named(copy)}) disagrees with its lineage, "
                f"which declares {_named(declared)}"
            )
            next_step = "fit the stored signal again; never edit the copy of a stored result"
            raise SubtractionMismatchError(problem, next_step)


class PreparedSignal(Document):
    """L1: a spectrum after preparation steps.

    Attributes:
        parents (tuple[ContentHash, ...]): Content hashes of the documents this one was
            derived from, distinct, at least one; the order is part of the identity.
        axis (FrozenArray): Axis values, at least two points.
        values (NullableArray): Signal values, one per axis point; null (NaN in memory)
            only at masked points, and never infinite.
        axis_unit (str): Unit of the axis, e.g. ``"eV"``, ``"1"`` for a dimensionless one; not
            empty.
        value_unit (str): Unit of the values, e.g. ``"counts"``, by the same rule.
        operation (OperationRef): The preparation operation that produced it.
        sigma (NullableArray | None): Standard uncertainty of each value, one per point,
            positive; null only at masked points. None if the signal has no sigma.
        masked (tuple[int, ...]): Indices of the points every fit leaves out, ascending,
            distinct and in range; their values are kept (blank, never delete).
        n_contrib (tuple[int, ...]): How many input scans contributed to each point; empty,
            or one per point. A point with none is masked.
        birge (NullableArray | None): Birge ratio of each point, null where fewer than two
            scans contributed; only together with ``n_contrib``.
        sigma_correlated (bool): ``sigma`` is the diagonal of a covariance that is not
            diagonal (the points were smoothed or interpolated), so a fit that takes it as
            independent understates its parameter uncertainty; only with ``sigma``.
        conditions (tuple[Condition, ...]): Measurement conditions with their uncertainty,
            unique names; empty if none were recorded.
        metadata (Metadata): Typed items and notes carried from the inputs.
        static_subtraction (SubtractionRecord | None): The static background subtraction its
            raw signals declared, carried by the prep pump; None
            if none was declared, and then the body has no key.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    DOC_TYPE: ClassVar[str] = "prepared_signal"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V1_2_0
    TIER: ClassVar[Tier] = "L1"

    parents: tuple[ContentHash, ...] = Field(min_length=1)
    axis: FrozenArray
    values: NullableArray
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    operation: OperationRef
    sigma: OptionalNullableArray = None
    masked: tuple[NonNegativeInt, ...] = Field(
        default=(), json_schema_extra=reinterprets(body_field("values"), body_field("sigma"))
    )
    n_contrib: tuple[NonNegativeInt, ...] = Field(
        default=(), json_schema_extra=reinterprets(body_field("values"), body_field("sigma"))
    )
    birge: OptionalNullableArray = None
    sigma_correlated: bool = Field(
        default=False, json_schema_extra=reinterprets(body_field("sigma"))
    )
    conditions: tuple[Condition, ...] = ()
    metadata: Metadata = Metadata()
    static_subtraction: SubtractionRecord | None = None

    @field_serializer("sigma", "birge")
    def _store_optional(self, array: npt.NDArray[np.float64] | None) -> StoredPoints | None:
        """Write an optional array with its nulls; see `serialise_optional`.

        Args:
            array (npt.NDArray[np.float64] | None): The field value.

        Returns:
            StoredPoints | None: The stored list, or None if the field is absent.
        """
        return serialise_optional(array)

    @field_validator("parents")
    @classmethod
    def _unique_parents(cls, parents: tuple[str, ...]) -> tuple[str, ...]:
        """Require distinct parents.

        Args:
            parents (tuple[str, ...]): The parent hashes as given.

        Returns:
            tuple[str, ...]: The same parents.
        """
        return _require_distinct(parents)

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

    @staticmethod
    def carried_subtraction(sources: tuple[Signal, ...]) -> SubtractionRecord | None:
        """Return the static subtraction a signal prepared from ``sources`` carries.

        The prep pump never drops a declaration, which would hide a static subtraction from the
        report, and never keeps one of several, which would claim it for every
        source: the sources must all declare the same one, or all none.

        Args:
            sources (tuple[Signal, ...]): The input signals, in source order, at least one.

        Returns:
            SubtractionRecord | None: The shared declaration, or None if no source declares one.

        Raises:
            SubtractionMismatchError: If the sources do not all declare the same subtraction.
        """
        declarations = [declared_subtraction_of(source) for source in sources]
        if any(declaration != declarations[0] for declaration in declarations):
            listing = ", ".join(f"{_named(d)} (source {i})" for i, d in enumerate(declarations))
            problem = f"the sources disagree on the declared static subtraction: {listing}"
            next_step = "join only signals that declare the same static subtraction"
            raise SubtractionMismatchError(problem, next_step)
        return declarations[0]

    @model_validator(mode="after")
    def _check_lengths(self) -> Self:
        """Require equal lengths, at least two points and consistent per-point fields.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If ``masked`` is not ascending, distinct and in range; a value or
                sigma is null at an unmasked point; a sigma is not positive; ``n_contrib``
                has the wrong length or a zero at an unmasked point; or ``birge`` is set
                without ``n_contrib``, is negative, or is not null where fewer than two
                scans contributed; or ``sigma_correlated`` is set without ``sigma``.
        """
        _check_signal_lengths(self.axis, self.values)
        size = self.values.size
        masked = np.zeros(size, dtype=np.bool_)
        if self.masked:
            if list(self.masked) != sorted(set(self.masked)):
                message = "masked must be ascending and without repeats"
                raise ValueError(message)
            if self.masked[-1] >= size:
                message = f"masked index {self.masked[-1]} is out of range for {size} points"
                raise ValueError(message)
            masked[list(self.masked)] = True
        unusable = np.isnan(self.values) & ~masked
        if unusable.any():
            message = f"values is null at unmasked index {_first_bad(unusable)}"
            raise ValueError(message)
        if self.sigma is not None:
            _check_sigma("sigma", self.sigma, size, masked)
        elif self.sigma_correlated:
            message = "sigma_correlated is only stored together with sigma"
            raise ValueError(message)
        self._check_contributions(masked)
        return self

    def _check_contributions(self, masked: npt.NDArray[np.bool_]) -> None:
        """Check ``n_contrib`` and ``birge`` against the mask.

        Args:
            masked (npt.NDArray[np.bool_]): True at the masked points.

        Raises:
            ValueError: As in `_check_lengths`.
        """
        size = masked.size
        if self.n_contrib and len(self.n_contrib) != size:
            message = (
                "n_contrib must be empty or have one entry per point, "
                f"got {len(self.n_contrib)} for {size} points"
            )
            raise ValueError(message)
        if self.birge is not None and not self.n_contrib:
            message = "birge is only stored together with n_contrib"
            raise ValueError(message)
        if not self.n_contrib:
            return
        counts = np.asarray(self.n_contrib)
        orphan = (counts == 0) & ~masked
        if orphan.any():
            message = f"n_contrib is 0 at unmasked index {_first_bad(orphan)}; mask the point"
            raise ValueError(message)
        if self.birge is None:
            return
        if self.birge.size != size:
            message = (
                f"birge must have one entry per point, got {self.birge.size} for {size} points"
            )
            raise ValueError(message)
        single = counts < 2  # noqa: PLR2004  # a Birge ratio needs two scans
        has_value = ~np.isnan(self.birge)
        if (has_value & single).any():
            message = (
                "birge must be null where fewer than 2 scans contributed, "
                f"at index {_first_bad(has_value & single)}"
            )
            raise ValueError(message)
        negative = has_value & (self.birge < 0.0)
        if negative.any():
            message = f"birge must not be negative, at index {_first_bad(negative)}"
            raise ValueError(message)

    __eq__ = _equal_by_body
    __hash__ = _hash_of_body

    @override
    def __reduce__(self) -> _Reduced:
        """Pickle as a validated rebuild, so the unpickled arrays are frozen again.

        Returns:
            _Reduced: `_rebuild` with this type and the stored body.
        """
        return _rebuild, (type(self), dump_body(self))

    @override
    def __deepcopy__(self, memo: dict[int, object] | None = None) -> Self:
        """Copy through validation, so the new arrays are frozen again.

        Args:
            memo (dict[int, object] | None): Unused; the copy shares nothing.

        Returns:
            Self: An equal document with fresh read-only arrays.
        """
        return type(self).model_validate(dump_body(self))


def masked_of(signal: Signal) -> tuple[int, ...]:
    """Return the masked indices of a signal; a raw signal has none.

    Args:
        signal (Signal): A raw or prepared signal.

    Returns:
        tuple[int, ...]: Ascending indices of the points every fit leaves out.
    """
    return signal.masked if isinstance(signal, PreparedSignal) else ()


def sigma_correlated_of(signal: Signal) -> bool:
    """Return whether a signal's sigma is correlated between points; a raw signal's is not.

    Args:
        signal (Signal): A raw or prepared signal.

    Returns:
        bool: True if the points were smoothed or interpolated with sigma propagated.
    """
    return signal.sigma_correlated if isinstance(signal, PreparedSignal) else False


def n_contrib_of(signal: Signal) -> tuple[int, ...]:
    """Return the contribution counts of a signal; a raw signal has none.

    Args:
        signal (Signal): A raw or prepared signal.

    Returns:
        tuple[int, ...]: One count per point, or empty.
    """
    return signal.n_contrib if isinstance(signal, PreparedSignal) else ()


def birge_of(signal: Signal) -> npt.NDArray[np.float64] | None:
    """Return the Birge ratios of a signal; a raw signal has none.

    Args:
        signal (Signal): A raw or prepared signal.

    Returns:
        npt.NDArray[np.float64] | None: One ratio per point (NaN where undefined), or None.
    """
    return signal.birge if isinstance(signal, PreparedSignal) else None


class PriorKnowledge(BaseModel):
    """What was known about a parameter before the fit: a value with an uncertainty.

    The fit treats it as one more measurement of the parameter. The pull of the result against it
    is ``(fitted value - value) / sigma.value`` and is computed where it is shown, never stored.

    Attributes:
        value (Finite): The known value, in the unit of the parameter; finite.
        sigma (StatedSigma): Its standard uncertainty as the user stated it; positive and finite.

    Examples:
        >>> PriorKnowledge(value=7112.0, sigma=StatedSigma(value=0.1)).sigma.value
        0.1
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    value: Finite
    sigma: StatedSigma


class ParameterValue(BaseModel):
    """A fitted parameter with its uncertainty.

    A fit stores the sigma its sigma policy shows: the engine's
    standard error on T0's degrees of freedom (or T0's own sigma where the two scales cannot be
    matched), none where the policy withholds it (with the reason), and the parameters held at
    a bound that the sigma is conditional on. A result of an older schema version carries the
    engine's own standard error, no reason and no mark.

    Attributes:
        name (str): Parameter name, unique within a result.
        value (float): Fitted value; finite.
        sigma (float | None): Standard uncertainty, not negative; None if not estimated.
        unit (str): Unit of value and sigma.
        sigma_method (PolicySigmaMethod | None): How sigma was obtained: the engine's own
            covariance, or, where the fit's sigma policy shows T0's own sigma (the engine's and
            T0's scales cannot be matched), T0's covariance method; None if not recorded. Only
            set together with a sigma.
        sigma_withheld (NoSigmaReason | None): Why a varied or tied parameter stores no sigma, as
            the fit's sigma policy states it; None with a sigma, for a fixed parameter, and in a
            result of an older schema version.
        conditional_on (tuple[str, ...]): The parameters held at a bound that the sigma is
            conditional on, sorted; only set together with a sigma.
        prior (PriorKnowledge | None): The knowledge the fit combined with the data for this
            parameter, so value and sigma rest on both; None if only the data were
            used. No fit of this version sets it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    name: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    unit: str
    sigma_method: PolicySigmaMethod | None = None
    sigma_withheld: NoSigmaReason | None = Field(
        default=None, json_schema_extra=reinterprets(_parameter_field("sigma"))
    )
    conditional_on: tuple[str, ...] = Field(
        default=(), json_schema_extra=reinterprets(_parameter_field("sigma"))
    )
    prior: PriorKnowledge | None = Field(
        default=None,
        json_schema_extra=reinterprets(_parameter_field("value"), _parameter_field("sigma")),
    )

    @model_validator(mode="after")
    def _method_needs_sigma(self) -> Self:
        """Require a sigma where a sigma method or a mark is given, and none with a reason.

        Returns:
            Self: The unchanged parameter.

        Raises:
            ValueError: If ``sigma_method`` or ``conditional_on`` is set and ``sigma`` is None,
                if ``sigma_withheld`` is set together with a sigma, or if the mark is unsorted,
                repeats or names the parameter itself.
        """
        if self.sigma_method is not None and self.sigma is None:
            message = f"parameter {self.name!r} has a sigma_method but no sigma"
            raise ValueError(message)
        if self.sigma_withheld is not None and self.sigma is not None:
            message = f"parameter {self.name!r} has a sigma and a reason it has none"
            raise ValueError(message)
        marks = self.conditional_on
        if marks and self.sigma is None:
            message = f"parameter {self.name!r} has no sigma, so it is conditional on nothing"
            raise ValueError(message)
        if list(marks) != sorted(set(marks)) or self.name in marks:
            message = f"parameter {self.name!r} is conditional on {list(marks)}: sort them, "
            message += "without repeats and without the parameter itself"
            raise ValueError(message)
        return self

    @field_validator("value", "sigma")
    @classmethod
    def _positive_zero(cls, number: float | None) -> float | None:
        """Turn ``-0.0`` into ``0.0``; the stored form writes both as ``0``.

        Args:
            number (float | None): The value or sigma as validated.

        Returns:
            float | None: The same number, with a negative zero made positive.
        """
        return None if number is None else number + 0.0


_RECORD_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


def _positive_zero(number: float) -> float:
    """Turn ``-0.0`` into ``0.0``; the stored form writes both as ``0``.

    Args:
        number (float): The number as validated.

    Returns:
        float: The same number, with a negative zero made positive.
    """
    return number + 0.0


class LmSettingsRecord(BaseModel):
    """The stored settings of a fit with the solver ``lm``.

    The stored twin of `spectrafit.fitting.LmSettings`, which this package cannot import; the fit
    package converts one into the other, and so for every solver. Every field is required, so a
    stored record never depends on a default that may change.

    Attributes:
        kind (Literal['lm']): The solver name.
        iteration_limit (int): How long the solver might search; from 1 to 2^53 - 1.
        convergence_tolerance (float): The relative change at which the solver stopped; finite
            and not negative.
    """

    model_config: ClassVar[ConfigDict] = _RECORD_CONFIG

    kind: Literal["lm"]
    iteration_limit: int = Field(ge=1, le=MAX_SAFE_INTEGER)
    convergence_tolerance: float = Field(ge=0.0, allow_inf_nan=False)

    _zero = field_validator("convergence_tolerance")(_positive_zero)


class TrfSettingsRecord(BaseModel):
    """The stored settings of a fit with the solver ``trf``.

    Attributes:
        kind (Literal['trf']): The solver name.
        iteration_limit (int): How long the solver might search; from 1 to 2^53 - 1.
        convergence_tolerance (float): The relative change at which the solver stopped; finite
            and not negative.
    """

    model_config: ClassVar[ConfigDict] = _RECORD_CONFIG

    kind: Literal["trf"]
    iteration_limit: int = Field(ge=1, le=MAX_SAFE_INTEGER)
    convergence_tolerance: float = Field(ge=0.0, allow_inf_nan=False)

    _zero = field_validator("convergence_tolerance")(_positive_zero)


type FitSettingsRecord = Annotated[
    LmSettingsRecord | TrfSettingsRecord, Field(discriminator="kind")
]
"""The solver settings a stored fit ran with: one record per solver, told apart by ``kind``."""

_OPTION_NAMES_OF_MODEL_2: Final[dict[str, str]] = {
    "solver": "kind",
    "max_iterations": "iteration_limit",
    "tolerance": "convergence_tolerance",
}
"""The names of the stored solver settings before and from `ModelledResult` 2-0-0."""


def renamed_solver_options(settings: JsonValue) -> dict[str, JsonValue] | None:
    """Give solver settings written under the old option names the present names.

    Args:
        settings (JsonValue): The settings as written; not changed.

    Returns:
        dict[str, JsonValue] | None: The same values under the new names; None unless the
            settings are an object of exactly the three old names.

    Examples:
        >>> old = {"solver": "lm", "max_iterations": 50, "tolerance": 0.25}
        >>> renamed_solver_options(old)
        {'kind': 'lm', 'iteration_limit': 50, 'convergence_tolerance': 0.25}
        >>> renamed_solver_options({"kind": "lm"}) is None
        True
    """
    if not isinstance(settings, dict) or set(settings) != set(_OPTION_NAMES_OF_MODEL_2):
        return None
    return {_OPTION_NAMES_OF_MODEL_2[name]: value for name, value in settings.items()}


def _rename_solver_options(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Take a stored result of MODEL 1 to MODEL 2: its solver settings get SpectraFit's names.

    The values are unchanged. Every result of MODEL 1 ran with ``lm`` or ``trf``, which have the
    same options before and after; the validation after the migration refuses another solver.

    Args:
        body (dict[str, JsonValue]): The stored body; not changed.

    Returns:
        dict[str, JsonValue]: The body of MODEL 2; the same body where no settings are stored.

    Raises:
        ValueError: If the settings are no object of exactly the three old names.
    """
    settings = body.get("fit_settings")
    if settings is None:
        return body
    renamed = renamed_solver_options(settings)
    if renamed is None:
        message = f"fit_settings must hold exactly {', '.join(_OPTION_NAMES_OF_MODEL_2)}"
        raise ValueError(message)
    return {**body, "fit_settings": renamed}


def _unchanged(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Take a stored result over a version that only allows one more value.

    Args:
        body (dict[str, JsonValue]): The stored body.

    Returns:
        dict[str, JsonValue]: The same body.
    """
    return body


MODELLED_RESULT_CHAIN: Final = MigrationChain(
    start=_V1_1_4,
    steps=(
        MigrationStep(source=_V1_1_4, target=_V2_0_0, migrate=_rename_solver_options),
        MigrationStep(source=_V2_0_0, target=_V2_0_1, migrate=_unchanged),
        MigrationStep(source=_V2_0_1, target=_V2_0_2, migrate=_unchanged),
    ),
)
"""The migrations of `ModelledResult`; a result of any earlier version reads as 2-0-2."""


class ResidualCorrelation(BaseModel):
    """Whether the residuals of a fit are correlated, and the level that decided it.

    Attributes:
        verdict (Literal['correlated_residuals', 'none_found', 'not_tested']): What the test says:
            ``correlated_residuals``, the kind of the warning the fit then carries;
            ``none_found`` where the test finds no correlation; ``not_tested`` for a fit with
            too few points, one whose residuals are all equal, or an exact one, whose
            residuals are only rounding.
        level_version (str): Version of the level the verdict was made at. A report that judges
            under another version gives that version's name beside its own flag.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    verdict: Literal["correlated_residuals", "none_found", "not_tested"]
    level_version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$", max_length=64)


type Likelihood = Literal["gaussian", "poisson"]
"""What a fit maximised: the likelihood of Gaussian noise (least squares) or of raw counts."""

type JointNoiseModel = Literal[
    "given_sigma", "common_scale", "scale_per_spectrum", "given_sigma_and_scales"
]
"""Where the size of the noise of a joint fit comes from: every spectrum has a sigma; none has
one, and one scale is estimated for all; none has one, and each gets its own scale; or some have a
sigma and each of the others gets its own scale."""

type BandKind = Literal["confidence", "prediction"]
"""What a band covers: the fitted curve, or a new measurement of it."""

type BandCovariance = Literal[
    "engine_covariance",
    "t0_covariance_absolute",
    "t0_covariance_scaled",
    "correlated_noise_covariance",
]
"""The covariance a band is made from: the members of `SigmaMethod` that are one."""

_JOINT_LEAST: Final = 2
"""Fewest spectra of a joint fit; the fit of one spectrum has one stored form, the single one."""


class JointSpectrum(BaseModel):
    """One spectrum of a joint fit: its parameters, conditions and noise.

    Attributes:
        signal (ContentHash): Content id of the fitted signal, one of the result's parents.
        parameters (tuple[str, ...]): The result's parameters the model of this spectrum reads,
            unique and in the order of the result; at least one. A name that another spectrum
            lists too is shared.
        conditions (tuple[Condition, ...]): All measurement conditions of this spectrum, unique
            names.
        static_subtraction (SubtractionRecord | None): A copy of the static subtraction the
            signal declares; None for none.
        rss (NonNegativeFinite | None): Sum of the squared residuals of this spectrum, not
            weighted by a sigma; None if not recorded.
        noise_level (float | None): The standard deviation of the noise estimated for this
            spectrum alone, in the unit of its values; positive. None where its sigma is given or
            one scale holds for all spectra, and where the estimate did not settle, which leaves
            the whole fit without a covariance.
        spare_points (NonNegativeFinite | None): The points of this spectrum its noise is
            estimated from, after its share of the parameters is taken off; not a whole number
            where a parameter is shared. None if not recorded.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    signal: ContentHash
    parameters: tuple[str, ...] = Field(min_length=1)
    conditions: tuple[Condition, ...] = ()
    static_subtraction: SubtractionRecord | None = None
    rss: NonNegativeFinite | None = None
    noise_level: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    spare_points: NonNegativeFinite | None = None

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


class CurveBand(BaseModel):
    """A band around the fitted curve of one spectrum.

    The edges are tuples of numbers, not arrays, as the stored profile traces are. A band is not
    fit data: it holds no measured value, only what the fit says about the curve.

    Attributes:
        signal (ContentHash): Content id of the fitted signal, one of the result's parents.
        kind (BandKind): ``confidence`` for the curve, ``prediction`` for a new measurement.
        level (float): Coverage, strictly between 0 and 1.
        simultaneous (bool): The band covers the whole curve at once with this level, not each
            point by itself.
        quantile (QuantileFamily): The distribution the half-width is read from; for a T0
            covariance the one its scaling implies.
        sigma_method (BandCovariance): The covariance the band is made from.
        axis (tuple[Finite, ...]): The axis values of the band, strictly ascending; empty where
            they are the axis of the signal, point by point.
        lower (tuple[Finite | None, ...]): Lower edge; None where there is none. At least one.
        upper (tuple[Finite | None, ...]): Upper edge, None exactly where ``lower`` is and
            otherwise not below it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", revalidate_instances="always"
    )

    signal: ContentHash
    kind: BandKind
    level: float = Field(gt=0, lt=1, allow_inf_nan=False)
    simultaneous: bool = False
    quantile: QuantileFamily
    sigma_method: BandCovariance
    axis: tuple[Finite, ...] = ()
    lower: tuple[Finite | None, ...] = Field(min_length=1)
    upper: tuple[Finite | None, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        """Require the quantile of the covariance, an ascending axis and edges that fit together.

        Returns:
            Self: The unchanged band.

        Raises:
            ValueError: If the quantile does not follow from the scaling of a T0 covariance, the
                lengths differ, the axis does not ascend strictly, one edge of a point is missing,
                or the lower edge is above the upper one.
        """
        implied = {
            "t0_covariance_absolute": quantile_family("absolute"),
            "t0_covariance_scaled": quantile_family("scaled"),
        }.get(self.sigma_method, self.quantile)
        if self.quantile != implied:
            message = f"a band from {self.sigma_method} has quantile {implied}, not {self.quantile}"
            raise ValueError(message)
        if len(self.lower) != len(self.upper) or len(self.axis) not in {0, len(self.lower)}:
            message = (
                f"a band needs edges and axis of one length, got {len(self.lower)} lower, "
                f"{len(self.upper)} upper and {len(self.axis)} axis values"
            )
            raise ValueError(message)
        if any(a >= b for a, b in itertools.pairwise(self.axis)):
            message = "the axis of a band ascends strictly"
            raise ValueError(message)
        for index, (low, high) in enumerate(zip(self.lower, self.upper, strict=True)):
            if (low is None) != (high is None):
                message = f"point {index} of the band has one edge, not both or none"
                raise ValueError(message)
            if low is not None and high is not None and low > high:
                message = f"point {index} of the band has its lower edge {low} above {high}"
                raise ValueError(message)
        return self

    @property
    def order(self) -> tuple[str, str, float, bool]:
        """The place of the band in a result, which holds each combination once.

        Returns:
            tuple[str, str, float, bool]: Signal, kind, level and ``simultaneous``.
        """
        return self.signal, self.kind, self.level, self.simultaneous


def _name_in_model(name: str, spectrum: int, *, shared: bool) -> tuple[str, str, str]:
    """Return the parts of the name a parameter of a joint fit has in the model of one spectrum.

    The parts are compared and never joined: only `spectrafit.model.components.qualified` builds
    a qualified name.

    Args:
        name (str): The name in the result, ``<component>.<parameter>``.
        spectrum (int): The place of the spectrum in the result, from 0.
        shared (bool): Whether another spectrum reads the parameter too.

    Returns:
        tuple[str, str, str]: Component, dot and parameter, as `str.rpartition` gives them; for a
            parameter of its own the component is without the mark ``_s<spectrum>`` at its end.

    Raises:
        ValueError: If a parameter of one spectrum does not carry the mark.

    Examples:
        >>> _name_in_model("peak_s1.height", 1, shared=False)
        ('peak', '.', 'height')
    """
    component, dot, parameter = name.rpartition(".")
    if shared:
        return component, dot, parameter
    mark = f"_s{spectrum}"
    stem = component.removesuffix(mark)
    if not dot or not parameter or not stem or stem == component:
        message = (
            f"{name!r} belongs to spectrum {spectrum} alone, so its name is "
            f"'<component>{mark}.<parameter>'"
        )
        raise ValueError(message)
    return stem, dot, parameter


class ModelledResult(Document):
    """L2: the parameters of a fitted model.

    Attributes:
        parents (tuple[ContentHash, ...]): Content hashes of the documents this one was
            derived from, distinct, at least one; the order is part of the identity.
        parameters (tuple[ParameterValue, ...]): At least one, with unique names.
        operation (OperationRef): The fit operation that produced it.
        covariance (Covariance | None): Covariance of the parameters the fit varied, kept
            for ``corr(q1, q2)``; its names are parameter names of this result.
        conditions (tuple[Condition, ...]): Measurement conditions with their uncertainty,
            unique names; empty if none were recorded.
        uncertainty (tuple[UncertaintyResult, ...]): The results of the uncertainty methods
            run on this fit, each with its verdict; at most one per method, and each
            names only parameters of this result; empty if none was run. A verdict can name
            ``shifted_estimates``. A parameter that follows another one has the reason ``tied``; a
            result of an older schema version calls it ``fixed``.
        fit_settings (FitSettingsRecord | None): The solver settings of the fit run; part of the
        identity, so equal numbers from another solver are another
            result. One record per solver, in SpectraFit's option names. None for a result of an
            older schema version or built without a fit run.
        static_subtraction (SubtractionRecord | None): A copy of the static subtraction its
            fitted signal declares, for direct reading. The
            lineage is the truth: the commit replay, the close and the verification replay refuse a
            result whose copy disagrees with it (`check_subtraction_copy`). None if none was
            declared; in a joint fit also None where the spectra declare different ones, which
            ``spectra`` then holds.
        residual_correlation (ResidualCorrelation | None): Whether the residuals of the fit are
            correlated, with the version of the level. None for a result of an older schema version
            or built without a fit run.
        spectra (tuple[JointSpectrum, ...]): The spectra of a joint fit, one per parent
            and in their order, which is ascending by content id, so the order they were given in
            changes nothing; empty for the fit of one spectrum. A parameter of one spectrum alone
            is called ``<component>_s<i>.<parameter>`` with the place ``i`` of its spectrum from
            0, as the engine names it; a shared one keeps its name. ``conditions`` and
            ``static_subtraction`` hold what all spectra have in common.
        noise_model (JointNoiseModel | None): Where the size of the noise of a joint fit with
            Gaussian noise comes from; None for every other fit.
        likelihood (Likelihood): What the fit maximised. ``poisson`` takes the size of the noise
            from the counts: its T0 covariance is the inverse Fisher information,
            stored as ``absolute``, and it has no chi-square.
        deviance (NonNegativeFinite | None): Twice the distance of the Poisson log-likelihood from
            the one of a perfect fit, over the fitted points; None for Gaussian noise.
        bands (tuple[CurveBand, ...]): The confidence and prediction bands the user asked for,
            ascending by signal, kind, level and ``simultaneous``, each combination once; empty if
            none was asked for.

    ``likelihood``, ``deviance``, ``bands``, ``prior`` of a parameter and the uncertainty methods
    after T1 may still change; every fit leaves the fields at their defaults and uses none of
    these methods yet.
    """

    # A copy edited past its validators is refused where a fit result carries it.
    model_config: ClassVar[ConfigDict] = ConfigDict(revalidate_instances="always")

    DOC_TYPE: ClassVar[str] = "modelled_result"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V2_0_2
    TIER: ClassVar[Tier] = "L2"

    parents: tuple[ContentHash, ...] = Field(min_length=1)
    parameters: tuple[ParameterValue, ...] = Field(min_length=1)
    operation: OperationRef
    covariance: Covariance | None = None
    conditions: tuple[Condition, ...] = ()
    uncertainty: tuple[UncertaintyResult, ...] = ()
    fit_settings: FitSettingsRecord | None = None
    static_subtraction: SubtractionRecord | None = None
    residual_correlation: ResidualCorrelation | None = None
    spectra: tuple[JointSpectrum, ...] = Field(
        default=(),
        json_schema_extra=reinterprets(
            body_field("parameters"), body_field("conditions"), body_field("static_subtraction")
        ),
    )
    noise_model: JointNoiseModel | None = Field(
        default=None, json_schema_extra=reinterprets(body_field("uncertainty"))
    )
    likelihood: Likelihood = Field(
        default="gaussian",
        json_schema_extra=reinterprets(body_field("parameters"), body_field("uncertainty")),
    )
    deviance: NonNegativeFinite | None = None
    bands: tuple[CurveBand, ...] = ()

    @field_validator("parents")
    @classmethod
    def _unique_parents(cls, parents: tuple[str, ...]) -> tuple[str, ...]:
        """Require distinct parents.

        Args:
            parents (tuple[str, ...]): The parent hashes as given.

        Returns:
            tuple[str, ...]: The same parents.
        """
        return _require_distinct(parents)

    __eq__ = _equal_by_body
    __hash__ = _hash_of_body

    @property
    def solver(self) -> SolverName | None:
        """The solver the fit ran with, for the audit that compares runs.

        Returns:
            SolverName | None: The solver of `fit_settings`; None where no settings are stored.
        """
        return None if self.fit_settings is None else self.fit_settings.kind

    @model_validator(mode="after")
    def _check_unique_names(self) -> Self:
        """Require unique parameter names.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If two parameters share a name.
        """
        names = [parameter.name for parameter in self.parameters]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            message = f"duplicate parameter names: {duplicates}"
            raise ValueError(message)
        if self.covariance is not None:
            unknown = [name for name in self.covariance.names if name not in names]
            if unknown:
                message = f"covariance names that are no parameter of this result: {unknown}"
                raise ValueError(message)
        self._check_uncertainty(names)
        return self

    @model_validator(mode="after")
    def _check_spectra(self) -> Self:
        """Require the spectra of a joint fit to be its parents, in one order and naming.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If there is one spectrum only, the spectra are not the parents in
                ascending order of their ids, a common condition or static subtraction is not the
                one the spectra share, or the parameters or the noise model do not fit them.
        """
        if not self.spectra:
            if self.noise_model is not None:
                message = "noise_model is stored only with the spectra of a joint fit"
                raise ValueError(message)
            return self
        signals = tuple(spectrum.signal for spectrum in self.spectra)
        if len(signals) < _JOINT_LEAST:
            message = f"a joint fit has at least {_JOINT_LEAST} spectra; store one as a single fit"
            raise ValueError(message)
        if signals != self.parents or list(signals) != sorted(signals):
            message = "the spectra of a joint fit are its parents, ascending by content id"
            raise ValueError(message)
        self._check_common()
        self._check_membership()
        self._check_noise()
        return self

    def _check_common(self) -> None:
        """Require the fields of the whole fit to hold what its spectra have in common.

        Raises:
            ValueError: If ``conditions`` are not the conditions every spectrum gives identically,
                in the order of the first, or ``static_subtraction`` is not the declaration of
                every spectrum (None where they differ).
        """
        first, *others = self.spectra
        common = tuple(c for c in first.conditions if all(c in o.conditions for o in others))
        if self.conditions != common:
            message = "conditions of a joint fit are those all its spectra share, first order"
            raise ValueError(message)
        agreed = all(o.static_subtraction == first.static_subtraction for o in others)
        if self.static_subtraction != (first.static_subtraction if agreed else None):
            message = (
                "static_subtraction of a joint fit is the one all its spectra declare, or none"
            )
            raise ValueError(message)

    def _check_membership(self) -> None:
        """Require every parameter to belong to a spectrum and to carry the name that says so.

        Raises:
            ValueError: If a spectrum lists an unknown parameter or not in the order of the
                result, a parameter belongs to no spectrum, the name of a parameter of one
                spectrum lacks its mark (`_name_in_model`), or two parameters of a spectrum have
                one name in its model.
        """
        names = [parameter.name for parameter in self.parameters]
        uses = Counter(name for spectrum in self.spectra for name in spectrum.parameters)
        if set(uses) != set(names):
            message = f"parameters without a spectrum, or unknown: {sorted(set(uses) ^ set(names))}"
            raise ValueError(message)
        for place, spectrum in enumerate(self.spectra):
            listed = set(spectrum.parameters)
            if list(spectrum.parameters) != [name for name in names if name in listed]:
                message = f"spectrum {place} lists its parameters once each, in the result's order"
                raise ValueError(message)
            own = Counter(_name_in_model(n, place, shared=uses[n] > 1) for n in spectrum.parameters)
            if len(own) != len(spectrum.parameters):
                twice = [parts for parts, count in own.items() if count > 1]
                message = f"two parameters of spectrum {place} have one name in its model: {twice}"
                raise ValueError(message)

    def _check_noise(self) -> None:
        """Require a noise model that fits the likelihood and the scales of the spectra.

        Raises:
            ValueError: If a Gaussian joint fit has no noise model or a Poisson one has any, or
                the number of spectra with a scale of their own is not the one it implies. Fewer
                are taken where the fit holds no standard error (`_has_standard_error`): a scale
                did not settle.
        """
        if (self.noise_model is None) != (self.likelihood == "poisson"):
            message = "a joint fit names its noise model, and a Poisson one has none"
            raise ValueError(message)
        scaled = sum(spectrum.noise_level is not None for spectrum in self.spectra)
        total = len(self.spectra)
        unsettled = not self._has_standard_error()
        match self.noise_model:
            case "scale_per_spectrum":
                fits = scaled == total or unsettled
            case "given_sigma_and_scales":
                fits = scaled < total and (scaled > 0 or unsettled)
            case "given_sigma" | "common_scale" | None:
                fits = scaled == 0
            case _:
                assert_never(self.noise_model)
        if not fits:
            message = (
                f"{scaled} of {total} spectra have a noise scale, not so in {self.noise_model}"
            )
            raise ValueError(message)

    def _has_standard_error(self) -> bool:
        """Tell whether any field of the fit rests on a known size of the noise.

        Returns:
            bool: True with a covariance, a band, or a sigma of a parameter, its own or one in a
                result of an uncertainty method.
        """
        return (
            self.covariance is not None
            or bool(self.bands)
            or any(parameter.sigma is not None for parameter in self.parameters)
            or any(isinstance(p.sigma, Sigma) for r in self.uncertainty for p in r.parameters)
        )

    @model_validator(mode="after")
    def _check_likelihood(self) -> Self:
        """Require a deviance exactly for a Poisson fit, and no scaling or chi-square there.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If a Poisson fit has no deviance or a Gaussian one has one, or an
                uncertainty result, a sigma or a band of a Poisson fit is scaled by the residuals,
                or its T0 result holds a chi-square.
        """
        poisson = self.likelihood == "poisson"
        if poisson != (self.deviance is not None):
            message = "a deviance is stored exactly for a Poisson fit"
            raise ValueError(message)
        if not poisson:
            return self
        found = [result.diagnostics for result in self.uncertainty]
        if (
            any(d.scaling != "absolute" for d in found)
            or any(p.sigma_method == "t0_covariance_scaled" for p in self.parameters)
            or any(band.quantile == "student_t" for band in self.bands)
            or any(
                (d.chi2, d.s2, d.chi2_z) != (None,) * 3
                for d in found
                if isinstance(d, T0Diagnostics)
            )
        ):
            message = "every uncertainty of a Poisson fit is absolute and has no chi-square"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _check_bands(self) -> Self:
        """Require bands of fitted signals in one order, each combination once.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If a band is of no parent, or the bands are not strictly ascending.
        """
        unknown = sorted({band.signal for band in self.bands} - set(self.parents))
        if unknown:
            message = f"bands of signals that are no parent of this result: {unknown}"
            raise ValueError(message)
        if any(a.order >= b.order for a, b in itertools.pairwise(self.bands)):
            message = "bands ascend by signal, kind, level and simultaneous, each once"
            raise ValueError(message)
        return self

    def _check_uncertainty(self, names: list[str]) -> None:
        """Require uncertainty results about this result's parameters, one per method.

        Args:
            names (list[str]): The parameter names of this result.

        Raises:
            ValueError: If a result names a parameter this result lacks, or two results
                are of the same method.
        """
        methods = [result.method for result in self.uncertainty]
        if len(set(methods)) != len(methods):
            message = f"at most one result per method in uncertainty, got {methods}"
            raise ValueError(message)
        for result in self.uncertainty:
            unknown = [p.name for p in result.parameters if p.name not in names]
            if unknown:
                message = f"uncertainty parameters that are no parameter of this result: {unknown}"
                raise ValueError(message)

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


class ResultRow(BaseModel):
    """One value of a derived table in long format.

    Attributes:
        quantity (str): What the value measures.
        value (float): The value; finite.
        sigma (float | None): Standard uncertainty, not negative; None if not estimated.
        unit (str): Unit of value and sigma.
        status (Literal['ok', 'warning', 'failed']): Outcome of the computation.
        provenance (ContentHash): Content hash of the document the value comes from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    quantity: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    unit: str
    status: Literal["ok", "warning", "failed"]
    provenance: ContentHash

    @field_validator("value", "sigma")
    @classmethod
    def _positive_zero(cls, number: float | None) -> float | None:
        """Turn ``-0.0`` into ``0.0``; the stored form writes both as ``0``.

        Args:
            number (float | None): The value or sigma as validated.

        Returns:
            float | None: The same number, with a negative zero made positive.
        """
        return None if number is None else number + 0.0


class DerivedTable(Document):
    """L3: a table of derived quantities in canonical long format.

    Attributes:
        parents (tuple[ContentHash, ...]): Content hashes of the documents this one was
            derived from, distinct, at least one; the order is part of the identity.
        rows (tuple[ResultRow, ...]): One row per value.
        operation (OperationRef): The operation that derived it.
    """

    DOC_TYPE: ClassVar[str] = "derived_table"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V1_0_0
    TIER: ClassVar[Tier] = "L3"

    parents: tuple[ContentHash, ...] = Field(min_length=1)
    rows: tuple[ResultRow, ...]
    operation: OperationRef

    @field_validator("parents")
    @classmethod
    def _unique_parents(cls, parents: tuple[str, ...]) -> tuple[str, ...]:
        """Require distinct parents.

        Args:
            parents (tuple[str, ...]): The parent hashes as given.

        Returns:
            tuple[str, ...]: The same parents.
        """
        return _require_distinct(parents)

    __eq__ = _equal_by_body
    __hash__ = _hash_of_body
