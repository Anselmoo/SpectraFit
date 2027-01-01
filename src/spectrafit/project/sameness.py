"""Sameness of two signals by named aspects, not one boolean.

Two signals are the same in separable ways: their shape, axis, values, units, uncertainty,
mask and metadata. `compare_signals` checks each aspect and reports every one that fails with
the field named; `assert_signal_equal` raises an `AssertionError` that lists them all.

The shape is compared first and always: when it differs, the element-wise aspects (axis,
values, sigma, mask) are not compared and are listed in ``not_compared``, so there are no
index errors and no silent truncation. A null at the same index counts as equal; a null
against a value does not. Metadata is compared by its stored form, so a whole-valued float
and the integer a store read gives back are the same. Notes in the annotation log are not
part of a signal and are not compared.

Two results made at different numerics epochs are not compared at all: a difference
would say what the calculation did, not what the data did. A signal names its operation by digest
only, so the caller gives the epochs, or `compare_stored` reads them from the kept steps. Where
nobody can tell them the signals are compared, and the result says ``unknown`` in ``epoch_check``.

The Birge ratio belongs to the ``sigma`` aspect, and the contribution counts to ``mask``,
because both say how far a point may be trusted.
"""

import logging
from typing import TYPE_CHECKING, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.errors import KEPT, SpectraFitError, shorten
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.metadata import MetaItem, Note
from spectrafit.project.recipe import LineageError, Workspace
from spectrafit.project.tiers import (
    PreparedSignal,
    RawSignal,
    Signal,
    birge_of,
    masked_of,
    n_contrib_of,
)
from spectrafit.schema import Document, canonical_json

if TYPE_CHECKING:
    from collections.abc import Callable

type Aspect = Literal["shape", "axis", "values", "units", "sigma", "mask", "metadata"]
"""One separable way two signals can differ."""

type EpochCheck = Literal["same", "unknown", "not needed"]
"""What a comparison knows of the numerics epochs of its two signals; two known ones that differ
are refused and give no result."""

ALL_ASPECTS: Final[tuple[Aspect, ...]] = (
    "shape",
    "axis",
    "values",
    "units",
    "sigma",
    "mask",
    "metadata",
)
"""Every aspect, in the order they are checked and reported."""

_LOG: Final = logging.getLogger(__name__)

_EPOCHS_UNKNOWN: Final = (
    "the numerics epochs of the two results are not known, so they may come from two calculations: "
    "give epochs, or compare them by id with compare_stored"
)
"""What a comparison of two derived signals says when nothing tells their epochs."""

_ELEMENT_WISE: Final[tuple[Aspect, ...]] = ("axis", "values", "sigma", "mask")
"""The aspects that need the same number of points on both sides."""

_LISTED_INDICES: Final = 6
"""How many indices a mask difference names before it counts the rest."""

_NOTE_WIDTH: Final = 40
"""Longest note text a difference echoes."""


class MixedEpochsError(SpectraFitError, ValueError):
    """Two results of different numerics epochs were to be compared."""


class Tolerance(BaseModel):
    """How closely two arrays must agree.

    Attributes:
        kind (Literal['bitwise', 'rtol']): ``bitwise``: equal as numbers (``-0.0`` and ``0.0``
            are the same, a null equals a null). ``rtol``: ``|a - b| <= atol + rtol * max(|a|,
            |b|)``.
        rtol (float): Relative tolerance, not negative; zero for ``bitwise``.
        atol (float): Absolute tolerance, not negative; zero for ``bitwise``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["bitwise", "rtol"] = "bitwise"
    rtol: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    atol: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _bitwise_is_exact(self) -> Self:
        """Refuse a bitwise tolerance that names a tolerance.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If ``kind`` is ``bitwise`` and ``rtol`` or ``atol`` is not zero.
        """
        if self.kind == "bitwise" and (self.rtol or self.atol):
            message = "a bitwise tolerance has no rtol or atol; use kind 'rtol' for those"
            raise ValueError(message)
        return self


class AspectDiff(BaseModel):
    """One difference between two signals.

    Attributes:
        aspect (Aspect): The aspect that differs.
        field (str): Where, e.g. ``axis_unit``, ``values[17]``, ``metadata.sample``.
        left (str): Short text of the left side, never a whole array.
        right (str): Short text of the right side.
        count (int): How many elements or points differ; 1 for a scalar.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    aspect: Aspect
    field: str
    left: str
    right: str
    count: int = Field(default=1, ge=1)


class SamenessCheck(BaseModel):
    """The result of comparing two signals aspect by aspect.

    Attributes:
        left (ContentHash): Content id of the left signal.
        right (ContentHash): Content id of the right signal.
        aspects (tuple[Aspect, ...]): The aspects compared, in canonical order; always
            starts with ``shape``.
        tolerance (Tolerance): The tolerance used for arrays.
        epoch_check (EpochCheck): ``same``: both signals were made at one numerics epoch.
            ``unknown``: a step made both and nothing tells whether at one epoch, so `same` speaks
            for the numbers only. ``not needed``: at least one is raw, which no step calculated.
        diffs (tuple[AspectDiff, ...]): Every difference, grouped by aspect in canonical order.
        not_compared (tuple[Aspect, ...]): Requested aspects skipped because the shapes
            differ.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    left: ContentHash
    right: ContentHash
    aspects: tuple[Aspect, ...]
    tolerance: Tolerance
    epoch_check: EpochCheck
    diffs: tuple[AspectDiff, ...]
    not_compared: tuple[Aspect, ...] = ()

    @property
    def same(self) -> bool:
        """Tell whether no aspect differs.

        Returns:
            bool: True if there is no difference.
        """
        return not self.diffs


def _value_text(value: float) -> str:
    """Write one array element; ``null`` for a point without a value.

    Args:
        value (float): The element.

    Returns:
        str: ``null`` or the float's repr.
    """
    return "null" if np.isnan(value) else repr(float(value))


def _array_diff(
    aspect: Aspect,
    name: str,
    left: npt.NDArray[np.float64],
    right: npt.NDArray[np.float64],
    tolerance: Tolerance,
) -> list[AspectDiff]:
    """Compare two arrays of the same length element by element.

    Args:
        aspect (Aspect): The aspect the array belongs to.
        name (str): The field name, e.g. ``values``.
        left (npt.NDArray[np.float64]): The left array; NaN is a null.
        right (npt.NDArray[np.float64]): The right array, as long as the left.
        tolerance (Tolerance): How closely they must agree.

    Returns:
        list[AspectDiff]: Empty if equal, else one difference naming the first index.
    """
    nulls = np.isnan(left) & np.isnan(right)
    # bitwise has rtol = atol = 0, which makes this exact equality of the numbers
    reach = tolerance.atol + tolerance.rtol * np.maximum(np.abs(left), np.abs(right))
    differ = ~(np.abs(left - right) <= reach) & ~nulls
    if not differ.any():
        return []
    first = int(np.flatnonzero(differ)[0])
    return [
        AspectDiff(
            aspect=aspect,
            field=f"{name}[{first}]",
            left=_value_text(left[first]),
            right=_value_text(right[first]),
            count=int(differ.sum()),
        )
    ]


def _optional_array_diff(
    aspect: Aspect,
    name: str,
    left: npt.NDArray[np.float64] | None,
    right: npt.NDArray[np.float64] | None,
    tolerance: Tolerance,
) -> list[AspectDiff]:
    """Compare two arrays that may be absent.

    Args:
        aspect (Aspect): The aspect the array belongs to.
        name (str): The field name.
        left (npt.NDArray[np.float64] | None): The left array, or None.
        right (npt.NDArray[np.float64] | None): The right array, or None.
        tolerance (Tolerance): How closely they must agree.

    Returns:
        list[AspectDiff]: A presence difference, the element difference, or none.
    """
    if left is None and right is None:
        return []
    if left is None or right is None:
        return [
            AspectDiff(
                aspect=aspect,
                field=name,
                left="absent" if left is None else "present",
                right="absent" if right is None else "present",
            )
        ]
    return _array_diff(aspect, name, left, right, tolerance)


def _indices_text(indices: tuple[int, ...]) -> str:
    """Write a list of indices, naming the first few and counting the rest.

    Args:
        indices (tuple[int, ...]): The indices.

    Returns:
        str: ``[1, 2, 3]``, or the first six then ``... (N in all)``.
    """
    shown = ", ".join(str(index) for index in indices[:_LISTED_INDICES])
    if len(indices) > _LISTED_INDICES:
        return f"[{shown}, ... ({len(indices)} in all)]"
    return f"[{shown}]"


def _units_diffs(left: Signal, right: Signal) -> list[AspectDiff]:
    """Compare the axis and value units.

    Args:
        left (Signal): The left signal.
        right (Signal): The right signal.

    Returns:
        list[AspectDiff]: One difference per unit that differs.
    """
    pairs = (
        ("axis_unit", left.axis_unit, right.axis_unit),
        ("value_unit", left.value_unit, right.value_unit),
    )
    return [
        AspectDiff(aspect="units", field=name, left=repr(one), right=repr(other))
        for name, one, other in pairs
        if one != other
    ]


def _sigma_diffs(left: Signal, right: Signal, tolerance: Tolerance) -> list[AspectDiff]:
    """Compare the uncertainties and the Birge ratios.

    Args:
        left (Signal): The left signal.
        right (Signal): The right signal.
        tolerance (Tolerance): How closely arrays must agree.

    Returns:
        list[AspectDiff]: The differences of sigma, then of the Birge ratio.
    """
    return _optional_array_diff(
        "sigma", "sigma", left.sigma, right.sigma, tolerance
    ) + _optional_array_diff("sigma", "birge", birge_of(left), birge_of(right), tolerance)


def _mask_diffs(left: Signal, right: Signal) -> list[AspectDiff]:
    """Compare the masked points and the contribution counts.

    Args:
        left (Signal): The left signal.
        right (Signal): The right signal.

    Returns:
        list[AspectDiff]: The mask difference, then the contribution difference.
    """
    diffs: list[AspectDiff] = []
    one, other = masked_of(left), masked_of(right)
    if one != other:
        count = len(set(one) ^ set(other))
        diffs.append(
            AspectDiff(
                aspect="mask",
                field="masked",
                left=_indices_text(one),
                right=_indices_text(other),
                count=count,
            )
        )
    first, second = n_contrib_of(left), n_contrib_of(right)
    if first and second:
        differ = np.flatnonzero(np.asarray(first) != np.asarray(second))
        if differ.size:
            index = int(differ[0])
            diffs.append(
                AspectDiff(
                    aspect="mask",
                    field=f"n_contrib[{index}]",
                    left=str(first[index]),
                    right=str(second[index]),
                    count=int(differ.size),
                )
            )
    elif first or second:
        diffs.append(
            AspectDiff(
                aspect="mask",
                field="n_contrib",
                left="present" if first else "absent",
                right="present" if second else "absent",
            )
        )
    return diffs


def _item_text(item: MetaItem | None, *, with_source: bool) -> str:
    """Write a metadata item for a difference.

    Args:
        item (MetaItem | None): The item, or None if it is absent.
        with_source (bool): Add where it came from.

    Returns:
        str: ``absent``, or the value's repr with its unit and, if asked, its source.
    """
    if item is None:
        return "absent"
    text = repr(item.value) if item.unit is None else f"{item.value!r} {item.unit}"
    return f"{text} ({item.source})" if with_source else text


def _items_equal(left: MetaItem, right: MetaItem) -> bool:
    """Compare two items by their stored form: value as canonical JSON, unit and source.

    Args:
        left (MetaItem): One item.
        right (MetaItem): Another item.

    Returns:
        bool: True if value, unit and source agree.
    """
    return (
        canonical_json(left.value) == canonical_json(right.value)
        and left.unit == right.unit
        and left.source == right.source
    )


def _note_text(note: Note, *, detail: bool) -> str:
    """Write a note for a difference.

    Args:
        note (Note): The note.
        detail (bool): Add its source and origin, for notes whose text is the same.

    Returns:
        str: The bounded repr of the text, with the source and origin if asked.
    """
    text = shorten(note.text, _NOTE_WIDTH)
    if not detail:
        return text
    return (
        f"{text} ({note.source}, {note.origin})"
        if note.origin is not None
        else f"{text} ({note.source})"
    )


def _count_text(count: int) -> str:
    """Write a number of notes.

    Args:
        count (int): The number.

    Returns:
        str: ``1 note`` or ``N notes``.
    """
    return "1 note" if count == 1 else f"{count} notes"


def _notes_diffs(left: tuple[Note, ...], right: tuple[Note, ...]) -> list[AspectDiff]:
    """Compare the notes.

    Args:
        left (tuple[Note, ...]): The left notes.
        right (tuple[Note, ...]): The right notes.

    Returns:
        list[AspectDiff]: One difference for another number of notes, else one per note.
    """
    if len(left) != len(right):
        return [
            AspectDiff(
                aspect="metadata",
                field="metadata.notes",
                left=_count_text(len(left)),
                right=_count_text(len(right)),
            )
        ]
    return [
        AspectDiff(
            aspect="metadata",
            field=f"metadata.notes[{index}]",
            left=_note_text(note, detail=note.text == right[index].text),
            right=_note_text(right[index], detail=note.text == right[index].text),
        )
        for index, note in enumerate(left)
        if note != right[index]
    ]


def _condition_text(condition: Condition | None) -> str:
    """Write a condition for a difference.

    Args:
        condition (Condition | None): The condition, or None if it is absent.

    Returns:
        str: ``absent``, or ``value``, ``value +- sigma``, each followed by the unit.
    """
    if condition is None:
        return "absent"
    text = repr(condition.value)
    if condition.sigma is not None:
        text = f"{text} +- {condition.sigma!r}"
    return f"{text} {condition.unit}" if condition.unit else text


def _metadata_diffs(left: Signal, right: Signal) -> list[AspectDiff]:
    """Compare typed items, notes and conditions.

    Args:
        left (Signal): The left signal.
        right (Signal): The right signal.

    Returns:
        list[AspectDiff]: Differing items by key, then notes, then conditions by name.
    """
    diffs: list[AspectDiff] = []
    one = {item.key: item for item in left.metadata.items}
    other = {item.key: item for item in right.metadata.items}
    for key in sorted(one.keys() | other.keys()):
        first, second = one.get(key), other.get(key)
        if first is not None and second is not None and _items_equal(first, second):
            continue
        with_source = first is not None and second is not None and first.source != second.source
        diffs.append(
            AspectDiff(
                aspect="metadata",
                field=f"metadata.{key}",
                left=_item_text(first, with_source=with_source),
                right=_item_text(second, with_source=with_source),
            )
        )
    diffs += _notes_diffs(left.metadata.notes, right.metadata.notes)
    first_conditions = {c.name: c for c in left.conditions}
    second_conditions = {c.name: c for c in right.conditions}
    for name in sorted(first_conditions.keys() | second_conditions.keys()):
        first_condition, second_condition = first_conditions.get(name), second_conditions.get(name)
        if first_condition != second_condition:
            diffs.append(
                AspectDiff(
                    aspect="metadata",
                    field=f"conditions.{name}",
                    left=_condition_text(first_condition),
                    right=_condition_text(second_condition),
                )
            )
    return diffs


def _require_one_epoch(left: int | None, right: int | None) -> None:
    """Refuse two results of different numerics epochs.

    Args:
        left (int | None): The epoch of the left one; None if it has none or it is not known.
        right (int | None): The epoch of the right one.

    Raises:
        MixedEpochsError: Both are known and differ.
    """
    if left is not None and right is not None and left != right:
        problem = (
            f"the left result was made at numerics epoch {left} and the right one at {right}, so a "
            "difference between them may come from the calculation alone"
        )
        raise MixedEpochsError(
            problem, "run the steps of the older one again with this version, then compare"
        )


def _epoch_check(left: Signal, right: Signal, epochs: tuple[int | None, int | None]) -> EpochCheck:
    """Say what is known of the epochs of two signals that were not refused.

    An operation digest covers the epoch, so two signals of the same digest share it.

    Args:
        left (Signal): The left signal.
        right (Signal): The right signal.
        epochs (tuple[int | None, int | None]): Their epochs as far as known; equal if both are.

    Returns:
        EpochCheck: ``not needed`` with a raw signal, else ``same`` or ``unknown``.
    """
    if isinstance(left, RawSignal) or isinstance(right, RawSignal):
        return "not needed"
    if None not in epochs or left.operation.digest == right.operation.digest:
        return "same"
    return "unknown"


def compare_signals(
    left: Signal,
    right: Signal,
    /,
    *,
    aspects: tuple[Aspect, ...] = ALL_ASPECTS,
    tolerance: Tolerance = Tolerance(),  # noqa: B008  # frozen, shared on purpose
    epochs: tuple[int | None, int | None] = (None, None),
) -> SamenessCheck:
    """Compare two signals aspect by aspect.

    Args:
        left (Signal): One signal, raw or prepared.
        right (Signal): Another signal.
        aspects (tuple[Aspect, ...]): The aspects to compare; ``shape`` is always compared
            because the others depend on it.
        tolerance (Tolerance): How closely arrays must agree; bitwise by default.
        epochs (tuple[int | None, int | None]): The numerics epochs the left and the right signal
            were made at, as `Workspace.epoch_of` gives them; None for a raw signal and where it is
            not known, which refuses nothing.

    Returns:
        SamenessCheck: Every difference found, with the field named, and in ``epoch_check``
            whether the two signals are known to be of one epoch.

    Raises:
        MixedEpochsError: Both epochs are known and differ.

    Examples:
        >>> from spectrafit.project import RawSignal, SourceFile
        >>> source = SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32)
        >>> one = RawSignal(
        ...     axis=[0.0, 1.0], values=[1.0, 2.0], axis_unit="eV", value_unit="a.u.", source=source
        ... )
        >>> two = one.model_copy(update={"axis_unit": "keV"})
        >>> [(d.aspect, d.field) for d in compare_signals(one, two).diffs]
        [('units', 'axis_unit')]
    """  # noqa: DOC502  # raised by _require_one_epoch
    _require_one_epoch(*epochs)
    wanted = tuple(aspect for aspect in ALL_ASPECTS if aspect == "shape" or aspect in aspects)
    diffs: list[AspectDiff] = []
    skipped: tuple[Aspect, ...] = ()
    if left.values.size != right.values.size:
        diffs.append(
            AspectDiff(
                aspect="shape",
                field="shape",
                left=str(left.values.size),
                right=str(right.values.size),
            )
        )
        skipped = tuple(aspect for aspect in wanted if aspect in _ELEMENT_WISE)
    checks: dict[Aspect, Callable[[], list[AspectDiff]]] = {
        "axis": lambda: _array_diff("axis", "axis", left.axis, right.axis, tolerance),
        "values": lambda: _array_diff("values", "values", left.values, right.values, tolerance),
        "units": lambda: _units_diffs(left, right),
        "sigma": lambda: _sigma_diffs(left, right, tolerance),
        "mask": lambda: _mask_diffs(left, right),
        "metadata": lambda: _metadata_diffs(left, right),
    }
    diffs += [
        diff
        for aspect in wanted
        if aspect != "shape" and aspect not in skipped
        for diff in checks[aspect]()
    ]
    order = {aspect: position for position, aspect in enumerate(ALL_ASPECTS)}
    diffs.sort(key=lambda diff: order[diff.aspect])
    return SamenessCheck(
        left=content_hash(left),
        right=content_hash(right),
        aspects=wanted,
        tolerance=tolerance,
        epoch_check=_epoch_check(left, right, epochs),
        diffs=tuple(diffs),
        not_compared=skipped,
    )


def _signal(document: Document) -> Signal:
    """Require a signal.

    Args:
        document (Document): The document.

    Returns:
        Signal: The same document.

    Raises:
        LineageError: It is of another type.
    """
    if isinstance(document, RawSignal | PreparedSignal):
        return document
    problem = f"a {type(document).DOC_TYPE} is no signal, so it has no aspects to compare"
    raise LineageError(problem, "name two signals")


def compare_stored(
    left: ContentHash,
    right: ContentHash,
    /,
    workspace: Workspace,
    *,
    aspects: tuple[Aspect, ...] = ALL_ASPECTS,
    tolerance: Tolerance = Tolerance(),  # noqa: B008  # frozen, shared on purpose
) -> SamenessCheck:
    """Compare two signals of a project by id; the epochs come from the steps that made them.

    Args:
        left (ContentHash): Content id of one signal.
        right (ContentHash): Content id of the other.
        workspace (Workspace): Resolves the ids and keeps the steps.
        aspects (tuple[Aspect, ...]): The aspects to compare; ``shape`` is always compared.
        tolerance (Tolerance): How closely arrays must agree; bitwise by default.

    Returns:
        SamenessCheck: Every difference found, with the field named.

    Raises:
        MixedEpochsError: The two results, signals or not, were made at different numerics epochs.
        LineageError: An id is unknown, or names a document that is no signal.
    """  # noqa: DOC502  # raised by the helpers and by Workspace.fetch
    one, other = workspace.fetch(left), workspace.fetch(right)
    epochs = (workspace.epoch_of(one), workspace.epoch_of(other))
    _require_one_epoch(*epochs)
    return compare_signals(
        _signal(one), _signal(other), aspects=aspects, tolerance=tolerance, epochs=epochs
    )


def _describe(check: SamenessCheck) -> str:
    """Write a failed check as the message of an `AssertionError`.

    Args:
        check (SamenessCheck): The check, with at least one difference.

    Returns:
        str: A summary line naming the aspects and both ids, one line per difference, the
            aspects that were not compared, and a line if the epochs are not known.
    """
    failing = [aspect for aspect in check.aspects if any(d.aspect == aspect for d in check.diffs)]
    noun = "aspect" if len(failing) == 1 else "aspects"
    head = (
        f"signals differ in {len(failing)} {noun} ({', '.join(failing)}): "
        f"{check.left} vs {check.right}"
    )
    lines = [head]
    for diff in check.diffs:
        more = f" ({diff.count} differ)" if diff.count > 1 else ""
        lines.append(f"  {diff.aspect}: {diff.field}: {diff.left} != {diff.right}{more}")
    if check.not_compared:
        lines.append(f"not compared because the shapes differ: {', '.join(check.not_compared)}")
    if check.epoch_check == "unknown":
        lines.append(_EPOCHS_UNKNOWN)
    return "\n".join(lines)


def assert_signal_equal(
    left: Signal,
    right: Signal,
    /,
    *,
    aspects: tuple[Aspect, ...] = ALL_ASPECTS,
    tolerance: Tolerance = Tolerance(),  # noqa: B008  # frozen, shared on purpose
    epochs: tuple[int | None, int | None] = (None, None),
) -> None:
    """Require two signals to be the same in every requested aspect.

    Two equal results of steps whose epochs are not known pass, with a warning in the log.

    Args:
        left (Signal): One signal, raw or prepared.
        right (Signal): Another signal.
        aspects (tuple[Aspect, ...]): The aspects to compare; ``shape`` is always compared.
        tolerance (Tolerance): How closely arrays must agree; bitwise by default.
        epochs (tuple[int | None, int | None]): The numerics epochs of the two signals, as for
            `compare_signals`.

    Raises:
        AssertionError: If any aspect differs; the message lists every difference.
        MixedEpochsError: Both epochs are known and differ.
    """  # noqa: DOC502  # the second is raised by compare_signals
    check = compare_signals(left, right, aspects=aspects, tolerance=tolerance, epochs=epochs)
    if not check.same:
        raise AssertionError(_describe(check))
    if check.epoch_check == "unknown":
        _LOG.warning(_EPOCHS_UNKNOWN, extra=KEPT)
