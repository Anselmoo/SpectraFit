"""Shared pieces of every PrepStep: input, lineage, metadata and preview.

A PrepStep is a `Step` of the prepare unit that names its input signal by content hash in a
``source`` field (a fan-in step such as Merge names several in ``sources``). Its numerics are
a pure module-level function of the step and the input signals; `run` delegates to `preview`
or `preview_many`, which read the inputs through the `FetchDocument` the door passes, check
them and apply the step. Views never write: a preview carries the content id the
prepared signal would have.

This module is the prep pump: the one place where lineage, units, conditions,
metadata, the declared static subtraction and the points' mask are carried from the
inputs to the output, so no step can forget them. `prepared_signal` builds the output of a
one-input step, `merged_signal` that of a fan-in step. A step with a report composes its own
flat output model from the content id, the signal and its typed report; it does not subclass
`PrepPreview`.
"""

import re
from collections.abc import Callable, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import ContentHash, content_hash, is_known_by, plan_hash, stored_id
from spectrafit.project.metadata import (
    DISAGREEMENT_SUFFIX,
    ENGINE_KEYS,
    Metadata,
    MetaItem,
    MetaScalar,
    Note,
)
from spectrafit.project.tiers import (
    OperationRef,
    PreparedSignal,
    RawSignal,
    birge_of,
    masked_of,
    n_contrib_of,
    sigma_correlated_of,
)
from spectrafit.schema import canonical_json
from spectrafit.steps import FetchDocument, Step

type SignalDocument = RawSignal | PreparedSignal
"""A stored signal a PrepStep can read: raw (L0) or already prepared (L1)."""


class PrepInputError(SpectraFitError, ValueError):
    """The input signal does not suit the step (wrong document, unit or shape)."""


class NoDocumentSourceError(SpectraFitError, LookupError):
    """A PrepStep ran without a project store to read its input from."""


class PrepPreview(BaseModel):
    """What a PrepStep would produce, without writing it.

    Attributes:
        content_id (ContentHash): The id the prepared signal gets when it is stored.
        signal (PreparedSignal): The prepared signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    signal: PreparedSignal


class ReportedPreview[R: BaseModel](BaseModel):
    """What a PrepStep with a typed report would produce, without writing it (composed in).

    Attributes:
        content_id (ContentHash): The id the prepared signal gets when it is stored.
        signal (PreparedSignal): The prepared signal.
        report (R): The step's own typed report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    signal: PreparedSignal
    report: R


def operation_of(step: Step) -> OperationRef:
    """Name a step as the operation that produced a prepared signal.

    Args:
        step (Step): The PrepStep.

    Returns:
        OperationRef: The kind and the step's operation digest, `plan_hash`.
    """
    return OperationRef(name=step.kind, digest=plan_hash(step))


def _check_lineage(step: Step, source: str, signal: SignalDocument, which: str = "") -> None:
    # refuse an input that the id the step names does not name (PrepInputError)
    if not is_known_by(signal, source):
        problem = f"{step.kind} was given {stored_id(signal)}, but its source{which} is {source}"
        raise PrepInputError(problem, "apply the step to the signal its source names")


def prepared_signal(  # noqa: PLR0913  # one keyword per stored per-point field; arrays cannot sit in a model
    step: Step,
    source: str,
    signal: SignalDocument,
    axis: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    *,
    sigma: npt.NDArray[np.float64] | None,
    masked: tuple[int, ...] | None = None,
    n_contrib: tuple[int, ...] | None = None,
    birge: npt.NDArray[np.float64] | None = None,
    moved: bool = False,
    correlates: bool = False,
    value_unit: str | None = None,
    counts: bool = True,
) -> PreparedSignal:
    """Build the output of a one-input PrepStep with honest lineage.

    Units, conditions, metadata and the declared static subtraction are copied from the input,
    ``source`` is the only parent
    and the step is the operation. The uncertainty is not carried on its own, because it
    depends on what the step did to the values: pass the input's (``signal.sigma``) if the
    step left the values alone, a propagated one if it changed them, or None for none.

    The points' ``masked`` indices, ``n_contrib`` and ``birge`` are copied from the input when
    the number of points is unchanged, and are empty when it changed; pass them to override.
    A step that moves the points (a regrid onto a new axis) passes ``moved=True``: nothing
    per-point is carried then, even when the count happens to match.

    Args:
        step (Step): The PrepStep that prepares ``signal``.
        source (str): The step's ``source`` field.
        signal (SignalDocument): The input signal; its content id must be ``source``.
        axis (npt.NDArray[np.float64]): The new axis values.
        values (npt.NDArray[np.float64]): The new signal values; NaN only at masked points.
        sigma (npt.NDArray[np.float64] | None): The new standard uncertainties, one per
            point, or None if the output has none.
        masked (tuple[int, ...] | None): The masked indices of the output; the input's if
            None and the point count is unchanged.
        n_contrib (tuple[int, ...] | None): Contributions per point; the input's if None
            and the point count is unchanged.
        birge (npt.NDArray[np.float64] | None): Birge ratio per point; the input's if None
            and the point count is unchanged.
        moved (bool): The points moved: carry nothing per-point from the input.
        correlates (bool): The step mixes points, so the output sigma is correlated; the
            input's ``sigma_correlated`` is copied, and it is False without an output sigma.
        value_unit (str | None): The unit of the output values, for a step that changes it (a
            derivative); the input's if None.
        counts (bool): Values declared as counts are still counts in the output, or a mean of
            counts; a step that mixes or differences points passes False, which drops the
            declaration (`Metadata.without_declared_noise`).

    Returns:
        PreparedSignal: The output signal.

    Raises:
        PrepInputError: The input's content id is not ``source``, so the lineage would lie.
    """  # noqa: DOC502  # raised by _check_lineage
    _check_lineage(step, source, signal)
    same = axis.size == signal.axis.size and not moved
    return PreparedSignal(
        parents=(source,),
        axis=axis,
        values=values,
        axis_unit=signal.axis_unit,
        value_unit=signal.value_unit if value_unit is None else value_unit,
        operation=operation_of(step),
        sigma=sigma,
        masked=masked if masked is not None else (masked_of(signal) if same else ()),
        n_contrib=(n_contrib if n_contrib is not None else (n_contrib_of(signal) if same else ())),
        birge=birge if birge is not None else (birge_of(signal) if same else None),
        sigma_correlated=sigma is not None and (correlates or sigma_correlated_of(signal)),
        conditions=signal.conditions,
        metadata=signal.metadata if counts else signal.metadata.without_declared_noise(),
        static_subtraction=PreparedSignal.carried_subtraction((signal,)),
    )


def merged_signal(  # noqa: PLR0913  # as prepared_signal
    step: Step,
    sources: tuple[str, ...],
    signals: tuple[SignalDocument, ...],
    axis: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    *,
    sigma: npt.NDArray[np.float64] | None,
    masked: tuple[int, ...] = (),
    n_contrib: tuple[int, ...] = (),
    birge: npt.NDArray[np.float64] | None = None,
    correlates: bool = False,
    value_unit: str | None = None,
    counts: bool = True,
) -> PreparedSignal:
    """Build the output of a fan-in PrepStep with honest lineage.

    Every input is checked against its source id in order, the sources must be distinct and
    agree on both units (on the axis unit only when ``value_unit`` is given), and they become
    the parents in that order. Conditions and metadata
    are merged once by `merge_annotations`; ``sigma_correlated`` is any source's or ``correlates``.
    The declared static subtraction is carried when every source declares the same one, none
    included; `PreparedSignal.carried_subtraction` raises `SubtractionMismatchError` otherwise.

    Args:
        step (Step): The PrepStep that merges the signals.
        sources (tuple[str, ...]): The step's source ids, at least two and distinct.
        signals (tuple[SignalDocument, ...]): The input signals, in the order of ``sources``.
        axis (npt.NDArray[np.float64]): The output axis.
        values (npt.NDArray[np.float64]): The output values; NaN only at masked points.
        sigma (npt.NDArray[np.float64] | None): The output uncertainties, or None.
        masked (tuple[int, ...]): The masked indices of the output.
        n_contrib (tuple[int, ...]): Contributions per point, or empty.
        birge (npt.NDArray[np.float64] | None): Birge ratio per point, or None.
        correlates (bool): The step correlates the output sigma between points.
        value_unit (str | None): The unit of the output values, for a step whose result has
            another unit than its inputs (a ratio); the sources then need not agree on their
            value unit. If None they must, and the shared unit is used.
        counts (bool): As in `prepared_signal`: False where values declared as counts are none
            in the output (a difference, a ratio).

    Returns:
        PreparedSignal: The output signal; its parents are ``sources``.

    Raises:
        PrepInputError: Fewer than two or repeated sources, a source that does not match its
            input, disagreeing units, or conditions and metadata that cannot be merged.
    """
    if len(sources) < _MIN_SOURCES:
        problem = f"{step.kind} needs at least {_MIN_SOURCES} sources, got {len(sources)}"
        raise PrepInputError(problem, f"name {_MIN_SOURCES} or more different signals")
    repeated = sorted({source for source in sources if sources.count(source) > 1})
    if repeated:
        problem = f"{step.kind} names the same source more than once: {repeated[0]}"
        raise PrepInputError(problem, "name each signal once")
    if len(signals) != len(sources):
        problem = f"{step.kind} has {len(sources)} sources but was given {len(signals)} signals"
        raise PrepInputError(problem, "pass one signal per source")
    for position, source in enumerate(sources):
        _check_lineage(step, source, signals[position], f" {position}")
    axis_unit = _one_unit(step, "axis", [signal.axis_unit for signal in signals])
    value_unit = value_unit or _one_unit(step, "value", [each.value_unit for each in signals])
    conditions, metadata = merge_annotations(sources, signals)
    return PreparedSignal(
        parents=sources,
        axis=axis,
        values=values,
        axis_unit=axis_unit,
        value_unit=value_unit,
        operation=operation_of(step),
        sigma=sigma,
        masked=masked,
        n_contrib=n_contrib,
        birge=birge,
        sigma_correlated=sigma is not None
        and (correlates or any(sigma_correlated_of(signal) for signal in signals)),
        conditions=conditions,
        metadata=metadata if counts else metadata.without_declared_noise(),
        static_subtraction=PreparedSignal.carried_subtraction(signals),
    )


_MIN_SOURCES: Final = 2
_WORD: Final = re.compile(r"[a-z0-9]+")


def _one_unit(step: Step, kind: str, units: list[str]) -> str:
    """Return the one unit every source has, or refuse sources that disagree.

    Args:
        step (Step): The PrepStep, named in the message.
        kind (str): ``axis`` or ``value``.
        units (list[str]): The unit of each source, in source order.

    Returns:
        str: The shared unit.

    Raises:
        PrepInputError: The units are not all the same.
    """
    unique = set(units)
    if len(unique) > 1:
        listing = ", ".join(f"{unit!r} (source {i})" for i, unit in enumerate(units))
        problem = f"{step.kind} sources disagree on the {kind} unit: {listing}"
        raise PrepInputError(problem, f"convert the signals to one {kind} unit first")
    return next(iter(unique))


def _scalar_text(value: MetaScalar) -> str:
    # write a metadata value for a disagreement listing: true/false, text as it is, else repr
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else repr(value)


def _same_value(first: MetaScalar, second: MetaScalar) -> bool:
    # compare as the stored form does: canonical JSON, so 1 and True differ, 1 and 1.0 do not
    return canonical_json(first) == canonical_json(second)


def _common_unit(units: Sequence[str | None]) -> str | None:
    # the unit all listed items share, else None
    return units[0] if len(set(units)) == 1 else None


def _condition_key(name: str) -> str:
    """Turn a condition name into a metadata key: lower case, ``_`` between words.

    Args:
        name (str): The condition name, e.g. ``"Temperature (K)"``.

    Returns:
        str: ``temperature_k``; a leading digit gets the prefix ``c_``.

    Raises:
        PrepInputError: The name has no ASCII letter or digit, or the key is reserved.
    """
    key = "_".join(word[0] for word in _WORD.finditer(name.lower()))
    if not key:
        problem = f"condition {name!r} has no ASCII letter or digit to make a metadata key from"
        raise PrepInputError(problem, "rename the condition with letters or digits")
    key = f"c_{key}" if key[0].isdigit() else key
    if key in ENGINE_KEYS:
        problem = f"condition {name!r} would make the reserved metadata key {key!r}"
        raise PrepInputError(problem, "rename the condition")
    return key


def _condition_text(condition: Condition) -> str:
    # write a condition for a disagreement listing: ``295.0`` or ``295.0 +- 0.5``
    text = repr(condition.value)
    return text if condition.sigma is None else f"{text} +- {condition.sigma!r}"


def merge_annotations(
    sources: Sequence[str], signals: Sequence[SignalDocument]
) -> tuple[tuple[Condition, ...], Metadata]:
    """Merge the conditions and metadata of several signals, once, for every fan-in step.

    A condition or metadata key that every signal has with the same value and unit is kept.
    Any other becomes a ``reader_derived`` item ``<key>[*]`` whose value lists the values in
    source order, joined by ``", "`` (signals without the key are left out of the list; the
    unit is kept only if all listed items share it). Conditions that disagree move to
    metadata the same way, under the lower snake form of their name, so a disagreeing
    condition never silently reports one of its values. Notes are concatenated in source
    order, each tagged with the id of the signal it came from unless it already names one.

    Args:
        sources (Sequence[str]): The content ids of the signals, in order.
        signals (Sequence[SignalDocument]): The signals.

    Returns:
        tuple[tuple[Condition, ...], Metadata]: The agreeing conditions and the merged
            metadata.

    Raises:
        PrepInputError: A disagreeing condition and a metadata key make the same ``[*]`` key,
            or a condition name cannot be made into a key.
    """
    items: dict[str, list[MetaItem | None]] = {}
    for position, signal in enumerate(signals):
        for item in signal.metadata.items:
            slots = items.setdefault(
                item.key.removesuffix(DISAGREEMENT_SUFFIX), [None] * len(signals)
            )
            slots[position] = item
    merged: dict[str, MetaItem] = {}
    for base, slots in items.items():
        present = [item for item in slots if item is not None]
        first = present[0]
        agrees = len(present) == len(slots) and all(
            item.key == first.key
            and item.unit == first.unit
            and _same_value(item.value, first.value)
            for item in present
        )
        if agrees:
            merged[first.key] = first
        else:
            merged[f"{base}{DISAGREEMENT_SUFFIX}"] = MetaItem(
                key=f"{base}{DISAGREEMENT_SUFFIX}",
                value=", ".join(_scalar_text(item.value) for item in present),
                unit=_common_unit([item.unit for item in present]),
                source="reader_derived",
            )
    kept: list[Condition] = []
    names = list(dict.fromkeys(c.name for signal in signals for c in signal.conditions))
    for name in names:
        found = [next((c for c in signal.conditions if c.name == name), None) for signal in signals]
        present = [condition for condition in found if condition is not None]
        first = present[0]
        if len(present) == len(found) and all(condition == first for condition in present):
            kept.append(first)
            continue
        base = _condition_key(name)
        key = f"{base}{DISAGREEMENT_SUFFIX}"
        if key in merged:
            problem = f"condition {name!r} and a metadata key both make the key {key!r}"
            raise PrepInputError(problem, "rename the condition or the metadata key")
        if base in merged:
            problem = (
                f"condition {name!r} would make the key {key!r}, which clashes with "
                f"the metadata key {base!r}"
            )
            raise PrepInputError(problem, "rename the condition or the metadata key")
        merged[key] = MetaItem(
            key=key,
            value=", ".join(_condition_text(condition) for condition in present),
            unit=_common_unit([condition.unit for condition in present]),
            source="reader_derived",
        )
    notes = tuple(
        Note(
            text=note.text,
            source=note.source,
            origin=note.origin if note.origin is not None else source,
        )
        for source, signal in zip(sources, signals, strict=True)
        for note in signal.metadata.notes
    )
    return tuple(kept), Metadata.of(items=tuple(merged.values()), notes=notes)


def read_signal(step: Step, source: str, fetch: FetchDocument | None) -> SignalDocument:
    """Read a PrepStep's input signal from the project.

    Args:
        step (Step): The PrepStep; named in messages.
        source (str): The content id of the input.
        fetch (FetchDocument | None): Reads ``source``; None when no project is open.

    Returns:
        SignalDocument: The stored raw or prepared signal.

    Raises:
        NoDocumentSourceError: No project store is open.
        PrepInputError: The stored document is not a signal.
    """
    if fetch is None:
        problem = f"{step.kind} reads the stored signal {source}, but no project is open"
        raise NoDocumentSourceError(problem, "open the project that holds this signal")
    document = fetch(source)
    if not isinstance(document, RawSignal | PreparedSignal):
        problem = f"{source} is not a signal, so {step.kind} cannot prepare it"
        raise PrepInputError(problem, "pass the content id of a raw or prepared signal")
    return document


def preview(
    step: Step,
    source: str,
    fetch: FetchDocument | None,
    apply: Callable[[SignalDocument], PreparedSignal],
) -> PrepPreview:
    """Read a PrepStep's input, apply the step and return the result without writing it.

    Args:
        step (Step): The PrepStep; named in messages.
        source (str): The step's ``source`` field.
        fetch (FetchDocument | None): Reads ``source``; None when no project is open.
        apply (Callable[[SignalDocument], PreparedSignal]): The step's pure function, bound
            to the step; it checks the input first.

    Returns:
        PrepPreview: The prepared signal and the id it would be stored under.

    Raises:
        NoDocumentSourceError: No project store is open.
        PrepInputError: The stored document is not a signal, or the step refuses it.
    """  # noqa: DOC502  # raised by read_signal and apply
    prepared = apply(read_signal(step, source, fetch))
    return PrepPreview(content_id=content_hash(prepared), signal=prepared)


def preview_many(
    step: Step,
    sources: tuple[str, ...],
    fetch: FetchDocument | None,
    apply: Callable[[tuple[SignalDocument, ...]], PreparedSignal],
) -> PrepPreview:
    """Read a fan-in PrepStep's inputs in order, apply the step and return the result.

    Args:
        step (Step): The PrepStep; named in messages.
        sources (tuple[str, ...]): The step's ``sources`` field.
        fetch (FetchDocument | None): Reads each source; None when no project is open.
        apply (Callable[[tuple[SignalDocument, ...]], PreparedSignal]): The step's pure
            function, bound to the step.

    Returns:
        PrepPreview: The prepared signal and the id it would be stored under.

    Raises:
        NoDocumentSourceError: No project store is open.
        PrepInputError: A stored document is not a signal, or the step refuses the inputs.
    """  # noqa: DOC502  # raised by read_signal and apply
    prepared = apply(tuple(read_signal(step, source, fetch) for source in sources))
    return PrepPreview(content_id=content_hash(prepared), signal=prepared)
