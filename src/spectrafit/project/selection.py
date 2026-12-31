"""Select stored spectra by a filter over their metadata.

A `Filter` is a small tree of typed predicates over the `MetaItem` values of signals: `Equals`,
`OneOf`, `Between` (both ends included), `IsMissing`, and `AllOf`, `AnyOf`, `Not` to combine
them. It is a pydantic model, so a table can record it next to the content ids it resolved to
(`Selection`); a replay reads those ids and never evaluates the filter again.

Rules:

- A spectrum that lacks a field never matches a predicate on it, a negated one included: a leaf
  on a missing field is undecided, and `Not`, `AllOf` and `AnyOf` follow three-valued logic
  (`AnyOf` with one true part is true, `AllOf` with one false part is false, otherwise an
  undecided part makes the whole undecided). Only a true result selects.
  `IsMissing(field)` is the one predicate that selects a spectrum without the field.
- A value of another kind than the predicate's operand (string, number, boolean; an integer
  and a float are both numbers, a boolean is no number) is a `MistypedMetadataError` naming
  every such item. Every leaf is checked on every spectrum, so the error does not depend on
  the order of the parts or on a part that would have excluded the spectrum anyway.
- The result is sorted by content id, so it is the same whatever order the candidates came in.
- A selection of nothing is an `EmptySelectionError`, never an empty batch.
"""

import math
import re
import stat
from collections.abc import Sequence
from itertools import pairwise
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.project.hashing import ContentHash
from spectrafit.project.labels import labelled_signals
from spectrafit.project.metadata import KEY_PATTERN, MAX_SAFE_INTEGER, Metadata, MetaScalar
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import PreparedSignal, RawSignal

__all__ = [
    "AllOf",
    "AnyOf",
    "Between",
    "Candidate",
    "EmptySelectionError",
    "Equals",
    "Filter",
    "IsMissing",
    "MistypedMetadataError",
    "Not",
    "OneOf",
    "Selection",
    "project_candidates",
    "select",
]

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
_OBJECT_FILE: Final = re.compile(r"^([0-9a-f]{64})\.json$")
_SHOWN: Final = 5
"""Most mistyped items an error lists before it counts the rest."""

type Kind = Literal["string", "number", "boolean"]
type Truth = bool | None
"""A predicate's verdict on one spectrum; None is undecided (the field is missing or mistyped)."""

type SignalType = Literal["raw_signal", "prepared_signal"]
"""The two stored signal types a project can be listed by."""


class EmptySelectionError(SpectraFitError, ValueError):
    """The filter matched none of the spectra, or there were none to match."""


class MistypedMetadataError(SpectraFitError, ValueError):
    """A spectrum holds a value of another kind than the filter compares it with."""


def _kind(value: MetaScalar) -> Kind:
    """Name the kind of a metadata value; a boolean is no number.

    Args:
        value (MetaScalar): The value.

    Returns:
        Kind: ``boolean``, ``number`` (an integer or a float) or ``string``.
    """
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    return "string"


def _storable(value: MetaScalar) -> MetaScalar:
    """Require an operand a stored filter reads back exactly: finite, within 2^53 - 1.

    A metadata value is held to the same bounds (`MetaItem`), so an operand outside them could
    never match, and canonical JSON cannot write it into the recorded filter.

    Args:
        value (MetaScalar): The operand.

    Returns:
        MetaScalar: The same operand.

    Raises:
        ValueError: A float is not finite, or a number is beyond plus or minus (2^53 - 1).
    """
    if isinstance(value, bool | str):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        message = f"an operand must be finite, got {value}"
        raise ValueError(message)
    if abs(value) > MAX_SAFE_INTEGER:
        message = f"an operand must be within plus or minus {MAX_SAFE_INTEGER}"
        raise ValueError(message)
    return value


class Equals(BaseModel):
    """The field has this value.

    Attributes:
        op (Literal['equals']): Names the predicate in the stored form.
        field (str): The metadata key.
        value (MetaScalar): The value; numbers compare by value, so 295 equals 295.0.
    """

    model_config = _FROZEN

    op: Literal["equals"] = "equals"
    field: str = Field(pattern=KEY_PATTERN)
    value: MetaScalar

    @field_validator("value")
    @classmethod
    def _storable_value(cls, value: MetaScalar) -> MetaScalar:
        """Require a finite operand within the safe integer range.

        Args:
            value (MetaScalar): The operand as given.

        Returns:
            MetaScalar: The same operand.
        """
        return _storable(value)


class OneOf(BaseModel):
    """The field has one of these values.

    Attributes:
        op (Literal['one_of']): Names the predicate in the stored form.
        field (str): The metadata key.
        values (tuple[MetaScalar, ...]): At least one value, all of one kind.
    """

    model_config = _FROZEN

    op: Literal["one_of"] = "one_of"
    field: str = Field(pattern=KEY_PATTERN)
    values: tuple[MetaScalar, ...] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def _one_kind(cls, values: tuple[MetaScalar, ...]) -> tuple[MetaScalar, ...]:
        """Require values of one kind, so the predicate has one type to compare with.

        Args:
            values (tuple[MetaScalar, ...]): The values as given.

        Returns:
            tuple[MetaScalar, ...]: The same values.

        Raises:
            ValueError: If the kinds differ.
        """
        for value in values:
            _storable(value)
        if len({_kind(value) for value in values}) > 1:
            message = "the values of one_of must all be strings, all numbers or all booleans"
            raise ValueError(message)
        return values


class Between(BaseModel):
    """The field is a number from ``low`` to ``high``, both included.

    Attributes:
        op (Literal['between']): Names the predicate in the stored form.
        field (str): The metadata key.
        low (StrictInt | StrictFloat): The smallest value that matches; finite.
        high (StrictInt | StrictFloat): The largest value that matches; finite, not below ``low``.
    """

    model_config = _FROZEN

    op: Literal["between"] = "between"
    field: str = Field(pattern=KEY_PATTERN)
    low: StrictInt | StrictFloat = Field(allow_inf_nan=False)
    high: StrictInt | StrictFloat = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``low <= high``.

        Returns:
            Self: The unchanged predicate.

        Raises:
            ValueError: If ``low`` is above ``high``.
        """
        for bound in (self.low, self.high):
            _storable(bound)
        if self.low > self.high:
            message = f"low ({self.low}) is above high ({self.high})"
            raise ValueError(message)
        return self


class IsMissing(BaseModel):
    """The spectrum has no item with this key.

    Attributes:
        op (Literal['is_missing']): Names the predicate in the stored form.
        field (str): The metadata key.
    """

    model_config = _FROZEN

    op: Literal["is_missing"] = "is_missing"
    field: str = Field(pattern=KEY_PATTERN)


class AllOf(BaseModel):
    """Every part matches.

    Attributes:
        op (Literal['all_of']): Names the predicate in the stored form.
        parts (tuple['Filter', ...]): At least one part.
    """

    model_config = _FROZEN

    op: Literal["all_of"] = "all_of"
    parts: tuple["Filter", ...] = Field(min_length=1)


class AnyOf(BaseModel):
    """At least one part matches.

    Attributes:
        op (Literal['any_of']): Names the predicate in the stored form.
        parts (tuple['Filter', ...]): At least one part.
    """

    model_config = _FROZEN

    op: Literal["any_of"] = "any_of"
    parts: tuple["Filter", ...] = Field(min_length=1)


class Not(BaseModel):
    """The part does not match; a spectrum the part cannot decide on stays out.

    Attributes:
        op (Literal['not']): Names the predicate in the stored form.
        part ('Filter'): The predicate to negate.
    """

    model_config = _FROZEN

    op: Literal["not"] = "not"
    part: "Filter"


type Filter = Annotated[
    Equals | OneOf | Between | IsMissing | AllOf | AnyOf | Not, Field(discriminator="op")
]
"""A predicate tree over metadata; the ``op`` field names each node."""

for _model in (AllOf, AnyOf, Not):
    _model.model_rebuild()


class Candidate(BaseModel):
    """One stored signal a filter can choose from.

    Attributes:
        content_id (ContentHash): The signal's content id.
        label (str | None): The label of the project's label index, for messages; None if none.
        metadata (Metadata): The signal's metadata.
    """

    model_config = _FROZEN

    content_id: ContentHash
    label: str | None = None
    metadata: Metadata


class Selection(BaseModel):
    """The spectra a filter resolved to: what a batch records and a replay reuses.

    Attributes:
        filter (Filter): The filter as it was given.
        content_ids (tuple[ContentHash, ...]): At least one id, ascending and without repeats.
    """

    model_config = _FROZEN

    filter: Filter
    content_ids: tuple[ContentHash, ...] = Field(min_length=1)

    @field_validator("content_ids")
    @classmethod
    def _ascending(cls, content_ids: tuple[ContentHash, ...]) -> tuple[ContentHash, ...]:
        """Require ascending ids, so a selection has one order whoever made it.

        Args:
            content_ids (tuple[ContentHash, ...]): The ids as given.

        Returns:
            tuple[ContentHash, ...]: The same ids.

        Raises:
            ValueError: If the ids are not strictly ascending.
        """
        if any(a >= b for a, b in pairwise(content_ids)):
            message = "content ids must be ascending and without repeats"
            raise ValueError(message)
        return content_ids


class _Mistyped(BaseModel):
    """One value of another kind than the predicate compares it with.

    Attributes:
        content_id (ContentHash): The signal.
        label (str | None): Its label.
        field (str): The key.
        found (Kind): The kind of the value it holds.
        expected (Kind): The kind the predicate compares with.
    """

    model_config = _FROZEN

    content_id: ContentHash
    label: str | None
    field: str
    found: Kind
    expected: Kind


def _leaf(
    candidate: Candidate, field: str, expected: Kind, problems: list[_Mistyped]
) -> MetaScalar | None:
    """Read the value a leaf compares, or note that it cannot.

    Args:
        candidate (Candidate): The signal.
        field (str): The key.
        expected (Kind): The kind the predicate compares with.
        problems (list[_Mistyped]): Gets an entry when the value has another kind.

    Returns:
        MetaScalar | None: The value; None if the field is missing or mistyped.
    """
    item = candidate.metadata.get(field)
    if item is None:
        return None
    found = _kind(item.value)
    if found != expected:
        problems.append(
            _Mistyped(
                content_id=candidate.content_id,
                label=candidate.label,
                field=field,
                found=found,
                expected=expected,
            )
        )
        return None
    return item.value


def _truth(filter_: Filter, candidate: Candidate, problems: list[_Mistyped]) -> Truth:  # noqa: PLR0911  # one return per predicate
    """Evaluate a filter on one signal, visiting every leaf.

    Args:
        filter_ (Filter): The predicate tree.
        candidate (Candidate): The signal.
        problems (list[_Mistyped]): Gets one entry per mistyped value met.

    Returns:
        Truth: True or False, or None where a field is missing or mistyped and nothing else
            decides.
    """
    match filter_:
        case IsMissing(field=field):
            return candidate.metadata.get(field) is None
        case Equals(field=field, value=value):
            found = _leaf(candidate, field, _kind(value), problems)
            return None if found is None else found == value
        case OneOf(field=field, values=values):
            found = _leaf(candidate, field, _kind(values[0]), problems)
            return None if found is None else found in values
        case Between(field=field, low=low, high=high):
            found = _leaf(candidate, field, "number", problems)
            return None if found is None else bool(low <= found <= high)  # ty: ignore[unsupported-operator]  # a "number" kind is an int or a float
        case Not(part=part):
            verdict = _truth(part, candidate, problems)
            return None if verdict is None else not verdict
        case AllOf(parts=parts):
            verdicts = [_truth(part, candidate, problems) for part in parts]
            if any(verdict is False for verdict in verdicts):
                return False
            return None if any(verdict is None for verdict in verdicts) else True
        case AnyOf(parts=parts):
            verdicts = [_truth(part, candidate, problems) for part in parts]
            if any(verdict is True for verdict in verdicts):
                return True
            return None if any(verdict is None for verdict in verdicts) else False


def _mistyped_text(problems: Sequence[_Mistyped]) -> tuple[str, str]:
    """Describe the mistyped values, by content id, label and key, never by value.

    Args:
        problems (Sequence[_Mistyped]): At least one.

    Returns:
        tuple[str, str]: The problem, naming up to five items and counting the rest, and the
            next step.
    """
    ordered = sorted(set(problems), key=lambda p: (p.content_id, p.field))
    lines = [
        f"{p.content_id}{'' if p.label is None else f' ({shorten(p.label)})'}: {p.field} is "
        f"a {p.found} where the filter compares a {p.expected}"
        for p in ordered[:_SHOWN]
    ]
    more = len(ordered) - _SHOWN
    if more > 0:
        lines.append(f"and {more} more")
    problem = f"{len(ordered)} metadata value(s) have another type than the filter: " + "; ".join(
        lines
    )
    return problem, "correct the metadata of these spectra, or filter on another field"


def select(candidates: Sequence[Candidate], filter_: Filter) -> Selection:
    """Choose the candidates a filter matches.

    Args:
        candidates (Sequence[Candidate]): The signals to choose from, in any order; a content id
            given twice counts once.
        filter_ (Filter): The predicate tree.

    Returns:
        Selection: The filter and the matching content ids, ascending.

    Raises:
        MistypedMetadataError: A value has another kind than the filter compares it with.
        EmptySelectionError: No candidate matches, or there are no candidates.
    """
    unique = {candidate.content_id: candidate for candidate in candidates}
    problems: list[_Mistyped] = []
    chosen = sorted(
        content_id
        for content_id, candidate in unique.items()
        if _truth(filter_, candidate, problems) is True
    )
    if problems:
        raise MistypedMetadataError(*_mistyped_text(problems))
    if not chosen:
        problem = f"the filter matches none of the {len(unique)} spectra"
        raise EmptySelectionError(problem, "loosen the filter, or check the metadata it names")
    return Selection(filter=filter_, content_ids=tuple(chosen))


def project_candidates(
    project: ProjectSession, signal_type: SignalType = "raw_signal"
) -> tuple[Candidate, ...]:
    """List the stored signals of a project as candidates, with their labels.

    Args:
        project (ProjectSession): The bound project.
        signal_type (SignalType): Which tier to list; raw signals by default, since a prepared
            signal carries the metadata of its raw one and would be chosen twice.

    Returns:
        tuple[Candidate, ...]: One per stored signal of that type, ascending by content id; the
            label is the first one the label index holds for it.
    """
    labels: dict[str, str] = {}
    for entry in labelled_signals(project):
        labels.setdefault(entry.content_id, entry.label)
    found: list[Candidate] = []
    for folder, _, names in (project.store.root / "objects").walk():
        for name in names:
            matched = _OBJECT_FILE.fullmatch(name)
            if matched is None or not stat.S_ISREG((folder / name).lstat().st_mode):
                continue
            content_id = f"sha256:{matched.group(1)}"
            if project.store.stored_type(content_id) != signal_type:
                continue
            document = project.store.fetch(content_id, REGISTRY)
            if isinstance(document, RawSignal | PreparedSignal):
                found.append(
                    Candidate(
                        content_id=content_id,
                        label=labels.get(content_id),
                        metadata=document.metadata,
                    )
                )
    return tuple(sorted(found, key=lambda candidate: candidate.content_id))
