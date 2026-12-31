"""Typed metadata and free-text notes that travel with a signal.

Free text is for people, typed items are for programs. A `MetaItem` is one named value with an
optional unit and the place it came from; a `Note` is free text with its source and, after a
merge, the content id of the signal it came from. Both are part of the stored signal, so the
read-time metadata of a file is hashed with it and a prepared signal carries it on unchanged
(the prep pump merges it once, see `spectrafit.prep.base`). Notes added later by a person or an
agent are annotations in the log and never change a signal's id.
"""

import math
from typing import Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from spectrafit.errors import SchemaError
from spectrafit.project.hashing import ContentHash
from spectrafit.schema.canonical import parse_json

type MetaScalar = StrictStr | StrictInt | StrictFloat | StrictBool
"""The one value of a `MetaItem`: a string, integer, finite float or boolean."""

type MetaSource = Literal["file_header", "file_note", "reader_derived", "logbook", "user"]
"""Where an item came from."""

type NoteSource = Literal["file_note", "user", "agent"]
"""Who wrote a note."""

KEY_PATTERN: Final = r"^[a-z][a-z0-9_]*(\[\*\])?$"
"""A key is lower_snake; the suffix ``[*]`` marks a merge result whose sources disagreed."""

DISAGREEMENT_SUFFIX: Final = "[*]"
"""Appended to a key whose source signals disagreed; the value lists them in source order."""

RESERVED_KEYS: Final = frozenset(
    {
        "content_id",
        "core_version",
        "doc_type",
        "operation",
        "parents",
        "run_id",
        "schema_version",
        "spectrafit_core_version",
        "spectrafit_version",
    }
)
"""Keys the engine writes itself; a user or reader cannot set them."""

READ_DEFINITION: Final = "read_definition"
"""Key of the item that says how a file became the map a document is or comes from: the options of
the reader that change a value or an axis."""

MAP_DEFINITION: Final = "map_definition"
"""Key of the item that says how a derived map was made: the parameters of its operation.

A cut, a reduction or a pixel spectrum carries it on, and so do the steps after them. There it still
says how the map was made that the spectrum comes from."""

CUT_DEFINITION: Final = "cut_definition"
"""Key of the item that holds the parameters of the cut a spectrum comes from."""

REDUCTION_DEFINITION: Final = "reduction_definition"
"""Key of the item that holds the parameters of the sum or mean over a map a spectrum comes from."""

DEFINITION_KEYS: Final = frozenset(
    {CUT_DEFINITION, MAP_DEFINITION, READ_DEFINITION, REDUCTION_DEFINITION}
)
"""Keys only a reader or an operation of SpectraFit writes; a user or a file cannot set them, or a
stored document could tell a making that never took place."""

ENGINE_KEYS: Final = RESERVED_KEYS | DEFINITION_KEYS
"""Every key that a condition name cannot become."""

MAX_NOTE_LENGTH: Final = 20_000
"""Longest note, in characters."""

MAX_SAFE_INTEGER: Final = 2**53 - 1
"""Largest integer that canonical JSON (RFC 8785) writes exactly."""


def _base_key(key: str) -> str:
    """Return a key without its ``[*]`` suffix.

    Args:
        key (str): A key as stored.

    Returns:
        str: The key without ``[*]``.
    """
    return key.removesuffix(DISAGREEMENT_SUFFIX)


def _json_objects(value: MetaScalar) -> int:
    """Count the JSON objects a text consists of, one or several joined by a comma.

    Args:
        value (MetaScalar): The value of an item.

    Returns:
        int: Their number; 0 if the value is no text, no JSON, or holds anything else.
    """
    if not isinstance(value, str):
        return 0
    try:
        parts = parse_json(f"[{value}]".encode())
    except ValueError:
        return 0
    objects = isinstance(parts, list) and all(isinstance(part, dict) for part in parts)
    return len(parts) if isinstance(parts, list) and objects else 0


class MetaItem(BaseModel):
    """One typed metadata value.

    Attributes:
        key (str): Lower snake case, optionally ending in ``[*]``; not a reserved key.
        value (MetaScalar): A string, an integer or a finite float within plus or minus
            (2^53 - 1), or a boolean. A whole-valued float is stored as digits and reads back
            as an integer; compare metadata by its stored form, not by type.
        unit (str | None): Unit of the value, if it has one.
        source (MetaSource): Where the item came from.

    Examples:
        >>> MetaItem(key="temperature", value=295, unit="K", source="file_header").value
        295
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(pattern=KEY_PATTERN)
    value: MetaScalar
    unit: str | None = None
    source: MetaSource

    @field_validator("key")
    @classmethod
    def _not_reserved(cls, key: str) -> str:
        """Refuse a key the engine writes itself.

        Args:
            key (str): The key as given.

        Returns:
            str: The same key.

        Raises:
            ValueError: If the key, without ``[*]``, is reserved.
        """
        if _base_key(key) in RESERVED_KEYS:
            message = f"key {key!r} is reserved for the engine and cannot be set"
            raise ValueError(message)
        return key

    @model_validator(mode="after")
    def _definition_is_written_here(self) -> Self:
        """Refuse a definition that a user, a logbook or a file gives, or that is no JSON object.

        A definition has no unit of its own. Nothing is asked of the content of the object, so the
        definition of a later version stays readable. Under a key with ``[*]`` stand the definitions
        of several sources, joined by a comma.

        Returns:
            Self: The unchanged item.

        Raises:
            ValueError: If the key, without ``[*]``, is one of `DEFINITION_KEYS` and the source is
                not ``reader_derived``, or the value is not the text of JSON objects.
            SchemaError: If a definition has a unit.
        """
        base = _base_key(self.key)
        if base not in DEFINITION_KEYS:
            return self
        if self.source != "reader_derived":
            message = f"key {self.key!r} holds a definition that only SpectraFit writes"
            raise ValueError(message)
        found = _json_objects(self.value)
        if found == 0 or (found > 1 and self.key == base):
            message = f"the value of key {self.key!r} is not the text of a JSON object"
            raise ValueError(message)
        if self.unit is not None:
            problem = f"key {self.key!r} holds a definition, which has no unit"
            raise SchemaError(problem, "leave the unit out; the units stand inside the definition")
        return self

    @field_validator("value")
    @classmethod
    def _storable(cls, value: MetaScalar) -> MetaScalar:
        """Require a finite float and a number canonical JSON writes and reads back exactly.

        Canonical JSON writes a whole float as digits, and digits beyond 2^53 - 1 are an
        integer that no reader accepts, so floats are bounded like integers.

        Args:
            value (MetaScalar): The value as given.

        Returns:
            MetaScalar: The same value, with a negative zero made positive.

        Raises:
            ValueError: If a float is not finite, or a float or integer is too large.
        """
        if isinstance(value, bool):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                message = f"a float value must be finite, got {value}"
                raise ValueError(message)
            if abs(value) > MAX_SAFE_INTEGER:
                message = f"a float value must be within plus or minus {MAX_SAFE_INTEGER}"
                raise ValueError(message)
            return value + 0.0
        if isinstance(value, int) and abs(value) > MAX_SAFE_INTEGER:
            message = f"an integer value must be within plus or minus {MAX_SAFE_INTEGER}"
            raise ValueError(message)
        return value

    @field_validator("unit")
    @classmethod
    def _unit_not_empty(cls, unit: str | None) -> str | None:
        """Refuse an empty unit; a value without one has none.

        Args:
            unit (str | None): The unit as given.

        Returns:
            str | None: The same unit.

        Raises:
            ValueError: If the unit is an empty string.
        """
        if unit == "":
            message = "a unit must not be empty; leave it out instead"
            raise ValueError(message)
        return unit


type NoiseModel = Literal["counts"]
"""A noise model a user can declare for the values of a file: raw counts."""

COUNTS_DECLARATION: Final = MetaItem(key="noise_model", value="counts", source="user")
"""The item a stored signal carries when its values were declared as raw counts.

It stands in the metadata and not in a field of its own, so the schema of the signal stays as it is
and a file read without the declaration keeps its stored bytes and its content id.
"""


class Note(BaseModel):
    """Free text that travels with a signal.

    Attributes:
        text (str): 1 to 20 000 characters.
        source (NoteSource): Who wrote it.
        origin (ContentHash | None): Content id of the signal the note came from, set when a
            merge brings notes of several signals together.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_NOTE_LENGTH)
    source: NoteSource
    origin: ContentHash | None = None


class Metadata(BaseModel):
    """The typed items and notes of one signal.

    Attributes:
        items (tuple[MetaItem, ...]): Sorted by key, keys unique.
        notes (tuple[Note, ...]): In the order they were written.

    Examples:
        >>> item = MetaItem(key="sample", value="Fe-S", source="file_header")
        >>> Metadata.of(items=(item,)).get("sample") == item
        True
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: tuple[MetaItem, ...] = ()
    notes: tuple[Note, ...] = ()

    @field_validator("items")
    @classmethod
    def _sorted_unique(cls, items: tuple[MetaItem, ...]) -> tuple[MetaItem, ...]:
        """Require sorted, unique keys, so the stored form has one spelling.

        Args:
            items (tuple[MetaItem, ...]): The items as given.

        Returns:
            tuple[MetaItem, ...]: The same items.

        Raises:
            ValueError: If a key occurs twice, or the keys are not sorted.
        """
        keys = [item.key for item in items]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            message = f"duplicate metadata keys: {duplicates}"
            raise ValueError(message)
        if keys != sorted(keys):
            message = "metadata items must be sorted by key; build them with Metadata.of"
            raise ValueError(message)
        return items

    @model_validator(mode="after")
    def _bases_distinct(self) -> Self:
        """Refuse a key together with its own ``[*]`` form.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If both ``key`` and ``key[*]`` are present.
        """
        keys = {item.key for item in self.items}
        clashes = sorted(key for key in keys if f"{key}{DISAGREEMENT_SUFFIX}" in keys)
        if clashes:
            message = f"keys present with and without {DISAGREEMENT_SUFFIX}: {clashes}"
            raise ValueError(message)
        return self

    @classmethod
    def of(cls, items: tuple[MetaItem, ...] = (), notes: tuple[Note, ...] = ()) -> Self:
        """Build metadata from items in any order.

        Args:
            items (tuple[MetaItem, ...]): The items, keys unique.
            notes (tuple[Note, ...]): The notes.

        Returns:
            Self: The metadata with the items sorted by key.
        """
        return cls(items=tuple(sorted(items, key=lambda item: item.key)), notes=notes)

    def get(self, key: str) -> MetaItem | None:
        """Return the item with a key.

        Args:
            key (str): The key, with ``[*]`` if it is a disagreement item.

        Returns:
            MetaItem | None: The item, or None if there is none.
        """
        for item in self.items:
            if item.key == key:
                return item
        return None

    def without(self, *keys: str) -> Self:
        """Drop items by key, for a step that writes its own or whose result they do not describe.

        Args:
            *keys (str): The keys; an item a merge marked with ``[*]`` goes with its key.

        Returns:
            Self: The other items and all notes.
        """
        kept = tuple(item for item in self.items if _base_key(item.key) not in keys)
        return type(self)(items=kept, notes=self.notes)

    def declared_noise(self) -> NoiseModel | None:
        """Return the noise model the user declared for the values when the file was read.

        Returns:
            NoiseModel | None: ``"counts"`` where `COUNTS_DECLARATION` is an item; None else,
                also after a merge of signals of which only some are declared.
        """
        return "counts" if COUNTS_DECLARATION in self.items else None

    def without_declared_noise(self) -> Self:
        """Drop the declaration, for a step whose output values are no counts any more.

        Returns:
            Self: The metadata without `COUNTS_DECLARATION`; unchanged where there is none.
        """
        kept = tuple(item for item in self.items if item != COUNTS_DECLARATION)
        return type(self)(items=kept, notes=self.notes)
