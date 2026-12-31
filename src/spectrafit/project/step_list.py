"""The replay step list: preparation steps and fit requests by graph position.

A recipe (`spectrafit.project.recipe`) names inputs by position but its roots are content
ids, and a content id includes the MODEL of its document type. The step list is the
same graph with the roots named by what produces them: a raw file below the data root and the
reader options that turn it into a `RawSignal`. It holds no content id and no operation digest,
so a later version can replay it after a MODEL bump.

Positions: an input is ``{origin: "raw", index}``, the n-th raw entry, or ``{origin: "step",
index}``, the output of the n-th earlier step. A step list whose position points forward, past
the raw entries, or leaves a raw entry unread is refused when it is built.

Fits: the list may also carry fit requests. A `FitEntry` names the
signal it fits by the same positions, and holds the request (model and settings, without data) as
canonical JSON that this unit does not interpret: the project unit sits below the fit and model
units and cannot import their types, so the fit unit validates a request through a callback
(`spectrafit.project.replay_artefact.FitRequestValidator`). A fit names no other fit, only a raw
entry or a step. A raw entry that only a fit reads counts as read. The list records and validates
the fits; a replay runs its steps and not the fits.

Expected answer: the list may also hold the answer its replay must give
(`ExpectedAnswer`) and the SHA-256 of each raw file (`RawEntry.sha256`), so the artefact says by
itself what its replay is compared with. Both are optional in the model, and a replay refuses a
list that lacks either, so an artefact without them is never taken for a verified one. The expected
answer holds values digests (`spectrafit.project.replay_artefact`), bare hex digits and never a
content id, so the list still names no content id.

Conditions: a raw entry may carry the measurement conditions that
joined its signal through `spectrafit.project.tiers.with_conditions` after the reader, so a root
made that way replays to its id. They enter the raw node digest only when there are some, so a
list without them keeps its digests.

`fits`, `expected`, `RawEntry.sha256` and `RawEntry.conditions` are the fields with a default
(the empty tuple, None): `dump_body` leaves defaults out, so a list without them has the same bytes
and content id as if they did not exist. No other field has a default, because a default would make
the stored bytes depend on it. `load_step_list` refuses a stored ``"fits": []`` and a stored
``null`` for `expected` or `sha256`, and a raw entry refuses a stored ``"conditions": []``: absent
is the one stored form of none.

Names: a step may carry a `StepName`. Its effective name
(`effective_names`) is the stored name, else its kind if the kind occurs once, else ``kind_k``
by occurrence. From 1-0-3 on a writer stores a name for every step whose kind repeats
(`require_stored_names`), so ``kind_k`` is derived only when a list of 1-0-2 or older is read
and never re-derived after an edit; `insert_step` and `rename_step` store the old names before
they edit. A stored name equal to the kind of a step whose kind occurs once is refused: one
stored form. The step list is the one home of a name: no name file, no
session name. A list rebuilt from a lineage takes its names from the committed list, step by
step of equal node digest (`adopt_names`), and a new step of a repeated kind gets the first
``kind_k`` no step of either list holds (`materialise_names`).

Node digest: `node_digests` computes one digest per step from the list alone,
from its kind, parameters, input fields and the digests of its producers, where a raw producer
is its file's SHA-256, source path, reader, options, signal index and any conditions: exactly
what enters the raw signal's content id (`SourceFile.path` is the source path), and not
``file``, which only locates the bytes in the hash catalog. It holds no position and no name,
and it is computed, never stored; `plan_hash` stays the operation digest of a resolved step. No
two raw entries and no two steps of a list are equal nodes (`ReplayStepList` refuses them, by
structure, also in a list without file hashes), so the digests of a list are unique.
"""

import hashlib
import itertools
import unicodedata
from collections import Counter
from collections.abc import Callable
from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from spectrafit.project.conditions import Condition, require_unique_names
from spectrafit.project.external_data import Sha256Hex
from spectrafit.schema import Document, SchemaError, SchemaVer, canonical_json
from spectrafit.steps import StepName

_V1_0_3: SchemaVer = SchemaVer.parse("1-0-3")
_V1_0_4: SchemaVer = SchemaVer.parse("1-0-4")
NAMES_REQUIRED_FROM: Final[SchemaVer] = _V1_0_3
"""The first version whose writers store a name for every step whose kind repeats."""

_UNWRITABLE: Final = itertools.count()
"""Numbers the comparison keys of values without a canonical form, so no two are equal."""

_NODE_DOMAIN: Final = b"spectrafit/node/v1\n"
_RAW_NODE_DOMAIN: Final = b"spectrafit/node/raw/v1\n"
_SAFE_INTEGER: Final = 2**53 - 1
_DIGEST_LENGTH: Final = 64

VALUES_DIGEST_FORMAT: Final = "spectrafit/values/v1"
"""Tag of the values digest: its preimage starts with it, and the expected answer records it."""

type ExpectedDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{16,128}$")]
"""A digest in an expected answer: 16 to 128 lowercase hex digits, so that an answer of another
digest format still loads; the current format has exactly 64 (`ExpectedAnswer`)."""


class RawEntry(BaseModel):
    """A raw file below the data root and how it becomes one `RawSignal`.

    Attributes:
        file (str): The file as the hash catalog names it: relative to the data root, POSIX
            separators, Unicode NFC, no ``..`` segment.
        source_path (str): The path passed to the reader, which becomes `SourceFile.path`.
        reader (Literal['columns']): The reader; only the columns reader is known.
        options (dict[str, JsonValue]): The reader's options with every default written out.
        signal (int): Index of the signal the reader returns that this entry stands for.
        sha256 (Sha256Hex | SkipJsonSchema[None]): SHA-256 of the raw file, 64 lowercase hex
            digits, as the exporter took it from the hash catalog; None only in a list of an older
            schema version, which no replay accepts. Absent is the one stored form of None.
        conditions (tuple[Condition, ...]): The conditions known at read time that
            `with_conditions` added after the reader, not the
            reader's own; a replay adds them again. None by default, and then the stored entry
            has no ``conditions`` key.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    reader: Literal["columns"]
    options: dict[str, JsonValue]
    signal: int = Field(ge=0)
    sha256: Sha256Hex | SkipJsonSchema[None] = None
    conditions: tuple[Condition, ...] = ()

    @model_validator(mode="after")
    def _absent_not_null(self) -> Self:
        """Refuse a hash given as None or conditions given empty: absent is the one form of none.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If ``sha256`` was set to None or ``conditions`` to an empty tuple.
        """
        if "sha256" in self.model_fields_set and self.sha256 is None:
            message = "sha256 is stored as null; absent is the one stored form of no hash"
            raise ValueError(message)
        if "conditions" in self.model_fields_set and not self.conditions:
            message = "conditions are stored empty; absent is the one stored form of none"
            raise ValueError(message)
        return self

    @field_validator("conditions")
    @classmethod
    def _unique_conditions(cls, conditions: tuple[Condition, ...]) -> tuple[Condition, ...]:
        """Require distinct condition names, as the signal they join does.

        Args:
            conditions (tuple[Condition, ...]): The conditions as given.

        Returns:
            tuple[Condition, ...]: The same conditions.
        """
        return require_unique_names(conditions)

    @field_validator("file")
    @classmethod
    def _plain_relative_path(cls, file: str) -> str:
        """Accept only a relative POSIX path in NFC that stays below the root.

        Args:
            file (str): The path as given.

        Returns:
            str: The same path.

        Raises:
            ValueError: If the path is not NFC, holds a backslash or NUL, starts with a slash,
                or has an empty, ``.`` or ``..`` segment.
        """
        if unicodedata.normalize("NFC", file) != file:
            message = "a raw file path is written in Unicode NFC"
            raise ValueError(message)
        if "\\" in file or "\x00" in file or file.startswith("/"):
            message = "a raw file path is relative with POSIX separators and no NUL"
            raise ValueError(message)
        if any(segment in {"", ".", ".."} for segment in file.split("/")):
            message = "a raw file path has no empty, '.' or '..' segment"
            raise ValueError(message)
        return file


class StepNode(BaseModel):
    """One input of a step, by graph position.

    Attributes:
        origin (Literal['raw', 'step']): ``raw``: an entry of `ReplayStepList.raw`; ``step``:
            the output of an earlier step.
        index (int): Position in that list.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    origin: Literal["raw", "step"]
    index: int = Field(ge=0)


class StepBinding(BaseModel):
    """The inputs one step parameter names.

    Attributes:
        field (str): Name of the step parameter that holds content ids.
        many (bool): True for a tuple parameter, False for a single id.
        nodes (tuple[StepNode, ...]): The inputs, in parameter order; exactly one unless many.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: str = Field(min_length=1)
    many: bool
    nodes: tuple[StepNode, ...] = Field(min_length=1)


class StepEntry(BaseModel):
    """One step: its kind, every parameter but the inputs, the inputs by position, its name.

    Attributes:
        kind (str): Registered step kind.
        parameters (dict[str, JsonValue]): Every parameter with its default, without the
            fields that hold content ids.
        inputs (tuple[StepBinding, ...]): The content-id fields, by graph position.
        name (StepName | SkipJsonSchema[None]): The step's name; None
            leaves it to `effective_names`. Outside `plan_hash`, inside the list's content id.
            Absent is the one stored form of None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1)
    parameters: dict[str, JsonValue]
    inputs: tuple[StepBinding, ...]
    name: StepName | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _absent_not_null(self) -> Self:
        """Refuse a name given as an explicit None: absent is the one form of no name.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: If ``name`` was set to None.
        """
        if "name" in self.model_fields_set and self.name is None:
            message = "name is stored as null; absent is the one stored form of no name"
            raise ValueError(message)
        return self


def _check_field_names(number: int, step: StepEntry) -> None:
    """Require each input field once and none that is also a key of the step's parameters.

    A replay writes the bound ids over the parameters, so a clash would be overwritten silently.

    Raises:
        ValueError: If a field is bound twice or is also a parameter.
    """
    fields = [binding.field for binding in step.inputs]
    if len(set(fields)) != len(fields):
        message = f"step {number} binds an input field twice"
        raise ValueError(message)
    for field in fields:
        if field in step.parameters:
            message = f"step {number}: the input field '{field}' is also a parameter"
            raise ValueError(message)


class FitEntry(BaseModel):
    """One fit request: the signal it fits by graph position and the request as opaque JSON.

    Attributes:
        input (StepNode): The signal that is fitted: the output of a step, or a raw entry.
        request (JsonValue): The fit request without its data (model and settings), as the fit
            unit writes it; this unit stores it and never reads into it, and the fit unit's
            validator decides whether it is valid.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: StepNode
    request: JsonValue


def _raw_read_by_fits(fits: tuple[FitEntry, ...], n_raw: int, n_steps: int) -> set[int]:
    """Check the input position of every fit and collect the raw entries the fits read.

    Returns:
        set[int]: The indices of the raw entries some fit reads.

    Raises:
        ValueError: If a fit reads a raw entry or a step that does not exist.
    """
    read: set[int] = set()
    for number, fit in enumerate(fits):
        node = fit.input
        if node.origin == "raw":
            read.add(node.index)
        limit = n_raw if node.origin == "raw" else n_steps
        if node.index >= limit:
            what = "raw entry" if node.origin == "raw" else "step"
            message = f"fit {number} reads {what} {node.index}, which does not exist"
            raise ValueError(message)
    return read


def _float_if_large(item: JsonValue) -> JsonValue:
    """Return the float of an integer outside plus or minus (2^53 - 1), anything else unchanged.

    Returns:
        JsonValue: The item.
    """
    if isinstance(item, int) and not isinstance(item, bool) and abs(item) > _SAFE_INTEGER:
        return float(item)
    return item


def _large_ints_to_floats(body: dict[str, JsonValue]) -> None:
    """Replace, in place, every integer outside plus or minus (2^53 - 1) by the float it was.

    Pydantic reads a float without a fraction, such as ``1e16``, as an integer, and canonical
    JSON cannot write such an integer. A literal of that size can only have come from a float
    (canonical JSON writes a float from 2^53 up to 1e21 without an exponent), so the float is
    exact. Walks without recursion.

    Args:
        body (dict[str, JsonValue]): The body, changed in place.
    """
    pending: list[list[JsonValue] | dict[str, JsonValue]] = [body]
    while pending:
        container = pending.pop()
        if isinstance(container, list):
            for number, item in enumerate(container):
                container[number] = _float_if_large(item)
                if isinstance(item, list | dict):
                    pending.append(item)
        else:
            for key, item in container.items():
                container[key] = _float_if_large(item)
                if isinstance(item, list | dict):
                    pending.append(item)


class ExpectedAnswer(BaseModel):
    """What a replay of the step list must give, frozen with the list.

    The digests are values digests (`spectrafit.project.replay_artefact.values_digest`): they
    cover the numbers of a document and leave out its lineage, so they hold through a MODEL bump
    of a document type. Of the last step's output the stripped body is kept as well, so
    that a replay on another platform class can compare its numbers within a tolerance and name
    the first value that fails.

    Attributes:
        digest_format (str): The tag of the digest definition that wrote the digests.
        platform_class (str): The platform class the answer was made on.
        roots (tuple[ExpectedDigest, ...]): The values digest of each raw entry's signal, in raw
            order; at least one. Digests only: no value of a raw file is stored.
        steps (tuple[ExpectedDigest, ...]): The values digest of each step's output, in step
            order, one per step of the list; the last equals the digest of ``final_doc_type``
            and ``final_body``, which the loader checks.
        final_doc_type (str): The ``doc_type`` of the last step's output.
        final_body (dict[str, JsonValue]): The body of the last step's output without its
            ``parents`` and ``operation``, as canonical JSON would read it back.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    digest_format: str = Field(min_length=1)
    platform_class: str = Field(min_length=1)
    roots: tuple[ExpectedDigest, ...] = Field(min_length=1)
    steps: tuple[ExpectedDigest, ...] = Field(min_length=1)
    final_doc_type: str = Field(min_length=1)
    final_body: dict[str, JsonValue]

    @field_validator("final_body", mode="after")
    @classmethod
    def _floats_stay_floats(cls, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Read a number of 2^53 or more as the float it was written from.

        Args:
            body (dict[str, JsonValue]): The validated body, changed in place.

        Returns:
            dict[str, JsonValue]: The body with such integers as floats.
        """
        _large_ints_to_floats(body)
        return body

    @model_validator(mode="after")
    def _digests_have_the_length_of_their_format(self) -> Self:
        """Require exactly 64 hex digits in every digest of the current format.

        A digest of another format keeps the loose bound of `ExpectedDigest`, so a replay can
        report the change of format instead of refusing the file.

        Returns:
            Self: The unchanged answer.

        Raises:
            ValueError: If the format is the current one and a digest is not 64 digits.
        """
        if self.digest_format != VALUES_DIGEST_FORMAT:
            return self
        for name, digests in (("roots", self.roots), ("steps", self.steps)):
            if any(len(digest) != _DIGEST_LENGTH for digest in digests):
                message = f"{name}: a digest of {VALUES_DIGEST_FORMAT} has exactly 64 hex digits"
                raise ValueError(message)
        return self


class ReplayStepList(Document):
    """The preparation steps and fit requests of a frozen data set, replayable from its raw files.

    Attributes:
        epoch (int): `NUMERICS_EPOCH` when the list was written, the core epoch of the expected
            answer: a replay never raises on it, its verdict reports a change (`epoch_differs`).
        raw (tuple[RawEntry, ...]): The raw files and readers, in first-use order; at least one.
        steps (tuple[StepEntry, ...]): The steps in run order; at least one.
        fits (tuple[FitEntry, ...]): The fit requests, recorded and validated but not executed
            by a replay; none by default, and then the stored body has no ``fits`` key.
        expected (ExpectedAnswer | SkipJsonSchema[None]): The answer a replay is compared with;
            None only in a list of an older schema version, which no replay accepts.
            Absent is the one stored form of None.
    """

    DOC_TYPE: ClassVar[str] = "replay_step_list"
    SCHEMA_VERSION: ClassVar[SchemaVer] = _V1_0_4
    MIGRATABLE: ClassVar[bool] = False

    epoch: int = Field(ge=1)
    raw: tuple[RawEntry, ...] = Field(min_length=1)
    steps: tuple[StepEntry, ...] = Field(min_length=1)
    fits: tuple[FitEntry, ...] = ()
    expected: ExpectedAnswer | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _positions_exist_and_raw_is_read(self) -> Self:
        """Require earlier positions only, and every raw entry read by a step or a fit.

        Returns:
            Self: The unchanged list.

        Raises:
            ValueError: If a step reads its own or a later step, a raw entry that does not
                exist, a single-input binding with other than one node, a field twice, a field
                that is also a key of the step's parameters, if a fit reads a step or raw entry
                that does not exist, or if a raw entry is read by no step and no fit.
        """
        read: set[int] = set()
        for number, step in enumerate(self.steps):
            _check_field_names(number, step)
            for binding in step.inputs:
                if not binding.many and len(binding.nodes) != 1:
                    message = f"step {number}: {binding.field} names exactly one input"
                    raise ValueError(message)
                for node in binding.nodes:
                    if node.origin == "raw":
                        read.add(node.index)
                    limit = len(self.raw) if node.origin == "raw" else number
                    if node.index >= limit:
                        what = "raw entry" if node.origin == "raw" else "step"
                        message = (
                            f"step {number} reads {what} {node.index}, "
                            f"which does not exist before it"
                        )
                        raise ValueError(message)
        read |= _raw_read_by_fits(self.fits, len(self.raw), len(self.steps))
        unread = [index for index in range(len(self.raw)) if index not in read]
        if unread:
            message = f"raw entries {unread} are never read by a step or a fit"
            raise ValueError(message)
        _check_expected(self)
        _check_names(self.steps)
        _check_unique_nodes(self.raw, self.steps)
        return self


def _check_expected(step_list: ReplayStepList) -> None:
    """Require an expected answer to be stored only as present and to match the list in size.

    Raises:
        ValueError: If ``expected`` was set to None, or its roots differ in number from the raw
            entries, or its steps from the steps.
    """
    if "expected" in step_list.model_fields_set and step_list.expected is None:
        message = "expected is stored as null; absent is the one stored form of no answer"
        raise ValueError(message)
    expected = step_list.expected
    if expected is None:
        return
    if len(expected.roots) != len(step_list.raw):
        message = (
            f"expected holds {len(expected.roots)} roots "
            f"but the list has {len(step_list.raw)} raw entries"
        )
        raise ValueError(message)
    if len(expected.steps) != len(step_list.steps):
        message = (
            f"expected holds {len(expected.steps)} steps "
            f"but the list has {len(step_list.steps)} steps"
        )
        raise ValueError(message)


def _derived_names(steps: tuple[StepEntry, ...]) -> tuple[str, ...]:
    """Name each step by kind, or by ``kind_k`` where the kind repeats, ignoring stored names.

    Returns:
        tuple[str, ...]: One derived name per step, in step order.
    """
    counts = Counter(step.kind for step in steps)
    seen: Counter[str] = Counter()
    derived: list[str] = []
    for step in steps:
        seen[step.kind] += 1
        derived.append(step.kind if counts[step.kind] == 1 else f"{step.kind}_{seen[step.kind]}")
    return tuple(derived)


def _names_of(steps: tuple[StepEntry, ...]) -> tuple[str, ...]:
    """Return the stored name of each step, or its derived name where none is stored.

    Returns:
        tuple[str, ...]: One effective name per step, in step order.
    """
    derived = _derived_names(steps)
    return tuple(
        step.name if step.name is not None else name
        for step, name in zip(steps, derived, strict=True)
    )


def _check_names(steps: tuple[StepEntry, ...]) -> None:
    """Require unique effective names and no stored name that only repeats a unique kind.

    Raises:
        ValueError: If two steps have the same effective name, or a step whose kind occurs once
            stores its kind as its name.
    """
    counts = Counter(step.kind for step in steps)
    for number, step in enumerate(steps):
        if step.name is not None and step.name == step.kind and counts[step.kind] == 1:
            message = f"step {number} stores its kind {step.kind!r} as its name; leave it out"
            raise ValueError(message)
    first: dict[str, int] = {}
    for number, name in enumerate(_names_of(steps)):
        if name in first:
            message = f"steps {first[name]} and {number} have the same name {name!r}"
            raise ValueError(message)
        first[name] = number


def effective_names(step_list: ReplayStepList) -> tuple[str, ...]:
    """Name every step of a list: stored name, else kind, else ``kind_k``.

    Args:
        step_list (ReplayStepList): The list.

    Returns:
        tuple[str, ...]: One unique name per step, in step order.
    """
    return _names_of(step_list.steps)


def unnamed_repeats(steps: tuple[StepEntry, ...]) -> tuple[int, ...]:
    """List the steps a 1-0-3 writer must name: no stored name and a kind that repeats.

    Args:
        steps (tuple[StepEntry, ...]): The steps.

    Returns:
        tuple[int, ...]: Their positions, in step order.
    """
    counts = Counter(step.kind for step in steps)
    return tuple(
        number for number, step in enumerate(steps) if step.name is None and counts[step.kind] > 1
    )


def require_stored_names(step_list: ReplayStepList) -> None:
    """Refuse a list of 1-0-3 or newer that leaves a step of a repeated kind unnamed.

    Args:
        step_list (ReplayStepList): The list as written or read.

    Raises:
        ValueError: If a step of a repeated kind has no stored name; the message names them.
    """
    missing = unnamed_repeats(step_list.steps)
    if missing:
        message = (
            f"steps {list(missing)} repeat a kind and store no name; "
            f"from {NAMES_REQUIRED_FROM} every such step is named"
        )
        raise ValueError(message)


def materialise_names(
    steps: tuple[StepEntry, ...], reserved: frozenset[str] = frozenset()
) -> tuple[StepEntry, ...]:
    """Store a name for every step of a repeated kind that has none: the first free ``kind_k``.

    The first writer of a list derives ``kind_k`` once and stores it, so no later edit can
    move a name to another step. ``k`` counts up from 1 by occurrence and
    skips a name another step holds or ``reserved`` names, so a new step of a repeated kind
    never takes a ``kind_k`` the committed list gave another node. A step of a kind that occurs
    once is named by its kind, which the committed list may hold for another node (a known limit);
    without stored or reserved names ``k`` is the occurrence number, as `effective_names` derives it
    for an old list.

    Args:
        steps (tuple[StepEntry, ...]): The steps.
        reserved (frozenset[str]): Names no new name may take, such as the committed list's.

    Returns:
        tuple[StepEntry, ...]: The same steps, each of a repeated kind with a stored name.
    """
    counts = Counter(step.kind for step in steps)
    taken = set(reserved)
    taken.update(step.name for step in steps if step.name is not None)
    taken.update(step.kind for step in steps if step.name is None and counts[step.kind] == 1)
    last: Counter[str] = Counter()
    named: list[StepEntry] = []
    for step in steps:
        if step.name is not None or counts[step.kind] == 1:
            named.append(step)
            continue
        number = last[step.kind] + 1
        while f"{step.kind}_{number}" in taken:
            number += 1
        last[step.kind] = number
        name = f"{step.kind}_{number}"
        taken.add(name)
        named.append(_named(step, name))
    return tuple(named)


def _named(step: StepEntry, name: str | None) -> StepEntry:
    """Rebuild a step with a name, or without one for None, through validation.

    Returns:
        StepEntry: The step with the name.
    """
    if name is None:
        return StepEntry(kind=step.kind, parameters=step.parameters, inputs=step.inputs)
    return StepEntry(kind=step.kind, parameters=step.parameters, inputs=step.inputs, name=name)


def canonical_names(steps: tuple[StepEntry, ...]) -> tuple[StepEntry, ...]:
    """Drop a stored name that only repeats the kind of a step whose kind occurs once.

    Args:
        steps (tuple[StepEntry, ...]): The steps.

    Returns:
        tuple[StepEntry, ...]: The steps in the one stored form of their names.
    """
    counts = Counter(step.kind for step in steps)
    return tuple(
        _named(step, None)
        if step.name is not None and step.name == step.kind and counts[step.kind] == 1
        else step
        for step in steps
    )


type _Encode = Callable[[JsonValue], bytes]
"""Turns a JSON value into the bytes a node digest hashes."""


def _lenient_json(value: JsonValue) -> bytes:
    """Encode a JSON value for a structural comparison only, never for a stored digest.

    The canonical form where one exists, so two numbers that write alike (``1`` and ``1.0``)
    compare equal exactly as their node digests do. A value no canonical form holds (a
    non-finite float, an integer beyond plus or minus (2^53 - 1), a lone surrogate, too deep a
    nest) equals no other value: its refusal is left to the writer, which names it.

    Returns:
        bytes: The canonical JSON, or a key no other call returns if there is none.
    """
    try:
        return canonical_json(value)
    except SchemaError:
        return f"unwritable:{next(_UNWRITABLE)}".encode()


def _digest(domain: bytes, value: JsonValue, encode: _Encode = canonical_json) -> str:
    """Hash a JSON value under a domain tag.

    Returns:
        str: 64 lowercase hex digits.
    """
    return hashlib.sha256(domain + encode(value)).hexdigest()


def _raw_value(entry: RawEntry) -> dict[str, JsonValue]:
    """What a raw entry reads: file hash, source path, reader, options, signal; not ``file``.

    The conditions added after the reader enter only when there are some, so the digest of an
    entry without them does not depend on them.

    Returns:
        dict[str, JsonValue]: The preimage value; ``sha256`` is null in a list older than 1-0-2.
    """
    value: dict[str, JsonValue] = {
        "sha256": entry.sha256,
        "source_path": entry.source_path,
        "reader": entry.reader,
        "options": entry.options,
        "signal": entry.signal,
    }
    if entry.conditions:
        value["conditions"] = [condition.model_dump(mode="json") for condition in entry.conditions]
    return value


def _unhashed_value(entry: RawEntry) -> dict[str, JsonValue]:
    """What a raw entry reads where no file hash says which bytes: ``file`` names them.

    Returns:
        dict[str, JsonValue]: `_raw_value`, plus ``file`` if ``sha256`` is None.
    """
    value = _raw_value(entry)
    if entry.sha256 is None:
        value["file"] = entry.file
    return value


def _node_values(
    epoch: int,
    raw: tuple[RawEntry, ...],
    steps: tuple[StepEntry, ...],
    encode: _Encode = canonical_json,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Digest every raw entry and every step by what it is, never by position or name.

    Returns:
        tuple[tuple[str, ...], tuple[str, ...]]: The raw digests and the step digests.
    """
    raw_digests = tuple(_digest(_RAW_NODE_DOMAIN, _unhashed_value(entry), encode) for entry in raw)
    made: list[str] = []
    for step in steps:
        bindings: list[JsonValue] = [
            {
                "field": binding.field,
                "many": binding.many,
                "producers": [
                    raw_digests[node.index] if node.origin == "raw" else made[node.index]
                    for node in binding.nodes
                ],
            }
            for binding in step.inputs
        ]
        value: dict[str, JsonValue] = {
            "epoch": epoch,
            "kind": step.kind,
            "parameters": step.parameters,
            "inputs": bindings,
        }
        made.append(_digest(_NODE_DOMAIN, value, encode))
    return raw_digests, tuple(made)


def _first_twin(digests: tuple[str, ...]) -> tuple[int, int] | None:
    """Find the first two equal digests.

    Returns:
        tuple[int, int] | None: Their positions, or None if all differ.
    """
    first: dict[str, int] = {}
    for number, digest in enumerate(digests):
        if digest in first:
            return first[digest], number
        first[digest] = number
    return None


def _check_unique_nodes(raw: tuple[RawEntry, ...], steps: tuple[StepEntry, ...]) -> None:
    """Refuse two raw entries that read the same signal and two steps that are the same node.

    A lineage visits each document once, so a list made from one never holds two equal nodes;
    one that does would give two steps one node digest. The check needs no
    file hash, so it holds for a list older than 1-0-2 as well; there ``file`` stands for the
    bytes, since no hash does.

    Raises:
        ValueError: If two raw entries or two steps are equal nodes; the message names them.
    """
    raw_digests, step_digests = _node_values(0, raw, steps, _lenient_json)
    twin = _first_twin(raw_digests)
    if twin is not None:
        message = f"raw entries {twin[0]} and {twin[1]} read the same signal"
        raise ValueError(message)
    twin = _first_twin(step_digests)
    if twin is not None:
        message = f"steps {twin[0]} and {twin[1]} are the same node; keep one"
        raise ValueError(message)


def _digests_of(
    epoch: int, raw: tuple[RawEntry, ...], steps: tuple[StepEntry, ...]
) -> tuple[str, ...]:
    """Compute the node digests of a list's parts; see `node_digests`.

    Returns:
        tuple[str, ...]: One digest per step, in step order.

    Raises:
        ValueError: If a raw entry has no file hash.
    """
    for number, entry in enumerate(raw):
        if entry.sha256 is None:
            message = f"raw entry {number} has no sha256; a node digest needs the file's hash"
            raise ValueError(message)
    return _node_values(epoch, raw, steps)[1]


def node_digests(step_list: ReplayStepList) -> tuple[str, ...]:
    """Compute each step's node digest from the stored list alone.

    The preimage of a step is ``spectrafit/node/v1``, a newline and the canonical JSON of the
    list's ``epoch``, the step's ``kind`` and ``parameters``, and per binding its ``field``,
    ``many`` and the digests of its producers in order. A raw producer's digest covers its
    file's SHA-256, source path, reader, options and signal index, and its conditions when it
    has some, under ``spectrafit/node/raw/v1``. No position, catalog path or name enters, so an
    insert or a rename elsewhere keeps every digest, and no raw file is read. The digests of a
    list are unique, because a list holds no two equal nodes.

    Args:
        step_list (ReplayStepList): The list.

    Returns:
        tuple[str, ...]: One digest of 64 lowercase hex digits per step, in step order.

    Raises:
        ValueError: If a raw entry has no file hash.
    """  # noqa: DOC502  # raised by _digests_of
    return _digests_of(step_list.epoch, step_list.raw, step_list.steps)


def adopt_names(
    epoch: int, raw: tuple[RawEntry, ...], steps: tuple[StepEntry, ...], committed: ReplayStepList
) -> tuple[StepEntry, ...]:
    """Give each unnamed step the effective name of the committed step of equal node digest.

    The way a name reaches a list rebuilt from a lineage: the name is read
    from the committed list, never from a session or a file, so the order in which the lineage
    was walked cannot rename a step. A step with no equal node in the committed list keeps no
    name here; `materialise_names` names it if its kind repeats.

    Args:
        epoch (int): The epoch of the list being written.
        raw (tuple[RawEntry, ...]): Its raw entries.
        steps (tuple[StepEntry, ...]): Its steps; a step that already has a name keeps it.
        committed (ReplayStepList): The committed list the names come from.

    Returns:
        tuple[StepEntry, ...]: The steps, named where the committed list has their node.

    Raises:
        ValueError: If a raw entry of either list has no file hash.
    """  # noqa: DOC502  # raised by _digests_of
    kept = dict(zip(node_digests(committed), effective_names(committed), strict=True))
    digests = _digests_of(epoch, raw, steps)
    return tuple(
        _named(step, kept[digest]) if step.name is None and digest in kept else step
        for step, digest in zip(steps, digests, strict=True)
    )


def _shifted(node: StepNode, at: int) -> StepNode:
    """Move a step position at or after ``at`` one down; leave raw and earlier positions.

    Returns:
        StepNode: The node after an insert at ``at``.
    """
    if node.origin == "step" and node.index >= at:
        return StepNode(origin="step", index=node.index + 1)
    return node


def _shifted_entry(step: StepEntry, at: int) -> StepEntry:
    """Apply `_shifted` to every input of a step.

    Returns:
        StepEntry: The step with its edges kept.
    """
    inputs = tuple(
        StepBinding(
            field=binding.field,
            many=binding.many,
            nodes=tuple(_shifted(node, at) for node in binding.nodes),
        )
        for binding in step.inputs
    )
    return step.model_copy(update={"inputs": inputs})


def insert_step(step_list: ReplayStepList, at: int, entry: StepEntry) -> ReplayStepList:
    """Insert a step at a position and keep every explicit edge.

    Each step position at or after ``at`` in a later step's bindings and in every fit moves one
    down, so every step and fit reads the same producer as before. The new step has no consumer:
    rewiring a consumer to it is an edit, not an insert. Before inserting, each old step whose
    kind will repeat stores its effective name, so no name moves to another step.

    Args:
        step_list (ReplayStepList): The list; one with an expected answer is refused.
        at (int): The new step's position, from 0 to the number of steps.
        entry (StepEntry): The new step; it reads raw entries and steps before ``at`` only, and
            names itself if its kind repeats after the insert.

    Returns:
        ReplayStepList: The list with the step inserted and the names stored.

    Raises:
        ValueError: If the list has an expected answer, ``at`` is out of range, the entry reads
            a step at or after ``at``, its kind repeats and it has no name, or the names clash.
    """
    if step_list.expected is not None:
        message = "the list has an expected answer, which an insert would invalidate; drop expected"
        raise ValueError(message)
    if not 0 <= at <= len(step_list.steps):
        message = f"insert position {at} is outside 0..{len(step_list.steps)}"
        raise ValueError(message)
    if any(node.origin == "step" and node.index >= at for b in entry.inputs for node in b.nodes):
        message = f"the new step reads a step at or after its position {at}"
        raise ValueError(message)
    kinds = Counter(step.kind for step in step_list.steps)
    if entry.name is None and kinds[entry.kind] >= 1:
        message = f"the new step's kind {entry.kind!r} repeats; give it a name"
        raise ValueError(message)
    old_names = _names_of(step_list.steps)
    repeats = {kind for kind, count in kinds.items() if count > 1} | {entry.kind}
    kept = tuple(
        _named(step, old_names[number]) if step.kind in repeats and step.name is None else step
        for number, step in enumerate(step_list.steps)
    )
    before = kept[:at]
    after = tuple(_shifted_entry(step, at) for step in kept[at:])
    fits = tuple(
        FitEntry(input=_shifted(fit.input, at), request=fit.request) for fit in step_list.fits
    )
    steps = canonical_names((*before, entry, *after))
    if fits:
        return ReplayStepList(epoch=step_list.epoch, raw=step_list.raw, steps=steps, fits=fits)
    return ReplayStepList(epoch=step_list.epoch, raw=step_list.raw, steps=steps)


def rename_step(step_list: ReplayStepList, old: str, new: StepName) -> ReplayStepList:
    """Rename one step of a list; the rename API of the one home of a name.

    Every step of a repeated kind first stores its effective name, so renaming one cannot move
    another's derived name. A rename changes the list's content id and nothing else: no node
    digest, no SpecKey, no expected answer, which is kept.

    Args:
        step_list (ReplayStepList): The list.
        old (str): The step's effective name.
        new (StepName): Its new name; checked like any stored name.

    Returns:
        ReplayStepList: The list with the step renamed.

    Raises:
        ValueError: If ``old`` names no step; a clash or an invalid name is a `ValidationError`.
    """
    names = effective_names(step_list)
    if old not in names:
        message = f"{old!r} names no step; the steps are {list(names)}"
        raise ValueError(message)
    target = names.index(old)
    stored = materialise_names(step_list.steps)
    steps = canonical_names(
        tuple(
            StepEntry(kind=step.kind, parameters=step.parameters, inputs=step.inputs, name=new)
            if number == target
            else step
            for number, step in enumerate(stored)
        )
    )
    if step_list.expected is None:
        return ReplayStepList(
            epoch=step_list.epoch, raw=step_list.raw, steps=steps, fits=step_list.fits
        )
    return ReplayStepList(
        epoch=step_list.epoch,
        raw=step_list.raw,
        steps=steps,
        fits=step_list.fits,
        expected=step_list.expected,
    )


_NESTED_DISCRIMINATORS: Final = frozenset({"method", "kind"})


class FactorAddress(BaseModel):
    """Where a ``<step>__<parameter>`` factor points in a step list.

    Attributes:
        step_name (StepName): The step's effective name.
        step_index (int): The step's position.
        path (tuple[str, ...]): Keys from the step's parameters down to the factor's value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_name: StepName
    step_index: int = Field(ge=0)
    path: tuple[str, ...] = Field(min_length=1)


def resolve_factor(step_list: ReplayStepList, factor: str) -> FactorAddress:
    """Resolve a factor ``<step>__<key>[__<key>...]`` to a step and a parameter path.

    Args:
        step_list (ReplayStepList): The list.
        factor (str): The factor; the head is an effective step name.

    Returns:
        FactorAddress: The step and the key path into its parameters.

    Raises:
        ValueError: If the factor has no ``__``, names no step, names an input field, the
            ``step`` discriminator or a nested discriminator, or a key path the step's
            parameters do not hold.
    """
    head, separator, rest = factor.partition("__")
    if not separator or not rest:
        message = f"factor {factor!r} is not <step>__<parameter>"
        raise ValueError(message)
    names = effective_names(step_list)
    if head not in names:
        message = f"factor {factor!r} names no step; the steps are {list(names)}"
        raise ValueError(message)
    index = names.index(head)
    step = step_list.steps[index]
    path = tuple(rest.split("__"))
    if path[0] in {binding.field for binding in step.inputs}:
        message = f"factor {factor!r} names the input {path[0]!r}; inputs are not factors"
        raise ValueError(message)
    if path == ("step",) or (len(path) > 1 and path[-1] in _NESTED_DISCRIMINATORS):
        message = f"factor {factor!r} names a discriminator, which is not a factor"
        raise ValueError(message)
    node: JsonValue = step.parameters
    for key in path:
        if not isinstance(node, dict) or key not in node:
            message = f"factor {factor!r}: step {head!r} has no parameter path {list(path)}"
            raise ValueError(message)
        node = node[key]
    return FactorAddress(step_name=head, step_index=index, path=path)
