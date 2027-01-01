"""Load statistics of a file, stored with its signals and computed once per session.

A reader returns signals; this module adds what a person wants to see about the file at a glance
(size, number of signals and points, axis and value range) as typed metadata items whose keys
start with ``load_``. The items carry the content hash of the file's bytes, so a statistic can
always be traced to the bytes it describes. A `ReadSession` computes the statistics of a file
once per reader and reader options and reuses them when the same bytes are loaded again by the
same parse with equal options in that session; there is no module-level cache, so two sessions
never share state.
"""

from collections.abc import Callable, Hashable

import numpy as np
from pydantic import BaseModel, ConfigDict, JsonValue, PrivateAttr, ValidationError
from pydantic_core import PydanticSerializationError, to_json

from spectrafit.project import ContentHash, Metadata, MetaItem, RawSignal
from spectrafit.reading._files import ReadError, file_hash

type Parse[O: BaseModel] = Callable[[bytes, str, O], tuple[RawSignal, ...]]
"""A reader: takes the file's bytes, its project-relative path and the options to read with."""

type CacheKey = tuple[str, Hashable, str]
"""Content hash of the bytes, the parse that read them, and the canonical JSON of the options."""

LOAD_PREFIX = "load_"
"""Prefix of every metadata key this module writes; a reader must not use it."""


class LoadStatistics(BaseModel):
    """What a file's signals look like as loaded.

    Attributes:
        file_sha256 (ContentHash): Content hash of the file's bytes, as `SourceFile.sha256`.
        n_bytes (int): Size of the file in bytes.
        n_signals (int): Number of signals the reader returned, at least one.
        n_points (int): Total number of points over all signals.
        axis_min (float): Smallest axis value over all signals.
        axis_max (float): Largest axis value over all signals.
        value_min (float): Smallest signal value over all signals.
        value_max (float): Largest signal value over all signals.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_sha256: ContentHash
    n_bytes: int
    n_signals: int
    n_points: int
    axis_min: float
    axis_max: float
    value_min: float
    value_max: float

    def as_metadata(self) -> tuple[MetaItem, ...]:
        """Return the statistics as metadata items, sorted by key.

        Returns:
            tuple[MetaItem, ...]: One item per field, keyed ``load_<field>`` with source
                ``reader_derived``.

        Raises:
            ReadError: If a statistic is too large for a metadata value (beyond 2^53 - 1).
        """
        try:
            items = tuple(
                MetaItem(key=LOAD_PREFIX + name, value=value, source="reader_derived")
                for name, value in self
            )
        except ValidationError:
            problem = "a load statistic is outside the range metadata can store"
            raise ReadError(problem, "check the file for implausibly large values") from None
        return tuple(sorted(items, key=lambda item: item.key))


def compute_statistics(raw: bytes, signals: tuple[RawSignal, ...]) -> LoadStatistics:
    """Compute the load statistics of a file from its bytes and the signals read from it.

    Args:
        raw (bytes): The file's bytes, exactly as read.
        signals (tuple[RawSignal, ...]): The signals the reader returned for them.

    Returns:
        LoadStatistics: Sizes and ranges, with the content hash of ``raw``.

    Raises:
        ReadError: If there are no signals.
    """
    if not signals:
        problem = "the reader returned no signals"
        raise ReadError(problem, "check the file and the reader options")
    return LoadStatistics(
        file_sha256=file_hash(raw),
        n_bytes=len(raw),
        n_signals=len(signals),
        n_points=sum(int(signal.values.size) for signal in signals),
        axis_min=min(float(np.min(signal.axis)) for signal in signals),
        axis_max=max(float(np.max(signal.axis)) for signal in signals),
        value_min=min(float(np.min(signal.values)) for signal in signals),
        value_max=max(float(np.max(signal.values)) for signal in signals),
    )


def _with_items(signal: RawSignal, items: tuple[MetaItem, ...]) -> RawSignal:
    """Return a signal with metadata items added, validated again.

    Args:
        signal (RawSignal): The signal as the reader built it.
        items (tuple[MetaItem, ...]): The items to add; their keys are not in the signal.

    Returns:
        RawSignal: An equal signal whose metadata also holds ``items``, keys sorted.
    """
    metadata = Metadata.of(items=signal.metadata.items + items, notes=signal.metadata.notes)
    return RawSignal(
        axis=signal.axis,
        values=signal.values,
        axis_unit=signal.axis_unit,
        value_unit=signal.value_unit,
        source=signal.source,
        conditions=signal.conditions,
        sigma=signal.sigma,
        metadata=metadata,
        static_subtraction=signal.static_subtraction,
    )


def _check_signals(raw_hash: str, signals: tuple[RawSignal, ...]) -> None:
    """Require that no reader used the ``load_`` keys and that each signal names the file.

    Args:
        raw_hash (str): The content hash of the file's bytes.
        signals (tuple[RawSignal, ...]): The signals a reader returned.

    Raises:
        ReadError: If a metadata key starts with ``load_``, or a signal's source hash is not
            the hash of the bytes that were parsed.
    """
    for signal in signals:
        if signal.source.sha256 != raw_hash:
            problem = "a signal's source hash differs from the hash of the bytes that were read"
            raise ReadError(problem, "build the signal's source from file_hash of the bytes")
        clashes = [item.key for item in signal.metadata.items if item.key.startswith(LOAD_PREFIX)]
        if clashes:
            problem = f"the reader set keys reserved for load statistics: {clashes}"
            raise ReadError(problem, f"rename keys that start with {LOAD_PREFIX!r}")


def _canonical(value: object) -> JsonValue:
    """Give a value as JSON with every field of every model, excluded fields included.

    ``model_dump_json`` leaves out fields declared with ``exclude=True``, so two options that
    differ only there would dump alike; this form walks the declared fields instead and records
    the type of every model, nested ones included.

    Args:
        value (object): Reader options or one of their field values.

    Returns:
        JsonValue: Models as ``{"type", "fields", "extra"}``, lists and tuples as lists, sets as
            ``{"set": [...]}`` sorted by the JSON text of each member, mappings as objects keyed
            by the JSON text of the canonical key (so ``1`` and ``"1"`` stay apart), everything
            else as the text of its pydantic JSON form.

    A leaf without a JSON form is a `PydanticSerializationError`, which `_cache_key` turns into a
    `ReadError`.
    """
    if isinstance(value, BaseModel):
        kind = type(value)
        fields = {name: _canonical(getattr(value, name)) for name in kind.model_fields}
        extra = {name: _canonical(item) for name, item in (value.model_extra or {}).items()}
        return {"type": [kind.__module__, kind.__qualname__], "fields": fields, "extra": extra}
    if isinstance(value, list | tuple):
        return [_canonical(item) for item in value]
    if isinstance(value, set | frozenset):
        members = sorted(to_json(_canonical(item)).decode() for item in value)
        return {"set": list(members)}
    if isinstance(value, dict):
        return {
            to_json(_canonical(name)).decode(): _canonical(item) for name, item in value.items()
        }
    return to_json(value).decode()


def _cache_key[O: BaseModel](sha256: str, options: O, parse: Parse[O]) -> CacheKey:
    """Return the key under which a session stores the statistics of one read.

    Reader options decide what a file yields (which columns are values, which lines are a
    header), so the statistics belong to the bytes, the options and the parse together. The parse
    enters as itself (a function compares by identity), so statistics stored by one parse are
    never reused by another, even with equal options: a parse that ignores the options it is given
    cannot poison the entry of the reader that honours them. The options enter as their canonical
    JSON, type and excluded fields included.

    Args:
        sha256 (str): The content hash of the file's bytes, ``"sha256:<hex>"``.
        options (O): The options the parse is called with.
        parse (Parse[O]): The parse that is called; it must be hashable, as functions are.

    Returns:
        CacheKey: The content hash, the parse and the canonical JSON of the options.

    Raises:
        ReadError: If the parse is not hashable or a value of the options has no JSON form.
    """
    try:
        hash(parse)
    except TypeError:
        name = getattr(parse, "__qualname__", type(parse).__qualname__)
        problem = f"the parse {name} is not hashable, so it cannot key a read"
        raise ReadError(problem, "pass a module-level function or a long-lived object") from None
    try:
        text = to_json(_canonical(options)).decode()
    except PydanticSerializationError:
        problem = f"the reader options {type(options).__qualname__} have a value without JSON form"
        raise ReadError(problem, "use options whose fields serialise to JSON") from None
    return sha256, parse, text


class ReadSession(BaseModel):
    """One session of reading files; it keeps the load statistics of the files it has seen.

    The cache key is the content hash of the bytes together with the parse and the reader
    options it was called with, so the same bytes read with other options or by another parse get
    statistics of their own, and the same bytes read again by the same parse with equal
    options reuse the stored ones. The session hands the options to the parse itself, so the
    options of the key are the options the file was read with.

    Attributes:
        _cache (dict[CacheKey, LoadStatistics]): Statistics by content hash, parse and reader
            options.
        _computations (int): How many times statistics were computed, that is, cache misses.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    _cache: dict[CacheKey, LoadStatistics] = PrivateAttr(default_factory=dict)
    _computations: int = PrivateAttr(default=0)

    @property
    def computations(self) -> int:
        """Return how many times this session computed statistics.

        Returns:
            int: The number of cache misses so far.
        """
        return self._computations

    def statistics[O: BaseModel](
        self, sha256: str, options: O, parse: Parse[O]
    ) -> LoadStatistics | None:
        """Return the statistics stored for a file hash read by a parse with the given options.

        Args:
            sha256 (str): The content hash, ``"sha256:<hex>"``.
            options (O): The reader options the file was loaded with.
            parse (Parse[O]): The parse the file was loaded by.

        Returns:
            LoadStatistics | None: The statistics, or None if the session has not loaded the
                file by this parse with these options.

        A parse that is not hashable or options without a JSON form are a `ReadError`, as in
        `load`.
        """
        return self._cache.get(_cache_key(sha256, options, parse))

    def load[O: BaseModel](
        self, raw: bytes, *, path: str, options: O, parse: Parse[O]
    ) -> tuple[RawSignal, ...]:
        """Parse a file with the given options and attach its load statistics to every signal.

        The session calls ``parse(raw, path, options)``, so the options of the cache key are the
        options the file is read with, and the key also holds ``parse`` itself, so a parse that
        reads with other options than it is given stores statistics no other parse reuses. The
        statistics are computed on the first load of these bytes by this parse with these
        options in this session and read from the cache on every later one. The key is built
        before ``parse`` runs; a parse that is not hashable or options with a value that has no
        JSON form are a `ReadError` and nothing is read.

        A parse should be a module-level function or a long-lived object: the key compares it
        by identity, so a lambda, closure or ``functools.partial`` made anew for each call never
        hits the cache, and each such entry stays in the session for its lifetime.

        Errors of ``parse`` propagate unchanged: a `ReadError` for a file that cannot be read,
        a `TableTooLargeError` (a sibling of `ReadError`) for a table over a byte,
        row or signal cap of its options, and a `NonRectangularGridError` for a long table that
        is not a rectangular grid; a door catches all three. A `ReadError` is also raised if
        ``parse`` returns no signals, sets a ``load_`` key, or builds a signal whose source hash
        is not the hash of ``raw``.

        Args:
            raw (bytes): The file's bytes, exactly as read.
            path (str): The project-relative path, passed on to ``parse``.
            options (O): The reader options, passed on to ``parse``; part of the cache key.
            parse (Parse[O]): The reader; part of the cache key, so it must be hashable, as
                functions are.

        Returns:
            tuple[RawSignal, ...]: The signals ``parse`` returned, each with the ``load_``
                items added to its metadata.
        """
        digest = file_hash(raw)
        key = _cache_key(digest, options, parse)
        signals = parse(raw, path, options)
        _check_signals(digest, signals)
        statistics = self._cache.get(key)
        if statistics is None:
            statistics = compute_statistics(raw, signals)
            self._cache[key] = statistics
            self._computations += 1
        items = statistics.as_metadata()
        return tuple(_with_items(signal, items) for signal in signals)
