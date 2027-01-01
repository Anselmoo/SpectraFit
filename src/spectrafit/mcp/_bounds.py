"""Bounds of an MCP tool result: a summary and pages, not a context-filling output.

A tool result that would fit no agent context (arrays, tables, data trees) is not sent. The tool
returns an `OversizeSummary` (a content id, the number of points, their minimum and maximum, and
the URI of the pages) and the full output is read from a paged resource. A page holds at most
`PAGE_POINTS` points and at most `PAGE_BYTES` bytes of JSON text, whichever comes first;
the summary keeps the inline budget of `MAX_INLINE_BYTES` as sent. This module is free of
framework imports: the adapter sends what `bound` returns.

A *point* is a scalar that sits below a list, at any depth, a piece of a long text, or a scalar
the head has no room for. Every other scalar (a name, a unit, a count) is a *head* value and
travels with page 0; the head holds at most `MAX_HEAD` values in at most `HEAD_BYTES` bytes and
no text longer than `MAX_TEXT_CHARS` characters. A longer text is cut into pieces of
`MAX_TEXT_CHARS` characters, listed as a slice with ``text`` set; the client joins them. Every
slice names its place by an RFC 6901 pointer and, letter by letter, whether each part of it is an
object key or a list position (``kinds``), so a digit key is never taken for a position.

No unit of a page is unbounded: a value has at most `MAX_TEXT_CHARS` characters and a pointer at
most `MAX_POINTER_CHARS`. An output with a longer pointer (a long key, or many medium keys deep)
is paged as its JSON text instead: one text slice at the root pointer ``""``, which the client
joins and parses. The points, in document order, are packed into pages greedily, each page
filled until the next value would pass either limit; each page lists the stretches of arrays it
holds with their position, so the pages put together give the output back (`ResultPage`), but
for an empty object, which holds no point and is not written.

The pages of the last `CACHE_SIZE` oversize outputs are kept in memory by the server that made
them (`ResultCache`). A view never writes, so no page is written to the project; an
evicted id is asked for again by calling the tool again.
"""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Sequence
from typing import Final, TypeIs

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, JsonValue
from pydantic_core import to_json

from spectrafit.errors import SpectraFitError, shorten

MAX_INLINE_BYTES: Final = 65_536
"""Most bytes of JSON one tool result carries inline."""

PAGE_POINTS: Final = 10_000
"""Most points of one page of a stored result."""

PAGE_BYTES: Final = 65_536
"""Most bytes of the JSON text of one page, as UTF-8."""

MAX_IMAGE_BYTES: Final = 1_048_576
"""Most bytes of the base64 text of one image block, 1 MiB."""

CACHE_SIZE: Final = 4
"""How many oversize outputs a server keeps for paging; the oldest read goes first."""

MAX_HEAD: Final = 256
"""Most scalars the head of page 0 holds; later ones become lone points."""

HEAD_BYTES: Final = 16_384
"""Most bytes of the head's JSON; a scalar that would pass it becomes a lone point."""

MAX_TEXT_CHARS: Final = 256
"""Longest text kept whole; a longer one is cut into pieces of this many characters."""

MAX_POINTER_CHARS: Final = 256
"""Longest pointer a page names; an output with a longer one is paged as its JSON text."""

MAX_LISTED_ARRAYS: Final = 8
"""Most arrays an `OversizeSummary` lists, the largest first."""

MAX_LISTED_WARNINGS: Final = 20
"""Most warnings an `OversizeSummary` repeats, in the order of the output."""

MAX_WARNING_CHARS: Final = 600
"""Longest text of a repeated warning; a longer one is cut, and the pages hold it whole."""

ID_LENGTH: Final = len("sha256:") + 64
"""Length of a result id."""

_MAX_DIGITS: Final = 20
"""Digits of the largest page number or index a page may name; bounds the first packing."""

type Scalar = int | float | str | bool | None
"""A JSON leaf."""

type Number = int | float
"""A JSON number; an integer stays exact, however large."""

type Path = tuple[str | int, ...]
"""The keys and indices that lead from the root of an output to a node."""


class ResultNotFoundError(SpectraFitError, LookupError):
    """A result id or page names nothing this server holds."""


class ArrayInfo(BaseModel):
    """One array of an oversize output.

    Attributes:
        path (str): Where the array sits, as an RFC 6901 JSON pointer into the output.
        n_points (int): Its length.
        min (Number | None): Its smallest number; None when it holds no number.
        max (Number | None): Its largest number; None when it holds no number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    n_points: int
    min: Number | None
    max: Number | None


class SummaryWarning(BaseModel):
    """One warning of an oversize output, repeated so that no client misses it.

    Attributes:
        kind (str): Its kind, cut as the text is.
        message (str): Its text, cut after `MAX_WARNING_CHARS` characters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    message: str


class OversizeSummary(BaseModel):
    """What a tool returns instead of an output that does not fit inline.

    ``n_points``, ``min`` and ``max`` count every point of the output, the axis and the values
    of a signal alike; ``arrays`` gives them per array, the largest first, so a client finds the
    values of one array without reading a page. They are counted on the output, also when its
    pages hold its JSON text (a key path longer than `MAX_POINTER_CHARS`); then no scalar is a
    head value. ``arrays`` lists fewer than `MAX_LISTED_ARRAYS` where the summary as sent would
    pass `MAX_INLINE_BYTES`, and leaves out arrays whose pointer is longer than that limit.

    Attributes:
        content_id (str): The id of the output, ``sha256:`` and the SHA-256 of its JSON; the
            same output has the same id on every server.
        n_points (int): Points of the whole output.
        min (Number | None): Smallest number among them; None when there is none.
        max (Number | None): Largest number among them; None when there is none.
        size_bytes (int): Bytes of the output's JSON as the message would carry it, not sent.
        page_size (int): Most points of a page; a page ends earlier when the next value would
            pass `PAGE_BYTES` bytes of JSON text.
        n_pages (int): Pages, at least one.
        uri (str): The resource of the pages; replace ``{page}`` by ``0`` to ``n_pages - 1``.
        arrays (tuple[ArrayInfo, ...]): The largest arrays, at most `MAX_LISTED_ARRAYS`.
        omitted_arrays (int): Arrays with points that ``arrays`` leaves out.
        warnings (tuple[SummaryWarning, ...]): The warnings of the output, wherever a
            ``warnings`` list holds them, each once and at most `MAX_LISTED_WARNINGS`.
        omitted_warnings (int): Warnings that ``warnings`` leaves out.
        note (str): What happened and what to do next.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: str
    n_points: int
    min: Number | None
    max: Number | None
    size_bytes: int
    page_size: int
    n_pages: int
    uri: str
    arrays: tuple[ArrayInfo, ...]
    omitted_arrays: int
    warnings: tuple[SummaryWarning, ...] = ()
    omitted_warnings: int = 0
    note: str


class Slice(BaseModel):
    """A stretch of one array, or one lone point, on a page.

    Attributes:
        path (str): RFC 6901 JSON pointer to the array, or to the point when ``array`` is False;
            ``""``, the root, for the pieces of the whole output's JSON text.
        kinds (str): One letter per part of ``path``: ``k`` for an object key, ``i`` for a list
            position.
        start (int): Index of the first value in its array; 0 for a lone point.
        values (tuple[Scalar, ...]): The values.
        array (bool): True when ``path`` names a list or a cut text; False when it names one
            scalar that sits below a list, as in the rows of a table, or that the head had no
            room for.
        text (bool): True when ``values`` are the pieces of one text, to be joined in order; at
            the root, the text is the output's JSON.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    kinds: str
    start: int
    values: tuple[Scalar, ...]
    array: bool
    text: bool = False


class ResultPage(BaseModel):
    """One page of a stored oversize output.

    Attributes:
        content_id (str): The id of the output.
        page (int): This page, counted from 0.
        n_pages (int): Pages of the output.
        page_size (int): Most points of a page.
        head (dict[str, Scalar]): The scalars that sit below no list, by JSON pointer, every part
            of which is an object key; on page 0 only, empty on every other page.
        slices (tuple[Slice, ...]): The arrays and points of this page, in document order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: str
    page: int
    n_pages: int
    page_size: int
    head: dict[str, Scalar]
    slices: tuple[Slice, ...]


class Chunk(BaseModel):
    """A run of points that share one place in the output.

    Attributes:
        path (str): JSON pointer to the array or the lone point.
        kinds (str): One letter per part of ``path``, ``k`` for a key and ``i`` for a position.
        values (list[Scalar]): The array, or the one value of a lone point.
        array (bool): Whether ``path`` names a list or a cut text.
        start (int): Points before this chunk in the whole output.
        text (bool): Whether the values are the pieces of one text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    kinds: str
    values: list[Scalar]
    array: bool
    start: int
    text: bool = False


type Cursor = tuple[int, int]
"""A place in the chunks of an output: the chunk and the index of a value in it."""


class PagedResult(BaseModel):
    """An oversize output cut for paging.

    Attributes:
        content_id (str): The id of the output.
        head (dict[str, Scalar]): The scalars below no list, by JSON pointer.
        chunks (tuple[Chunk, ...]): The points, in document order.
        n_points (int): Points of the whole output.
        cuts (tuple[Cursor, ...]): Where each page starts, the first at ``(0, 0)``; a page ends
            where the next one starts, the last at the end of the chunks.
        whole_text (bool): Whether the chunks are the pieces of the output's JSON text, because
            a pointer was longer than `MAX_POINTER_CHARS`.
        measured (tuple[Chunk, ...]): The points of the output as the walk found them, which the
            summary counts; the same as ``chunks`` unless ``whole_text``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: str
    head: dict[str, Scalar]
    chunks: tuple[Chunk, ...]
    n_points: int
    cuts: tuple[Cursor, ...] = ((0, 0),)
    whole_text: bool = False
    measured: tuple[Chunk, ...] = ()

    @property
    def n_pages(self) -> int:
        """Pages of the output, at least one."""
        return len(self.cuts)


class ResultCache:
    """The last `CACHE_SIZE` paged outputs of one server, the least recently read dropped first.

    Attributes:
        size (int): How many outputs it keeps.
    """

    def __init__(self, size: int = CACHE_SIZE) -> None:
        """Make an empty cache.

        Args:
            size (int): How many outputs to keep, at least one.
        """
        self.size: int = max(1, size)
        self._held: OrderedDict[str, PagedResult] = OrderedDict()

    def put(self, result: PagedResult) -> None:
        """Keep an output, dropping the least recently used one beyond `size`.

        Args:
            result (PagedResult): The output.
        """
        self._held[result.content_id] = result
        self._held.move_to_end(result.content_id)
        while len(self._held) > self.size:
            self._held.popitem(last=False)

    def get(self, content_id: str) -> PagedResult | None:
        """Look an output up and mark it as used.

        Args:
            content_id (str): The id.

        Returns:
            PagedResult | None: The output, or None when this server does not hold it.
        """
        found = self._held.get(content_id)
        if found is not None:
            self._held.move_to_end(content_id)
        return found


def _pointer(path: Path) -> str:
    """Write a path as an RFC 6901 JSON pointer.

    Args:
        path (Path): Keys and indices from the root.

    Returns:
        str: ``""`` for the root, else ``/`` before each part, ``~`` as ``~0`` and ``/`` as ``~1``.
    """
    return "".join(f"/{str(part).replace('~', '~0').replace('/', '~1')}" for part in path)


def _kinds(path: Path) -> str:
    """Name each part of a path: ``i`` for a list position, ``k`` for an object key.

    Args:
        path (Path): Keys and indices from the root.

    Returns:
        str: One letter per part.
    """
    return "".join("i" if isinstance(part, int) else "k" for part in path)


class _Run(BaseModel):
    """A place in the output and what sits there, as the walk finds it.

    Attributes:
        path (Path): Where it sits.
        values (list[Scalar]): The values below it.
        array (bool): Whether it names a list or a cut text.
        text (bool): Whether the values are the pieces of one text.
        loose (bool): Whether it is one scalar below no list, which the head may take.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    values: list[Scalar]
    array: bool
    text: bool = False
    loose: bool = False


def _is_scalar(node: JsonValue) -> TypeIs[Scalar]:
    return node is None or isinstance(node, int | float | str)


def _is_long(node: JsonValue) -> bool:
    return isinstance(node, str) and len(node) > MAX_TEXT_CHARS


def _pieces(text: str) -> list[Scalar]:
    return [text[i : i + MAX_TEXT_CHARS] for i in range(0, len(text), MAX_TEXT_CHARS)]


def _walk(node: JsonValue, path: Path, *, below_list: bool, runs: list[_Run]) -> None:
    """Collect the runs of a JSON tree, depth first, in document order.

    A list that holds no list, object or long text is one array run; a long text is a run of
    pieces; a scalar below a list but inside an object or a list of lists is a lone point; a
    scalar below no list is loose, and `_settle` decides whether the head takes it.

    Args:
        node (JsonValue): A JSON node.
        path (Path): Where it sits.
        below_list (bool): Whether a list is among its ancestors.
        runs (list[_Run]): The runs in document order, filled in place.
    """
    if isinstance(node, dict):
        for key, child in node.items():
            _walk(child, (*path, key), below_list=below_list, runs=runs)
    elif isinstance(node, list):
        scalars = [item for item in node if _is_scalar(item)]
        if len(scalars) == len(node) and not any(_is_long(item) for item in scalars):
            runs.append(_Run.model_construct(path=path, values=scalars, array=True))
            return
        for index, child in enumerate(node):
            _walk(child, (*path, index), below_list=True, runs=runs)
    elif isinstance(node, str) and len(node) > MAX_TEXT_CHARS:
        runs.append(_Run.model_construct(path=path, values=_pieces(node), array=True, text=True))
    elif _is_scalar(node):
        runs.append(
            _Run.model_construct(path=path, values=[node], array=False, loose=not below_list)
        )


def _json_bytes(value: JsonValue) -> int:
    """Count the UTF-8 bytes of a value as a page's JSON writes it (pydantic, NaN as null).

    Args:
        value (JsonValue): A value.

    Returns:
        int: Its bytes.
    """
    return len(to_json(value, inf_nan_mode="null"))


def _settle(runs: list[_Run]) -> tuple[dict[str, Scalar], list[_Run]]:
    """Give the loose scalars to the head while it has room, the rest stay lone points.

    The head takes a loose scalar while it holds fewer than `MAX_HEAD` values and its JSON stays
    within `HEAD_BYTES` bytes, in document order; a scalar that does not fit becomes a lone point,
    and a later, smaller one may still fit.

    Args:
        runs (list[_Run]): The runs of the walk.

    Returns:
        tuple[dict[str, Scalar], list[_Run]]: The head by pointer and the runs that are points.
    """
    head: dict[str, Scalar] = {}
    used = len(b"{}")
    points: list[_Run] = []
    for run in runs:
        if run.loose and len(head) < MAX_HEAD:
            pointer = _pointer(run.path)
            entry = _json_bytes(pointer) + 1 + _json_bytes(run.values[0]) + (1 if head else 0)
            if used + entry <= HEAD_BYTES:
                head[pointer] = run.values[0]
                used += entry
                continue
        points.append(run)
    return head, points


def content_id_of(text: str) -> str:
    """Give the id of an output: ``sha256:`` and the SHA-256 of its JSON text.

    Args:
        text (str): The output's JSON, as the model dumps it.

    Returns:
        str: The id.
    """
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _value_bytes(values: list[Scalar]) -> NDArray[np.int64]:
    """Count the bytes of each value as a page writes it, plus one for the comma after it.

    A list without a text is written once and measured between its commas, which no number,
    boolean or null contains; a list with a text is measured value by value.

    Args:
        values (list[Scalar]): The values of a chunk.

    Returns:
        NDArray[np.int64]: One count per value.
    """
    if not values:
        return np.zeros(0, dtype=np.int64)
    if any(isinstance(value, str) for value in values):
        return np.fromiter(
            (_json_bytes(value) + 1 for value in values), dtype=np.int64, count=len(values)
        )
    written = np.frombuffer(to_json(values, inf_nan_mode="null"), dtype=np.uint8)
    ends = np.append(np.flatnonzero(written == ord(",")), written.size - 1)
    return np.diff(ends, prepend=0).astype(np.int64)


def _slice_bytes(chunk: Chunk) -> int:
    """Count the bytes of a slice of a chunk with no value and start 0.

    Args:
        chunk (Chunk): The chunk.

    Returns:
        int: The bytes of ``{"path":…,"start":0,"values":[],…}``.
    """
    empty = Slice(
        path=chunk.path, kinds=chunk.kinds, start=0, values=(), array=chunk.array, text=chunk.text
    )
    return len(empty.model_dump_json().encode())


def _digits(number: int) -> int:
    return len(str(number))


class _Packing(BaseModel):
    """The fixed sizes one packing of an output works with.

    Attributes:
        first (int): Bytes of page 0 without a slice, its head included.
        rest (int): Bytes of a later page without a slice.
        n_pages_digits (int): Digits assumed for ``n_pages``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    first: int
    rest: int
    n_pages_digits: int


def _envelope(content_id: str, head: dict[str, Scalar], n_pages_digits: int) -> int:
    """Count the bytes of a page without a slice, numbered 0, with ``n_pages`` of the digits.

    Args:
        content_id (str): The id of the output.
        head (dict[str, Scalar]): The head the page carries.
        n_pages_digits (int): Digits of ``n_pages``.

    Returns:
        int: The bytes; a later page adds the digits of its number beyond the first.
    """
    bare = ResultPage(
        content_id=content_id, page=0, n_pages=0, page_size=PAGE_POINTS, head=head, slices=()
    )
    return len(bare.model_dump_json().encode()) - 1 + n_pages_digits


def _pack(chunks: Sequence[Chunk], packing: _Packing) -> tuple[Cursor, ...]:
    """Cut the chunks into pages, each filled until the next value would pass a limit.

    A page holds at most `PAGE_POINTS` points and at most `PAGE_BYTES` bytes of JSON text; an
    empty array costs only its slice. The bytes are counted as `read_page` writes them, the
    digits of each index and page number included.

    Args:
        chunks (Sequence[Chunk]): The chunks in document order.
        packing (_Packing): The bytes of a page without slices.

    Returns:
        tuple[Cursor, ...]: Where each page starts.

    Raises:
        ValueError: One value with its slice does not fit a page without head; with the
            limits of this module only an integer of more than 60 000 digits does, which
            Python refuses to write by default.
    """
    cuts: list[Cursor] = [(0, 0)]
    used, points, slices = packing.first, 0, 0
    for index, chunk in enumerate(chunks):
        empty = _slice_bytes(chunk)
        costs = _value_bytes(chunk.values)
        offset = 0
        while True:
            base = empty - 1 + _digits(offset) + (1 if slices else 0)
            room = PAGE_BYTES - used - base
            window = np.cumsum(costs[offset : offset + PAGE_POINTS - points])
            take = int(np.count_nonzero(window <= room + 1))
            if take or (not chunk.values and room >= 0):
                used += base + (int(window[take - 1]) - 1 if take else 0)
                points += take
                slices += 1
                offset += take
                if offset >= len(chunk.values):
                    break
            elif not slices and (len(cuts) > 1 or packing.first == packing.rest):
                where = shorten(chunk.path)
                problem = f"a value at {where} does not fit one page of {PAGE_BYTES} bytes"
                raise ValueError(problem)
            cuts.append((index, offset))
            used, points, slices = packing.rest + _digits(len(cuts) - 1) - 1, 0, 0
    return tuple(cuts)


def _chunks(runs: list[_Run]) -> list[Chunk]:
    """Turn the runs that are points into chunks, each with the points before it.

    Args:
        runs (list[_Run]): The runs, in document order.

    Returns:
        list[Chunk]: The chunks.
    """
    chunks: list[Chunk] = []
    before = 0
    for run in runs:
        chunks.append(
            Chunk.model_construct(
                path=_pointer(run.path),
                kinds=_kinds(run.path),
                values=run.values,
                array=run.array,
                start=before,
                text=run.text,
            )
        )
        before += len(run.values)
    return chunks


def _cut(
    content_id: str, head: dict[str, Scalar], chunks: list[Chunk], measured: list[Chunk]
) -> PagedResult:
    """Pack the chunks into pages, again while the page count needs more digits than assumed.

    Args:
        content_id (str): The id of the output.
        head (dict[str, Scalar]): The head of page 0.
        chunks (list[Chunk]): The chunks of the pages.
        measured (list[Chunk]): The points of the output as walked; the pages hold its JSON
            text when these are not ``chunks``.

    Returns:
        PagedResult: The output with the start of each page.
    """
    digits = 1
    while True:
        packing = _Packing(
            first=_envelope(content_id, head, digits),
            rest=_envelope(content_id, {}, digits),
            n_pages_digits=digits,
        )
        cuts = _pack(chunks, packing)
        if _digits(len(cuts)) <= digits:
            break
        digits = _digits(len(cuts))
    return PagedResult(
        content_id=content_id,
        head=head,
        chunks=tuple(chunks),
        n_points=sum(len(chunk.values) for chunk in chunks),
        cuts=cuts,
        whole_text=measured is not chunks,
        measured=tuple(measured),
    )


def split(tree: JsonValue, content_id: str) -> PagedResult:
    """Cut a JSON tree into head values and chunks of points, and those into pages.

    An output with a pointer longer than `MAX_POINTER_CHARS` characters is cut as its compact
    JSON text instead, in pieces of `MAX_TEXT_CHARS` characters at the root pointer; its points
    as walked are kept for the summary.

    Args:
        tree (JsonValue): The output as loaded JSON.
        content_id (str): Its id.

    Returns:
        PagedResult: The head, the chunks and where each page starts.
    """
    runs: list[_Run] = []
    _walk(tree, (), below_list=False, runs=runs)
    head, points = _settle(runs)
    chunks = _chunks(points)
    if any(len(chunk.path) > MAX_POINTER_CHARS for chunk in chunks) or any(
        len(pointer) > MAX_POINTER_CHARS for pointer in head
    ):
        whole = Chunk(
            path="", kinds="", values=_pieces(compact_json(tree)), array=True, start=0, text=True
        )
        return _cut(content_id, {}, [whole], _chunks(runs))
    return _cut(content_id, head, chunks, chunks)


def _numbers(values: list[Scalar]) -> list[Number]:
    return [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]


def _extent(groups: list[list[Number]]) -> tuple[Number | None, Number | None]:
    """Give the smallest and largest number of several lists.

    Args:
        groups (list[list[Number]]): Lists of numbers, some empty.

    Returns:
        tuple[Number | None, Number | None]: The minimum and the maximum; both None without
            a number.
    """
    filled = [group for group in groups if group]
    if not filled:
        return None, None
    return min(min(group) for group in filled), max(max(group) for group in filled)


def _note(result: PagedResult, *, size_bytes: int, sent_bytes: int) -> str:
    """Say what happened to an output and how to read it.

    Args:
        result (PagedResult): The output, cut.
        size_bytes (int): Bytes of its JSON.
        sent_bytes (int): Bytes of the result as it would have been sent, the JSON and its
            text copy together.

    Returns:
        str: The note; it names the bytes that were compared with the budget.
    """
    note = (
        f"The output is {size_bytes} bytes of JSON; sent with its text copy the result is "
        f"{sent_bytes} bytes, more than the {MAX_INLINE_BYTES} an inline result may carry. "
        f"Read it page by page from the resource at uri, at most {PAGE_POINTS} points and "
        f"{PAGE_BYTES} bytes a page, or call the tool again with a smaller input."
    )
    if result.whole_text:
        note += (
            f" A key path is longer than {MAX_POINTER_CHARS} characters, so the pages hold the "
            "output's JSON text in pieces: join them in order and parse the text."
        )
    return note


def summarise(
    result: PagedResult, *, size_bytes: int, uri_prefix: str, sent_bytes: int | None = None
) -> OversizeSummary:
    """Describe a paged output for the client that will not get it inline.

    Args:
        result (PagedResult): The output, cut.
        size_bytes (int): Bytes of its JSON.
        uri_prefix (str): The tool's unit prefix, the first segment of the page URI.
        sent_bytes (int | None): Bytes of the result as it would have been sent; None when only
            the JSON would have been.

    Returns:
        OversizeSummary: The summary.
    """
    numbers = [_numbers(chunk.values) for chunk in result.measured]
    low, high = _extent(numbers)
    infos = [
        ArrayInfo(
            path=chunk.path,
            n_points=len(chunk.values),
            min=_extent([group])[0],
            max=_extent([group])[1],
        )
        for chunk, group in zip(result.measured, numbers, strict=True)
        if chunk.array and chunk.values and not chunk.text and len(chunk.path) <= MAX_POINTER_CHARS
    ]
    largest = sorted(infos, key=lambda info: -info.n_points)[:MAX_LISTED_ARRAYS]
    uri = f"spectrafit://{uri_prefix}/result/{result.content_id}/{{page}}"
    sent = size_bytes if sent_bytes is None else sent_bytes
    return OversizeSummary(
        content_id=result.content_id,
        n_points=sum(len(chunk.values) for chunk in result.measured),
        min=low,
        max=high,
        size_bytes=size_bytes,
        page_size=PAGE_POINTS,
        n_pages=result.n_pages,
        uri=uri,
        arrays=tuple(largest),
        omitted_arrays=len(infos) - len(largest),
        note=_note(result, size_bytes=size_bytes, sent_bytes=sent),
    )


def page_of(result: PagedResult, page: int) -> ResultPage:
    """Take one page of a paged output.

    Page ``k`` holds the values from ``result.cuts[k]`` up to, not including, the start of page
    ``k + 1``, in document order; an empty array sits on the page it was packed into.

    Args:
        result (PagedResult): The output, cut.
        page (int): The page, from 0.

    Returns:
        ResultPage: The page.

    Raises:
        ResultNotFoundError: The page is not one of the output's.
    """
    if not 0 <= page < result.n_pages:
        problem = f"page {page} is not a page of this result, which has {result.n_pages}"
        raise ResultNotFoundError(problem, f"ask for a page from 0 to {result.n_pages - 1}")
    low = result.cuts[page]
    high = result.cuts[page + 1] if page + 1 < result.n_pages else (len(result.chunks), 0)
    slices: list[Slice] = []
    for index in range(low[0], min(high[0] + 1, len(result.chunks))):
        chunk = result.chunks[index]
        first = low[1] if index == low[0] else 0
        last = high[1] if index == high[0] else len(chunk.values)
        if first < last or (not chunk.values and (index, 0) < high):
            slices.append(
                Slice(
                    path=chunk.path,
                    kinds=chunk.kinds,
                    start=first,
                    values=tuple(chunk.values[first:last]),
                    array=chunk.array,
                    text=chunk.text,
                )
            )
    return ResultPage(
        content_id=result.content_id,
        page=page,
        n_pages=result.n_pages,
        page_size=PAGE_POINTS,
        head=result.head if page == 0 else {},
        slices=tuple(slices),
    )


def compact_json(tree: JsonValue) -> str:
    """Write a JSON tree compactly, in the order it has.

    Args:
        tree (JsonValue): Loaded JSON.

    Returns:
        str: The text, without spaces, non-ASCII characters as they are.
    """
    return json.dumps(tree, separators=(",", ":"), ensure_ascii=False)


def bound(
    tree: dict[str, JsonValue],
    texts: Sequence[str],
    *,
    cache: ResultCache,
    uri_prefix: str,
    limit: int = MAX_INLINE_BYTES,
) -> OversizeSummary | None:
    """Give the summary of an output that does not fit inline, and keep its pages.

    The result of a tool carries its output twice, as structured content and as the text blocks
    the protocol asks for next to it; the budget ``limit`` is spent on both, each counted as
    pydantic writes it into the message (a text block as a JSON string, with its quotes and
    escapes). The summary keeps the same budget as sent; it lists fewer arrays where it would
    not.

    Args:
        tree (dict[str, JsonValue]): The structured content of the result.
        texts (Sequence[str]): The text blocks of the result.
        cache (ResultCache): Where an oversize output is kept for its pages.
        uri_prefix (str): The tool's unit prefix, for the page URI.
        limit (int): The inline budget in bytes.

    Returns:
        OversizeSummary | None: None when the result fits; else the summary that replaces it.
    """
    size = len(to_json(tree))
    sent = size + sum(len(to_json(text)) for text in texts)
    if sent <= limit:
        return None
    result = split(tree, content_id_of(compact_json(tree)))
    cache.put(result)
    summary = summarise(result, size_bytes=size, uri_prefix=uri_prefix, sent_bytes=sent)
    found = _warnings_of(tree)
    shown = found[:MAX_LISTED_WARNINGS]
    return within(
        summary.model_copy(update={"warnings": shown, "omitted_warnings": len(found) - len(shown)}),
        limit,
    )


_WARNING_LISTS: Final = (
    "warnings",
    "axis_warnings",
    "path_warnings",
    "figure_warnings",
)
"""The fields of an output that hold typed warnings."""


def _warnings_of(tree: JsonValue) -> tuple[SummaryWarning, ...]:
    """Collect the typed warnings of an output, from its lists of warnings (`_WARNING_LISTS`).

    Args:
        tree (JsonValue): The output.

    Returns:
        tuple[SummaryWarning, ...]: Each kind and text once, in the order of the output; an entry
            without a kind and a message as text is no typed warning and is left out.
    """
    found: dict[tuple[str, str], None] = {}
    nodes: list[JsonValue] = [tree]
    while nodes:
        node = nodes.pop()
        if isinstance(node, list):
            nodes.extend(child for child in reversed(node) if isinstance(child, dict | list))
        elif isinstance(node, dict):
            nodes.extend(
                child for child in reversed(node.values()) if isinstance(child, dict | list)
            )
            lists = [node.get(name) for name in _WARNING_LISTS]
            for entry in (e for listed in lists if isinstance(listed, list) for e in listed):
                kind = entry.get("kind") if isinstance(entry, dict) else None
                message = entry.get("message") if isinstance(entry, dict) else None
                if isinstance(kind, str) and isinstance(message, str):
                    found.setdefault((kind, message))
    return tuple(
        SummaryWarning(kind=_shortened(kind), message=_shortened(message))
        for kind, message in found
    )


def _shortened(text: str) -> str:
    """Cut a text to `MAX_WARNING_CHARS` characters.

    Args:
        text (str): The text.

    Returns:
        str: The text, or its start and an ellipsis.
    """
    return text if len(text) <= MAX_WARNING_CHARS else text[: MAX_WARNING_CHARS - 1] + "…"


def _sent_size(summary: OversizeSummary) -> int:
    """Count the bytes a summary takes as sent: its JSON and its text copy as a JSON string.

    Args:
        summary (OversizeSummary): The summary.

    Returns:
        int: The bytes.
    """
    return len(to_json(summary.model_dump(mode="json"))) + len(to_json(summary.model_dump_json()))


def within(summary: OversizeSummary, limit: int) -> OversizeSummary:
    """List fewer arrays in a summary until it fits the inline budget as sent.

    `bound` calls it with its whole limit; the adapter calls it again with less where it sends text
    beside the summary that an inline result would not have.

    Args:
        summary (OversizeSummary): The summary.
        limit (int): The inline budget in bytes.

    Returns:
        OversizeSummary: The summary, its smallest listed arrays counted as omitted instead.
    """
    while summary.arrays and _sent_size(summary) > limit:
        summary = summary.model_copy(
            update={
                "arrays": summary.arrays[:-1],
                "omitted_arrays": summary.omitted_arrays + 1,
            }
        )
    return summary


def read_page(cache: ResultCache, content_id: str, page: str) -> str:
    """Read one page of a kept output: the body of the page resource.

    Args:
        cache (ResultCache): The server's cache.
        content_id (str): The id of the output, from the URI.
        page (str): The page number as text, from the URI.

    Returns:
        str: The `ResultPage` as JSON, at most `PAGE_BYTES` bytes.

    Raises:
        ResultNotFoundError: The id is no result id, this server does not hold it, or the page
            is no number or out of range. The text shows at most 80 characters of what was sent.
    """
    if len(content_id) != ID_LENGTH or not content_id.startswith("sha256:"):
        problem = f"{shorten(content_id)} is not a result id (sha256: and 64 hex digits)"
        raise ResultNotFoundError(problem, "use the uri a tool's summary gave")
    result = cache.get(content_id)
    if result is None:
        problem = f"this server holds no result {shorten(content_id)}"
        raise ResultNotFoundError(problem, "call the tool again, which stores its result anew")
    if not (page.isascii() and page.isdecimal()) or len(page) > len(str(result.n_pages)):
        problem = f"{shorten(page)} is not a page number of this result"
        raise ResultNotFoundError(problem, f"ask for a page from 0 to {result.n_pages - 1}")
    return page_of(result, int(page)).model_dump_json()
