"""HDF5 and NeXus files: the in-process tree walk and hyperslab cut.

These run libhdf5 on the bytes they get, so they are private: only the child process of
`open_hdf5` (deadline, memory limit; libhdf5 crashes or spins on some edited files) and tests on
synthetic files call them.

`_data_explain` walks the tree of a file and returns, as typed models, every group and dataset
with its shape, dtype, chunking, compression, attributes and a short numeric preview, and lists
the NXdata signals with their axis datasets. It reads structure only, never an array: a preview
is the first few points, taken only where that reads at most `PREVIEW_MAX_BYTES`. `_slab` cuts
one line out of an N-dimensional signal with a typed selection (`Index` fixes a dimension, one
`Span` runs along another); `_signal` makes it an L0 `RawSignal`. The resolved selection is
stored as the read-time metadata item ``hdf5_selection``, next to ``hdf5_dataset`` and
``hdf5_axis``. The stored L0 document, identified by its content hash, is the `DatasetRev`
record: the same bytes and selection, or an equivalent one (``-1`` and the last
index), give the same id.

The functions take a binary stream, never a path, and never write. A file over its byte cap is
refused before h5py opens it. Before libhdf5 decodes a chunk, the filter pipeline of the
dataset is checked: a filter other than deflate, shuffle, fletcher32, lzf, nbit and
scaleoffset is not decoded (no preview, a read is refused), and an nbit or scaleoffset filter
whose element count or size, or an lzf filter whose buffer size, disagrees with the declared
chunk is refused (`ReadError`): their decoders allocate what those parameters say. So is an
nbit or scaleoffset stage decoded before a deflate or lzf stage, as its output is not computed
here, an lzf stage decoded after a deflate or lzf stage, as its input would not be bounded by
the stored bytes, and a shuffle of item size 0. Then every chunk a read or preview touches is
passed here through every stage of its pipeline in read order, each on the real output of the
one before it (deflate inflated in bounded steps, lzf decoded, a last lzf only counted), so a
stream that decodes past its chunk's declared size at any stage is refused (`ReadError`)
instead of being decoded (libhdf5 grows its deflate buffer, h5py its lzf buffer, without a
bound); the check stops decoding at most one deflate block or one lzf run past that size. A
read whose chunks then add up to more than `max_read_bytes` is
refused (`Hdf5TooLargeError`) and, in the child process, one over its memory budget raises
`MemoryError` before the read. A library error whose message names a failed memory
allocation is a `MemoryError` too, never a damaged file; one that only mentions an allocated
size or allocation state is a damaged file. A variable-length attribute over
`max_attribute_bytes` is refused after its read (only its heap knows its size, and neither
libhdf5 nor h5py tells it before the read; the child's memory limit bounds that read).
Attribute names are listed only up to the tree-wide cap (`max_attributes`), the walk holds
at most ``max_nodes`` pending entries, and the explanation is capped at
`MAX_HDF5_EXPLAIN_BYTES`, so its size does not depend on the file. Links are
listed, not followed, in no component of a path, and a dataset whose bytes live in another file
(external storage, virtual) is not previewed and is refused on read, so no stream other than
the one given is opened. HDF4 is
refused by name. h5py is the optional ``hdf5`` extra, imported inside the functions:
without it `Hdf5ExtraMissingError`. Each cap and ceiling is a named constant below.
"""

import hashlib
import io
import re
import zlib
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from itertools import islice, product
from math import ceil, prod
from typing import TYPE_CHECKING, BinaryIO, Final, Literal, NoReturn

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import SpectraFitError
from spectrafit.project import Metadata, MetaItem, RawSignal, SourceFile
from spectrafit.reading._files import ReadError

if TYPE_CHECKING:
    import h5py

type NodeKind = Literal["group", "dataset", "soft_link", "external_link", "other"]
"""What a node of the tree is; links are listed, never followed."""

type Selector = Index | Span
"""What one dimension of a hyperslab selection does: fix it or run along it."""

MAX_HDF5_BYTES: Final = 4 * 2**30  # chosen, not measured
"""Default byte cap of a file to open: 4 GiB, checked on its size, not on reads."""

MAX_HDF5_BYTES_CEILING: Final = 16 * 2**30
"""Highest `max_bytes` an override may set."""

MAX_HDF5_NODES: Final = 2**14
"""Default cap on groups, datasets and links of a tree: 16 384."""

MAX_HDF5_NODES_CEILING: Final = 2**17
"""Highest `max_nodes` an override may set."""

MAX_HDF5_POINTS: Final = 2**21
"""Default cap on the points of one hyperslab: 2**21, as the row cap of tables."""

MAX_HDF5_POINTS_CEILING: Final = 2**24
"""Highest `max_points` an override may set."""

MAX_HDF5_READ_BYTES: Final = 256 * 2**20
"""Default cap on the bytes one hyperslab read decompresses: whole chunks touched times their size,
or the points times the item size for contiguous storage. The point cap does not bound this: 2
points of one 512 MiB gzip chunk decompress the chunk."""

MAX_HDF5_READ_BYTES_CEILING: Final = 4 * 2**30
"""Highest `max_read_bytes` an override may set."""

MAX_HDF5_ATTRIBUTE_BYTES: Final = 2**20
"""Default cap on the stored bytes of one attribute that is read: 1 MiB."""

MAX_HDF5_ATTRIBUTE_BYTES_CEILING: Final = 64 * 2**20
"""Highest `max_attribute_bytes` an override may set."""

MAX_HDF5_ATTRIBUTES: Final = 2**16  # chosen, not measured
"""Default cap on the attributes of the whole tree: 65 536."""

MAX_HDF5_ATTRIBUTES_CEILING: Final = 2**18
"""Highest `max_attributes` an override may set."""

MAX_HDF5_EXPLAIN_BYTES: Final = 8 * 2**20  # chosen, not measured
"""Cap on the JSON bytes of the nodes and signals of one explanation: a larger tree is refused
as `Hdf5TooLargeError` in the child, so its reply stays under the caller's reply cap."""

PREVIEW_POINTS: Final = 5
"""Default number of leading points shown per numeric dataset."""

PREVIEW_MAX_BYTES: Final = 64 * 1024
"""A dataset is previewed only if the chunks (contiguous: the points) that the preview touches add
up to at most this size; larger chunks would be read and decompressed whole for a few points."""

_HDF4_MAGIC: Final = b"\x0e\x03\x13\x01"

_MAX_ATTRIBUTE_ITEMS: Final = 16
_MAX_ATTRIBUTE_TEXT: Final = 1000
_HASH_BLOCK: Final = 2**20
_INFLATE_BLOCK: Final = 2**20
_SHOWN_CHARACTERS: Final = 200
_DEFLATE: Final = 1
_SHUFFLE: Final = 2
_FLETCHER32: Final = 3
_NBIT: Final = 5
_SCALEOFFSET: Final = 6
_LZF: Final = 32000
_DECODED_FILTERS: Final = frozenset({_DEFLATE, _SHUFFLE, _FLETCHER32, _NBIT, _SCALEOFFSET, _LZF})
"""The filters whose output size is checked before libhdf5 decodes a chunk; any other is not."""
_DECOMPRESSORS: Final = frozenset({_DEFLATE, _LZF})
"""The filters whose decoders grow their output buffer with the stream, so a stream decides
how much they decode."""
_BEFORE_DECOMPRESSOR: Final = frozenset({_SHUFFLE, _FLETCHER32, _DEFLATE, _LZF})
"""The filters that may be decoded before deflate or lzf: their output bytes are computed here,
so the stage after them is decoded on its real input and counted too."""
_SIZED_BY_PARAMETERS: Final = frozenset({_NBIT, _SCALEOFFSET})
"""Filters whose decoder allocates element count (value 2) times element size (value 4)."""
_LZF_BUFFER: Final = 2
"""The value of an lzf filter that h5py takes as its first output buffer size."""
_LZF_LITERAL: Final = 32
_FILTER_NAMES: Final = {
    _DEFLATE: "deflate",
    _SHUFFLE: "shuffle",
    _FLETCHER32: "fletcher32",
    _NBIT: "nbit",
    _SCALEOFFSET: "scaleoffset",
    _LZF: "lzf",
}
"""The names shown for the checked filters (the name stored in the file is not shown)."""
_SCALEOFFSET_HEADER: Final = 22
"""What scaleoffset adds to its input at most: 21 bytes of parameters and one byte of rounding
(H5Zscaleoffset.c, ``buf_offset + nbytes * minbits / (size * 8) + 1``), so the stage before it
(deflate, lzf) may give that much more than the declared chunk."""
_NUMERIC_KINDS: Final = "biuf"
_LIBRARY_ERRORS: Final = (
    OSError,
    ValueError,
    RuntimeError,
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    ArithmeticError,
)
"""What h5py raises for a damaged, truncated or unsupported file (an overflowing offset in the
file-object driver raises OverflowError, an ArithmeticError). Not MemoryError: the child process
reports that as a memory-limit breach, not as a damaged file."""

_ALLOCATION_FAILED: Final = re.compile(
    r"out of memory|memory allocation|allocating additional memory|reallocating .* failed"
    r"|(?:can't|cannot|couldn't|could not|unable to|failed to) (?:re)?allocate(?! file)"
    r"|allocation failed(?! from)"
)
"""A libhdf5 message of a failed memory allocation ("memory allocation failed for raw data
chunk", "can't allocate buffer", "allocation failed for B-tree header"). Not every message with
"allocat" in it: "chunk storage is not allocated", "invalid space allocation state" or "bad
allocation size pointer" come from a damaged file, and "can't allocate file space" or
"allocation failed from aggr/vfd" from file space, which a read never allocates."""


class Hdf5ExtraMissingError(SpectraFitError, ImportError):
    """The optional ``hdf5`` extra (h5py) is not installed, so the HDF5 reader cannot run."""


class Hdf5TooLargeError(SpectraFitError, ValueError):
    """A file, a tree or a hyperslab exceeds a cap; the message names the actual size and option.

    A sibling of `ReadError`, not a subclass, as `TableTooLargeError` is.
    """


class Hdf5Attribute(BaseModel):
    """One attribute of a node, rendered as text.

    Attributes:
        name (str): The attribute name.
        value (str): The value as text; an array longer than 16 items or a text longer than 1 000
            characters is shown as a placeholder naming its shape, dtype or length, never cut. An
            item over 4 000 bytes is a placeholder too: its stored size is checked before the read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    value: str


class Hdf5Node(BaseModel):
    """One group, dataset or link of the tree.

    Attributes:
        path (str): The absolute path in the file, ``"/"`` for the root.
        kind (NodeKind): Group, dataset, soft or external link, or another object.
        nx_class (str | None): The ``NX_class`` attribute of a group, if it has one.
        shape (tuple[int, ...] | None): The shape of a dataset.
        dtype (str | None): The dtype of a dataset as numpy names it.
        chunks (tuple[int, ...] | None): The chunk shape of a chunked dataset.
        compression (str | None): The compression filter of a dataset, if any.
        attributes (tuple[Hdf5Attribute, ...]): The attributes sorted by name.
        preview (tuple[str, ...] | None): The leading points of a numeric dataset as text, or None
            if the dataset is not numeric, empty, stored in another file or chunked too coarsely.
        target (str | None): The path a soft link points to; None for other kinds, and for an
            external link, whose file name is not shown.
        same_as (str | None): For a group or dataset reached again through another hard link,
            the path where it was first described; such a node has no attributes and no
            preview, and its children are listed once, under the first path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    kind: NodeKind
    nx_class: str | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    chunks: tuple[int, ...] | None = None
    compression: str | None = None
    attributes: tuple[Hdf5Attribute, ...] = ()
    preview: tuple[str, ...] | None = None
    target: str | None = None
    same_as: str | None = None


class NexusSignal(BaseModel):
    """An NXdata signal as the NeXus attributes ``signal`` and ``axes`` declare it.

    Attributes:
        group (str): The path of the NXdata group.
        signal (str): The path of the signal dataset.
        shape (tuple[int, ...]): The shape of the signal.
        dtype (str): The dtype of the signal.
        axes (tuple[str | None, ...]): For each dimension the path of its axis dataset, or None
            if the dimension has none (``"."``) or the named dataset is missing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str
    signal: str
    shape: tuple[int, ...]
    dtype: str
    axes: tuple[str | None, ...]


class Hdf5Explain(BaseModel):
    """What `data_explain` found.

    Attributes:
        n_bytes (int): The size of the file in bytes.
        nodes (tuple[Hdf5Node, ...]): Every node in depth-first order, names sorted; the root
            first. The path of a node places it in the tree.
        signals (tuple[NexusSignal, ...]): The NXdata signals, in tree order.
        sha256 (str | None): The content hash of the file (``"sha256:"`` and 64 hex digits),
            computed by the calling process from the bytes it handed to the child; None only
            from the private in-process walk.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_bytes: int
    nodes: tuple[Hdf5Node, ...]
    signals: tuple[NexusSignal, ...]
    sha256: str | None = None


class Index(BaseModel):
    """Fix one dimension of a signal at a point.

    Attributes:
        at (int): The index; a negative one counts from the end, as in Python.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    at: int


class Span(BaseModel):
    """Run along one dimension of a signal, as a Python slice with a positive step.

    Attributes:
        start (int | None): First index; None is the beginning.
        stop (int | None): Index after the last; None is the end.
        step (int): Distance between points, at least one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: int | None = None
    stop: int | None = None
    step: int = Field(default=1, ge=1)


class HyperslabOptions(BaseModel):
    """Which line of which dataset `read_hyperslab` reads, and its caps.

    Attributes:
        dataset (str): The absolute path of the signal dataset; links on the way are not followed.
        selection (tuple[Selector, ...]): One selector per dimension, exactly one of them a `Span`.
        max_points (int): The cap on the points read (default `MAX_HDF5_POINTS`, at most
            `MAX_HDF5_POINTS_CEILING`).
        max_bytes (int): The cap on the file size (default `MAX_HDF5_BYTES`, at most
            `MAX_HDF5_BYTES_CEILING`).
        max_read_bytes (int): The cap on the bytes the signal read and the axis read each
            decompress (default `MAX_HDF5_READ_BYTES`, at most `MAX_HDF5_READ_BYTES_CEILING`).
        axis_unit (str | None): Unit of the axis of a file that states none, e.g. ``"eV"``, or
            ``"1"`` for a dimensionless one; not empty. None leaves it to the file, and a file
            without it is then refused. It never replaces a unit the file states.
        value_unit (str | None): Unit of the values, by the same rule.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = Field(min_length=1)
    selection: tuple[Selector, ...] = Field(min_length=1, max_length=32)
    max_points: int = Field(default=MAX_HDF5_POINTS, ge=1, le=MAX_HDF5_POINTS_CEILING)
    max_bytes: int = Field(default=MAX_HDF5_BYTES, ge=1, le=MAX_HDF5_BYTES_CEILING)
    max_read_bytes: int = Field(default=MAX_HDF5_READ_BYTES, ge=1, le=MAX_HDF5_READ_BYTES_CEILING)
    axis_unit: str | None = Field(default=None, min_length=1)
    value_unit: str | None = Field(default=None, min_length=1)


class ExplainOptions(BaseModel):
    """The caps of `data_explain`.

    Attributes:
        max_nodes (int): The cap on groups, datasets and links (default `MAX_HDF5_NODES`, at
            most `MAX_HDF5_NODES_CEILING`).
        preview_points (int): Leading points per numeric dataset; 0 turns previews off.
        max_attribute_bytes (int): The cap on the stored bytes of one attribute that is read
            (default `MAX_HDF5_ATTRIBUTE_BYTES`, at most `MAX_HDF5_ATTRIBUTE_BYTES_CEILING`).
        max_attributes (int): The cap on the attributes of the whole tree (default
            `MAX_HDF5_ATTRIBUTES`, at most `MAX_HDF5_ATTRIBUTES_CEILING`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_nodes: int = Field(default=MAX_HDF5_NODES, ge=1, le=MAX_HDF5_NODES_CEILING)
    preview_points: int = Field(default=PREVIEW_POINTS, ge=0, le=PREVIEW_MAX_BYTES)
    max_attribute_bytes: int = Field(
        default=MAX_HDF5_ATTRIBUTE_BYTES, ge=1, le=MAX_HDF5_ATTRIBUTE_BYTES_CEILING
    )
    max_attributes: int = Field(default=MAX_HDF5_ATTRIBUTES, ge=0, le=MAX_HDF5_ATTRIBUTES_CEILING)


class SlabHeader(BaseModel):
    """What a hyperslab read found besides its two arrays.

    Attributes:
        points (int): The number of points of the axis and of the values.
        axis_unit (str): The unit of the axis, ``"index"`` without an axis dataset.
        value_unit (str): The unit of the values, from the file or the options.
        items (tuple[MetaItem, ...]): The read-time metadata: dataset, selection, axis path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    points: int = Field(ge=0)
    axis_unit: str = Field(min_length=1)
    value_unit: str = Field(min_length=1)
    items: tuple[MetaItem, ...]


@contextmanager
def _opened(stream: BinaryIO, max_bytes: int) -> Generator["h5py.File"]:
    """Open a stream read-only with h5py, after the size and signature checks.

    Args:
        stream (BinaryIO): A seekable binary stream.
        max_bytes (int): The cap on its size.

    Yields:
        h5py.File: The open file, closed on exit.

    Raises:
        Hdf5ExtraMissingError: If h5py is not installed.
        Hdf5TooLargeError: If the stream is longer than ``max_bytes``.
        ReadError: If the file is HDF4, not HDF5, or h5py cannot read its structure (a failed
            allocation is a `MemoryError`, see `_library_failure`).
        SpectraFitError: Any refusal raised in the body of the ``with`` block, unchanged.
    """
    try:
        import h5py  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        problem = "reading HDF5 needs h5py, which the optional hdf5 extra provides"
        raise Hdf5ExtraMissingError(problem, "pip install 'spectrafit[hdf5]'") from error
    size = stream.seek(0, io.SEEK_END)
    stream.seek(0)
    if size > max_bytes:
        problem = f"the file has {size} bytes, over the cap of {max_bytes} (option max_bytes)"
        raise Hdf5TooLargeError(problem, "cut the file or raise max_bytes")
    if stream.read(len(_HDF4_MAGIC)) == _HDF4_MAGIC:
        problem = "the file is HDF4, which is not supported"
        raise ReadError(problem, "convert it to HDF5 (for example with h4toh5) and read that")
    stream.seek(0)
    try:
        file = h5py.File(stream, "r")
    except _LIBRARY_ERRORS as error:
        _library_failure(error)
    try:
        yield file
    except SpectraFitError:
        raise
    except _LIBRARY_ERRORS as error:
        _library_failure(error)
    finally:
        file.close()


def _library_failure(error: Exception) -> NoReturn:
    """Classify an error of h5py: a failed allocation is a memory breach, the rest a damaged file.

    Args:
        error (Exception): What h5py raised.

    Raises:
        MemoryError: If the message reports a failed allocation; the child process exits on it
            with its memory exit code.
        ReadError: Otherwise: the file is not HDF5, or damaged or not supported.
    """
    if _ALLOCATION_FAILED.search(str(error).lower()):
        problem = "libhdf5 could not allocate memory"
        raise MemoryError(problem) from None
    damaged = "the file is not HDF5, or its structure is damaged or not supported"
    raise ReadError(damaged, "re-export the file from its source") from None


def _shown(text: str) -> str:
    """Quote a name from the file for a message, escaped, its length named if it is long.

    Args:
        text (str): The name.

    Returns:
        str: ``repr`` of the name, or of its first 200 characters and the full length.
    """
    if len(text) <= _SHOWN_CHARACTERS:
        return repr(text)
    return f"{text[:_SHOWN_CHARACTERS]!r}... ({len(text)} characters)"


def _text(value: object) -> str | None:
    """Decode an attribute that should be a text.

    Args:
        value (object): What h5py gave.

    Returns:
        str | None: The text, or None if it is not one.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value if isinstance(value, str) else None


def _names(value: object) -> tuple[str, ...]:
    """Read the ``axes`` attribute: an array of names, or one name with colons between them.

    Args:
        value (object): What h5py gave.

    Returns:
        tuple[str, ...]: The names in order; empty if the attribute is not names.
    """
    if isinstance(value, np.ndarray):
        parts = [_text(item) for item in value.reshape(-1).tolist()]
    else:
        text = _text(value)
        parts = [] if text is None else text.split(":")
    return tuple(part for part in parts if part is not None)


def _render(value: object) -> str:
    """Render an attribute value as text; large values become a placeholder, not a cut.

    Args:
        value (object): What h5py gave.

    Returns:
        str: The text.
    """
    text = _text(value)
    if text is not None:
        if len(text) > _MAX_ATTRIBUTE_TEXT:
            return f"<text of {len(text)} characters>"
        return text
    if isinstance(value, np.ndarray):
        if value.size > _MAX_ATTRIBUTE_ITEMS:
            return f"<array {value.shape} {value.dtype}>"
        return repr(value.tolist())
    return str(value.item()) if isinstance(value, np.generic) else str(value)


def _text_bytes(value: object) -> int:
    """Count the bytes of a read attribute value, variable-length items included.

    Args:
        value (object): What h5py gave.

    Returns:
        int: The UTF-8 bytes of a text, the sum over an array's items, 8 for a number.
    """
    if isinstance(value, np.ndarray):
        return sum(_text_bytes(item) for item in value.reshape(-1).tolist())
    if isinstance(value, str | bytes):
        return len(value.encode() if isinstance(value, str) else value)
    return 8


def _attributes(
    obj: "h5py.Group | h5py.Dataset", left: int, options: ExplainOptions
) -> tuple[Hdf5Attribute, ...]:
    """List the attributes of an object, sorted by name.

    Args:
        obj ('h5py.Group | h5py.Dataset'): The object.
        left (int): How many attributes the tree may still have under ``max_attributes``.
        options (ExplainOptions): The caps.

    Returns:
        tuple[Hdf5Attribute, ...]: The attributes; one that h5py cannot read is ``<unreadable>``.

    Raises:
        Hdf5TooLargeError: If the tree would have more than ``max_attributes`` attributes, none
            cut, or an attribute that is read has more than ``max_attribute_bytes`` bytes: a
            fixed-size one checked on its stored size before the read, a variable-length one
            after it.
    """
    max_bytes = options.max_attribute_bytes
    stored_names = _attribute_names(obj, left + 1)
    if len(stored_names) > left:
        cap = options.max_attributes
        problem = f"the tree has more than {cap} attributes (option max_attributes)"
        raise Hdf5TooLargeError(problem, "raise max_attributes")
    found: list[Hdf5Attribute] = []
    for stored_name in sorted(stored_names, key=_decoded):
        name = _decoded(stored_name)
        key = name if name.encode() == stored_name else stored_name  # h5py takes either
        size = 0
        try:
            stored = obj.attrs.get_id(key)
            shape, dtype = stored.shape, stored.dtype
            large = dtype.itemsize > 4 * _MAX_ATTRIBUTE_TEXT
            if shape is not None and (prod(shape) > _MAX_ATTRIBUTE_ITEMS or large):
                value = f"<array {shape} {dtype}>"
            else:
                size = stored.get_storage_size()
                read = obj.attrs[key] if size <= max_bytes else None
                size = size if read is None else max(size, _text_bytes(read))
                value = _render(read)
        except _LIBRARY_ERRORS:
            value = "<unreadable>"
        if size > max_bytes:
            problem = f"attribute {_shown(name)} has {size} bytes, over the cap of {max_bytes}"
            raise Hdf5TooLargeError(problem + " (option max_attribute_bytes)", "raise it")
        found.append(Hdf5Attribute(name=name, value=value))
    return tuple(found)


def _decoded(name: bytes) -> str:
    """Decode an attribute name as stored; bytes that are not UTF-8 become U+FFFD.

    Args:
        name (bytes): The stored name.

    Returns:
        str: The name as text.
    """
    return name.decode("utf-8", errors="replace")


def _attribute_names(obj: "h5py.Group | h5py.Dataset", most: int) -> list[bytes]:
    """List the stored names of at most ``most`` attributes, stopping libhdf5 there.

    h5py's ``attrs`` iterator collects every name before it yields the first, so a node with a
    million attributes would be listed whole before any cap applied.

    Args:
        obj ('h5py.Group | h5py.Dataset'): The object.
        most (int): How many names to take.

    Returns:
        list[bytes]: The names in libhdf5's order, at most ``most``.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    names: list[bytes] = []
    if most <= 0:
        return names

    def collect(name: bytes) -> int | None:
        names.append(name)
        return 1 if len(names) >= most else None  # anything but None stops the iteration

    h5py.h5a.iterate(obj.id, collect)
    return names


def _stored_elsewhere(dataset: "h5py.Dataset") -> bool:
    """Say whether a dataset's bytes live outside the file (external storage or virtual).

    Args:
        dataset ('h5py.Dataset'): The dataset.

    Returns:
        bool: True for a virtual dataset or one with external raw storage.
    """
    return bool(dataset.is_virtual or dataset.external)


def _preview(dataset: "h5py.Dataset", points: int) -> tuple[str, ...] | None:
    """Give the leading points of a small-chunk numeric dataset as text.

    Args:
        dataset ('h5py.Dataset'): The dataset.
        points (int): How many leading points of the last dimension to take.

    Returns:
        tuple[str, ...] | None: ``repr`` of each point, or None if the dataset is not numeric, is
            empty, is stored elsewhere, has a filter that is not checked here, or the preview
            would read over `PREVIEW_MAX_BYTES`. Filter values or a touched chunk that decode
            past the declared size raise `ReadError` (`_check_inflation`).
    """
    if points <= 0 or dataset.dtype.kind not in _NUMERIC_KINDS or dataset.size == 0:
        return None
    if any(code not in _DECODED_FILTERS for code, *_ in _pipeline(dataset)):
        return None
    itemsize = dataset.dtype.itemsize
    chunks = dataset.chunks
    read_bytes = points * itemsize
    if chunks is not None:
        read_bytes = prod(chunks) * itemsize * ceil(points / chunks[-1])
    if _stored_elsewhere(dataset) or read_bytes > PREVIEW_MAX_BYTES:
        return None
    if dataset.shape == ():
        head = np.asarray(dataset[()])
    else:
        stop = min(points, dataset.shape[-1])
        resolved = (0,) * (len(dataset.shape) - 1) + (slice(0, stop, 1),)
        _check_inflation(dataset, resolved)
        head = np.asarray(dataset[resolved])
    return tuple(repr(item) for item in head.reshape(-1).tolist())


def _touched_chunks(
    chunks: tuple[int, ...], resolved: tuple[int | slice, ...]
) -> Iterator[tuple[int, ...]]:
    """List the offsets of the chunks a resolved selection touches.

    Args:
        chunks (tuple[int, ...]): The chunk shape.
        resolved (tuple[int | slice, ...]): One index or resolved slice per dimension.

    Yields:
        tuple[int, ...]: The offset of each touched chunk, once.
    """
    starts: list[range] = []
    for item, size in zip(resolved, chunks, strict=True):
        if isinstance(item, int):
            first = item // size * size
            starts.append(range(first, first + 1))
        elif item.step < size:
            starts.append(
                range(item.start // size * size, (item.stop - 1) // size * size + 1, size)
            )
        else:  # every point in its own chunk
            starts.append(range(item.start, item.stop, item.step))
    for offset in product(*starts):
        yield tuple(point // size * size for point, size in zip(offset, chunks, strict=True))


def _inflate(data: bytes, cap: int, *, keep: bool) -> tuple[int, bytes]:
    """Inflate a deflate stream in steps of `_INFLATE_BLOCK`, stopping once over ``cap`` bytes.

    Args:
        data (bytes): The stream.
        cap (int): The most output bytes accepted.
        keep (bool): Keep the output (a later filter needs it) or only count it.

    Returns:
        tuple[int, bytes]: The output bytes counted (at most one block over ``cap``) and the
            output if ``keep``.

    Raises:
        ReadError: If the stream is not valid deflate.
    """
    inflater = zlib.decompressobj()
    kept: list[bytes] = []
    total = 0
    pending = data
    try:
        while total <= cap:
            out = inflater.decompress(pending, _INFLATE_BLOCK)
            total += len(out)
            kept.extend([out] if keep else [])
            pending = inflater.unconsumed_tail
            if inflater.eof or (not pending and len(out) < _INFLATE_BLOCK):
                break
    except zlib.error:
        damaged = "a chunk of the file is not a valid deflate stream"
        raise ReadError(damaged, "re-export the file from its source") from None
    return total, b"".join(kept)


def _unshuffle(data: bytes, size: int) -> bytes:
    """Undo the HDF5 shuffle filter: the bytes of each item were grouped by position.

    Args:
        data (bytes): The shuffled bytes.
        size (int): The item size.

    Returns:
        bytes: The bytes in item order; a tail shorter than one item stays as it is.
    """
    if size <= 1:
        return data
    count = len(data) // size
    if count == 0:
        return data
    grouped = np.frombuffer(data, dtype=np.uint8, count=count * size).reshape(size, count)
    return grouped.T.tobytes() + data[count * size :]


def _pipeline(dataset: "h5py.Dataset") -> tuple[tuple[int, int, tuple[int, ...], bytes], ...]:
    """List the filters of a dataset in write order, as h5py gives them.

    Args:
        dataset ('h5py.Dataset'): The dataset.

    Returns:
        tuple[tuple[int, int, tuple[int, ...], bytes], ...]: Code, flags, values and name of
            each filter.
    """
    plist = dataset.id.get_create_plist()
    filters: list[tuple[int, int, tuple[int, ...], bytes]] = []
    for index in range(plist.get_nfilters()):
        code, flags, values, name = plist.get_filter(index)
        filters.append((int(code), int(flags), tuple(int(value) for value in values), bytes(name)))
    return tuple(filters)


def _check_pipeline(
    dataset: "h5py.Dataset", pipeline: tuple[tuple[int, int, tuple[int, ...], bytes], ...]
) -> None:
    """Refuse a filter pipeline whose decoders could allocate past the declared chunk.

    Runs before any chunk is read: nbit and scaleoffset allocate their
    element count times their element size, both taken from the file; h5py's lzf decoder starts
    from the buffer size the file gives. `_inflated_size` computes the output bytes of
    fletcher32, shuffle, deflate and lzf only, so only those may feed a deflate or lzf stage
    (nbit or scaleoffset before lzf is refused too). An lzf stage after a deflate or lzf stage is
    refused: the check decodes lzf in Python, its time grows with its input, and the input of such a
    stage is the output of the stage before, up to the chunk size, not the stored bytes (178 KB
    stored took 26 s).

    Args:
        dataset ('h5py.Dataset'): The dataset (chunked).
        pipeline (tuple[tuple[int, int, tuple[int, ...], bytes], ...]): Its filters.

    Raises:
        ReadError: If a filter is not one checked here; if a shuffle declares item size 0;
            if an lzf stage is decoded after a deflate or lzf stage; if nbit or scaleoffset is
            decoded before a deflate or lzf stage (its output is not computed here, so that
            stage would run unchecked); or if the parameters of an nbit, scaleoffset or lzf
            filter disagree with the declared chunk.
    """
    name = _shown(dataset.name)
    codes = [code for code, *_ in pipeline]
    unknown = sorted({code for code in codes if code not in _DECODED_FILTERS})
    if unknown:
        problem = f"the filters {unknown} of {name} are not supported"
        raise ReadError(problem, "re-export the file with deflate (gzip) compression")
    if any(code == _SHUFFLE and values[:1] == (0,) for code, _, values, _ in pipeline):
        problem = f"the shuffle filter of {name} declares an item size of 0"
        raise ReadError(problem, "the file is damaged or crafted; re-export it")
    read_order = codes[::-1]
    if any(
        code == _LZF and any(step in _DECOMPRESSORS for step in read_order[:at])
        for at, code in enumerate(read_order)
    ):
        order = [_FILTER_NAMES[code] for code in codes]
        problem = (
            f"the filters of {name} (write order {order}) decode lzf after deflate or lzf, "
            "so the time to check that stage is not bounded by the stored bytes"
        )
        raise ReadError(problem, "re-export the file with lzf only as the outermost compression")
    last = max((at for at, code in enumerate(read_order) if code in _DECOMPRESSORS), default=0)
    before = sorted({code for code in read_order[:last] if code not in _BEFORE_DECOMPRESSOR})
    if before:
        problem = (
            f"the filters of {name} decode filter {before} before deflate or lzf, "
            "so the output of that stage cannot be bounded"
        )
        raise ReadError(problem, "re-export the file with compression as the outermost filter")
    elements = prod(int(size) for size in dataset.chunks or ())
    itemsize = int(dataset.dtype.itemsize)
    for code, _, values, _ in pipeline:
        sized = code in _SIZED_BY_PARAMETERS
        if sized and (len(values) < 5 or (values[2], values[4]) != (elements, itemsize)):  # noqa: PLR2004  # values 2 and 4
            problem = (
                f"filter {code} of {name} declares elements and size {values[2:5:2]}, not "
                f"the chunk's {(elements, itemsize)}"
            )
            raise ReadError(problem, "the file is damaged or crafted; re-export it")
        lzf_buffer = values[_LZF_BUFFER] if code == _LZF and len(values) > _LZF_BUFFER else 0
        if lzf_buffer > elements * itemsize:
            problem = (
                f"the lzf filter of {name} declares a buffer of {lzf_buffer} bytes, over the "
                f"chunk's {elements * itemsize}"
            )
            raise ReadError(problem, "the file is damaged or crafted; re-export it")


def _check_inflation(dataset: "h5py.Dataset", resolved: tuple[int | slice, ...]) -> None:
    """Check the filters, then decode every touched chunk's size here before libhdf5 does.

    libhdf5 grows its deflate output buffer until the stream ends, and h5py its lzf buffer, so a
    few bytes of stream in a 4-point chunk can decode to gigabytes, and each stacked stage can
    multiply that again. After `_check_pipeline`, the stored chunk is passed through the filter
    pipeline in read order (fletcher32 trailer cut, shuffle undone, deflate inflated in bounded
    steps, lzf decoded, a last lzf only counted), each stage on the output of the one before,
    never past the declared chunk size plus its margins; nbit and scaleoffset, decoded after
    every deflate and lzf stage, give the declared size. A chunk not written yet reads as the
    fill value and is skipped.

    Args:
        dataset ('h5py.Dataset'): The dataset.
        resolved (tuple[int | slice, ...]): One index or resolved slice per dimension.

    Raises:
        ReadError: If `_check_pipeline` refuses the filters, or a stage of a chunk decodes to
            more than its declared bytes, or a stream is not valid deflate or lzf.
    """
    pipeline = _pipeline(dataset)
    if dataset.chunks is None or not pipeline:
        return
    _check_pipeline(dataset, pipeline)
    if not any(code in _DECOMPRESSORS for code, *_ in pipeline):
        return
    chunks = tuple(int(size) for size in dataset.chunks)
    declared = prod(chunks) * int(dataset.dtype.itemsize)
    cap = declared + 4 * len(pipeline)  # a fletcher32 trailer per filter at most
    cap += _SCALEOFFSET_HEADER if any(code == _SCALEOFFSET for code, *_ in pipeline) else 0
    itemsize = int(dataset.dtype.itemsize)
    for offset in _touched_chunks(chunks, resolved):
        if dataset.id.get_chunk_info_by_coord(offset).byte_offset is None:
            continue
        mask, data = dataset.id.read_direct_chunk(offset)
        if _inflated_size(data, mask, pipeline, (itemsize, declared), cap) > cap:
            name = _shown(dataset.name)
            problem = f"a chunk of {name} inflates to more than its {declared} declared bytes"
            raise ReadError(problem, "the file is damaged or crafted; re-export it")


def _inflated_size(
    data: bytes,
    mask: int,
    pipeline: tuple[tuple[int, int, tuple[int, ...], bytes], ...],
    sizes: tuple[int, int],
    cap: int,
) -> int:
    """Pass a stored chunk through the filters in read order and give its decoded size.

    Every stage works on the real output of the stage before it: a stacked deflate or lzf stage
    is bounded like the outermost one only if its input is what libhdf5 would give it.

    Args:
        data (bytes): The stored chunk.
        mask (int): Its filter mask: bit ``i`` set skips filter ``i`` for this chunk.
        pipeline (tuple[tuple[int, int, tuple[int, ...], bytes], ...]): The filters in write
            order, as h5py lists them (code, flags, values, name); checked by `_check_pipeline`.
        sizes (tuple[int, int]): The item size (for a shuffle filter without values) and the
            declared chunk bytes (the output of nbit and scaleoffset).
        cap (int): The most bytes the last stage may give; a stage that a deflate stage reads
            later may give `_deflate_bound` of it.

    Returns:
        int: The size after the last filter; over ``cap`` if any stage gives more than its cap
            (deflate by up to one block, lzf by up to one run), where decoding stops.
    """
    itemsize, declared = sizes
    size = len(data)
    for index in reversed(range(len(pipeline))):
        code, _, values, _ = pipeline[index]
        if mask & (1 << index):
            continue
        later = [pipeline[at][0] for at in range(index) if not mask & (1 << at)]
        needed = any(step in _DECOMPRESSORS for step in later)
        stage_cap = cap
        for step in later:
            stage_cap = _deflate_bound(stage_cap) if step == _DEFLATE else stage_cap
        if code == _FLETCHER32:
            data, size = data[:-4], max(size - 4, 0)
        elif code == _SHUFFLE and needed:
            data = _unshuffle(data, int(values[0]) if values else itemsize)
        elif code == _DEFLATE:
            size, data = _inflate(data, stage_cap, keep=needed)
        elif code == _LZF:
            size, data = _lzf(data, stage_cap, keep=needed)
        elif code in _SIZED_BY_PARAMETERS:
            size = declared
        if size > stage_cap:
            break
    return size


def _deflate_bound(size: int) -> int:
    """Give the most bytes a deflate encoder writes for ``size`` input bytes.

    An honest stage that a deflate stage reads holds a deflate stream, which incompressible
    data makes longer than the declared chunk; zlib's ``compressBound`` and the older libhdf5
    output buffer (``ceil(1.001 * size) + 12``) both stay within this.

    Args:
        size (int): The input bytes.

    Returns:
        int: ``size`` plus one per mille, rounded up, plus 13.
    """
    return size + -(-size // 1000) + 13


def _lzf(data: bytes, cap: int, *, keep: bool) -> tuple[int, bytes]:
    """Decode or only count an LZF stream, stopping once over ``cap`` output bytes.

    An LZF stream is a sequence of runs: a control byte below 32 copies the next control + 1
    bytes; any other control byte copies earlier output, its length in the top three bits (7
    adds the next byte) plus 2, its distance in the low five bits and the next byte, plus 1.

    Args:
        data (bytes): The stream.
        cap (int): The most output bytes accepted.
        keep (bool): Decode the output (a later filter reads it) or only count it.

    Returns:
        tuple[int, bytes]: The output bytes counted (at most one run over ``cap``) and the
            output if ``keep``.

    Raises:
        ReadError: If the stream is cut or copies from before its start.
    """
    out = bytearray()
    size = at = 0
    end = len(data)
    while at < end and size <= cap:
        control = data[at]
        at += 1
        if control < _LZF_LITERAL:
            length = control + 1
            out += data[at : at + length] if keep else b""
            at += length
            valid = at <= end
        else:
            length = control >> 5
            if length == 7:  # noqa: PLR2004  # the length that takes one more byte
                length += data[at] if at < end else 0
                at += 1
            length += 2
            distance = ((control & 0x1F) << 8) + (data[at] if at < end else 0) + 1
            valid = at < end and distance <= size
            at += 1
            if valid and keep:
                # A copy may overlap its own output (distance < length): it repeats the last
                # ``distance`` bytes, so build it from them rather than byte by byte.
                pattern = out[size - distance : size - distance + min(distance, length)]
                out += (pattern * ceil(length / len(pattern)))[:length]
        size += length
        if not valid:
            damaged = "a chunk of the file is not a valid lzf stream"
            raise ReadError(damaged, "re-export the file from its source")
    return size, bytes(out)


def _hard_child(group: "h5py.Group", name: str) -> "h5py.Group | h5py.Dataset | None":
    """Open a child only through a hard link, so no link is ever followed.

    Args:
        group ('h5py.Group'): The parent.
        name (str): The child's name.

    Returns:
        'h5py.Group | h5py.Dataset | None': The group or dataset; None for a missing name, a soft or
            external link, or another kind of object.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        return None
    child = group[name]
    return child if isinstance(child, h5py.Group | h5py.Dataset) else None


def _hard_path(group: "h5py.Group", name: str) -> "h5py.Group | h5py.Dataset | None":
    """Open a relative path from the file one component at a time, each through a hard link.

    Args:
        group ('h5py.Group'): Where the path starts.
        name (str): The path, for example a NeXus ``signal`` or ``axes`` entry.

    Returns:
        'h5py.Group | h5py.Dataset | None': The object; None if any component is missing, empty
            (an absolute or ``//`` path), a soft or external link, or below a dataset.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    node: h5py.Group | h5py.Dataset | None = group
    for part in name.split("/"):
        if not isinstance(node, h5py.Group) or not part:
            return None
        node = _hard_child(node, part)
    return node


def _nexus_signal(group: "h5py.Group", path: str) -> NexusSignal | None:
    """Read the NXdata declaration of a group: the signal and the datasets of its axes.

    Args:
        group ('h5py.Group'): A group with ``NX_class`` equal to NXdata.
        path (str): Its path.

    Returns:
        NexusSignal | None: The signal, or None if the group names none or it is not a dataset.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    name = _text(group.attrs.get("signal"))
    signal = None if name is None else _hard_path(group, name)
    if name is None or not isinstance(signal, h5py.Dataset):
        return None
    axes: list[str | None] = []
    for axis in _names(group.attrs.get("axes")):
        found = None if axis == "." else _hard_path(group, axis)
        axes.append(f"{path.rstrip('/')}/{axis}" if isinstance(found, h5py.Dataset) else None)
    return NexusSignal(
        group=path,
        signal=f"{path.rstrip('/')}/{name}",
        shape=tuple(signal.shape),
        dtype=str(signal.dtype),
        axes=tuple(axes),
    )


def _describe(
    path: str, obj: "h5py.Group | h5py.Dataset", options: ExplainOptions, left: int
) -> tuple[Hdf5Node, NexusSignal | None]:
    """Describe a group or dataset.

    Args:
        path (str): Its path.
        obj ('h5py.Group | h5py.Dataset'): The object.
        options (ExplainOptions): The preview length and the attribute caps.
        left (int): How many attributes the tree may still have.

    Returns:
        tuple[Hdf5Node, NexusSignal | None]: The node, and the NXdata signal if it is a group
            that declares one.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    attributes = _attributes(obj, left, options)
    if isinstance(obj, h5py.Dataset):
        node = Hdf5Node(
            path=path,
            kind="dataset",
            shape=tuple(obj.shape),
            dtype=str(obj.dtype),
            chunks=obj.chunks,
            compression=obj.compression,
            attributes=attributes,
            preview=_preview(obj, options.preview_points),
        )
        return node, None
    nx_class = _text(obj.attrs.get("NX_class"))
    node = Hdf5Node(path=path, kind="group", nx_class=nx_class, attributes=attributes)
    return node, _nexus_signal(obj, path) if nx_class == "NXdata" else None


def _walk(
    root: "h5py.File", options: ExplainOptions, max_explain_bytes: int
) -> tuple[tuple[Hdf5Node, ...], tuple[NexusSignal, ...]]:
    """Walk the tree depth first, names sorted, through hard links only, each object once.

    An object reached again through another hard link is not described again: its node keeps
    the kind, shape and dtype of the first description, names its path in ``same_as`` and has
    no attributes and no preview; its children and NXdata signal are listed once. A path is
    built when its node is reached, so the pending names never hold more than one copy of it.
    Every pending name becomes a node, so a group's children are taken only up to the nodes
    still allowed: the walk never holds more than ``max_nodes`` names.

    Args:
        root ('h5py.File'): The open file.
        options (ExplainOptions): The caps and the preview length.
        max_explain_bytes (int): The cap on the JSON bytes of the nodes and signals.

    Returns:
        tuple[tuple[Hdf5Node, ...], tuple[NexusSignal, ...]]: The nodes and the NXdata signals.

    Raises:
        Hdf5TooLargeError: If the tree has more than ``max_nodes`` nodes or ``max_attributes``
            attributes, or the explanation more than ``max_explain_bytes`` bytes.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    max_nodes = options.max_nodes
    nodes: list[Hdf5Node] = []
    signals: list[NexusSignal] = []
    described: dict[object, Hdf5Node] = {}
    left = options.max_attributes
    size = 0
    pending: list[tuple[str, h5py.Group | None, str]] = [("", None, "")]
    while pending:
        base, parent, name = pending.pop()
        path = "/" if parent is None else f"{base.rstrip('/')}/{name}"
        if len(nodes) >= max_nodes:
            problem = f"the tree has more than {max_nodes} nodes (option max_nodes)"
            raise Hdf5TooLargeError(problem, "raise max_nodes or explain a subtree")
        found = _visit(root, parent, name, path)
        signal: NexusSignal | None = None
        if isinstance(found, Hdf5Node):
            node = found
        elif found.id in described:
            first = described[found.id]
            update = {"path": path, "attributes": (), "preview": None, "same_as": first.path}
            node = first.model_copy(update=update)
        else:
            node, signal = _describe(path, found, options, left)
            described[found.id] = node
            left -= len(node.attributes)
            if isinstance(found, h5py.Group):
                room = max_nodes - len(nodes) - 1 - len(pending)  # each pending entry is a node
                children = sorted(islice(found, max(room, 0) + 1), reverse=True)
                if len(children) > room:
                    problem = f"the tree has more than {max_nodes} nodes (option max_nodes)"
                    raise Hdf5TooLargeError(problem, "raise max_nodes or explain a subtree")
                pending.extend((path, found, child) for child in children)
        nodes.append(node)
        size += len(node.model_dump_json())
        if signal is not None:
            signals.append(signal)
            size += len(signal.model_dump_json())
        if size > max_explain_bytes:
            problem = f"the explanation has more than {max_explain_bytes} bytes"
            raise Hdf5TooLargeError(problem, "explain fewer nodes (option max_nodes)")
    return tuple(nodes), tuple(signals)


def _visit(
    root: "h5py.File", parent: "h5py.Group | None", name: str, path: str
) -> "Hdf5Node | h5py.Group | h5py.Dataset":
    """Open one entry of the walk through a hard link, or describe the link that it is.

    Args:
        root ('h5py.File'): The open file.
        parent ('h5py.Group | None'): The parent group; None for the root.
        name (str): The entry's name in the parent.
        path (str): The entry's path.

    Returns:
        'Hdf5Node | h5py.Group | h5py.Dataset': The node of a link or of another kind of object,
            or the group or dataset to describe.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    if parent is None:
        return root
    link = parent.get(name, getlink=True)
    if isinstance(link, h5py.SoftLink):
        return Hdf5Node(path=path, kind="soft_link", target=link.path)
    if not isinstance(link, h5py.HardLink):
        kind = "external_link" if isinstance(link, h5py.ExternalLink) else "other"
        return Hdf5Node(path=path, kind=kind)
    obj = parent[name]
    if not isinstance(obj, h5py.Group | h5py.Dataset):
        return Hdf5Node(path=path, kind="other")
    return obj


def _data_explain(  # noqa: PLR0913  # one keyword per cap, as `ExplainOptions` has them
    stream: BinaryIO,
    *,
    max_bytes: int = MAX_HDF5_BYTES,
    max_nodes: int = MAX_HDF5_NODES,
    preview_points: int = PREVIEW_POINTS,
    max_attribute_bytes: int = MAX_HDF5_ATTRIBUTE_BYTES,
    max_attributes: int = MAX_HDF5_ATTRIBUTES,
    max_explain_bytes: int = MAX_HDF5_EXPLAIN_BYTES,
) -> Hdf5Explain:
    """Explain an HDF5 or NeXus file in this process: its tree, attributes and NXdata signals.

    No array is read except the leading points of a dataset that `PREVIEW_MAX_BYTES` allows; where
    arrays dominate the file, as in a NeXus file, the bytes read stay below 1 % of it. The stream is
    never written, and the file is not hashed (``sha256`` is None).

    Args:
        stream (BinaryIO): A seekable binary stream over the file's bytes.
        max_bytes (int): The cap on the file size, checked before h5py opens it.
        max_nodes (int): The cap on groups, datasets and links.
        preview_points (int): Leading points per numeric dataset; 0 turns previews off.
        max_attribute_bytes (int): The cap on the bytes of one attribute that is read.
        max_attributes (int): The cap on the attributes of the whole tree.
        max_explain_bytes (int): The cap on the JSON bytes of the nodes and signals.

    Returns:
        Hdf5Explain: The size, the nodes and the signals. A missing h5py raises
            `Hdf5ExtraMissingError`; a file, tree, attribute or explanation over its cap
            `Hdf5TooLargeError`; an HDF4, non-HDF5 or damaged file, or a preview chunk that
            inflates past its size, `ReadError`; a failed allocation `MemoryError`.
    """
    options = ExplainOptions.model_construct(
        max_nodes=max_nodes,
        preview_points=preview_points,
        max_attribute_bytes=max_attribute_bytes,
        max_attributes=max_attributes,
    )
    with _opened(stream, max_bytes) as file:
        nodes, signals = _walk(file, options, max_explain_bytes)
    return Hdf5Explain(n_bytes=stream.seek(0, io.SEEK_END), nodes=nodes, signals=signals)


def _signal_dataset(file: "h5py.File", path: str) -> tuple["h5py.Group", "h5py.Dataset", str]:
    """Find a dataset by its absolute path through hard links only.

    Args:
        file ('h5py.File'): The open file.
        path (str): The absolute path of the dataset.

    Returns:
        tuple['h5py.Group', 'h5py.Dataset', str]: The parent group, the dataset and its normalised
            path.

    Raises:
        ReadError: If a part of the path is missing or a link, or the path is not a numeric,
            non-empty dataset stored in the file itself.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    parts = [part for part in path.split("/") if part]
    parent = _hard_path(file, "/".join(parts[:-1])) if len(parts) > 1 else file
    dataset = _hard_path(parent, parts[-1]) if parts and isinstance(parent, h5py.Group) else None
    if not isinstance(parent, h5py.Group) or not isinstance(dataset, h5py.Dataset):
        problem = "the path names no dataset (links on the way are not followed)"
        raise ReadError(problem, "list the file with data_explain and give a dataset path")
    if _stored_elsewhere(dataset):
        problem = "the dataset is stored in another file, which is never opened"
        raise ReadError(problem, "copy the data into the file or read the other file")
    if dataset.dtype.kind not in _NUMERIC_KINDS or dataset.size == 0:
        problem = "the dataset is empty or not numeric"
        raise ReadError(problem, "pick a numeric signal dataset")
    return parent, dataset, "/" + "/".join(parts)


def _resolve(
    shape: tuple[int, ...], selection: tuple[Selector, ...]
) -> tuple[tuple[int | slice, ...], int, slice]:
    """Resolve a selection against a shape into plain indices and one canonical slice.

    Args:
        shape (tuple[int, ...]): The shape of the dataset.
        selection (tuple[Selector, ...]): One selector per dimension.

    Returns:
        tuple[tuple[int | slice, ...], int, slice]: The resolved indices (the slice stops just
            after its last point), the dimension of the span and the span itself.

    Raises:
        ReadError: If the rank differs, an index is out of range, a span is empty, or the
            selection does not have exactly one span.
    """
    if len(selection) != len(shape):
        problem = f"the selection has {len(selection)} selectors for {len(shape)} dimensions"
        raise ReadError(problem, "give one Index or Span per dimension")
    resolved: list[int | slice] = []
    for length, selector in zip(shape, selection, strict=True):
        if isinstance(selector, Index):
            at = selector.at + length if selector.at < 0 else selector.at
            if not 0 <= at < length:
                problem = f"index {selector.at} is outside a dimension of {length} points"
                raise ReadError(problem, "choose an index inside the dimension")
            resolved.append(at)
            continue
        start, stop, step = slice(selector.start, selector.stop, selector.step).indices(length)
        count = len(range(start, stop, step))
        if count == 0:
            problem = f"the span {selector.start}:{selector.stop}:{selector.step} is empty"
            raise ReadError(problem, "choose a span with at least one point")
        resolved.append(slice(start, start + (count - 1) * step + 1, step))
    spans = [(i, item) for i, item in enumerate(resolved) if isinstance(item, slice)]
    if len(spans) != 1:
        problem = f"a hyperslab needs exactly one Span, got {len(spans)}"
        raise ReadError(problem, "fix every other dimension with an Index")
    dim, span = spans[0]
    return tuple(resolved), dim, span


def _selection_text(resolved: tuple[int | slice, ...]) -> str:
    """Write a resolved selection canonically, ``"5,0:200:1"``.

    Args:
        resolved (tuple[int | slice, ...]): The output of `_resolve`.

    Returns:
        str: One comma-separated entry per dimension.
    """
    return ",".join(
        f"{item.start}:{item.stop}:{item.step}" if isinstance(item, slice) else str(item)
        for item in resolved
    )


def _decompressed(dataset: "h5py.Dataset", resolved: tuple[int | slice, ...]) -> int:
    """Count the bytes a read of a resolved selection decompresses: every chunk it touches, whole.

    Args:
        dataset ('h5py.Dataset'): The dataset.
        resolved (tuple[int | slice, ...]): One index or resolved slice per dimension.

    Returns:
        int: Chunks touched times the chunk bytes; for contiguous storage the points times the
            item size. A step below the chunk length touches every chunk between the ends.
    """
    counts = [len(range(i.start, i.stop, i.step)) if isinstance(i, slice) else 1 for i in resolved]
    itemsize = int(dataset.dtype.itemsize)
    chunks = None if dataset.chunks is None else tuple(int(size) for size in dataset.chunks)
    if chunks is None:
        return prod(counts) * itemsize
    touched = 1
    for item, count, size in zip(resolved, counts, chunks, strict=True):
        spread = count
        if isinstance(item, slice) and item.step < size:
            spread = int((item.stop - 1) // size - item.start // size + 1)
        touched *= spread
    return touched * prod(chunks) * itemsize


def _check_read(
    dataset: "h5py.Dataset", resolved: tuple[int | slice, ...], cap: int, memory_bytes: int
) -> None:
    """Refuse a read that would decompress too much, before libhdf5 decodes a chunk.

    Args:
        dataset ('h5py.Dataset'): The dataset.
        resolved (tuple[int | slice, ...]): The selection.
        cap (int): The ``max_read_bytes`` option.
        memory_bytes (int): The memory budget of the child process; 0 for none.

    Raises:
        Hdf5TooLargeError: If `_decompressed` is over ``cap``.
        MemoryError: If it is over ``memory_bytes``: the child reports a memory breach.

    A touched chunk that inflates past its declared size raises `ReadError` in
    `_check_inflation`.
    """
    size = _decompressed(dataset, resolved)
    name = _shown(dataset.name)
    if size > cap:
        problem = f"the read of {name} decompresses {size} bytes, over the cap of {cap}"
        raise Hdf5TooLargeError(problem + " (option max_read_bytes)", "narrow the selection")
    if memory_bytes and size > memory_bytes:
        problem = f"the read of {name} needs {size} bytes, over the memory of {memory_bytes}"
        raise MemoryError(problem)
    _check_inflation(dataset, resolved)


def _axis(
    parent: "h5py.Group",
    dataset: "h5py.Dataset",
    dim: int,
    span: slice,
    caps: tuple[int, int],
) -> tuple[np.ndarray, str | None, str | None]:
    """Read the axis of the span: the NXdata axis dataset of its dimension, else the index.

    Args:
        parent ('h5py.Group'): The group of the signal dataset.
        dataset ('h5py.Dataset'): The signal dataset.
        dim (int): The dimension the span runs along.
        span (slice): The resolved span.
        caps (tuple[int, int]): The ``max_read_bytes`` option and the memory budget (0 for
            none), applied to the axis read.

    Returns:
        tuple[np.ndarray, str | None, str | None]: The axis values at the span, the unit the
            file states for them (``"index"`` without an axis dataset, None if the dataset
            states none), and the axis dataset's path if there is one.

    Raises:
        ReadError: If ``axes`` names a dataset that is missing, reached through a soft or external
            link in any component, not numeric or of the wrong length. An axis read that
            would decompress more than ``cap`` bytes raises `Hdf5TooLargeError`.
    """
    import h5py  # noqa: PLC0415  # optional extra, opened only after `_opened` imported it

    names = _names(parent.attrs.get("axes"))
    name = names[dim] if len(names) == len(dataset.shape) else "."
    if name == ".":
        return np.arange(span.start, span.stop, span.step, dtype=np.float64), "index", None
    axis = _hard_path(parent, name)
    if (
        not isinstance(axis, h5py.Dataset)
        or axis.shape != (dataset.shape[dim],)
        or axis.dtype.kind not in _NUMERIC_KINDS
        or _stored_elsewhere(axis)
    ):
        problem = (
            f"the axis dataset {name!r} is missing, behind a link, not numeric or of the wrong "
            "length"
        )
        raise ReadError(problem, "fix the axes attribute of the NXdata group")
    _check_read(axis, (span,), *caps)
    unit = _unit_in_file(axis)
    return np.asarray(axis[span], dtype=np.float64), unit, f"{parent.name.rstrip('/')}/{name}"


def _unit_in_file(dataset: "h5py.Dataset") -> str | None:
    """Read the unit a dataset states in its ``units`` attribute.

    Args:
        dataset ('h5py.Dataset'): The axis or signal dataset.

    Returns:
        str | None: The unit unchanged; None if the attribute is missing, not a text or blank.
    """
    unit = _text(dataset.attrs.get("units"))
    return unit if unit is not None and unit.strip() else None


def _settled_units(
    options: HyperslabOptions,
    axis: tuple[str, str | None],
    values: tuple[str, str | None],
) -> tuple[str, str]:
    """Settle the units of the axis and of the values, never by a default.

    | file states | options give | result |
    |-------------|--------------|--------|
    | a unit | nothing, or the same | the file's |
    | a unit | another one | refused |
    | nothing | a unit | the option's |
    | nothing | nothing | refused |

    Args:
        options (HyperslabOptions): Their ``axis_unit`` and ``value_unit``.
        axis (tuple[str, str | None]): Where the axis is in the file, and the unit stated there.
        values (tuple[str, str | None]): The same for the signal dataset.

    Returns:
        tuple[str, str]: The axis unit and the value unit.

    Raises:
        ReadError: If a unit is stated nowhere, naming every such field, or if an option
            contradicts the file.
    """
    settled: list[str] = []
    missing: list[str] = []
    for field, given, (place, stated) in (
        ("axis_unit", options.axis_unit, axis),
        ("value_unit", options.value_unit, values),
    ):
        if stated is not None and given is not None and given != stated:
            problem = f"{field} is {_shown(given)}, but {place} is in {_shown(stated)}"
            raise ReadError(problem, f"leave {field} out, or convert the signal after reading it")
        unit = stated if stated is not None else given
        if unit is None:
            missing.append(f"{field} ({place} has no units attribute)")
        else:
            settled.append(unit)
    if missing:
        problem = f"the file states no unit for {' and '.join(missing)}"
        raise ReadError(problem, 'give it in the options, "1" for a dimensionless quantity')
    axis_unit, value_unit = settled
    return axis_unit, value_unit


def _stream_hash(stream: BinaryIO) -> str:
    """Hash the whole stream in blocks, in the form `SourceFile.sha256` stores.

    Args:
        stream (BinaryIO): A seekable binary stream.

    Returns:
        str: ``"sha256:"`` and 64 hex digits; the position is left at the start.
    """
    digest = hashlib.sha256()
    stream.seek(0)
    while block := stream.read(_HASH_BLOCK):
        digest.update(block)
    stream.seek(0)
    return "sha256:" + digest.hexdigest()


def _slab(
    stream: BinaryIO, options: HyperslabOptions, *, memory_bytes: int = 0
) -> tuple[SlabHeader, np.ndarray, np.ndarray]:
    """Cut one line of a signal dataset in this process, touching only the selected chunks.

    The axis is the NXdata axis dataset of the span's dimension at the same points, or the
    point index. The metadata holds the dataset path, the resolved selection and the axis path,
    so the same bytes and selection give the same content hash (the `DatasetRev` record).
    The file is not hashed here.

    Args:
        stream (BinaryIO): A seekable binary stream over the file's bytes.
        options (HyperslabOptions): The dataset, the selection and the caps.
        memory_bytes (int): The memory budget of the child process; 0 for none.

    Returns:
        tuple[SlabHeader, np.ndarray, np.ndarray]: The header, the axis and the values (float64).
            A path, selection or axes attribute that is not valid, a unit that is stated
            nowhere, or a chunk that inflates past its size, raises `ReadError`; a read that
            would decompress more than ``max_read_bytes`` `Hdf5TooLargeError`; one over
            ``memory_bytes`` or a failed allocation `MemoryError`.

    Raises:
        Hdf5TooLargeError: If the hyperslab is over ``max_points``.
    """
    with _opened(stream, options.max_bytes) as file:
        parent, dataset, name = _signal_dataset(file, options.dataset)
        resolved, dim, span = _resolve(tuple(dataset.shape), options.selection)
        count = len(range(span.start, span.stop, span.step))
        if count > options.max_points:
            problem = f"the hyperslab has {count} points, over the cap of {options.max_points}"
            raise Hdf5TooLargeError(problem, "narrow the Span or raise max_points")
        caps = (options.max_read_bytes, memory_bytes)
        _check_read(dataset, resolved, *caps)
        values = np.asarray(dataset[resolved], dtype=np.float64).reshape(-1)
        axis, stated, axis_path = _axis(parent, dataset, dim, span, caps)
        axis_unit, value_unit = _settled_units(
            options,
            ("the point index" if axis_path is None else _shown(axis_path), stated),
            (_shown(name), _unit_in_file(dataset)),
        )
    items = [
        MetaItem(key="hdf5_dataset", value=name, source="reader_derived"),
        MetaItem(key="hdf5_selection", value=_selection_text(resolved), source="reader_derived"),
    ]
    if axis_path is not None:
        items.append(MetaItem(key="hdf5_axis", value=axis_path, source="reader_derived"))
    header = SlabHeader(
        points=count, axis_unit=axis_unit, value_unit=value_unit, items=tuple(items)
    )
    return header, axis, values


def _signal(
    header: SlabHeader, axis: np.ndarray, values: np.ndarray, *, path: str, sha256: str
) -> RawSignal:
    """Make the L0 signal of a cut line.

    Args:
        header (SlabHeader): Units and read-time metadata.
        axis (np.ndarray): The axis values.
        values (np.ndarray): The signal values.
        path (str): The project-relative path recorded as the source.
        sha256 (str): The content hash of the whole file.

    Returns:
        RawSignal: The selected points, in the units of the header.

    Raises:
        ReadError: If the points are not a valid signal or the path is not portable.
    """
    try:
        return RawSignal(
            axis=axis,
            values=values,
            axis_unit=header.axis_unit,
            value_unit=header.value_unit,
            source=SourceFile(path=path, sha256=sha256),
            metadata=Metadata.of(items=header.items),
        )
    except ValidationError:
        problem = "the selected points are not a valid signal or the path is not portable"
        raise ReadError(
            problem, "select at least two finite points; give a relative path"
        ) from None


def _read_hyperslab(stream: BinaryIO, *, path: str, options: HyperslabOptions) -> RawSignal:
    """Read one line as an L0 `RawSignal` in this process; tests on synthetic files only.

    Args:
        stream (BinaryIO): A seekable binary stream over the file's bytes.
        path (str): The project-relative path recorded as the source.
        options (HyperslabOptions): The dataset, the selection and the caps.

    Returns:
        RawSignal: As `_slab` and `_signal` give it; the stream is hashed in blocks.
    """
    header, axis, values = _slab(stream, options)
    return _signal(header, axis, values, path=path, sha256=_stream_hash(stream))
