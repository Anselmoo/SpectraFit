"""HDF5/NeXus: `data_explain` tree, hyperslab reads and the refusals.

The files are synthetic, built in memory, so these tests call the private in-process functions;
the child-process entry is tested in ``test_read_hdf5_child.py``. `CountingStream`
counts the bytes the HDF5 library reads. The test compares `content_hash`.
"""

import io
import subprocess
import sys
from collections.abc import Buffer
from pathlib import Path
from typing import Final, override

import h5py
import numpy as np
import pytest
from pydantic import ValidationError
from tests.read_fixtures import refusal

from spectrafit.errors import SpectraFitError
from spectrafit.project import content_hash
from spectrafit.reading import (
    Hdf5ExtraMissingError,
    Hdf5TooLargeError,
    HyperslabOptions,
    Index,
    ReadError,
    Span,
)
from spectrafit.reading import nexus as nexus_module
from spectrafit.reading.nexus import PREVIEW_MAX_BYTES
from spectrafit.reading.nexus import _data_explain as data_explain
from spectrafit.reading.nexus import _read_hyperslab as read_hyperslab

_PATH = "data/scan.nxs"
_SIGNAL = "/entry/data/counts"
_N_SCAN: Final = 2048
_N_ENERGY: Final = 1024


class CountingStream(io.BytesIO):
    """A stream over bytes that counts what the HDF5 library reads from it."""

    def __init__(self, raw: bytes) -> None:
        """Wrap the file's bytes."""
        super().__init__(raw)
        self.bytes_read = 0

    @override
    def read(self, size: int | None = -1, /) -> bytes:
        data = super().read(size)
        self.bytes_read += len(data)
        return data

    @override
    def readinto(self, buffer: Buffer, /) -> int:
        count = super().readinto(buffer)
        self.bytes_read += count
        return count


def nexus_bytes(*, compressed: bool = False) -> bytes:
    """Build a NeXus file: one NXdata signal (scan by energy) with an energy axis.

    Returns:
        bytes: The file, 16 MiB when contiguous; ``compressed`` makes it one gzip chunk.
    """
    buffer = io.BytesIO()
    rng = np.random.default_rng(7)
    energy = np.linspace(7100.0, 7200.0, _N_ENERGY)
    counts = rng.normal(size=(_N_SCAN, _N_ENERGY))
    with h5py.File(buffer, "w") as file:
        entry = file.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry.create_dataset("title", data="Fe K-edge")
        data = entry.create_group("data")
        data.attrs["NX_class"] = "NXdata"
        data.attrs["signal"] = "counts"
        data.attrs["axes"] = [".", "energy"]
        axis = data.create_dataset("energy", data=energy)
        axis.attrs["units"] = "eV"
        if compressed:
            signal = data.create_dataset(
                "counts", data=counts, chunks=counts.shape, compression="gzip"
            )
        else:
            signal = data.create_dataset("counts", data=counts)
        signal.attrs["units"] = "counts"
    return buffer.getvalue()


@pytest.fixture(scope="module")
def nexus() -> bytes:
    """Build the contiguous NeXus file once.

    Returns:
        bytes: The file.
    """
    return nexus_bytes()


def _slab(scan: int | None = 3, stop: int | None = None) -> HyperslabOptions:
    """Make the options that cut one scan out of the signal.

    Returns:
        HyperslabOptions: Index ``scan``, then ``0:stop`` on the energy axis.
    """
    first = Index(at=scan) if scan is not None else Span()
    return HyperslabOptions(dataset=_SIGNAL, selection=(first, Span(start=0, stop=stop)))


def test_explain_lists_the_nxdata_signal_and_shape_reading_under_one_percent(nexus: bytes) -> None:
    """The signal and its shape are listed, and the arrays are not read."""
    stream = CountingStream(nexus)
    explained = data_explain(stream)
    assert stream.bytes_read < len(nexus) // 100
    assert explained.n_bytes == len(nexus)
    (signal,) = explained.signals
    assert signal.group == "/entry/data"
    assert signal.signal == _SIGNAL
    assert signal.shape == (_N_SCAN, _N_ENERGY)
    assert signal.dtype == "float64"
    assert signal.axes == (None, "/entry/data/energy")
    by_path = {node.path: node for node in explained.nodes}
    assert by_path["/entry/data"].nx_class == "NXdata"
    assert by_path["/entry/data/counts"].shape == (_N_SCAN, _N_ENERGY)
    assert {a.name: a.value for a in by_path["/entry/data/energy"].attributes} == {"units": "eV"}


def test_explain_gives_a_leading_preview_of_every_numeric_dataset(nexus: bytes) -> None:
    """Previews are the first points as text, never the whole array."""
    nodes = {node.path: node for node in data_explain(io.BytesIO(nexus), preview_points=3).nodes}
    energy = np.linspace(7100.0, 7200.0, _N_ENERGY)[:3]
    assert nodes["/entry/data/energy"].preview == tuple(repr(float(v)) for v in energy)
    assert len(nodes["/entry/data/counts"].preview or ()) == 3
    assert nodes["/entry/title"].preview is None
    assert nodes["/entry"].preview is None


def test_explain_skips_the_preview_of_a_chunk_that_would_be_decompressed_whole() -> None:
    """A one-chunk compressed signal gets no preview, so no chunk is read."""
    raw = nexus_bytes(compressed=True)
    stream = CountingStream(raw)
    explained = data_explain(stream)
    counts = next(node for node in explained.nodes if node.path == _SIGNAL)
    assert counts.preview is None
    assert counts.compression == "gzip"
    assert counts.chunks == (_N_SCAN, _N_ENERGY)
    assert stream.bytes_read < len(raw) // 100


def test_explain_does_not_follow_links_and_stops_on_a_hard_link_cycle() -> None:
    """Soft and external links are listed, never opened; a cycle of hard links ends."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        group = file.create_group("a")
        group["back"] = file
        file["soft"] = h5py.SoftLink("/a")
        file["external"] = h5py.ExternalLink("other.h5", "/x")
    nodes = {node.path: node for node in data_explain(buffer).nodes}
    assert nodes["/soft"].kind == "soft_link"
    assert nodes["/soft"].target == "/a"
    assert nodes["/external"].kind == "external_link"
    assert nodes["/external"].target is None
    assert nodes["/a/back"].kind == "group"
    assert "/a/back/a" not in nodes


def test_explain_refuses_a_file_over_the_byte_cap_before_opening_it(nexus: bytes) -> None:
    """The byte cap is checked on the stream size, and the message names the cap option."""
    stream = CountingStream(nexus)
    problem, step = refusal(lambda: data_explain(stream, max_bytes=len(nexus) - 1))
    assert "max_bytes" in problem or "max_bytes" in step
    assert stream.bytes_read == 0
    with pytest.raises(Hdf5TooLargeError):
        data_explain(io.BytesIO(nexus), max_bytes=1)


def test_hdf4_and_other_bytes_are_refused_with_a_typed_error() -> None:
    """An HDF4 file is named as unsupported; any other bytes are not HDF5."""
    hdf4 = b"\x0e\x03\x13\x01" + bytes(512)
    problem, step = refusal(lambda: data_explain(io.BytesIO(hdf4)))
    assert "HDF4" in problem
    assert "HDF5" in step
    problem, _ = refusal(lambda: data_explain(io.BytesIO(b"1.0 2.0\n3.0 4.0\n")))
    assert "not HDF5" in problem
    refusal(lambda: read_hyperslab(io.BytesIO(hdf4), path=_PATH, options=_slab()))
    readme = (Path(__file__).resolve().parents[1] / "src/spectrafit/reading/README.md").read_text(
        encoding="utf-8"
    )
    assert "**HDF4.**" in readme


def test_a_truncated_file_gives_a_read_error_not_a_library_error(nexus: bytes) -> None:
    """A file cut inside its tree raises `ReadError`, not the library's own error."""
    with pytest.raises(ReadError):
        data_explain(io.BytesIO(nexus[:2048]))


def test_the_same_hyperslab_reproduces_the_same_dataset_record(nexus: bytes) -> None:
    """One selection read twice gives one content hash, and holds the slab."""
    first = read_hyperslab(io.BytesIO(nexus), path=_PATH, options=_slab(scan=5, stop=200))
    second = read_hyperslab(io.BytesIO(nexus), path=_PATH, options=_slab(scan=5, stop=200))
    assert content_hash(first) == content_hash(second)
    expected = np.random.default_rng(7).normal(size=(_N_SCAN, _N_ENERGY))[5, :200]
    assert np.array_equal(first.values, expected)
    assert np.array_equal(first.axis, np.linspace(7100.0, 7200.0, _N_ENERGY)[:200])
    assert (first.axis_unit, first.value_unit) == ("eV", "counts")
    assert first.source.path == _PATH


def test_the_selection_is_read_time_metadata_and_changes_the_dataset_record(nexus: bytes) -> None:
    """The selection is a metadata item, so another one is another record."""
    one = read_hyperslab(io.BytesIO(nexus), path=_PATH, options=_slab(scan=5, stop=200))
    other = read_hyperslab(io.BytesIO(nexus), path=_PATH, options=_slab(scan=6, stop=200))
    items = {item.key: item for item in one.metadata.items}
    assert items["hdf5_dataset"].value == _SIGNAL
    assert items["hdf5_selection"].value == "5,0:200:1"
    assert items["hdf5_selection"].source == "reader_derived"
    assert items["hdf5_axis"].value == "/entry/data/energy"
    assert content_hash(one) != content_hash(other)


def test_equivalent_selections_normalise_to_one_record(nexus: bytes) -> None:
    """``-1`` and the explicit last index, ``None`` and the length, are equal."""
    explicit = HyperslabOptions(
        dataset=_SIGNAL, selection=(Index(at=_N_SCAN - 1), Span(start=0, stop=_N_ENERGY, step=1))
    )
    implicit = HyperslabOptions(dataset=_SIGNAL, selection=(Index(at=-1), Span()))
    a = read_hyperslab(io.BytesIO(nexus), path=_PATH, options=explicit)
    b = read_hyperslab(io.BytesIO(nexus), path=_PATH, options=implicit)
    assert content_hash(a) == content_hash(b)
    strided = [Span(step=100), Span(start=0, stop=1001, step=100)]
    reads = [HyperslabOptions(dataset=_SIGNAL, selection=(Index(at=0), span)) for span in strided]
    first, second = (read_hyperslab(io.BytesIO(nexus), path=_PATH, options=o) for o in reads)
    assert content_hash(first) == content_hash(second)
    assert len(first.values) == 11


@pytest.mark.parametrize(
    "options",
    [
        HyperslabOptions(dataset=_SIGNAL, selection=(Span(),)),
        HyperslabOptions(dataset=_SIGNAL, selection=(Span(), Span())),
        HyperslabOptions(dataset=_SIGNAL, selection=(Index(at=0), Index(at=0))),
        HyperslabOptions(dataset="/entry/nothing", selection=(Span(),)),
        HyperslabOptions(dataset="/entry/data", selection=(Span(),)),
        HyperslabOptions(dataset=_SIGNAL, selection=(Index(at=_N_SCAN), Span(start=0, stop=10))),
        HyperslabOptions(dataset=_SIGNAL, selection=(Index(at=0), Span(start=10, stop=10))),
    ],
    ids=["rank", "two spans", "no span", "missing", "group", "off the end", "empty"],
)
def test_a_bad_selection_is_refused(nexus: bytes, options: HyperslabOptions) -> None:
    """Wrong rank, no span, two spans, a missing dataset and an index off the end are refused."""
    with pytest.raises(ReadError):
        read_hyperslab(io.BytesIO(nexus), path=_PATH, options=options)


def test_a_hyperslab_over_the_point_cap_is_refused(nexus: bytes) -> None:
    """More points than `max_points` are refused with the option named."""
    options = HyperslabOptions(
        dataset=_SIGNAL, selection=(Index(at=0), Span(start=0, stop=100)), max_points=10
    )
    with pytest.raises(Hdf5TooLargeError) as caught:
        read_hyperslab(io.BytesIO(nexus), path=_PATH, options=options)
    assert "max_points" in str(caught.value)


def test_a_signal_without_axes_gets_an_index_axis() -> None:
    """A plain dataset outside NXdata has the point index as axis, unit ``index``."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(5.0))
    options = HyperslabOptions(dataset="/y", selection=(Span(),), value_unit="1")
    signal = read_hyperslab(buffer, path=_PATH, options=options)
    assert signal.axis_unit == "index"
    assert signal.value_unit == "1"
    assert list(signal.axis) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert "hdf5_axis" not in {item.key for item in signal.metadata.items}


def _with_units(axis: str | bytes | float | None, value: str | bytes | float | None) -> io.BytesIO:
    """Build an NXdata signal whose two datasets state the given units; None states nothing.

    Returns:
        io.BytesIO: The file.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        data = file.create_group("data")
        data.attrs["signal"] = "y"
        data.attrs["axes"] = ["energy"]
        for name, unit in (("energy", axis), ("y", value)):
            dataset = data.create_dataset(name, data=np.arange(5.0))
            if unit is not None:
                dataset.attrs["units"] = unit
    return buffer


def _read_units(
    file: io.BytesIO, axis_unit: str | None = None, value_unit: str | None = None
) -> tuple[str, str]:
    options = HyperslabOptions(
        dataset="/data/y", selection=(Span(),), axis_unit=axis_unit, value_unit=value_unit
    )
    signal = read_hyperslab(file, path=_PATH, options=options)
    return signal.axis_unit, signal.value_unit


@pytest.mark.parametrize("stated", [None, "", " ", 3.0], ids=["none", "empty", "blank", "number"])
def test_a_file_without_units_is_refused_and_names_both_fields(stated: str | float | None) -> None:
    file = _with_units(stated, stated)
    problem, next_step = refusal(lambda: _read_units(file))
    assert problem == (
        "the file states no unit for axis_unit ('/data/energy' has no units attribute) and "
        "value_unit ('/data/y' has no units attribute)"
    )
    assert '"1" for a dimensionless quantity' in next_step
    assert _read_units(file, "eV", "1") == ("eV", "1")


@pytest.mark.parametrize(
    ("in_file", "given", "expected"),
    [
        ("eV", None, "eV"),
        (b"eV", "eV", "eV"),
        ("eV", "keV", None),
        (None, "keV", "keV"),
        (None, None, None),
    ],
    ids=["file", "both-agree", "both-differ", "option", "neither"],
)
@pytest.mark.parametrize("field", ["axis_unit", "value_unit"])
def test_the_unit_comes_from_the_file_or_the_options_and_never_from_a_default(
    field: str, in_file: str | bytes | None, given: str | None, expected: str | None
) -> None:
    """The decision table of `_settled_units`, for each field; None as result is a refusal."""
    is_axis = field == "axis_unit"
    file = _with_units(in_file, "counts") if is_axis else _with_units("eV", in_file)
    units = (given, None) if is_axis else (None, given)
    if expected is None:
        problem, _ = refusal(lambda: _read_units(file, *units))
        assert field in problem
        assert ("value_unit" if is_axis else "axis_unit") not in problem
    else:
        assert _read_units(file, *units) == ((expected, "counts") if is_axis else ("eV", expected))


def test_an_empty_unit_in_the_options_is_no_unit() -> None:
    for field in ("axis_unit", "value_unit"):
        with pytest.raises(ValidationError, match=field):
            HyperslabOptions.model_validate({"dataset": "/y", "selection": [{}], field: ""})


def test_external_and_virtual_storage_is_refused_on_read() -> None:
    """A dataset whose bytes live in another file is refused, so no path is ever opened."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("raw", shape=(4,), dtype="f8", external=[("elsewhere.bin", 0, 32)])
        layout = h5py.VirtualLayout(shape=(4,), dtype="f8")
        layout[:] = h5py.VirtualSource("elsewhere.h5", "/y", shape=(4,))
        file.create_virtual_dataset("virtual", layout, fillvalue=0.0)
    for name in ("raw", "virtual"):
        options = HyperslabOptions(dataset=f"/{name}", selection=(Span(),))
        problem, _ = refusal(
            lambda options=options: read_hyperslab(buffer, path=_PATH, options=options)
        )
        assert "another file" in problem
    nodes = {node.path: node for node in data_explain(buffer).nodes}
    assert nodes["/raw"].preview is None
    assert nodes["/virtual"].preview is None


def test_without_the_hdf5_extra_a_typed_error_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """No h5py gives `Hdf5ExtraMissingError`, naming the extra to install."""
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(Hdf5ExtraMissingError) as raised:
        data_explain(io.BytesIO(b"\x89HDF\r\n\x1a\n"))
    assert isinstance(raised.value, SpectraFitError)
    assert isinstance(raised.value, ImportError)
    assert "pip install 'spectrafit[hdf5]'" in raised.value.next_step
    assert "h5py" in raised.value.problem


def test_importing_the_read_unit_does_not_import_h5py() -> None:
    """The default install works: ``import spectrafit.reading`` leaves h5py out of the process."""
    code = "import sys, spectrafit.reading; sys.exit(int('h5py' in sys.modules))"
    done = subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-I", "-c", code], check=False, capture_output=True
    )
    assert done.returncode == 0, done.stderr.decode()


def test_many_hard_links_to_one_dataset_describe_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attributes are read once; every other link names the first.

    A later link is a node of the same kind with ``same_as`` set to the first path and no
    attributes or preview, so hard links cannot multiply the attributes of the reply.

    The 1 MiB attribute is not read at all: its shape is checked before the read.
    """
    dataset_attributes = (("big", np.zeros(2**17)), ("units", "eV"))
    buffer = io.BytesIO()
    with h5py.File(buffer, "w", libver="latest") as file:
        dataset = file.create_dataset("y", data=np.arange(3.0))
        dataset.attrs.update(dict(dataset_attributes))
        for number in range(500):
            file[f"g/l{number}"] = dataset
    single = io.BytesIO()
    with h5py.File(single, "w", libver="latest") as file:
        file.create_dataset("y", data=np.arange(3.0)).attrs.update(dict(dataset_attributes))
    read: list[str] = []
    original = h5py.AttributeManager.__getitem__

    def counted(self: h5py.AttributeManager, name: str) -> object:
        read.append(name)
        return original(self, name)

    monkeypatch.setattr(h5py.AttributeManager, "__getitem__", counted)
    nodes = data_explain(buffer).nodes
    assert read.count("units") == 1
    assert "big" not in read
    (expected,) = (n for n in data_explain(single).nodes if n.path == "/y")
    assert expected.attributes[0].value == "<array (131072,) float64>"
    (first,) = (node for node in nodes if node.path == "/g/l0")
    assert first == expected.model_copy(update={"path": "/g/l0"})
    links = [node for node in nodes if node.path.startswith("/g/") and node.path != "/g/l0"]
    assert len(links) == 499
    assert all(node.same_as == "/g/l0" and node.attributes == () for node in links)
    assert all(node.kind == "dataset" and node.shape == (3,) for node in links)


@pytest.fixture
def linked() -> bytes:
    """Build NXdata groups ``/entry/<kind>`` whose ``signal`` and ``axes`` are ``"s/x"``.

    ``s`` is a soft or external link to ``/entry/real``; h5py resolves an external link of a
    stream in the same stream, so a plain h5py read would follow both.

    Returns:
        bytes: The file.
    """
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("entry/real/x", data=np.arange(4.0))
        links = {
            "soft": h5py.SoftLink("/entry/real"),
            "external": h5py.ExternalLink("other.h5", "/entry/real"),
        }
        for kind, link in links.items():
            group = file.create_group(f"entry/{kind}")
            group.attrs.update({"NX_class": "NXdata", "signal": "s/x", "axes": ["s/x"]})
            group.create_dataset("y", data=np.arange(4.0) + 1.0)
            group["s"] = link
            group["sx"] = h5py.SoftLink("/entry/real/x")
    return buffer.getvalue()


@pytest.mark.parametrize("kind", ["soft", "external"])
def test_no_link_is_followed_in_a_middle_component_of_a_file_name(linked: bytes, kind: str) -> None:
    """The ``signal`` and ``axes`` names are opened component by component."""
    assert all(s.group != f"/entry/{kind}" for s in data_explain(io.BytesIO(linked)).signals)
    options = HyperslabOptions(dataset=f"/entry/{kind}/y", selection=(Span(),))
    problem, _ = refusal(lambda: read_hyperslab(io.BytesIO(linked), path=_PATH, options=options))
    assert "behind a link" in problem


@pytest.mark.parametrize("name", ["soft/s/x", "external/s/x", "soft/sx"])
def test_the_dataset_path_of_a_hyperslab_follows_no_link(linked: bytes, name: str) -> None:
    """A soft or external link anywhere on the dataset path, middle or last, is refused."""
    options = HyperslabOptions(dataset=f"/entry/{name}", selection=(Span(),))
    with pytest.raises(ReadError):
        read_hyperslab(io.BytesIO(linked), path=_PATH, options=options)


def _run_at(cap: str, nexus: bytes, limit: int) -> None:
    """Run the reader with one cap set to ``limit``."""
    match cap:
        case "bytes":
            data_explain(io.BytesIO(nexus), max_bytes=limit)
        case "nodes":
            data_explain(io.BytesIO(nexus), max_nodes=limit)
        case "attributes":
            buffer = io.BytesIO()
            with h5py.File(buffer, "w") as file:
                file.attrs.update({f"a{number}": number for number in range(5)})
            data_explain(buffer, max_attributes=limit)
        case _:
            options = _slab(stop=100).model_copy(update={"max_points": limit})
            read_hyperslab(io.BytesIO(nexus), path=_PATH, options=options)


@pytest.mark.parametrize("cap", ["bytes", "nodes", "attributes", "points"])
def test_every_cap_admits_its_limit_and_refuses_one_more(nexus: bytes, cap: str) -> None:
    """At the cap the read passes; one byte, node, attribute or point more is refused."""
    at = {"bytes": len(nexus), "nodes": 6, "attributes": 5, "points": 100}[cap]
    _run_at(cap, nexus, at)
    option = {"bytes": "max_bytes", "points": "max_points", "attributes": "max_attributes"}.get(
        cap, "max_nodes"
    )
    with pytest.raises(Hdf5TooLargeError, match=option):
        _run_at(cap, nexus, at - 1)


def test_a_preview_at_the_byte_budget_is_shown_and_one_point_more_is_none() -> None:
    """`PREVIEW_MAX_BYTES` of contiguous float64 is previewed; one point more gives None."""
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        file.create_dataset("y", data=np.arange(10_000.0))
    at = PREVIEW_MAX_BYTES // 8
    (node,) = (n for n in data_explain(buffer, preview_points=at).nodes if n.path == "/y")
    assert len(node.preview or ()) == at
    (over,) = (n for n in data_explain(buffer, preview_points=at + 1).nodes if n.path == "/y")
    assert over.preview is None


@pytest.mark.parametrize(
    ("data", "size", "plain"),
    [
        (b"\x01\x05\x02\x06\x03\x07\x04\x08", 4, b"\x01\x02\x03\x04\x05\x06\x07\x08"),
        (b"abcdef", 4, b"abcdef"),
        (b"\x01\x03\x02\x04z", 2, b"\x01\x02\x03\x04z"),
        (b"abc", 1, b"abc"),
        (b"abc", 4, b"abc"),
        (b"", 8, b""),
    ],
)
def test_the_shuffle_filter_is_undone_item_by_item(data: bytes, size: int, plain: bytes) -> None:
    """The bytes of each position go back to their items; a tail short of one item stays."""
    assert nexus_module._unshuffle(data, size) == plain  # noqa: SLF001  # the filter before decoding


def test_a_damaged_file_says_to_export_it_again() -> None:
    """A library error that is no failed allocation is a refusal with a next step."""
    with pytest.raises(ReadError) as refused:
        nexus_module._library_failure(OSError("bad symbol table node signature"))  # noqa: SLF001  # the mapping
    assert "re-export the file" in refused.value.next_step
