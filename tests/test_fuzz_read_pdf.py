"""Fuzz the PDF table reader: tables or a documented refusal, within the read's bounds.

The documented refusals are `ReadError`, `PdfTooLargeError`, `PdfProcessError` and
`OcrEngineMissingError`. The seeds are the hand-written tables, a rasterised table (so the
page goes to the render child) and the hostile PDFs of
`tests/pdf_attacks.py` (such as loops, oversized numbers, broken page trees and glyph floods) at
small sizes; Hypothesis changes
bytes of a seed, cuts it, or draws arbitrary bytes. The text layer is read in its child, so a
seed that loops in pdfminer costs the deadline of `_OPTIONS`. The OCR engine is replaced by an
empty reading, so a page that needs OCR is still rendered by PDFium in its child process and no
tesseract is needed. The Hypothesis generators carry the ``fuzz`` marker
(`poe fuzz`); the fixed inputs at the end keep running in the main gate.

A read through its children costs about 0.35 s, so those tests run 40 examples in every profile.
The ``_in_one_worker`` tests draw the same three kinds of input and run the examples of the
profile, 500 or 10 000 (`tests/conftest.py`), on the code that parses the bytes in one interpreter
(`tests.pdf_worker`). The seeds of `_COSTLY` stay out of them: each costs seconds there
and ends in the kill, so it would check nothing.
"""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.fuzz_inputs import isolated, seed_files, seed_id, seeds
from tests.hdf5_worker import Hdf5Worker
from tests.pdf_attacks import (
    ATTACKS,
    broken_tree_xref,
    cid_widths,
    glyphs_grid,
    glyphs_line,
    glyphs_random,
    glyphs_same,
    glyphs_tall,
    grid_pages,
    inline_bomb,
    inline_filter_id,
    inline_nospace,
    inline_space,
    ocr_noise,
    predictor_big,
    tounicode_flood,
    tounicode_range,
    untyped_kid,
    xref_index,
)
from tests.pdf_fixtures import rasterised, table_pdf
from tests.pdf_worker import DEADLINE_S, pdf_program

from spectrafit.reading import (
    OcrEngineMissingError,
    PdfProcessError,
    PdfTable,
    PdfTableOptions,
    PdfTooLargeError,
    ReadError,
    read_pdf_tables,
)
from spectrafit.reading import pdf_tables as module

pytestmark = []
fuzz = pytest.mark.fuzz

_OPTIONS: Final = PdfTableOptions(
    deadline_s=3,
    render_deadline_s=3,
    render_memory_bytes=256 * 2**20,
    text_memory_bytes=256 * 2**20,
    max_decoded_bytes=2**20,
    max_content_bytes=2**20,
    max_pixels=10**7,
    resolution=72,
)
"""Small bounds, so one example costs at most a few seconds and a few hundred MiB."""

_REFUSALS: Final = (ReadError, PdfTooLargeError, PdfProcessError, OcrEngineMissingError)

_ENGINE: Final = module.OcrEngine(name="none", version="0", language="eng", data_sha256=None)


def _seeds() -> dict[str, bytes]:
    """Return the seed documents by name.

    Returns:
        dict[str, bytes]: The kept files of ``tests/fuzz-seeds/pdf``, the tables,
            a rasterised table and the small hostile PDFs.
    """
    small = {
        "inline_bomb": inline_bomb(64),
        "untyped_kid": untyped_kid(64),
        "cid_widths": cid_widths(2_000_000),
        "tounicode_range": tounicode_range(2_000_000),
        "tounicode_flood": tounicode_flood(1),
        "xref_index": xref_index(100_000),
        "inline_nospace": inline_nospace(2),
        "glyphs_random": glyphs_random(3000),
        "glyphs_line": glyphs_line(3000),
        "glyphs_same": glyphs_same(3000),
        "glyphs_tall": glyphs_tall(3000),
        "glyphs_grid": glyphs_grid(3000),
        "inline_space": inline_space(1),
        "inline_filter_id": inline_filter_id(1),
        "broken_tree_xref": broken_tree_xref(10_000),
        "ocr_noise": ocr_noise(500),
        "predictor_big": predictor_big(1),
        "grid_pages": grid_pages(3, 200, 10),
    }
    hostile = {name: small.get(name) or build() for name, build in ATTACKS.items()}
    controls = {
        "inline_filter_id_spaced": inline_filter_id(1, spaced=True),
        "broken_tree_xref_shifted": broken_tree_xref(10_000, shifted=True),
    }
    kept = {f"kept_{number}": data for number, data in enumerate(seeds("pdf"))}
    tables = {"ruled": table_pdf("ruled"), "unruled": table_pdf("unruled")}
    tables["rasterised"] = rasterised(table_pdf("ruled"))
    return {**kept, **tables, **hostile, **controls}


_SEEDS: Final = _seeds()


_COSTLY: Final = frozenset(
    {
        "annotation_dag",
        "page_loop",
        "pattern_dag",
        "ref_loop",
        "ref_ring",
        "tounicode_range",
        "untyped_kid",
    }
)
"""Seeds that loop or take seconds to parse; they run through the children only."""

_WORKER: Final = Hdf5Worker(pdf_program(_OPTIONS), deadline_s=DEADLINE_S)


@pytest.fixture(scope="module", autouse=True)
def _worker() -> Iterator[None]:
    """End the shared interpreter after the last test of this file.

    Yields:
        None: While the tests run.
    """
    yield
    _WORKER.close()


@pytest.fixture(autouse=True)
def _no_ocr_engine() -> Iterator[None]:
    """Replace tesseract by an empty reading for every test of this module.

    Yields:
        None: While the test runs.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_ocr_engine", lambda *_: ("none", _ENGINE))
        patch.setattr(module, "_run", lambda *_: b"")
        yield


@isolated
def _check(data: bytes) -> None:
    """Read bytes and require tables or a documented refusal within the read's bounds.

    Args:
        data (bytes): The bytes.
    """
    start = time.monotonic()
    try:
        tables = read_pdf_tables(data, _OPTIONS)
    except _REFUSALS:
        tables = ()
    assert all(isinstance(table, PdfTable) for table in tables)
    assert time.monotonic() - start < _OPTIONS.deadline_s + _OPTIONS.render_deadline_s + 5


_FUZZ: Final = settings(
    deadline=None, max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
"""The settings of the tests through the children."""

_PROFILE: Final = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
"""The settings of the tests in one worker: the examples of the loaded profile."""

_FLIPS: Final = st.lists(st.tuples(st.integers(0, 10**6), st.integers(0, 255)), max_size=16)
_CUTS: Final = st.integers(0, 10**6)
_RAW: Final = st.binary(max_size=4096).map(lambda tail: b"%PDF-1.7\n" + tail)


def _changed(data: bytes, flips: list[tuple[int, int]]) -> bytes:
    """Change bytes of a document.

    Args:
        data (bytes): The document.
        flips (list[tuple[int, int]]): Position, taken modulo the length, and new value.

    Returns:
        bytes: The changed document.
    """
    changed = bytearray(data)
    for at, value in flips:
        changed[at % len(changed)] = value
    return bytes(changed)


def _cut(data: bytes, cut: int) -> bytes:
    """Cut a document.

    Args:
        data (bytes): The document.
        cut (int): The length, taken modulo the length of the document plus one.

    Returns:
        bytes: The first bytes of the document.
    """
    return data[: cut % (len(data) + 1)]


@isolated
def _check_in_worker(data: bytes) -> None:
    """Parse bytes in the shared interpreter and require that nothing untyped is raised.

    Args:
        data (bytes): The bytes.
    """
    failure = _WORKER.failure("pdf_tables", data)
    assert not failure, failure


@fuzz
@_FUZZ
@given(seed=st.sampled_from(sorted(_SEEDS)), flips=_FLIPS)
def test_changed_bytes(seed: str, flips: list[tuple[int, int]]) -> None:
    """Bytes of a seed changed at random positions."""
    _check(_changed(_SEEDS[seed], flips))


@fuzz
@_FUZZ
@given(seed=st.sampled_from(sorted(_SEEDS)), cut=_CUTS)
def test_cut_documents(seed: str, cut: int) -> None:
    """A seed cut at a random length."""
    _check(_cut(_SEEDS[seed], cut))


@fuzz
@_PROFILE
@given(seed=st.sampled_from(sorted(_SEEDS.keys() - _COSTLY)), flips=_FLIPS)
def test_changed_bytes_in_one_worker(seed: str, flips: list[tuple[int, int]]) -> None:
    _check_in_worker(_changed(_SEEDS[seed], flips))


@fuzz
@_PROFILE
@given(seed=st.sampled_from(sorted(_SEEDS.keys() - _COSTLY)), cut=_CUTS)
def test_cut_documents_in_one_worker(seed: str, cut: int) -> None:
    _check_in_worker(_cut(_SEEDS[seed], cut))


@fuzz
@_PROFILE
@given(data=_RAW)
def test_raw_bytes_in_one_worker(data: bytes) -> None:
    _check_in_worker(data)


def test_the_worker_parses_a_table() -> None:
    """The stand-in for the two children reads and renders a good document."""
    assert _SEEDS.keys() >= _COSTLY
    assert _WORKER.answer("pdf_tables", _SEEDS["ruled"]) == ""


@fuzz
@_FUZZ
@given(data=_RAW)
def test_raw_bytes(data: bytes) -> None:
    """Arbitrary bytes after a PDF header."""
    _check(data)


@fuzz
@pytest.mark.parametrize("path", seed_files("pdf"), ids=seed_id)
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    _check(path.read_bytes())


@pytest.mark.parametrize("name", sorted(_SEEDS))
def test_fixed_inputs(name: str) -> None:
    """Every seed, whole and cut in half, reads or is refused within the bounds."""
    _check(_SEEDS[name])
    _check(_SEEDS[name][: len(_SEEDS[name]) // 2])
