"""An MCP tool result stays small: a summary and pages, an image for a preview.

The unit tests at the top hold the rules of `spectrafit.mcp._bounds` and `_preview` against
numpy and against a naive reassembly of the pages. The tests with a client call the generated
tools on a golden signal of 1e6 points, the largest grid a signal may have, and measure what the
client receives with the `wire_bytes` below, which does not use the code under test.
"""

import asyncio
import base64
import hashlib
import json
import math
import shutil
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import rfc8785
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.client.transports import FastMCPTransport
from fastmcp.exceptions import MCPError
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp_types import ImageContent, TextContent, TextResourceContents
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from pydantic_core import to_json
from tests.agent_proposals import file_tool_proposal
from tests.canonical_memo import (
    CanonicalMemo,
    remember_fit_parts,
    remember_stored_signals,
    write_canonical,
)
from tests.mcp_new_tools import tools_called_elsewhere
from tests.mcp_pages import rebuild
from tests.prep_signals import prepared, raw
from tests.step_examples import StepExample, examples_of_new_kinds, filled

import spectrafit as sf
from spectrafit.mcp import _bounds, build_server
from spectrafit.mcp._adapter import _Bounds, _register_result_pages
from spectrafit.mcp._bounds import (
    CACHE_SIZE,
    MAX_IMAGE_BYTES,
    MAX_INLINE_BYTES,
    PAGE_POINTS,
    OversizeSummary,
    ResultCache,
    ResultNotFoundError,
    ResultPage,
    bound,
    compact_json,
    content_id_of,
    page_of,
    read_page,
    split,
    summarise,
)
from spectrafit.mcp._preview import RESOLUTIONS, preview_png
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.steps import Unit, registered_steps
from spectrafit.steps.paths import PathPolicy
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

pytestmark = [pytest.mark.anyio]

type Tree = dict[str, JsonValue]
type Step = dict[str, JsonValue]

GOLDEN_POINTS: Final = 1_000_000
"""The golden signal: the most points a grid may have (`MAX_GRID_POINTS`)."""

PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
SIGMA: Final = 0.5
SHIFT_PS: Final = 0.5


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def wire_bytes(result: object) -> int:
    """Measure what a client receives of a tool result: the structured JSON and the text blocks.

    The measure is that of the size limit on tool results. It is written
    here, not taken from the code under test: pydantic's JSON, which writes the message.
    A text block counts as it stands in the
    message, a JSON string with its quotes and escapes; image blocks have their own budget and
    are left out.

    Args:
        result (object): A `CallToolResult` of the client.

    Returns:
        int: The bytes of the structured content in compact JSON plus those of every text.
    """
    structured = getattr(result, "structured_content", None)
    texts = [b.text for b in getattr(result, "content", []) if isinstance(b, TextContent)]

    def sent(value: object) -> int:
        return len(to_json(value))

    return (0 if structured is None else sent(structured)) + sum(sent(text) for text in texts)


def assert_inline(result: object) -> None:
    """Fail when a result carries more than the inline budget.

    Args:
        result (object): A `CallToolResult` of the client.
    """
    size = wire_bytes(result)
    assert size <= 65_536, f"{size} bytes inline, more than 65536"


def _points(page: _bounds.ResultPage) -> int:
    return sum(len(piece.values) for piece in page.slices if piece.array or piece.values)


def _array(result: _bounds.PagedResult, pointer: str) -> list[_bounds.Scalar]:
    """Put the pages of one array back together by the pointers of the slices.

    Args:
        result (_bounds.PagedResult): The cut output.
        pointer (str): The array's JSON pointer.

    Returns:
        list[_bounds.Scalar]: The values, checked to follow each other without a gap.
    """
    pieces = [
        piece
        for number in range(result.n_pages)
        for piece in page_of(result, number).slices
        if piece.path == pointer
    ]
    values: list[_bounds.Scalar] = []
    for piece in pieces:
        assert piece.start == len(values)
        values.extend(piece.values)
    return values


@pytest.mark.parametrize(
    ("n", "pages"),
    [
        (0, 1),
        (1, 1),
        (PAGE_POINTS - 1, 1),
        (PAGE_POINTS, 1),
        (PAGE_POINTS + 1, 2),
        (2 * PAGE_POINTS - 1, 2),
        (2 * PAGE_POINTS, 2),
        (2 * PAGE_POINTS + 1, 3),
    ],
)
def test_pages_hold_at_most_10000_points_and_make_the_array_again(n: int, pages: int) -> None:
    """One-digit values, so the 10 000 points bind before the 65 536 bytes do."""
    values = np.random.default_rng(n).integers(0, 10, size=n)
    result = split({"v": values.tolist()}, "sha256:" + "0" * 64)
    assert result.n_points == n
    assert result.n_pages == pages == max(1, math.ceil(n / 10_000))
    held = [_points(page_of(result, number)) for number in range(pages)]
    assert max(held) <= 10_000
    assert sum(held) == n
    assert held[:-1] == [10_000] * (pages - 1)
    assert np.array_equal(np.array(_array(result, "/v")), values)


def test_a_page_beyond_the_last_is_refused_with_the_range() -> None:
    result = split({"v": [1.0] * (PAGE_POINTS + 1)}, "sha256:" + "0" * 64)
    assert page_of(result, 1).page == 1
    for page in (-1, 2):
        with pytest.raises(ResultNotFoundError) as caught:
            page_of(result, page)
        assert str(caught.value) == (
            f"page {page} is not a page of this result, which has 2. "
            "Next step: ask for a page from 0 to 1."
        )


def test_the_summary_carries_the_id_the_count_and_the_extremes_of_numpy() -> None:
    values = np.random.default_rng(3).normal(size=25_000)
    axis = np.linspace(-4.0, 9.0, 25_000)
    tree: Tree = {"signal": {"axis": axis.tolist(), "values": values.tolist(), "unit": "eV"}}
    text = compact_json(tree)
    result = split(tree, content_id_of(text))
    summary = summarise(result, size_bytes=len(text.encode()), uri_prefix="prep")
    assert summary.content_id == "sha256:" + __import__("hashlib").sha256(text.encode()).hexdigest()
    assert summary.n_points == 50_000
    assert summary.min == min(values.min(), axis.min())
    assert summary.max == max(values.max(), axis.max())
    assert summary.page_size == 10_000
    assert summary.n_pages == len([page_of(result, n) for n in range(summary.n_pages)])
    assert summary.n_pages >= max(5, math.ceil(len(text.encode()) / 65_536))
    assert summary.uri == f"spectrafit://prep/result/{summary.content_id}/{{page}}"
    by_path = {info.path: info for info in summary.arrays}
    assert by_path["/signal/axis"].min == axis.min()
    assert by_path["/signal/values"].max == values.max()
    assert by_path["/signal/values"].n_points == 25_000
    assert summary.omitted_arrays == 0


def test_the_extremes_skip_text_booleans_and_null() -> None:
    result = split({"v": [False, 3, 4.5, None, "s"]}, "sha256:" + "0" * 64)
    summary = summarise(result, size_bytes=1, uri_prefix="fit")
    assert (summary.n_points, summary.min, summary.max) == (5, 3.0, 4.5)
    none = summarise(
        split({"v": ["a", None]}, "sha256:" + "0" * 64), size_bytes=1, uri_prefix="fit"
    )
    assert (none.n_points, none.min, none.max) == (2, None, None)


def test_the_summary_lists_the_eight_largest_arrays_and_counts_the_rest() -> None:
    tree: Tree = {f"a{n:02d}": list(range(n + 1)) for n in range(11)}
    summary = summarise(split(tree, "sha256:" + "0" * 64), size_bytes=1, uri_prefix="fit")
    assert [info.n_points for info in summary.arrays] == [11, 10, 9, 8, 7, 6, 5, 4]
    assert summary.omitted_arrays == 3


KEYS: Final = "xy0/~"
"""Key letters of the round trip: a digit, the pointer separator and its escape character."""


def _tree(budget: int) -> st.SearchStrategy[object]:
    scalar = (
        st.none()
        | st.booleans()
        | st.integers(-5, 5)
        | st.floats(-9, 9)
        | st.text("ab", max_size=2)
        | st.text('\u00e9"', min_size=250, max_size=600)
    )
    del budget
    return st.recursive(
        scalar,
        lambda inner: (
            st.lists(inner, max_size=5)
            | st.dictionaries(st.text(KEYS, min_size=1, max_size=2), inner, min_size=1, max_size=3)
        ),
        max_leaves=25,
    )


@settings(max_examples=300, deadline=None)
@given(
    tree=st.dictionaries(st.text("pq1", min_size=1, max_size=2), _tree(0), min_size=1, max_size=4),
    size=st.integers(1, 6),
    page_bytes=st.integers(1_200, 4_000),
    long_key=st.booleans(),
)
def test_the_pages_put_together_give_the_output_back(
    tree: Tree, size: int, page_bytes: int, *, long_key: bool
) -> None:
    """Round trip: for any tree, point and byte budget the pages give the tree back, each within.

    Digit keys, ``/`` and ``~`` in keys and a key longer than 256 characters are in the domain.
    """

    def no_empty_object(node: JsonValue) -> bool:
        if isinstance(node, dict):
            return bool(node) and all(no_empty_object(v) for v in node.values())
        if isinstance(node, list):
            return all(no_empty_object(v) for v in node)
        return True

    if not no_empty_object(tree):
        return
    if long_key:
        tree = {"L" * 300: tree}
    with (
        patch.object(_bounds, "PAGE_POINTS", size),
        patch.object(_bounds, "PAGE_BYTES", page_bytes),
        patch.object(_bounds, "HEAD_BYTES", 200),
    ):
        result = split(tree, "sha256:" + "0" * 64)
        pages = [page_of(result, number) for number in range(result.n_pages)]
        texts = [read_page_text(result, number) for number in range(result.n_pages)]
    assert all(len(text.encode()) <= page_bytes for text in texts)
    assert all(_points(page) <= size for page in pages)
    assert sum(_points(page) for page in pages) == result.n_points
    assert rebuild([ResultPage.model_validate_json(text) for text in texts]) == tree


def _page_bytes(result: _bounds.PagedResult, number: int) -> int:
    return len(read_page_text(result, number).encode())


def read_page_text(result: _bounds.PagedResult, number: int) -> str:
    """Read the body of one page resource, as the server sends it.

    Args:
        result (_bounds.PagedResult): The cut output.
        number (int): The page.

    Returns:
        str: The page's JSON text.
    """
    cache = ResultCache()
    cache.put(result)
    return read_page(cache, result.content_id, str(number))


@pytest.mark.parametrize(
    "tree",
    [
        {"s": "\u00e9" * 70_000},
        {"k": {f"key{i}": i for i in range(30_000)}},
        {"k": {f"key{i}": "v" * 300 for i in range(2_000)}},
        {"l": ["w" * 5_000] * 20},
    ],
    ids=["long-string", "many-keys", "many-long-strings", "list-of-long-strings"],
)
def test_an_output_without_a_list_is_paged_too_and_no_page_is_unbounded(tree: Tree) -> None:
    """A long text or a wide object has points and pages, and page 0 holds a bounded head."""
    cache = ResultCache()
    summary = bound(tree, [], cache=cache, uri_prefix="prep")
    assert summary is not None
    assert summary.n_points > 0
    result = cache.get(summary.content_id)
    assert result is not None
    assert len(result.head) <= _bounds.MAX_HEAD
    pages = [page_of(result, number) for number in range(result.n_pages)]
    assert all(_points(page) <= PAGE_POINTS for page in pages)
    assert all(_page_bytes(result, number) <= 65_536 for number in range(result.n_pages))
    assert rebuild(pages) == tree


def _documents(n: int) -> Tree:
    """Make an answer in the shape of ``project_find_documents``: rows of many fields.

    Args:
        n (int): Documents.

    Returns:
        Tree: The answer.
    """
    return {
        "documents": [
            {
                "id": f"sha256:{i:064x}",
                "kind": "raw_signal",
                "name": f"signal \u00e9 {i}",
                "created": "2026-12-20T10:00:00+00:00",
                "parents": [f"sha256:{i + 1:064x}"],
                "tags": {"beamline": "P64", "edge": "Fe K", "sample": f"S{i}"},
                "size": i,
            }
            for i in range(n)
        ]
    }


def _deep(levels: int, key_chars: int) -> Tree:
    """Nest one list under ``levels`` objects whose keys have ``key_chars`` characters each.

    Args:
        levels (int): Objects around the list.
        key_chars (int): Characters of each key.

    Returns:
        Tree: The tree.
    """
    node: JsonValue = [i * 0.5 for i in range(8_000)]
    for level in range(levels):
        node = {f"{level:03d}".ljust(key_chars, "k"): node}
    assert isinstance(node, dict)
    return node


LARGE: Final[dict[str, Tree]] = {
    "find-documents": _documents(2_000),
    "long-text-e-acute": {"s": "\u00e9" * 70_000},
    "long-text-control": {"s": "\x01" * 70_000},
    "long-text-astral-quote-backslash": {"s": '\U0001f600"\\' * 25_000},
    "long-key": {"k" * 70_000: [1, 2, 3]},
    "deep-medium-keys": _deep(100, 250),
    "many-keys": {f"key{i}": i for i in range(30_000)},
    "many-empty-lists": {f"e{i}": [] for i in range(30_000)},
    "rows-of-many-fields": {
        "rows": [{f"f{j}": j * 0.5 + i for j in range(60)} for i in range(1_000)]
    },
    "head-of-long-texts": {f"h{i}": "\u00e9" * 256 for i in range(300)},
    "floats": {"v": np.random.default_rng(5).normal(size=100_000).tolist()},
    "small-floats-longer-in-pydantic": {"v": [1e-5] * 4_500},
    "huge-integers": {f"a{i}": [10**3999] * 2 for i in range(8)},
    "nine-arrays-under-long-control-keys": {
        chr(1) * 254 + chr(65 + i): list(range(-500 * i, 1_000 * (i + 1))) for i in range(9)
    },
}
"""Oversize answers with a long or wide part each."""


def _leaves(node: JsonValue, pointer: str = "") -> list[tuple[str, JsonValue]]:
    """List every scalar of a tree with its RFC 6901 pointer, depth first; a naive walk.

    Args:
        node (JsonValue): The tree.
        pointer (str): The pointer of ``node``.

    Returns:
        list[tuple[str, JsonValue]]: The pointers and scalars in document order.
    """
    if isinstance(node, dict):
        return [
            leaf
            for key, child in node.items()
            for leaf in _leaves(child, f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}")
        ]
    if isinstance(node, list):
        return [leaf for i, child in enumerate(node) for leaf in _leaves(child, f"{pointer}/{i}")]
    return [(pointer, node)]


def _expected_points(
    tree: JsonValue, head: dict[str, _bounds.Scalar]
) -> tuple[int, float | None, float | None]:
    """Count the points of a tree and their extremes by the counting rule of the bounds, naively.

    Every scalar outside the head is a point, a text longer than 256 characters one per started
    256 characters; the extremes are those of the numbers among the points.

    Args:
        tree (JsonValue): The output.
        head (dict[str, _bounds.Scalar]): The head of page 0.

    Returns:
        tuple[int, float | None, float | None]: The points, their minimum and maximum number.
    """
    rest = [value for pointer, value in _leaves(tree) if pointer not in head]
    count = sum(math.ceil(len(v) / 256) if isinstance(v, str) and len(v) > 256 else 1 for v in rest)
    numbers = [v for v in rest if isinstance(v, int | float) and not isinstance(v, bool)]
    if not numbers:
        return count, None, None
    return count, min(numbers), max(numbers)


class _Read(BaseModel):
    """What a client got from a planted tool and every page of its resource.

    Attributes:
        wire (int): Bytes of the tool result as sent (`wire_bytes`).
        summary (OversizeSummary): The structured content of the result.
        n_pages (int): Pages the summary names.
        page_bytes (list[int]): UTF-8 bytes of each page's text as received.
        pages (list[ResultPage]): The pages.
    """

    wire: int
    summary: OversizeSummary
    n_pages: int
    page_bytes: list[int]
    pages: list[ResultPage]


async def _read_planted(tree: Tree) -> _Read:
    """Send a tree through the middleware of the server and read every page a client gets.

    Args:
        tree (Tree): The output of the planted tool ``plant_out``.

    Returns:
        _Read: The result size, the page sizes and the pages.
    """
    plant = FastMCP("plant")
    cache = ResultCache()
    plant.add_middleware(_Bounds(cache))
    _register_result_pages(plant, "plant", cache)

    @plant.tool(name="plant_out", output_schema=None)
    def out() -> dict[str, JsonValue]:
        return tree

    async with Client(plant) as client:
        result = await client.call_tool("plant_out", {})
        assert result.structured_content is not None
        summary = OversizeSummary.model_validate(result.structured_content)
        texts: list[str] = []
        for number in range(summary.n_pages):
            (page,) = await client.read_resource(summary.uri.replace("{page}", str(number)))
            assert isinstance(page, TextResourceContents)
            texts.append(page.text)
    return _Read(
        wire=wire_bytes(result),
        summary=summary,
        n_pages=summary.n_pages,
        page_bytes=[len(text.encode()) for text in texts],
        pages=[ResultPage.model_validate_json(text) for text in texts],
    )


@pytest.mark.parametrize("name", sorted(LARGE))
async def test_no_page_and_no_summary_is_larger_than_65536_bytes(name: str) -> None:
    """Long texts, long keys, many keys and rows of many fields: every page and the summary fit.

    Each page holds at most 10 000 points and 65 536 bytes of JSON text as the client reads it,
    the summary as sent fits the inline budget and carries the id, the count and the extremes of
    a naive walk and the uri of the pages, and the pages give the output back.
    """
    tree = LARGE[name]
    read = await _read_planted(tree)
    assert read.wire <= 65_536, read.wire
    assert len(read.pages) == read.n_pages
    assert max(read.page_bytes) <= 65_536, max(read.page_bytes)
    assert max(_points(page) for page in read.pages) <= 10_000
    assert rebuild(read.pages) == tree
    text = json.dumps(tree, separators=(",", ":"), ensure_ascii=False)
    content_id = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    expected = _expected_points(tree, read.pages[0].head)
    summary = read.summary
    assert summary.content_id == content_id
    assert summary.uri == f"spectrafit://plant/result/{content_id}/{{page}}"
    assert (summary.n_points, summary.min, summary.max) == expected


def test_digit_keys_and_list_positions_give_different_pages() -> None:
    """``{'k': {'0': [1, 2], '1': [3]}}`` and ``{'k': [[1, 2], [3]]}`` are told apart."""
    as_keys: Tree = {"k": {"0": [1, 2], "1": [3]}}
    as_list: Tree = {"k": [[1, 2], [3]]}
    first = page_of(split(as_keys, "sha256:" + "0" * 64), 0)
    second = page_of(split(as_list, "sha256:" + "0" * 64), 0)
    assert first != second
    assert [piece.kinds for piece in first.slices] == ["kk", "kk"]
    assert [piece.kinds for piece in second.slices] == ["ki", "ki"]
    assert rebuild([first]) == as_keys
    assert rebuild([second]) == as_list


def test_a_page_ends_where_the_next_value_would_pass_the_byte_limit() -> None:
    """A page of S bytes fits a limit of S and is split at S - 1, each part within it."""
    tree: Tree = {"v": list(range(30)), "w": ["\u00e9" * 3] * 4}
    whole = split(tree, "sha256:" + "0" * 64)
    size = len(read_page_text(whole, 0).encode())
    with patch.object(_bounds, "PAGE_BYTES", size):
        exact = split(tree, "sha256:" + "0" * 64)
        assert exact.n_pages == 1
        assert len(read_page_text(exact, 0).encode()) == size
    with patch.object(_bounds, "PAGE_BYTES", size - 1):
        under = split(tree, "sha256:" + "0" * 64)
        texts = [read_page_text(under, number) for number in range(under.n_pages)]
    assert under.n_pages == 2
    assert all(len(text.encode()) <= size - 1 for text in texts)
    assert rebuild([ResultPage.model_validate_json(text) for text in texts]) == tree


def test_a_byte_limit_too_small_for_one_value_is_refused_not_overrun() -> None:
    with (
        patch.object(_bounds, "PAGE_BYTES", 150),
        pytest.raises(ValueError, match="does not fit one page of 150 bytes"),
    ):
        split({"v": ["a" * 200]}, "sha256:" + "0" * 64)


def test_many_empty_arrays_spread_over_pages_by_their_bytes() -> None:
    tree: Tree = {f"e{i}": [] for i in range(10_000)}
    result = split(tree, "sha256:" + "0" * 64)
    assert result.n_points == 0
    assert result.n_pages > 1
    assert all(_page_bytes(result, number) <= 65_536 for number in range(result.n_pages))
    assert rebuild([page_of(result, number) for number in range(result.n_pages)]) == tree


@pytest.mark.parametrize(("limit", "in_head"), [(15, ["/a", "/b"]), (14, ["/a"])])
def test_the_head_holds_scalars_while_its_json_fits_its_byte_budget(
    limit: int, in_head: list[str]
) -> None:
    """``{"/a":1,"/b":2}`` is 15 bytes: it fits a head budget of 15, and of 14 only ``/a`` does."""
    with patch.object(_bounds, "HEAD_BYTES", limit):
        result = split({"a": 1, "b": 2}, "sha256:" + "0" * 64)
    assert list(result.head) == in_head
    assert len(json.dumps(result.head, separators=(",", ":")).encode()) <= limit
    assert rebuild([page_of(result, 0)]) == {"a": 1, "b": 2}


def test_the_head_holds_at_most_16384_bytes() -> None:
    tree: Tree = {f"h{i:03d}": "\u00e9" * 256 for i in range(40)}
    result = split(tree, "sha256:" + "0" * 64)
    head = len(json.dumps(result.head, separators=(",", ":"), ensure_ascii=False).encode())
    entry = (
        len(
            json.dumps(
                {"/h000": "\u00e9" * 256}, separators=(",", ":"), ensure_ascii=False
            ).encode()
        )
        - 2
        + 1
    )
    assert head <= 16_384 < head + entry
    assert len(result.head) == (16_384 - 1) // entry


@pytest.mark.parametrize(
    ("key", "structured"),
    [
        ("k" * 255, True),
        ("k" * 256, False),
        ("/" * 127 + "a", True),
        ("/" * 128, False),
        ("~" * 127 + "a", True),
        ("~" * 128, False),
    ],
    ids=["255", "256", "slashes-256", "slashes-257", "tildes-256", "tildes-257"],
)
def test_a_pointer_longer_than_256_characters_sends_the_json_text_in_pieces(
    key: str, *, structured: bool
) -> None:
    """The pointer counts as written, ``/`` as ``~1`` and ``~`` as ``~0``."""
    tree: Tree = {key: [1, 2]}
    result = split(tree, "sha256:" + "0" * 64)
    page = page_of(result, 0)
    pointer = "/" + key.replace("~", "~0").replace("/", "~1")
    if structured:
        assert len(pointer) == 256
        assert [piece.path for piece in page.slices] == [pointer]
    else:
        assert len(pointer) == 257
        assert [(piece.path, piece.text) for piece in page.slices] == [("", True)]
        assert "".join(str(v) for v in page.slices[0].values) == compact_json(tree)
    assert rebuild([page]) == tree


def test_the_note_names_the_bytes_that_were_compared() -> None:
    """The text copy counts too: 42 503 bytes of JSON and its text copy, together over 65 536."""
    tree = _of_size(42_503)
    text = compact_json(tree)
    found = bound(tree, [text], cache=ResultCache(), uri_prefix="fit")
    assert found is not None
    sent = 42_503 + len(json.dumps(text, ensure_ascii=False).encode())
    assert found.size_bytes == 42_503
    assert "42503 bytes of JSON" in found.note
    assert f"{sent} bytes" in found.note
    assert "65536" in found.note
    assert "65536 bytes" in found.note.split("Read it")[1]


@pytest.mark.parametrize("width", [255, 256])
def test_a_long_key_keeps_the_count_and_the_extremes_of_the_summary(width: int) -> None:
    """The JSON-text pages of a 256-character key change nothing the summary says."""
    tree: Tree = {"k" * width: [-7, 42] * 16_000}
    found = bound(tree, [], cache=ResultCache(), uri_prefix="fit")
    assert found is not None
    assert (found.n_points, found.min, found.max) == (32_000, -7, 42)
    assert ("JSON text in pieces" in found.note) is (width == 256)


def test_a_value_that_misses_page_0_by_its_head_goes_to_page_1() -> None:
    """Page 0 is not empty when it holds a head: a value too large for it opens page 1."""
    alone = split({"v": ["y" * 250]}, "sha256:" + "0" * 64)
    size = len(read_page_text(alone, 0).encode())
    tree: Tree = {"h": "x" * 200, "v": ["y" * 250]}
    with patch.object(_bounds, "PAGE_BYTES", size):
        result = split(tree, "sha256:" + "0" * 64)
        texts = [read_page_text(result, number) for number in range(result.n_pages)]
    assert result.n_pages == 2
    assert all(len(text.encode()) <= size for text in texts)
    pages = [ResultPage.model_validate_json(text) for text in texts]
    assert (pages[0].head, pages[0].slices) == ({"/h": "x" * 200}, ())
    assert rebuild(pages) == tree


async def test_a_summary_lists_fewer_arrays_until_it_fits_as_sent() -> None:
    """Extremes of 4000 digits in eight arrays: the summary drops arrays, not the budget."""
    tree: Tree = {f"a{i}": [10**3999 + i] * 2 for i in range(8)}
    found = bound(tree, [compact_json(tree)], cache=ResultCache(), uri_prefix="fit")
    assert found is not None
    sent = len(to_json(found.model_dump(mode="json"))) + len(to_json(found.model_dump_json()))
    assert sent <= 65_536
    assert 0 < len(found.arrays) < 8
    assert len(found.arrays) + found.omitted_arrays == 8
    assert found.max == 10**3999 + 7


@pytest.mark.parametrize("length", [255, 256, 257, 512, 513])
def test_a_text_is_cut_into_pieces_of_at_most_256_characters_at_the_boundary(length: int) -> None:
    result = split({"s": "a" * length}, "sha256:" + "0" * 64)
    assert (result.head == {}) == (length > 256)
    assert result.n_points == math.ceil(length / 256) if length > 256 else result.n_points == 0
    assert rebuild([page_of(result, 0)]) == {"s": "a" * length}


def test_the_head_holds_at_most_256_scalars_and_the_rest_are_lone_points() -> None:
    wide: Tree = {f"k{i}": i for i in range(_bounds.MAX_HEAD + 1)}
    result = split(wide, "sha256:" + "0" * 64)
    assert len(result.head) == _bounds.MAX_HEAD
    assert result.n_points == 1
    exact = split({f"k{i}": i for i in range(_bounds.MAX_HEAD)}, "sha256:" + "0" * 64)
    assert (len(exact.head), exact.n_points) == (_bounds.MAX_HEAD, 0)


def test_the_head_is_on_page_0_only() -> None:
    tree: Tree = {"unit": "eV", "v": [1.0] * (2 * PAGE_POINTS + 1)}
    result = split(tree, "sha256:" + "0" * 64)
    heads = [page_of(result, number).head for number in range(result.n_pages)]
    assert heads == [{"/unit": "eV"}, {}, {}]


async def test_the_text_blocks_of_a_real_call_count_against_the_budget() -> None:
    """Structured 40 KB plus its 40 KB text is 80 KB sent: the middleware must summarise."""
    plant = FastMCP("plant")
    plant.add_middleware(_Bounds(ResultCache()))

    @plant.tool(output_schema=None)
    def middling() -> dict[str, str]:
        return {"t": "x" * 40_000}

    async with Client(plant) as client:
        result = await client.call_tool("middling", {})
    assert_inline(result)
    assert result.structured_content is not None
    assert "content_id" in result.structured_content


def _of_size(copies_bytes: int) -> Tree:
    """Make a tree whose compact JSON has exactly this many bytes.

    Args:
        copies_bytes (int): The size; ``{"t":""}`` is 8 of it.

    Returns:
        Tree: The tree.
    """
    return {"t": "a" * (copies_bytes - 8)}


@pytest.mark.parametrize(
    ("structured", "text", "summarised"),
    [
        (32_768, 32_766, False),
        (32_768, 32_767, True),
        (32_767, 32_767, False),
        (65_537, 0, True),
        (65_536, 0, False),
        (100, 100, False),
        (40_000, 40_000, True),
    ],
)
def test_the_budget_is_65536_bytes_for_the_structured_json_and_its_text_as_sent(
    structured: int, text: int, *, summarised: bool
) -> None:
    """The text counts with its two quotes: ``structured + text + 2 <= 65536`` fits."""
    tree = _of_size(structured)
    assert len(compact_json(tree)) == structured
    texts = [] if text == 0 else ["a" * text]
    found = bound(tree, texts, cache=ResultCache(), uri_prefix="prep")
    assert (found is not None) is summarised
    assert (found is not None) == (structured + (text + 2 if texts else 0) > MAX_INLINE_BYTES)


def test_a_quote_in_a_text_block_costs_two_bytes_as_sent() -> None:
    tree = _of_size(32_768)
    assert bound(tree, ['a"' * 10_922], cache=ResultCache(), uri_prefix="prep") is None
    assert bound(tree, ['a"' * 10_923], cache=ResultCache(), uri_prefix="prep") is not None


def test_the_summary_repeats_every_warning_of_the_output_once() -> None:
    """A client that reads no page still sees them; what is no typed warning is left out."""
    first: Tree = {"kind": "a", "message": "one"}
    second: Tree = {"kind": "b", "message": "x" * 700}
    tree: Tree = {
        "warnings": [first, "text", {"kind": "c"}],
        "planned": {"warnings": [first, second]},
        "v": list(range(40_000)),
    }
    found = bound(tree, [], cache=ResultCache(), uri_prefix="read")
    assert found is not None
    assert [(w.kind, w.message) for w in found.warnings] == [("a", "one"), ("b", "x" * 599 + "…")]
    assert found.omitted_warnings == 0
    many: Tree = {**tree, "warnings": [{"kind": "k", "message": str(i)} for i in range(30)]}
    cut = bound(many, [], cache=ResultCache(), uri_prefix="read")
    assert cut is not None
    assert (len(cut.warnings), cut.omitted_warnings) == (20, 12)


def test_a_large_integer_keeps_its_value_as_the_extreme() -> None:
    big = 2**60 + 1
    summary = summarise(
        split({"v": [big, 3]}, "sha256:" + "0" * 64), size_bytes=1, uri_prefix="fit"
    )
    assert (summary.min, summary.max) == (3, big)
    assert summary.arrays[0].max == big


def test_an_oversize_output_is_kept_for_its_pages_under_its_id() -> None:
    cache = ResultCache()
    tree: Tree = {"v": list(range(40_000))}
    found = bound(tree, [compact_json(tree)], cache=cache, uri_prefix="fit")
    assert found is not None
    assert found.n_points == 40_000
    page = json.loads(read_page(cache, found.content_id, "3"))
    assert page["page"] == 3
    assert page["slices"][0]["values"] == list(range(30_000, 40_000))


def test_the_cache_keeps_four_results_and_drops_the_least_recently_read() -> None:
    cache = ResultCache()
    ids = [f"sha256:{n:064x}" for n in range(CACHE_SIZE + 1)]
    for content_id in ids[:CACHE_SIZE]:
        cache.put(split({"v": [1]}, content_id))
    assert cache.get(ids[0]) is not None
    cache.put(split({"v": [1]}, ids[CACHE_SIZE]))
    assert cache.get(ids[1]) is None
    assert all(cache.get(content_id) is not None for content_id in (ids[0], *ids[2:]))


def test_a_page_request_bounds_what_it_echoes_of_a_long_id_or_page() -> None:
    cache = ResultCache()
    known = f"sha256:{'a' * 64}"
    cache.put(split({"v": list(range(5))}, known))
    problems = [
        (("x" * 10_000, "0"), "is not a result id"),
        ((f"sha256:{'b' * 64}", "0"), "this server holds no result"),
        ((known, "9" * 10_000), "is not a page number of this result"),
        ((known, "\u0663"), "is not a page number of this result"),
        ((known, "1"), "page 1 is not a page of this result"),
        ((known, "-1"), "is not a page number of this result"),
    ]
    for (content_id, page), fragment in problems:
        with pytest.raises(ResultNotFoundError) as caught:
            read_page(cache, content_id, page)
        text = str(caught.value)
        assert fragment in text
        assert len(text) < 200
        assert "x" * 100 not in text
        assert "9" * 100 not in text


def _png_size(png: bytes) -> tuple[int, int]:
    assert png[:8] == PNG_SIGNATURE
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def _signal_tree(n: int) -> Tree:
    x = np.linspace(0.0, 10.0, n)
    return {
        "signal": raw(x, np.sin(x), np.full(n, SIGMA)).model_dump(mode="json") | {"parents": []}
    }


def _prepared_tree(n: int = 50) -> Tree:
    x = np.linspace(0.0, 10.0, n)
    return {"signal": prepared(x, np.sin(x)).model_dump(mode="json")}


def test_a_prepared_signal_is_drawn_as_a_png_that_fits_one_mebibyte() -> None:
    png = preview_png(_prepared_tree())
    assert png is not None
    width, height = _png_size(png)
    assert width > 0
    assert height > 0
    assert len(base64.b64encode(png)) <= MAX_IMAGE_BYTES == 1_048_576


@pytest.mark.parametrize(
    ("raw_bytes", "fits"),
    [(786_431, True), (786_432, True), (786_433, False), (0, True)],
)
def test_the_image_budget_counts_the_base64_text_of_one_mebibyte(
    raw_bytes: int, *, fits: bool
) -> None:
    drawn: list[int] = []

    def draw(_signal: PreparedSignal, dpi: int) -> bytes:
        drawn.append(dpi)
        return b"\x00" * raw_bytes

    png = preview_png(_prepared_tree(), draw=draw)
    assert (png is not None) is fits
    assert drawn == ([RESOLUTIONS[0]] if fits else list(RESOLUTIONS))


def test_a_picture_that_is_too_large_is_drawn_again_at_a_lower_resolution() -> None:
    sizes = {300: 900_000, 150: 700_000, 72: 10}

    def draw(_signal: PreparedSignal, dpi: int) -> bytes:
        return b"\x00" * sizes[dpi]

    png = preview_png(_prepared_tree(), draw=draw)
    assert png is not None
    assert len(png) == 700_000


def test_an_output_without_a_prepared_signal_has_no_picture() -> None:
    assert preview_png({"expression": "x"}) is None
    assert preview_png({"signal": {"axis": [1.0]}}) is None


def test_a_signal_with_no_two_finite_points_in_a_row_has_no_picture() -> None:
    x = np.linspace(0.0, 1.0, 4)
    signal = prepared(x, np.array([np.nan, 1.0, np.nan, 2.0]), masked=(0, 2))
    tree: Tree = {"signal": signal.model_dump(mode="json")}
    assert preview_png(tree) is None


def _golden() -> RawSignal:
    x = np.linspace(-10.0, 90.0, GOLDEN_POINTS)
    values = 5.0 * np.exp(-((x - 30.0) ** 2) / 8.0) + 0.5 * np.sin(x)
    return raw(x, values, np.full(GOLDEN_POINTS, SIGMA), axis_unit="ps", value_unit="mOD")


@pytest.fixture(scope="module", autouse=True)
def _golden_documents_are_worked_out_once() -> Iterator[None]:
    """Let the golden documents, which nearly every case reads and hashes again, be known.

    The canonical JSON of each long array, the parsing and the check of the stored bytes and the
    noise-free parts of the fits are worked out at the first question. None of it changes what a
    tool answers, and the size of the answer is what is measured.

    Yields:
        None: While the module's tests run.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rfc8785, "dumps", CanonicalMemo(write_canonical, parts=True))
        remember_fit_parts(patch)
        remember_stored_signals(patch)
        yield


@pytest.fixture(scope="module")
def golden(tmp_path_factory: pytest.TempPathFactory) -> tuple[ProjectSession, str, str]:
    """Open a project that holds the golden signal.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the project folder.

    Returns:
        tuple[ProjectSession, str, str]: The session, the id of the golden signal and the id of a
            second one with the same axis, for the steps that take two.
    """
    root = tmp_path_factory.mktemp("golden")
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    first = _golden()
    second = raw(first.axis, first.values + 1.0, first.sigma, axis_unit="ps", value_unit="mOD")
    return session, session.store.put(first), session.store.put(second)


def _spec(points: int) -> SyntheticSpec:
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=5.0),
        center=ParameterSpec(value=4.0),
        sigma=ParameterSpec(value=1.0),
    )
    return SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=10.0, n=points, unit="eV"),
        model=FitModel(components=(peak,)),
        noise=GaussianNoise(sigma=0.2),
        seed=11,
        value_unit="a.u.",
    )


def _model() -> Step:
    peak = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=5.0),
        center=ParameterSpec(value=30.0),
        sigma=ParameterSpec(value=2.0),
    )
    return TypeAdapter(dict[str, JsonValue]).validate_json(
        FitModel(components=(peak,)).model_dump_json()
    )


type Make = Callable[[str, str], Step]
"""The ``step`` argument of a tool, given the ids of the two golden signals."""


def _source(extra: Step) -> Make:
    return lambda source, _other: {"source": source, **extra}


def _combine(source: str, other: str) -> Step:
    return {"source": source, "other": other, "operation": "difference", "ratio_floor": 1e-9}


GAUSSIAN: Final[Step] = {"method": {"method": "gaussian", "sigma_points": 1.5}}
PREPARE: Final[dict[str, Make]] = {
    "prep_combine": _combine,
    "prep_derivative": _source(
        {"method": {"method": "savitzky_golay", "window": 5, "polyorder": 2}}
    ),
    "prep_despike": _source({"method": {"method": "hampel", "window_x": 0.002}}),
    "prep_mask": _source({"methods": [{"method": "value_range", "hi": 1.0}], "reason": "clip"}),
    "prep_merge": lambda source, other: {"sources": [source, other], "weighting": "equal"},
    "prep_regrid": _source({"method": "bin_mean", "target": {"kind": "factor", "factor": [4]}}),
    "prep_shift_t0": _source({"shift_ps": SHIFT_PS}),
    "prep_smooth": _source(GAUSSIAN),
}
"""The prepare steps that take the golden signal."""

OTHER: Final[dict[str, Make]] = {
    "fit_seed_peaks": _source({}),
    "fit_fit": _source({"model": _model()}),
    "fit_joint": lambda source, _b: {"sources": [source], "model": _model()},
    "report_simulate": lambda _a, _b: {"spec": _spec(GOLDEN_POINTS).model_dump(mode="json")},
    "report_save_synthetic": lambda _a, _b: {
        "name": "golden",
        "spec": _spec(GOLDEN_POINTS).model_dump(mode="json"),
    },
    "report_synthetic_scenario": lambda _a, _b: {"name": "G3", "replicate": 1},
    "model_expression_check": lambda _a, _b: {"expression": "x"},
    "project_session_export": lambda _a, _b: {},
    "project_dataset_revisions": _source({}),
    "project_new_collection": lambda a, b: {"name": "pair", "members": [a, b]},
    "project_list_collections": lambda _a, _b: {},
    "project_supersede": lambda a, b: {"old": a, "new": b},
    "project_run_states": lambda _a, _b: {},
    "project_watch_poll_once": lambda _a, _b: {"folder": ".", "pattern": "*.csv"},
    "project_new_claim": lambda a, _b: {
        "name": "one",
        "statement": "one line",
        "falsification": {"criterion": "aic", "margin": 10.0},
        "scope": [a],
    },
    "project_list_claims": lambda _a, _b: {},
    "project_find_documents": lambda _a, _b: {},
    "report_verify": lambda _a, _b: {},
    "project_propose_code": lambda _a, _b: {"code": "print(1)", "missing_kind": "k"},
    "project_reject_action": lambda _a, _b: {"proposal_id": 1},
    "project_discard_proposal": lambda _a, _b: {"proposal_id": "0" * 64},
}
"""The other tools that run on the golden signal or need nothing from it."""


GOLDEN_FILE: Final = "golden.csv"
HDF5_FILE: Final = "golden.h5"
COLLECTION: Final = "golden"
SNAPSHOT: Final = "kept"


class _Documents(BaseModel):
    """What the golden project holds for the tools that need more than a signal.

    Attributes:
        source (str): Content id of the golden signal.
        other (str): Content id of the second signal of `golden`.
        sample (str): Content id of a spectrum with a velocity axis.
        iron (str): Content id of the alpha-iron spectrum beside it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    other: str
    sample: str
    iron: str


@pytest.fixture(scope="module")
def documents(golden: tuple[ProjectSession, str, str]) -> _Documents:
    """Add to the golden project the files and the collection the held tools are called on.

    The files hold the 1e6 points of the golden signal: a delimited text file and an HDF5
    file. The collection holds the two golden signals and has one snapshot. Two spectra of 1e6
    points have a velocity axis, for the step that corrects one.

    Args:
        golden (tuple[ProjectSession, str, str]): The golden project and its signals.

    Returns:
        _Documents: The ids.
    """
    session, source, other = golden
    signal = _golden()
    root = session.project.root
    columns = zip(signal.axis.tolist(), signal.values.tolist(), strict=True)
    rows = "".join(f"{x!r},{y!r},{SIGMA}\n" for x, y in columns)
    (root / GOLDEN_FILE).write_text("x,y,sigma\n" + rows, encoding="ascii")
    with h5py.File(root / HDF5_FILE, "w") as file:
        file.create_dataset("entry/data/y", data=signal.values)
    shutil.copyfile(Path(__file__).parents[1] / "uv.lock", root / "uv.lock")  # a snapshot pins it
    sf.new_collection(name=COLLECTION, members=(source, other), project=session)
    sf.snapshot(name=SNAPSHOT, collection=COLLECTION, project=session)
    velocity, counts = np.linspace(-10.0, 10.0, GOLDEN_POINTS), signal.values + 100.0
    sample, iron = (
        session.store.put(raw(velocity, y, signal.sigma, axis_unit="mm/s", value_unit="counts"))
        for y in (counts, counts + 1.0)
    )
    return _Documents(source=source, other=other, sample=sample, iron=iron)


type Held = Callable[[_Documents], Step]
"""The ``step`` argument of a tool that needs a file or a record of the golden project."""


def _proposal(held: _Documents) -> Step:
    smooth = {"source": held.source, **GAUSSIAN}
    return {
        "action": "smooth",
        "parameters_json": json.dumps(smooth),
        "rationale": "r",
        "predicted_outcome": "p",
    }


def _calibration(held: _Documents) -> Step:
    return {
        "source": held.sample,
        "reference": held.iron,
        "calibration": {
            "reference": held.iron,
            "gain": 1.02,
            "offset": 0.05,
            "gain_sigma": 1e-3,
            "offset_sigma": 2e-3,
            "correlation": 0.0,
            "resolved_lines": 6,
        },
    }


def _report(_held: _Documents) -> Step:
    """Give ``build_report`` the golden signal inline, as a fit request.

    Args:
        _held (_Documents): Unused; the request carries its data.

    Returns:
        Step: The request and a title.
    """
    signal = _golden()
    data: Step = {
        "x": signal.axis.tolist(),
        "y": signal.values.tolist(),
        "sigma": [SIGMA] * GOLDEN_POINTS,
        "axis_unit": "ps",
        "value_unit": "mOD",
    }
    return {"request": {"model": _model(), "data": data}, "title": "t"}


def _example(example: StepExample) -> Held:
    """Call a new prepare kind with the example of its own test module.

    Args:
        example (StepExample): The example; its signals become those of the golden project.

    Returns:
        Held: The maker of its step.
    """

    def make(held: _Documents) -> Step:
        ids = {
            "a": held.source,
            "b": held.other,
            "k": held.source,
            "sample": held.sample,
            "iron": held.iron,
        }
        return {name: filled(value, ids) for name, value in example.step.items()}

    return make


WRITTEN: Final = {"calibrate_velocity", *(name.removeprefix("prep_") for name in PREPARE)}
"""The prepare kinds this file writes a call for."""


HELD: Final[dict[str, Held]] = {
    **{f"prep_{kind}": _example(new) for kind, new in examples_of_new_kinds(WRITTEN).items()},
    "prep_calibrate_velocity": _calibration,
    "report_build_report": _report,
    "project_propose_action": _proposal,
    "read_read": lambda _held: {
        "path": GOLDEN_FILE,
        "options": {
            "table": {"delimiter": ",", "header_rows": 1},
            "value_indices": [1],
            "sigma_indices": [2],
            "axis_unit": "ps",
            "value_unit": "mOD",
        },
    },
    "read_explain_hdf5": lambda _held: {"path": HDF5_FILE},
    "project_snapshot": lambda _held: {"name": "new", "collection": COLLECTION},
    "project_show_snapshot": lambda _held: {"name": SNAPSHOT},
    "project_undo": lambda _held: {},
}
"""The tools that run on a file or an inline request of 1e6 points or on a record of the golden
project, and the prepare kinds that bring their own example."""


REFUSED: Final[dict[str, Step]] = {
    "fit_apply_patch": {"patches": []},
    "project_move_member": {
        "collection": "absent",
        "member": "sha256:" + "0" * 64,
        "to": "sha256:" + "1" * 64,
    },
    "assess_audit_consistency": {"runs": ["sha256:" + "0" * 64]},
    "project_commit": {"target": "sha256:" + "0" * 64},
    "report_export_longhand": {"target": "sha256:" + "0" * 64, "sources": []},
    "project_recipe_show": {"target": "sha256:" + "0" * 64},
    "project_replay": {"target": "sha256:" + "0" * 64},
    "project_select_claim": {
        "claims": ["one", "two"],
        "runs": ["sha256:" + "0" * 64, "sha256:" + "1" * 64],
    },
    "project_recipe_export": {"target": "sha256:" + "0" * 64},
    "report_close_report": {"target": "sha256:" + "0" * 64, "sources": [], "model": {}},
}
"""The tools that are only asked to refuse: each is called with an input of the right shape and must
refuse in a bounded text. On a recorded fit of 1e6 points they run the fit again, need a committed
result of it, or take minutes, which is too slow for a test."""


async def _with_target(
    client: Client[FastMCPTransport], session: ProjectSession, tool: str, step: Step
) -> Step:
    """Give a commit tool the open proposal it works on; the step of its view tool names none.

    Args:
        client (Client): A client of the server bound to ``session``.
        session (ProjectSession): The project the tool writes.
        tool (str): The commit tool.
        step (Step): The view tool's step.

    Returns:
        Step: For ``reject_action`` the id of a filed smoothing proposal, for
            ``discard_proposal`` the id of a committed code proposal, else ``step``.
    """
    if tool == "project_reject_action_commit":
        source = session.store.put(raw(np.arange(5.0), np.arange(5.0)))
        smooth = {"source": source, **GAUSSIAN}
        return {"proposal_id": file_tool_proposal(session, "prep_smooth", smooth)}
    if tool == "project_discard_proposal_commit":
        code: Step = {"code": "print(2)", "missing_kind": "k"}
        file_tool_proposal(session, "project_propose_code_commit", code)
        await _confirmed(client, "project_propose_code_commit", code)
        return {"proposal_id": ProposeCode(code="print(2)", missing_kind="k").run().proposal_id}
    return step


DRY_RUN_ONLY: Final = frozenset({"fit_apply_patch_commit", "project_move_member_commit"})
"""Commit tools of `REFUSED` whose dry run answers although the view tool refuses the same step;
their confirmed commit is not sent."""


async def _confirmed(client: Client[FastMCPTransport], tool: str, step: Step) -> CallToolResult:
    """Run a commit: the dry run, then the same call with its confirm token.

    Args:
        client (Client): A client of the server.
        tool (str): The commit tool; its proposal is filed already.
        step (Step): Its step.

    Returns:
        CallToolResult: The answer of the confirmed call; both answers are checked to be inline.
    """
    dry = await client.call_tool(tool, {"step": step})
    assert_inline(dry)
    assert dry.structured_content is not None
    token = dry.structured_content["confirm_token"]
    done = await client.call_tool(
        tool, {"step": step, "confirm_token": token}, raise_on_error=False
    )
    assert_inline(done)
    assert done.structured_content is not None
    assert done.structured_content["status"] == "committed", tool
    return done


def _unused(_source: str, _other: str) -> Step:
    """Stand for the step maker of a `HELD` tool, whose step comes from `HELD` itself.

    Args:
        _source (str): Unused.
        _other (str): Unused.

    Returns:
        Step: An empty step, never sent.
    """
    return {}


def _plan(listed: set[str]) -> dict[str, tuple[Make, bool]]:
    """Give each listed tool the step it is called with and whether the call must succeed.

    Args:
        listed (set[str]): The tool names.

    Returns:
        dict[str, tuple[Make, bool]]: The step maker and the expected success of each tool.

    A commit tool is called with the step of its view tool: first as a dry run and, where that
    succeeds and the tool is not in `DRY_RUN_ONLY`, again with the confirm token.
    """
    views = {**PREPARE, **OTHER, **dict.fromkeys(HELD, _unused)}
    plan: dict[str, tuple[Make, bool]] = {}
    for name in sorted(listed):
        for base in (name, name.removesuffix("_commit")):
            if base in views:
                plan[name] = (views[base], True)
            elif base in REFUSED:
                plan[name] = (lambda _a, _b, step=REFUSED[base]: step, name in DRY_RUN_ONLY)
            else:
                continue
            break
    return plan


async def _listed() -> set[str]:
    async with Client(build_server()) as client:
        return {tool.name for tool in await client.list_tools()}


ELSEWHERE: Final = tools_called_elsewhere({*PREPARE, *OTHER, *HELD, *REFUSED}, registered_steps())
"""The tools of new and long-running steps: `test_mcp_golden_results.py` calls them by example."""

LISTED: Final = tuple(sorted(asyncio.run(_listed()) - ELSEWHERE))
"""Every tool the server lists, the parameters of the budget test."""


def _own_project(golden_root: Path, folder: Path) -> ProjectSession:
    """Copy the golden project, so a commit changes nothing another case reads.

    Args:
        golden_root (Path): The golden project.
        folder (Path): Where the copy goes; it must not exist.

    Returns:
        ProjectSession: The copy, opened.
    """
    shutil.copytree(golden_root, folder)
    return open_project(folder, policy=PathPolicy.STRICT)


def test_the_example_of_a_new_kind_becomes_a_call_on_the_golden_signals() -> None:
    held = _Documents(source="s", other="o", sample="p", iron="i")
    names = ["@a", "@b", "@k", "@sample", "@iron"]
    make = _example(StepExample(step={"source": "@a", "others": [*names], "width": 2}))
    assert make(held) == {"source": "s", "others": ["s", "o", "s", "p", "i"], "width": 2}


async def test_the_table_has_a_call_for_every_listed_tool_and_no_other() -> None:
    listed = await _listed()
    assert set(LISTED) == listed - ELSEWHERE
    assert set(_plan(set(LISTED))) == listed - ELSEWHERE
    assert (PREPARE.keys() | OTHER.keys() | HELD.keys() | REFUSED.keys()) <= listed | ELSEWHERE


@pytest.mark.parametrize("tool", LISTED)
async def test_every_generated_tool_answers_within_the_inline_budget(
    tool: str,
    golden: tuple[ProjectSession, str, str],
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Each tool of the server, on the golden signal or with an input of its own shape.

    A tool that takes a signal gets the golden one of 1e6 points and must succeed. The tools of
    `HELD` are called on a file of 1e6 points or a record of the golden project. Those of
    `REFUSED` need a document the golden project does not hold and are asked with an input of the
    right shape that they refuse; a refusal is a result too and is bounded like the rest. Those
    tools answer on the golden signal in ``test_mcp_golden_results.py``, the other half of
    this check.

    A ``_commit`` tool that succeeds is called on its own copy of the golden project, after its
    proposal is filed there, because it writes; `DRY_RUN_ONLY` names the two whose confirmed
    commit is not sent.
    """
    session, source, other = golden
    make, succeeds = _plan({tool})[tool]
    held = tool.removesuffix("_commit")
    documents = request.getfixturevalue("documents") if held in HELD else None
    step = make(source, other) if documents is None else HELD[held](documents)
    if tool.endswith("_commit") and succeeds:
        session = _own_project(session.project.root, tmp_path / "project")
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        if tool.endswith("_commit") and succeeds:
            step = await _with_target(client, session, tool, step)
            file_tool_proposal(session, tool, step)
        if tool.endswith("_commit") and succeeds and tool not in DRY_RUN_ONLY:
            result = await _confirmed(client, tool, step)
        else:
            result = await client.call_tool(tool, {"step": step}, raise_on_error=False)
    assert result.is_error is not succeeds, tool
    assert_inline(result)
    if not succeeds:
        (text,) = result.content
        assert isinstance(text, TextContent)
        assert len(text.text) < 2_000


async def test_a_planted_oversized_tool_fails_the_inline_check() -> None:
    plant = FastMCP("plant")

    @plant.tool
    def oversized() -> str:
        return "x" * 100_000

    async with Client(plant) as client:
        result = await client.call_tool("oversized", {})
    assert wire_bytes(result) > 2 * 100_000
    with pytest.raises(AssertionError, match="more than 65536"):
        assert_inline(result)


class _Shifted(BaseModel):
    """What one call of ``prep_shift_t0`` on the golden signal gave, with its pages.

    Attributes:
        summary (OversizeSummary): The structured content.
        blocks (list[str]): The type name of each content block.
        wire (int): The bytes the client received, without the image.
        image (bytes): The PNG of the preview block.
        mime (str): Its mime type.
        keys (set[str]): The keys of the structured content as sent.
        pages (list[ResultPage]): Every page the summary's URI gives.
        page_bytes (list[int]): The UTF-8 bytes of each page's text as received.
    """

    summary: OversizeSummary
    keys: set[str]
    blocks: list[str]
    wire: int
    image: bytes
    mime: str
    pages: list[ResultPage]
    page_bytes: list[int]


async def _shift(session: ProjectSession, source: str) -> _Shifted:
    async with Client(build_server(project=session)) as client:
        result = await client.call_tool(
            "prep_shift_t0", {"step": {"source": source, "shift_ps": SHIFT_PS}}
        )
        sent = result.structured_content
        assert sent is not None
        summary = OversizeSummary.model_validate(sent)
        pages: list[ResultPage] = []
        sizes: list[int] = []
        for number in range(summary.n_pages):
            (page,) = await client.read_resource(summary.uri.replace("{page}", str(number)))
            assert isinstance(page, TextResourceContents)
            pages.append(ResultPage.model_validate_json(page.text))
            sizes.append(len(page.text.encode()))
    (image,) = [b for b in result.content if isinstance(b, ImageContent)]
    return _Shifted(
        summary=summary,
        keys=set(sent),
        blocks=[type(b).__name__ for b in result.content],
        wire=wire_bytes(result),
        image=base64.b64decode(image.data),
        mime=image.mime_type,
        pages=pages,
        page_bytes=sizes,
    )


@pytest.fixture(scope="module")
def shifted(golden: tuple[ProjectSession, str, str]) -> _Shifted:
    return asyncio.run(_shift(*golden[:2]))


def test_the_oversize_summary_of_1e6_points_has_id_count_extremes_and_a_uri(
    shifted: _Shifted,
) -> None:
    summary = shifted.summary
    x = np.linspace(-10.0, 90.0, GOLDEN_POINTS) + SHIFT_PS
    values = _golden().values
    assert shifted.wire <= 65_536
    assert shifted.keys == set(OversizeSummary.model_fields)
    assert summary.content_id.startswith("sha256:")
    assert len(summary.content_id) == 71
    assert summary.n_points == 3 * GOLDEN_POINTS + 1
    assert summary.min == min(x.min(), values.min(), SIGMA)
    assert summary.max == max(x.max(), values.max(), SIGMA)
    assert summary.page_size == 10_000
    assert summary.n_pages == len(shifted.pages)
    assert summary.n_pages >= max(301, math.ceil(summary.size_bytes / 65_536))
    assert summary.uri == f"spectrafit://prep/result/{summary.content_id}/{{page}}"
    arrays = {info.path: info for info in summary.arrays}
    assert arrays["/signal/axis"].min == x.min()
    assert arrays["/signal/values"].max == values.max()


def test_the_pages_of_1e6_points_hold_at_most_10000_and_give_the_signal_back(
    shifted: _Shifted,
) -> None:
    """The golden summary has id, count, extremes and uri; its pages keep both limits."""
    summary = shifted.summary
    x = np.linspace(-10.0, 90.0, GOLDEN_POINTS) + SHIFT_PS
    assert shifted.wire <= 65_536
    assert len(summary.content_id) == 71
    assert summary.content_id.startswith("sha256:")
    assert summary.uri == f"spectrafit://prep/result/{summary.content_id}/{{page}}"
    assert summary.n_points == 3 * GOLDEN_POINTS + 1
    assert summary.min == min(x.min(), _golden().values.min(), SIGMA)
    assert summary.max == max(x.max(), _golden().values.max(), SIGMA)
    held = [sum(len(piece.values) for piece in page.slices) for page in shifted.pages]
    assert max(held) <= 10_000
    assert sum(held) == 3 * GOLDEN_POINTS + 1
    assert len(held) == shifted.summary.n_pages
    assert max(shifted.page_bytes) <= 65_536

    def join(path: str) -> np.ndarray:
        return np.array(
            [
                v
                for page in shifted.pages
                for piece in page.slices
                if piece.path == path
                for v in piece.values
            ]
        )

    golden = _golden()
    assert np.array_equal(join("/signal/axis"), np.linspace(-10.0, 90.0, GOLDEN_POINTS) + SHIFT_PS)
    assert np.array_equal(join("/signal/values"), golden.values)
    assert np.array_equal(join("/signal/sigma"), np.full(GOLDEN_POINTS, SIGMA))


def test_the_preview_of_1e6_points_comes_as_one_png_image_of_at_most_one_mebibyte(
    shifted: _Shifted,
) -> None:
    assert shifted.blocks == ["TextContent", "ImageContent"]
    assert shifted.mime == "image/png"
    assert len(base64.b64encode(shifted.image)) <= 1_048_576
    width, height = _png_size(shifted.image)
    assert width > 0
    assert height > 0


async def test_a_small_preview_keeps_its_numbers_inline_and_gets_an_image(
    tmp_path: Path,
) -> None:
    root = tmp_path / "small"
    root.mkdir()
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    x = np.linspace(0.0, 10.0, 60)
    source = session.store.put(
        raw(x, np.sin(x), np.full(60, SIGMA), axis_unit="ps", value_unit="mOD")
    )
    async with Client(build_server(project=session)) as client:
        result = await client.call_tool(
            "prep_shift_t0", {"step": {"source": source, "shift_ps": SHIFT_PS}}
        )
    assert result.structured_content is not None
    assert "uri" not in result.structured_content
    assert np.array_equal(result.structured_content["signal"]["axis"], x + SHIFT_PS)
    assert [type(b).__name__ for b in result.content] == ["TextContent", "ImageContent"]
    assert_inline(result)


@pytest.mark.parametrize("units", [None, frozenset[Unit]({"report"})])
async def test_a_summary_uri_can_be_read_with_and_without_units_and_without_a_project(
    units: frozenset[Unit] | None,
) -> None:
    spec = _spec(40_000).model_dump(mode="json")
    async with Client(build_server(units=units)) as client:
        result = await client.call_tool("report_simulate", {"step": {"spec": spec}})
        summary = result.structured_content
        assert summary is not None
        assert summary["n_points"] >= 80_000
        (page,) = await client.read_resource(str(summary["uri"]).replace("{page}", "1"))
        templates = {t.uri_template for t in await client.list_resource_templates()}
    assert isinstance(page, TextResourceContents)
    assert json.loads(page.text)["page"] == 1
    assert "spectrafit://report/result/{content_id}/{page}" in templates
    assert_inline(result)


async def test_reading_a_page_of_an_id_this_server_does_not_hold_is_refused_and_bounded() -> None:
    async with Client(build_server()) as client:
        for tail in (
            f"sha256:{'a' * 64}/0",
            f"{'x' * 10_000}/0",
            f"sha256:{'a' * 64}/{'9' * 10_000}",
        ):
            with pytest.raises(MCPError) as caught:
                await client.read_resource(f"spectrafit://prep/result/{tail}")
            assert len(str(caught.value)) < 400
