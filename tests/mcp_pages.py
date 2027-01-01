"""Read an oversize MCP result back: the pages of its resource put together.

The summary a tool returns for an output over the inline budget names a resource; this module
reads every page of it and sets the head and the slices back into the tree the tool would have
returned. It is the naive reader of a client and shares no code with `spectrafit.mcp._bounds`.
"""

import itertools

from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport
from mcp_types import TextResourceContents
from pydantic import JsonValue, TypeAdapter

from spectrafit.mcp._bounds import OversizeSummary, ResultPage, Slice

type Tree = dict[str, JsonValue]


def parts_of(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped parts.

    Args:
        pointer (str): The pointer; ``""`` is the root and has no part.

    Returns:
        list[str]: The parts, ``~1`` read as ``/`` and ``~0`` as ``~``.
    """
    if not pointer:
        return []
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def put(root: dict[str, JsonValue], parts: list[str], kinds: str, value: JsonValue) -> None:
    """Set a value at a pointer in a tree that is built on the way.

    ``kinds`` has one letter per part, ``i`` for a list position and ``k`` for an object key;
    the container a part opens is a list when the letter after it is ``i``.
    """
    assert len(kinds) == len(parts)
    node: dict[str, JsonValue] | list[JsonValue] = root
    for (here, _), (_, ahead) in itertools.pairwise(zip(parts, kinds, strict=True)):
        fresh: JsonValue = [] if ahead == "i" else {}
        if isinstance(node, list):
            if int(here) == len(node):
                node.append(fresh)
            child = node[int(here)]
        else:
            child = node.setdefault(here, fresh)
        assert isinstance(child, dict | list)
        assert isinstance(child, list) == (ahead == "i")
        node = child
    if isinstance(node, list):
        assert int(parts[-1]) == len(node)
        node.append(value)
    else:
        node[parts[-1]] = value


def at(root: JsonValue, parts: list[str]) -> JsonValue:
    """Follow the parts of a pointer down a tree.

    Args:
        root (JsonValue): The tree.
        parts (list[str]): The unescaped parts of the pointer.

    Returns:
        JsonValue: The node.
    """
    node = root
    for part in parts:
        assert isinstance(node, dict | list)
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def _append_text(root: dict[str, JsonValue], parts: list[str], joined: str) -> None:
    """Add the next pieces of a cut text to the text already set at a pointer.

    Args:
        root (dict[str, JsonValue]): The tree being built.
        parts (list[str]): The unescaped parts of the text's pointer.
        joined (str): The pieces of this slice, joined.
    """
    parent = at(root, parts[:-1])
    if isinstance(parent, list):
        before = parent[int(parts[-1])]
        assert isinstance(before, str)
        parent[int(parts[-1])] = before + joined
    else:
        assert isinstance(parent, dict)
        before = parent[parts[-1]]
        assert isinstance(before, str)
        parent[parts[-1]] = before + joined


def _place(root: dict[str, JsonValue], piece: Slice) -> None:
    """Set the values of one slice below the root pointer into the tree being built.

    Args:
        root (dict[str, JsonValue]): The tree being built.
        piece (Slice): The slice.
    """
    parts = parts_of(piece.path)
    if not piece.array:
        put(root, parts, piece.kinds, piece.values[0])
    elif piece.text and piece.start == 0:
        put(root, parts, piece.kinds, "".join(str(v) for v in piece.values))
    elif piece.text:
        _append_text(root, parts, "".join(str(v) for v in piece.values))
    elif piece.start == 0:
        put(root, parts, piece.kinds, list(piece.values))
    else:
        node = at(root, parts)
        assert isinstance(node, list)
        assert piece.start == len(node)
        node.extend(piece.values)


def rebuild(pages: list[ResultPage]) -> JsonValue:
    """Naive reassembly of the head and the slices of every page, in order.

    A text slice at the root pointer ``""`` is the JSON text of the whole output, cut into
    pieces; its pieces are joined and parsed.

    Args:
        pages (list[ResultPage]): The pages, from 0.

    Returns:
        JsonValue: The tree they make.
    """
    root: dict[str, JsonValue] = {}
    whole: list[str] = []
    for pointer, value in pages[0].head.items():
        parts = parts_of(pointer)
        put(root, parts, "k" * len(parts), value)
    for page in pages:
        for piece in page.slices:
            if piece.path:
                _place(root, piece)
            else:
                assert piece.text
                whole.extend(str(v) for v in piece.values)
    if whole:
        assert root == {}
        return TypeAdapter(JsonValue).validate_json("".join(whole))
    return root


async def read_oversize(client: Client[FastMCPTransport], summary: Tree) -> Tree:
    """Read every page of an oversize summary and rebuild the output.

    Args:
        client (Client[FastMCPTransport]): A client of the server that gave the summary.
        summary (Tree): The structured content of the summary.

    Returns:
        Tree: The output the tool would have returned inline.
    """
    found = OversizeSummary.model_validate(summary)
    pages: list[ResultPage] = []
    for number in range(found.n_pages):
        (page,) = await client.read_resource(found.uri.replace("{page}", str(number)))
        assert isinstance(page, TextResourceContents)
        pages.append(ResultPage.model_validate_json(page.text))
    rebuilt = rebuild(pages)
    assert isinstance(rebuilt, dict)
    return rebuilt
