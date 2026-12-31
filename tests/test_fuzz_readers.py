"""Fuzz every reader of untrusted bytes: it parses, or it raises its documented error.

Each reader has one check function. The check runs the reader and accepts its return or the
error type its docstring names; any other exception, a hang, or a write anywhere in the temp
tree fails the test. Three generators feed every reader:

1. raw bytes (full Unicode text for the readers of text);
2. a seed from `tests/fuzz-seeds/<reader>/` with 1 to 8 random edits;
3. structured JSON text with one adversarial edit: an overflowing number literal, a lone
   surrogate escape, a BOM, UTF-16, a duplicate key, deep nesting, or a field of a valid
   envelope swapped for another JSON type.

A crashing input is added to `tests/fuzz-seeds/<reader>/` under a name that says what it
broke; `test_seed_replays` runs every file there through its reader without Hypothesis, so a
fixed bug stays fixed even when Hypothesis is off. The Hypothesis profiles are in
`tests/conftest.py`. The generator tests and the oversized inputs carry the `fuzz` marker:
`poe fuzz` runs only those, `poe test` leaves them out (the oversized inputs alone take 11 s)
and keeps the seed replay. The files of a batch worker (``run_*``) are checked by
`tests/test_fuzz_run_directory.py`, the operation log by `tests/test_fuzz_operation_log.py`;
here they get generator 2 and the seed replay.

| reader                                   | input         | documented outcome                    |
|------------------------------------------|---------------|---------------------------------------|
| parse_json                               | bytes         | JsonValue (finite) or SchemaError     |
| parse_json, then load_input per type     | bytes         | document or SchemaError               |
| read_stored (well-formed id)             | bytes         | Stored or SchemaError                 |
| read_stored (fuzzed id)                  | str           | Stored or SchemaError                 |
| ObjectStore.get, file overwritten        | bytes         | Stored, StoreError or SchemaError     |
| ObjectStore.get_any, the same file       | bytes         | Stored, StoreError or SchemaError     |
| ObjectStore.stored_answer, the same file | bytes         | a digest or StoreError                |
| ObjectStore.put over such a file         | bytes         | its id or StoreError, file unchanged  |
| ObjectStore.get / contains, any id       | str           | StoreError (or a bool from contains)  |
| AnnotationLog.read                       | bytes         | entries or LogError                   |
| ActionStore.get, file overwritten        | bytes         | SavedAction or ActionError            |
| open_project, manifest overwritten       | bytes         | a session or ProjectBindingError      |
| SchemaVer.parse                          | str           | SchemaVer or SchemaError              |
| require_ascii                            | str           | the input, or NonAsciiExpressionError |
| ApprovalGate.redeem                      | str or None   | None or ApprovalDeniedError           |
"""

import contextlib
import json
import math
import re
import tempfile
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path
from typing import Final

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import JsonValue
from tests.fuzz_inputs import isolated, unchanged
from tests.test_fuzz_operation_log import check as check_operation_log
from tests.test_fuzz_run_directory import check as check_run_file

from spectrafit.model.ascii_names import NAME_TABLE, NonAsciiExpressionError, require_ascii
from spectrafit.project import (
    REGISTRY,
    AnnotationLog,
    LogError,
    ObjectStore,
    RawSignal,
    StoreError,
    content_hash,
    content_hash_of_body,
)
from spectrafit.project.annotation_export import log_bytes
from spectrafit.project.approval import ApprovalDeniedError, ApprovalGate
from spectrafit.project.saved_actions import ActionError, ActionStore
from spectrafit.project.session import (
    MANIFEST,
    STATE_FOLDER,
    PathPolicy,
    ProjectBindingError,
    init_project,
    open_project,
)
from spectrafit.project.settings import PROJECT_FILE, SettingsError, effective_settings
from spectrafit.schema import (
    Document,
    SchemaError,
    SchemaVer,
    canonical_json,
    load_input,
    parse_json,
    read_stored,
)

fuzz = pytest.mark.fuzz
"""Marks the tests that `poe fuzz` runs alone and `poe test` leaves out (they are slow); the
seed replay is not marked, so the regression inputs stay in the main gate."""

SEED_ROOT: Final = Path(__file__).parent / "fuzz-seeds"
_ID: Final = re.compile(r"sha256:[0-9a-f]{64}")
_PLAN: Final = "plan-0123456789abcdef"

type _Check = Callable[[bytes], None]
type _TextCheck = Callable[[str | None], None]
type _Snapshot = dict[str, tuple[int, bytes]]

_FUZZ: Final = settings(deadline=None)
"""No deadline: a slow example is no failure; a hang is one, and `tests/conftest.py` stops it."""


def _seed_bytes(reader: str) -> list[bytes]:
    return [path.read_bytes() for path in sorted((SEED_ROOT / reader).iterdir()) if path.is_file()]


def _text(data: bytes) -> str:
    """Read seed or mutated bytes as text; bytes that are not UTF-8 become lone surrogates.

    Returns:
        str: The text; every byte string maps to some string.
    """
    return data.decode("utf-8", errors="surrogateescape")


_ENVELOPE: Final = (SEED_ROOT / "read_stored" / "raw-signal-envelope.json").read_bytes()
_VALID_ID: Final = (SEED_ROOT / "content_id" / "content-id.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------- watching the temp tree


def _snapshot(root: Path) -> _Snapshot:
    """Record every path under ``root`` with its mtime_ns and bytes (empty for a directory).

    Returns:
        _Snapshot: Relative path to (mtime_ns, content); equal snapshots mean that nothing
            was written, created, touched or removed.
    """
    result: _Snapshot = {}
    for path in [root, *sorted(root.rglob("*"))]:
        content = path.read_bytes() if path.is_file() else b""
        result[str(path.relative_to(root))] = (path.stat().st_mtime_ns, content)
    return result


def _plant(root: Path) -> Path:
    """Make ``project/`` for the reader and ``neighbour/canary.txt`` beside it.

    Returns:
        Path: The project directory.
    """
    (root / "neighbour").mkdir()
    (root / "neighbour" / "canary.txt").write_bytes(b"canary")
    project = root / "project"
    project.mkdir()
    return project


def _object_path(store: ObjectStore, content_id: str) -> Path:
    digest = content_id.removeprefix("sha256:")
    return store.root / "objects" / digest[:2] / f"{digest}.json"


# ---------------------------------------------------------------- the readers, one check each


def _assert_finite(value: JsonValue) -> None:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            assert math.isfinite(item), f"parse_json returned the non-finite value {item}"
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())


def _check_parse_json(data: bytes) -> None:
    try:
        value = parse_json(data)
    except SchemaError:
        return
    _assert_finite(value)


def _check_load_input(data: bytes) -> None:
    try:
        value = parse_json(data)
    except SchemaError:
        return
    if not isinstance(value, dict):
        return
    for model in REGISTRY.types():
        with contextlib.suppress(SchemaError):
            load_input(model, value)


def _models_for(data: bytes) -> list[type[Document]]:
    """Pick the types to read ``data`` as: the raw signal and the type its doc_type names.

    One mismatch (a wrong doc_type) and one match cover both paths of the type check; reading
    the same megabytes as every registered type would only repeat them.

    Returns:
        list[type[Document]]: One or two registered document types.
    """
    models: list[type[Document]] = [RawSignal]
    try:
        envelope = parse_json(data)
        if isinstance(envelope, dict) and isinstance(envelope.get("doc_type"), str):
            named = REGISTRY.model_for(str(envelope["doc_type"]))
            if named is not RawSignal:
                models.append(named)
    except (SchemaError, KeyError):  # not JSON, or a doc_type no type is registered under
        pass
    return models


def _check_read_stored(data: bytes) -> None:
    for model in _models_for(data):
        with contextlib.suppress(SchemaError):
            read_stored(model, data, REGISTRY, _VALID_ID)


def _honest_id(data: bytes) -> str | None:
    """Compute the id the store would accept for ``data``.

    Returns:
        str | None: The id, or None if ``data`` is not an envelope.
    """
    try:
        envelope = parse_json(data)
        if not isinstance(envelope, dict):
            return None
        doc_type = envelope.get("doc_type")
        version = envelope.get("schema_version")
        body = envelope.get("body")
        if not (isinstance(doc_type, str) and isinstance(version, str) and isinstance(body, dict)):
            return None
        return content_hash_of_body(doc_type, SchemaVer.parse(version).model, body)
    except ValueError:  # SchemaError, or a doc_type with a lone surrogate (UnicodeEncodeError)
        return None


def _get_object(data: bytes) -> None:
    """Overwrite an object file with ``data`` under the id it honestly hashes to, then read it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = ObjectStore(root=_plant(root))
        content_id = _honest_id(data) or _VALID_ID
        path = _object_path(store, content_id)
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        before = _snapshot(root)
        for model in _models_for(data):
            with contextlib.suppress(StoreError, SchemaError):
                store.get(model, content_id, REGISTRY)
        with contextlib.suppress(StoreError, SchemaError):
            store.get_any(content_id, REGISTRY)
        with contextlib.suppress(StoreError):
            assert _ID.fullmatch(store.stored_answer(content_id)) is not None
        assert _snapshot(root) == before


def _put_over(data: bytes) -> None:
    """Put documents whose object file already holds ``data``; the file must stay as it is.

    The documents are the one ``data`` reads as, if it does, and the raw signal of the seed.
    """
    with contextlib.suppress(SchemaError):
        _put_one_over(data, read_stored(RawSignal, data, REGISTRY, _VALID_ID).document)
    _put_one_over(data, read_stored(RawSignal, _ENVELOPE, REGISTRY, _VALID_ID).document)


def _put_one_over(data: bytes, doc: RawSignal) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = ObjectStore(root=_plant(root))
        content_id = content_hash(doc)
        path = _object_path(store, content_id)
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        before = _snapshot(root)
        try:
            stored_as = store.put(doc)
        except StoreError:
            pass
        else:  # outside the try: an id for an object that cannot be read is a failure
            assert stored_as == content_id
            assert store.get(RawSignal, content_id, REGISTRY).document == doc
        assert _snapshot(root) == before


def test_the_put_check_fails_if_a_successful_put_leaves_an_unreadable_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = read_stored(RawSignal, _ENVELOPE, REGISTRY, _VALID_ID).document
    monkeypatch.setattr(ObjectStore, "put", lambda _store, put: content_hash(put))
    with pytest.raises(StoreError, match="is damaged"):
        _put_one_over(b"bad", doc)


def _check_object_store(data: bytes) -> None:
    _get_object(data)
    _put_over(data)
    try:  # the canonical form passes the store's own checks and reaches `read_stored`
        canonical = canonical_json(parse_json(data))
    except SchemaError:
        return
    _get_object(canonical)
    _put_over(canonical)


def _read_log(data: bytes) -> None:
    """Read a log file of any bytes, and its bytes as a container takes them."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log = AnnotationLog(path=_plant(root) / "annotations.jsonl")
        log.path.write_bytes(data)
        before = _snapshot(root)
        with contextlib.suppress(LogError):
            log.read()
        assert _snapshot(root) == before
        with unchanged(root), contextlib.suppress(LogError):
            assert data.startswith(log_bytes(log))


def _canonical_lines(data: bytes) -> bytes:
    lines: list[bytes] = []
    for line in data.split(b"\n"):
        try:
            lines.append(canonical_json(parse_json(line)))
        except SchemaError:
            lines.append(line)
    return b"\n".join(lines)


def _check_annotation_log(data: bytes) -> None:
    _read_log(data)
    _read_log(_canonical_lines(data))


def _check_settings_file(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        project = _plant(root)
        (project / PROJECT_FILE).write_bytes(data)
        before = _snapshot(root)
        with contextlib.suppress(SettingsError):
            effective_settings(project_root=project)
        assert _snapshot(root) == before


def _check_saved_action(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        actions = ActionStore(root=_plant(root) / "actions")
        file = actions.root / "smooth_twice" / "v1.json"
        file.parent.mkdir(parents=True)
        file.write_bytes(data)
        before = _snapshot(root)
        with contextlib.suppress(ActionError):
            read = actions.get("smooth_twice")
            assert (read.name, read.version) == ("smooth_twice", 1)
        assert _snapshot(root) == before


def _check_schema_ver(text: str | None) -> None:
    assert text is not None
    try:
        version = SchemaVer.parse(text)
    except SchemaError:
        return
    assert str(version) == text
    assert version.model >= 1


def _check_require_ascii(text: str | None) -> None:
    assert text is not None
    outside = [index for index, character in enumerate(text) if ord(character) > 0x7F]
    if not outside:
        assert require_ascii(text) == text
        return
    with pytest.raises(NonAsciiExpressionError) as caught:
        require_ascii(text)
    covered: set[int] = set()
    for violation in caught.value.violations:
        assert 1 <= violation.column <= len(text)
        assert ord(text[violation.column - 1]) > 0x7F
        covered.update(
            range(violation.column - 1, violation.column - 1 + len(violation.characters))
        )
    assert set(outside) <= covered


def _check_redeem(text: str | None) -> None:
    gate = ApprovalGate()
    token = gate.issue(_PLAN)
    if text == token.value:  # not garbage
        return
    with pytest.raises(ApprovalDeniedError):
        gate.redeem(text, _PLAN)
    assert gate.pending_count == 1
    gate.redeem(token.value, _PLAN)
    assert gate.pending_count == 0


def _check_project_manifest(data: bytes) -> None:
    """A manifest opens the project or refuses it by type; no reader changes a refused one."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        init_project(root)
        manifest = root / STATE_FOLDER / MANIFEST
        manifest.write_bytes(data)
        message = ""
        try:
            with unchanged(root):
                open_project(root, policy=PathPolicy.LOCATE)
        except ProjectBindingError as error:
            message = str(error)
        assert tmp not in message
        if not message:
            init_project(root)
        assert manifest.read_bytes() == data


def _check_object_id(text: str | None) -> None:
    assert text is not None
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = ObjectStore(root=_plant(root))
        before = _snapshot(root)
        with pytest.raises(StoreError):
            store.get(RawSignal, text, REGISTRY)
        with contextlib.suppress(StoreError):
            assert store.contains(text) is False
        assert _snapshot(root) == before


def _check_content_id(text: str | None) -> None:
    assert text is not None
    try:
        stored = read_stored(RawSignal, _ENVELOPE, REGISTRY, text)
    except SchemaError:
        assert _ID.fullmatch(text) is None
        return
    assert stored.content_id == text
    assert _ID.fullmatch(text)


_BYTES_CHECKS: Final[dict[str, _Check]] = {
    "parse_json": _check_parse_json,
    "load_input": _check_load_input,
    "read_stored": _check_read_stored,
    "object_store": _check_object_store,
    "annotation_log": _check_annotation_log,
    "settings_file": _check_settings_file,
    "saved_action": _check_saved_action,
    "project_manifest": _check_project_manifest,
}
_TEXT_CHECKS: Final[dict[str, _TextCheck]] = {
    "schema_ver": _check_schema_ver,
    "require_ascii": _check_require_ascii,
    "approval": _check_redeem,
    "object_id": _check_object_id,
    "content_id": _check_content_id,
}


def _from_text(check: _TextCheck) -> _Check:
    return lambda data: check(_text(data))


_REPLAY: Final[dict[str, _Check]] = {
    **{name: isolated(check) for name, check in _BYTES_CHECKS.items()},
    **{name: isolated(_from_text(check)) for name, check in _TEXT_CHECKS.items()},
    **{f"run_{file}": partial(check_run_file, file) for file in ("manifest", "shard", "ledger")},
    "operation_log": check_operation_log,
}
_SEEDS: Final[dict[str, list[bytes]]] = {name: _seed_bytes(name) for name in _REPLAY}


# ---------------------------------------------------------------- generators

_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**53 - 1), max_value=2**53 - 1),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(),
)
_json_values: st.SearchStrategy[JsonValue] = st.recursive(
    _scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(), children, max_size=4),
    ),
    max_leaves=12,
)

_EDITS: Final = ("flip", "insert", "delete", "truncate", "duplicate")


@st.composite
def _mutated(draw: st.DrawFn, seed: bytes) -> bytes:
    """Apply 1 to 8 random edits to a seed: flip a byte, insert, delete, truncate, duplicate.

    Returns:
        bytes: The edited seed.
    """
    data = bytearray(seed)
    for _ in range(draw(st.integers(min_value=1, max_value=8))):
        edit = draw(st.sampled_from(_EDITS))
        position = draw(st.integers(min_value=0, max_value=len(data)))
        if edit == "flip" and data:
            data[min(position, len(data) - 1)] ^= draw(st.integers(min_value=1, max_value=255))
        elif edit == "insert":
            data[position:position] = draw(st.binary(min_size=1, max_size=8))
        elif edit == "delete":
            del data[position : position + draw(st.integers(min_value=1, max_value=8))]
        elif edit == "truncate":
            del data[position:]
        elif edit == "duplicate":
            length = draw(st.integers(min_value=1, max_value=32))
            data[position:position] = data[position : position + length]
    return bytes(data)


_NUMBER: Final = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_STRING: Final = re.compile(r'"(?:[^"\\]|\\.)*"')
_KEY: Final = re.compile(r'"(?:[^"\\]|\\.)*"\s*:')
_LITERALS: Final = ("1e999", "-1e999", "-0", "9007199254740993", "1e-400")
_DEPTHS: Final = (1, 100, 1000, 3000, 10_000, 30_000)
_SEPARATORS: Final = ((",", ":"), (", ", ": "), (" , ", " : "), (",\t", ":\n"))
_ADVERSARIAL: Final = ("number", "surrogate", "bom", "utf16", "duplicate", "nesting", "swap")
_PLACEHOLDER: Final = "NEST"
_OTHER_TYPES: Final[tuple[JsonValue, ...]] = (None, True, 1, 1.5, "x", "", [], {}, [1], {"a": 1})


def _replace_span(text: str, spans: list[tuple[int, int]], new: str, pick: int) -> str:
    start, end = spans[pick % len(spans)]
    return text[:start] + new + text[end:]


@st.composite
def _swapped(draw: st.DrawFn, value: JsonValue) -> JsonValue:
    """Swap one field of an envelope (or of its body) for a value of another JSON type.

    Returns:
        JsonValue: The value with one field replaced; a non-object is wrapped in a list.
    """
    if not isinstance(value, dict) or not value:
        return [value]
    target = dict(value)
    body = target.get("body")
    holder = target
    if isinstance(body, dict) and body and draw(st.booleans()):
        holder = dict(body)
        target["body"] = holder
    key = draw(st.sampled_from(sorted(holder)))
    holder[key] = draw(st.one_of(st.sampled_from(_OTHER_TYPES), _json_values))
    return target


@st.composite
def _structured(draw: st.DrawFn, bases: list[JsonValue]) -> bytes:
    """Serialise a JSON value with random whitespace, then apply one adversarial edit.

    Returns:
        bytes: JSON text (or a re-encoding of it) that is damaged on purpose.
    """
    value = draw(st.one_of(st.sampled_from(bases), _json_values))
    edit = draw(st.sampled_from(_ADVERSARIAL))
    if edit == "swap":
        value = draw(_swapped(value))
    text = json.dumps(
        value,
        indent=draw(st.one_of(st.none(), st.integers(min_value=0, max_value=4), st.just("\t"))),
        separators=draw(st.sampled_from(_SEPARATORS)),
        ensure_ascii=draw(st.booleans()),
    )
    pick = draw(st.integers(min_value=0, max_value=1000))
    match edit:
        case "number":
            literal = draw(st.sampled_from(_LITERALS))
            spans = [match.span() for match in _NUMBER.finditer(text)]
            text = _replace_span(text, spans, literal, pick) if spans else f"[{literal},{text}]"
        case "surrogate":
            spans = [match.span() for match in _STRING.finditer(text)]
            lone = '"\\ud800"'
            text = _replace_span(text, spans, lone, pick) if spans else f"[{lone},{text}]"
        case "bom":
            return b"\xef\xbb\xbf" + text.encode("utf-8", errors="surrogatepass")
        case "utf16":
            codec = draw(st.sampled_from(["utf-16", "utf-16-le", "utf-16-be", "utf-32"]))
            return text.encode(codec, errors="surrogatepass")
        case "duplicate":
            keys = list(_KEY.finditer(text))
            if keys:
                found = keys[pick % len(keys)]
                text = text[: found.start()] + found.group(0) + "null," + text[found.start() :]
            else:
                text = '{"a":1,"a":2}'
        case "nesting":
            text = draw(_nested(value))
    # surrogatepass: a base read from a seed may hold a lone surrogate (the crash seeds do)
    return text.encode("utf-8", errors="surrogatepass")


@st.composite
def _nested(draw: st.DrawFn, value: JsonValue) -> str:
    """Wrap ``value`` in deep arrays or objects, bare or as a field of the body of an envelope.

    Returns:
        str: JSON text nested to a depth drawn from `_DEPTHS`.
    """
    depth = draw(st.sampled_from(_DEPTHS))
    arrays = draw(st.booleans())
    opening, closing = ("[", "]") if arrays else ('{"a":', "}")
    nest = opening * depth + "0" + closing * depth
    if isinstance(value, dict) and isinstance(value.get("body"), dict) and draw(st.booleans()):
        version = draw(st.sampled_from(["1-0-0", "1-0-1", "1-0-9"]))
        envelope = {**value, "schema_version": version, "body": {"x": _PLACEHOLDER}}
        return json.dumps(envelope).replace(f'"{_PLACEHOLDER}"', nest)
    return nest


def _bases(reader: str) -> list[JsonValue]:
    """Parse the first line of every seed of a reader; seeds that are not JSON are skipped.

    Returns:
        list[JsonValue]: Base values for the structured generator; never empty.
    """
    values: list[JsonValue] = []
    for seed in _SEEDS[reader]:
        with contextlib.suppress(SchemaError):
            values.append(parse_json(seed.split(b"\n")[0]))
    return values or [{"doc_type": "raw_signal", "schema_version": "1-0-0", "body": {}}]


def _structured_for(reader: str) -> st.SearchStrategy[bytes]:
    structured = _structured(_bases(reader))
    if reader == "annotation_log":
        return st.tuples(structured, st.booleans()).map(lambda pair: pair[0] + b"\n" * pair[1])
    return structured


_NAMES: Final = tuple(entry.characters for entry in NAME_TABLE)
_ascii_text = st.text(alphabet=st.characters(max_codepoint=0x7F), max_size=20)
_ANY_UNICODE = st.text(
    alphabet=st.one_of(st.characters(), st.characters(categories=["Cs"])), max_size=40
)
"""Every code point, lone surrogates included (Hypothesis leaves them out by default)."""
_VERSION_PIECES: Final = ("0", "1", "9", "00", "-", "--", " ", "\n", "\x00", "٣", "−")
_TEXT_STRUCTURED: Final[dict[str, st.SearchStrategy[str | None]]] = {
    "schema_ver": st.one_of(
        st.lists(st.sampled_from([*_VERSION_PIECES, "1-0-0", "9" * 5000]), max_size=8).map("".join),
        st.from_regex(r"[0-9]{0,8}-[0-9]{0,8}-[0-9]{0,8}\n?", fullmatch=True),
    ),
    "require_ascii": st.lists(st.one_of(_ascii_text, st.sampled_from(_NAMES)), max_size=10).map(
        "".join
    ),
    "approval": st.one_of(
        st.none(),
        st.from_regex(r"[A-Za-z0-9_-]{0,64}", fullmatch=True),
        st.sampled_from(["", " ", "\x00", "\ud800", "\udcff", "é", "a" * 100_000]),
    ),
    "object_id": st.one_of(
        st.from_regex(r"sha256:[0-9a-fA-F]{0,70}\n?", fullmatch=True),
        st.sampled_from(
            [
                "sha256:../../etc/passwd",
                "sha256:" + "../" * 21 + "ab",
                "SHA256:" + "ab" * 32,
                "sha256:" + "ab" * 32 + "/x",
                "sha256:" + "١" * 64,
                "",
            ]
        ),
    ),
    "content_id": st.from_regex(r"sha256:[0-9a-fA-F]{60,68}\n?", fullmatch=True),
}
_TEXT_RAW: Final[dict[str, st.SearchStrategy[str | None]]] = {
    "schema_ver": st.text(max_size=40),
    "require_ascii": _ANY_UNICODE,
    "approval": st.one_of(st.none(), _ANY_UNICODE),
    "object_id": _ANY_UNICODE,
    "content_id": _ANY_UNICODE,
}


# ---------------------------------------------------------------- the tests


_OLDER_OBJECT: Final = (SEED_ROOT / "object_store" / "raw-signal-object.json").read_bytes()
"""A stored object of an older version: only such bytes reach the comparison after a migration,
which random bytes never do."""


@fuzz
@pytest.mark.parametrize("reader", sorted(_BYTES_CHECKS))
@_FUZZ
@given(data=st.binary(max_size=4096))
@example(data=_OLDER_OBJECT)
def test_raw_bytes(reader: str, data: bytes) -> None:
    _REPLAY[reader](data)


@fuzz
@pytest.mark.parametrize("reader", sorted(_REPLAY))
@_FUZZ
@given(draw=st.data())
def test_mutated_seed(reader: str, draw: st.DataObject) -> None:
    seed = draw.draw(st.sampled_from(_SEEDS[reader]))
    _REPLAY[reader](draw.draw(_mutated(seed)))


@fuzz
@pytest.mark.parametrize("reader", sorted(_BYTES_CHECKS))
@_FUZZ
@given(draw=st.data())
def test_structured_json(reader: str, draw: st.DataObject) -> None:
    _REPLAY[reader](draw.draw(_structured_for(reader)))


@fuzz
@pytest.mark.parametrize("reader", sorted(_TEXT_CHECKS))
@_FUZZ
@given(draw=st.data())
def test_raw_text(reader: str, draw: st.DataObject) -> None:
    isolated(_TEXT_CHECKS[reader])(draw.draw(_TEXT_RAW[reader]))


@fuzz
@pytest.mark.parametrize("reader", sorted(_TEXT_CHECKS))
@_FUZZ
@given(draw=st.data())
def test_structured_text(reader: str, draw: st.DataObject) -> None:
    isolated(_TEXT_CHECKS[reader])(draw.draw(_TEXT_STRUCTURED[reader]))


# ---------------------------------------------------------------- seeds


_SEED_FILES: Final = [
    path for name in sorted(_REPLAY) for path in sorted((SEED_ROOT / name).iterdir())
]
"""The seeds of this file's readers; the other files replay their own."""


@pytest.mark.parametrize("path", _SEED_FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_seed_replays(path: Path) -> None:
    _REPLAY[path.parent.name](path.read_bytes())


@fuzz
@pytest.mark.parametrize("path", _SEED_FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_seed_replays_in_poe_fuzz(path: Path) -> None:
    _REPLAY[path.parent.name](path.read_bytes())


# ---------------------------------------------------------------- oversized input

_MIB = 1024 * 1024
_ENVELOPE_HEAD = '{"body":{"x":'
_ENVELOPE_TAIL = '},"doc_type":"raw_signal","schema_version":"1-0-1"}'


@cache
def _oversized(name: str) -> bytes:
    """Build one oversized input: a 4 MiB string, a million-element array or 30000 levels.

    Returns:
        bytes: The input, bare or as a field of the body of a raw_signal envelope.
    """
    string = '"' + "a" * (4 * _MIB) + '"'
    array = "[" + ",".join(["0"] * 1_000_000) + "]"
    nesting = "[" * 30_000 + "0" + "]" * 30_000
    cases = {
        "string-4MiB": string,
        "array-1M": array,
        "nesting-30000": nesting,
        "envelope-string-4MiB": _ENVELOPE_HEAD + string + _ENVELOPE_TAIL,
        "envelope-array-1M": _ENVELOPE_HEAD + array + _ENVELOPE_TAIL,
        "envelope-nesting-30000": _ENVELOPE_HEAD + nesting + _ENVELOPE_TAIL,
    }
    return cases[name].encode("utf-8")


_OVERSIZED: Final = (
    "string-4MiB",
    "array-1M",
    "nesting-30000",
    "envelope-string-4MiB",
    "envelope-array-1M",
    "envelope-nesting-30000",
)


@fuzz
@pytest.mark.parametrize("name", _OVERSIZED)
@pytest.mark.parametrize("reader", sorted(_BYTES_CHECKS))
def test_oversized_input_finishes_with_a_documented_outcome(reader: str, name: str) -> None:
    _REPLAY[reader](_oversized(name))
