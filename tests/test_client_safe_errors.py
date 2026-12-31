"""Store and log errors are client-safe: exact text, a next step, no absolute path.

One trigger per `StoreError` and `LogError` path the store and log tests reach. Each text is
asserted whole, so it also pins the problem and the next step of every raise site.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pytest
from fastmcp import Client
from fastmcp.exceptions import MCPError
from mcp_types import TextContent

from spectrafit.errors import LogError, SpectraFitError, StoreError
from spectrafit.mcp import build_server
from spectrafit.project import REGISTRY, RawSignal, SourceFile, content_hash
from spectrafit.project.annotations import Annotation, AnnotationLog, Retraction
from spectrafit.project.hashing import content_hash_of_body
from spectrafit.project.store import ObjectStore
from spectrafit.schema import canonical_json, dump_envelope, parse_json

NEXT: Final = "Next step: "
UNKNOWN_ID: Final = "sha256:" + "ab" * 32
OTHER: Final = "sha256:" + "22" * 32
RESTORE: Final = (
    "Next step: restore the object from a backup; the store never repairs or overwrites objects."
)
PERMISSIONS: Final = (
    "Next step: check that the object is a regular file and that you may read and write "
    "the object store."
)
REPAIR_LAST: Final = "Next step: repair the last line of the log before reading or adding to it."
T0: Final = datetime(2026, 11, 9, 10, 0, tzinfo=UTC)

type _Trigger = Callable[[Path], None]


def _signal() -> RawSignal:
    return RawSignal(
        axis=[1.0, 2.0],
        values=[0.1, 0.25],
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32),
    )


SIGNAL_ID: Final = content_hash(_signal())


def _store(root: Path) -> ObjectStore:
    return ObjectStore(root=root / "store")


def _object(store: ObjectStore, content_id: str) -> Path:
    digest = content_id.removeprefix("sha256:")
    return store.root / "objects" / digest[:2] / f"{digest}.json"


def _plant(root: Path, raw: bytes, content_id: str = UNKNOWN_ID) -> ObjectStore:
    store = _store(root)
    path = _object(store, content_id)
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    return store


def _get_planted(raw: bytes) -> _Trigger:
    def trigger(root: Path) -> None:
        _plant(root, raw).get(RawSignal, UNKNOWN_ID, REGISTRY)

    return trigger


def _get_missing(root: Path) -> None:
    _store(root).get(RawSignal, UNKNOWN_ID, REGISTRY)


def _get_directory(root: Path) -> None:
    store = _store(root)
    _object(store, UNKNOWN_ID).mkdir(parents=True)
    store.get(RawSignal, UNKNOWN_ID, REGISTRY)


def _put_over_directory(root: Path) -> None:
    store = _store(root)
    _object(store, SIGNAL_ID).mkdir(parents=True)
    store.put(_signal())


def _put_divergent(root: Path) -> None:
    store = _store(root)
    path = _object(store, store.put(_signal()))
    path.write_bytes(path.read_bytes() + b" ")
    store.put(_signal())


def _get_flipped(root: Path) -> None:
    store = _store(root)
    content_id = store.put(_signal())
    path = _object(store, content_id)
    path.write_bytes(path.read_bytes().replace(b"0.25", b"0.26"))
    store.get(RawSignal, content_id, REGISTRY)


def _get_not_canonical(root: Path) -> None:
    store = _store(root)
    content_id = store.put(_signal())
    path = _object(store, content_id)
    path.write_bytes(path.read_bytes().replace(b'{"body":', b'{ "body":', 1))
    store.get(RawSignal, content_id, REGISTRY)


def _get_bad_id(root: Path) -> None:
    _store(root).get(RawSignal, "../" + "ab" * 32, REGISTRY)


def _contains_bad_id(root: Path) -> None:
    _store(root).contains("md5:" + "ab" * 16)


def _note(text: str = "peak looks odd") -> Annotation:
    return Annotation(target="sha256:" + "11" * 32, author="morgan", created=T0, text=text)


def _log(root: Path) -> AnnotationLog:
    return AnnotationLog(path=root / "log" / "annotations.jsonl")


def _append_torn(root: Path) -> None:
    log = _log(root)
    log.append(_note("one"))
    log.path.write_bytes(log.path.read_bytes()[:-10])
    log.append(_note("two"))


def _append_twice(root: Path) -> None:
    log = _log(root)
    log.append(_note())
    log.append(_note())


def _retract_unknown(root: Path) -> None:
    _log(root).append(Retraction(entry=OTHER, author="morgan", created=T0))


def _three(root: Path) -> tuple[AnnotationLog, list[bytes]]:
    log = _log(root)
    for index in range(3):
        log.append(_note(f"note {index}"))
    return log, log.path.read_bytes().split(b"\n")[:3]


def _read_lines(replace: Callable[[list[bytes]], list[bytes]]) -> _Trigger:
    def trigger(root: Path) -> None:
        log, lines = _three(root)
        log.path.write_bytes(b"\n".join(replace(lines)))
        log.read()

    return trigger


def _pretty(line: bytes) -> bytes:
    return canonical_json(parse_json(line)).replace(b'{"body":', b'{ "body":', 1)


def _invalid_target(line: bytes) -> bytes:
    envelope = parse_json(line)
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    body["target"] = "not-a-hash"
    return canonical_json(envelope)


def _retract_over_damage(root: Path) -> None:
    log = _log(root)
    note_id = log.append(_note())
    with log.path.open("ab") as handle:
        handle.write(b"{}\n")
    log.append(Retraction(entry=note_id, author="morgan", created=T0))


def _foreign(lines: list[bytes]) -> list[bytes]:
    return [lines[0], lines[1], dump_envelope(_signal()), b""]


ENVELOPE_PREFIX: Final = f"object {UNKNOWN_ID} is damaged: not a document envelope: "
STORE_CASES: Final[dict[str, tuple[_Trigger, str]]] = {
    "missing": (
        _get_missing,
        (
            f"no object {UNKNOWN_ID} in the object store. "
            "Next step: check the id, or put the object first."
        ),
    ),
    "unreadable": (
        _get_directory,
        f"object {UNKNOWN_ID} cannot be read (Is a directory). {PERMISSIONS}",
    ),
    "unreadable-on-put": (
        _put_over_directory,
        f"object {SIGNAL_ID} exists but cannot be read (Is a directory). {PERMISSIONS}",
    ),
    "divergent": (
        _put_divergent,
        f"object {SIGNAL_ID} already exists with different bytes. {RESTORE}",
    ),
    "flipped": (_get_flipped, f"object {SIGNAL_ID} is damaged: its stored bytes hash to "),
    "not-canonical": (
        _get_not_canonical,
        f"object {SIGNAL_ID} is not canonical: its bytes differ from the RFC 8785 form. {RESTORE}",
    ),
    "not-json": (
        _get_planted(b"not json"),
        f"{ENVELOPE_PREFIX}Expecting value: line 1 column 1 (char 0). {RESTORE}",
    ),
    "deeply-nested": (
        _get_planted(b"[" * 100_000),
        f"{ENVELOPE_PREFIX}JSON nested too deeply. {RESTORE}",
    ),
    "missing-keys": (
        _get_planted(b'{"doc_type": "raw_signal"}'),
        f"{ENVELOPE_PREFIX}schema_version: Field required; body: Field required. {RESTORE}",
    ),
    "extra-key": (
        _get_planted(
            b'{"doc_type": "raw_signal", "schema_version": "1-0-0", "body": {}, "extra": 1}'
        ),
        f"{ENVELOPE_PREFIX}extra: Extra inputs are not permitted. {RESTORE}",
    ),
    "non-finite": (
        _get_planted(b'{"body":{"a":1e999},"doc_type":"raw_signal","schema_version":"1-0-0"}'),
        f"{ENVELOPE_PREFIX}number literal overflows a double. {RESTORE}",
    ),
    "bad-version": (
        _get_planted(b'{"body":{},"doc_type":"raw_signal","schema_version":"one"}'),
        (
            f"object {UNKNOWN_ID} is damaged: not a SchemaVer (expected MODEL-REVISION-ADDITION, "
            f"e.g. 1-0-0): 'one'. {RESTORE}"
        ),
    ),
    "bad-id": (
        _get_bad_id,
        "not a content id (sha256: plus 64 lowercase hex digits): '../"
        + "ab" * 32
        + "'. Next step: pass sha256: followed by 64 lowercase hex digits.",
    ),
    "bad-id-contains": (
        _contains_bad_id,
        "not a content id (sha256: plus 64 lowercase hex digits): 'md5:"
        + "ab" * 16
        + "'. Next step: pass sha256: followed by 64 lowercase hex digits.",
    ),
}

LINE_2: Final = "Next step: repair line 2 of the log, or restore the log from a backup."
LOG_CASES: Final[dict[str, tuple[_Trigger, str]]] = {
    "append-torn": (
        _append_torn,
        (
            "annotations.jsonl: the log does not end in a newline, an earlier append was cut "
            f"short. {REPAIR_LAST}"
        ),
    ),
    "duplicate": (
        _append_twice,
        (
            f"entry {content_hash(_note())} is already in the log annotations.jsonl. "
            "Next step: leave the entry out; the log already holds it."
        ),
    ),
    "retract-unknown": (
        _retract_unknown,
        (
            f"retraction names no annotation in the log: {OTHER}. "
            "Next step: retract the id of an annotation of this log."
        ),
    ),
    "retract-over-damage": (
        _retract_over_damage,
        (
            "annotations.jsonl: line 2: not a document envelope: doc_type: Field required; "
            f"schema_version: Field required; body: Field required. {LINE_2}"
        ),
    ),
    "read-cut-short": (
        _read_lines(lambda lines: [lines[0], lines[1], lines[2][:-7]]),
        f"annotations.jsonl: line 3 is cut short, it has no terminating newline. {REPAIR_LAST}",
    ),
    "empty-line": (
        _read_lines(lambda lines: [lines[0], b"", lines[2], b""]),
        f"annotations.jsonl: line 2: Expecting value: line 1 column 1 (char 0). {LINE_2}",
    ),
    "bad-utf8": (
        _read_lines(lambda lines: [lines[0], lines[1], b"\xff\xfe", b""]),
        (
            "annotations.jsonl: line 3: 'utf-8' codec can't decode byte 0xff in position 0: "
            "invalid start byte. Next step: repair line 3 of the log, or restore the log from a "
            "backup."
        ),
    ),
    "not-canonical": (
        _read_lines(lambda lines: [lines[0], _pretty(lines[1]), lines[2], b""]),
        (
            "annotations.jsonl: line 2: not canonical: the bytes differ from the RFC 8785 form. "
            f"{LINE_2}"
        ),
    ),
    "not-an-envelope": (
        _read_lines(lambda lines: [lines[0], b"[1]", lines[2], b""]),
        (
            "annotations.jsonl: line 2: not a document envelope: value: Input should be a valid "
            f"dictionary or instance of Envelope. {LINE_2}"
        ),
    ),
    "foreign-doc-type": (
        _read_lines(_foreign),
        (
            "annotations.jsonl: line 3: doc_type 'raw_signal' is not a log entry type. "
            "Next step: repair line 3 of the log, or restore the log from a backup."
        ),
    ),
    "invalid-body": (
        _read_lines(lambda lines: [_invalid_target(lines[0]), lines[1], lines[2], b""]),
        (
            "annotations.jsonl: line 1: annotation stored at 1-0-1, read by code at 1-0-1: "
            "target: String should match pattern '^sha256:[0-9a-f]{64}$'. "
            "Next step: repair line 1 of the log, or restore the log from a backup."
        ),
    ),
}


def _raised(trigger: _Trigger, root: Path, kind: type[SpectraFitError]) -> SpectraFitError:
    with pytest.raises(kind) as caught:
        trigger(root)
    return caught.value


def _assert_client_safe(message: str, root: Path) -> None:
    assert NEXT in message, message
    assert message.split(NEXT, 1)[1].strip(), message
    assert str(root) not in message, message
    assert root.name not in message, message


@pytest.mark.parametrize("case", sorted(STORE_CASES))
def test_store_errors_are_exact_and_client_safe(tmp_path: Path, case: str) -> None:
    trigger, expected = STORE_CASES[case]
    message = str(_raised(trigger, tmp_path, StoreError))
    _assert_client_safe(message, tmp_path)
    if expected.endswith("."):
        assert message == expected
    else:  # the rest is the hash the damaged bytes have, pinned below
        assert message.startswith(expected), message


def test_flipped_object_names_the_hash_its_bytes_have(tmp_path: Path) -> None:
    error = _raised(_get_flipped, tmp_path, StoreError)
    envelope = parse_json(_object(_store(tmp_path), SIGNAL_ID).read_bytes())
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    actual = content_hash_of_body("raw_signal", 1, body)
    assert actual != SIGNAL_ID
    assert str(error) == (
        f"object {SIGNAL_ID} is damaged: its stored bytes hash to {actual}. {RESTORE}"
    )


@pytest.mark.parametrize("case", sorted(LOG_CASES))
def test_log_errors_are_exact_and_client_safe(tmp_path: Path, case: str) -> None:
    trigger, expected = LOG_CASES[case]
    message = str(_raised(trigger, tmp_path, LogError))
    _assert_client_safe(message, tmp_path)
    assert message == expected


LONG: Final = "x" * 10_000
"""A text of 10 000 characters where a content id is expected."""


def _bounded_text(message: str) -> None:
    assert len(message) < 400, len(message)
    assert LONG[:100] not in message
    assert "characters" in message


def test_a_content_id_of_10000_characters_comes_back_bounded_from_the_store(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for trigger in (
        lambda: store.get(RawSignal, LONG, REGISTRY),
        lambda: store.contains(LONG),
    ):
        with pytest.raises(StoreError) as caught:
            trigger()
        _bounded_text(str(caught.value))


def test_a_content_id_of_10000_characters_comes_back_bounded_from_a_tool_and_a_resource() -> None:
    """The tool call is cut by the argument check; the page resource cuts its own id and page."""

    async def ask() -> list[str]:
        async with Client(build_server()) as client:
            method = {"method": "gaussian", "sigma_points": 1.5}
            tool = await client.call_tool(
                "prep_smooth", {"step": {"source": LONG, "method": method}}, raise_on_error=False
            )
            texts: list[str] = []
            for tail in (f"{LONG}/0", f"sha256:{'a' * 64}/{LONG}"):
                with pytest.raises(MCPError) as caught:
                    await client.read_resource(f"spectrafit://prep/result/{tail}")
                texts.append(str(caught.value))
        (block,) = tool.content
        assert isinstance(block, TextContent)
        return [block.text, *texts]

    texts = asyncio.run(ask())
    assert "source" in texts[0]
    for text in texts:
        assert len(text) < 400, len(text)
        assert LONG[:100] not in text
    assert "(10000 characters)" in texts[1]
