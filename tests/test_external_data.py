"""External data by manifest: hash-checked reads in place, a clear skip without the drive.

Every manifest, catalog and target here is synthetic and lives in ``tmp_path``. The tests
never depend on whether a real data drive is mounted: the root comes from a mapping passed
in, or from the environment set by ``monkeypatch``.
"""

import ast
import gzip
import hashlib
import io
import json
import re
import traceback
from pathlib import Path
from typing import Final, Self

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

import spectrafit.project.external_data as data_module
from spectrafit.errors import SpectraFitError
from spectrafit.project.external_data import (
    EXTERNAL_ROOT_ENV,
    ExternalDataError,
    ExternalFile,
    ExternalHashMismatchError,
    ExternalSource,
    ExternalTarget,
    load_hash_catalog,
    load_manifest,
    load_target,
    locate_root,
    read_target,
    read_verified,
    select_target,
)

SPECTRUM: Final = b"energy,mu\n1000.0,0.01\n1001.0,0.02\n"
MANIFEST: Final = """\
schema = "example.data-sources"
schema_version = "1-0-0"
root_env = "ROOT_VARIABLE"
root_default = "{default}"

[[source]]
id = "source-1"
paper = "synthetic2026"
path = "source-a/run-1"
files = 2
bytes = 70
""".replace("ROOT_VARIABLE", EXTERNAL_ROOT_ENV)


@pytest.fixture(autouse=True)
def _no_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the root variable of the developer, so that a test sees only its own."""
    monkeypatch.delenv(EXTERNAL_ROOT_ENV, raising=False)


def _entry(path: str, data: bytes) -> ExternalFile:
    return ExternalFile(path=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def _drive(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def test_root_from_environment_wins_over_default(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    drive.mkdir()
    root = locate_root({EXTERNAL_ROOT_ENV: str(drive)}, default=str(tmp_path / "other"))
    assert root.path == drive
    assert root.available
    assert root.reason == ""


def test_root_falls_back_to_manifest_default(tmp_path: Path) -> None:
    root = locate_root({}, default=str(tmp_path))
    assert root.path == tmp_path
    assert root.available


def test_empty_environment_value_counts_as_unset(tmp_path: Path) -> None:
    root = locate_root({EXTERNAL_ROOT_ENV: ""}, default=str(tmp_path))
    assert root.path == tmp_path


def test_a_reason_names_the_variable_that_was_read(tmp_path: Path) -> None:
    root = locate_root({EXTERNAL_ROOT_ENV: str(tmp_path / "not-mounted")})
    assert root.reason == (
        "external data unavailable: the root from SPECTRAFIT_DATA_ROOT is not a folder; check that "
        "the folder is available or point SPECTRAFIT_DATA_ROOT at it"
    )


def test_empty_default_counts_as_no_default() -> None:
    # Path("") is the working directory, which exists; an empty default must not reach it.
    root = locate_root({}, default="")
    assert root.path is None
    assert root.reason.endswith("the manifest names no default root")


def test_no_root_at_all_is_unavailable_with_a_reason() -> None:
    root = locate_root({}, default=None)
    assert not root.available
    assert root.path is None
    assert root.reason == (
        f"external data unavailable: {EXTERNAL_ROOT_ENV} is not set and the manifest names no "
        "default root"
    )


def test_unmounted_root_is_unavailable_and_names_where_it_came_from(tmp_path: Path) -> None:
    missing = tmp_path / "not-mounted"
    from_env = locate_root({EXTERNAL_ROOT_ENV: str(missing)})
    from_default = locate_root({}, default=str(missing))
    assert not from_env.available
    assert from_env.path is None
    assert not from_default.available
    assert from_env.reason == (
        f"external data unavailable: the root from {EXTERNAL_ROOT_ENV} is not a folder; check "
        f"that the folder is available or point {EXTERNAL_ROOT_ENV} at it"
    )
    assert from_default.reason == (
        "external data unavailable: the manifest default root is not a folder; check that the "
        f"folder is available or point {EXTERNAL_ROOT_ENV} at it"
    )


def test_a_file_as_root_is_unavailable(tmp_path: Path) -> None:
    file = tmp_path / "file"
    file.write_bytes(b"")
    assert not locate_root({EXTERNAL_ROOT_ENV: str(file)}).available


def test_data_root_fixture_skips_with_the_reason_when_the_drive_is_not_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv(EXTERNAL_ROOT_ENV, str(tmp_path / "not-mounted"))
    with pytest.raises(pytest.skip.Exception, match="is not a folder"):
        request.getfixturevalue("data_root")


def test_data_root_fixture_skips_when_the_variable_is_unset(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.delenv(EXTERNAL_ROOT_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match=f"{EXTERNAL_ROOT_ENV} is not set"):
        request.getfixturevalue("data_root")


def test_data_root_fixture_returns_the_mounted_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv(EXTERNAL_ROOT_ENV, str(tmp_path))
    assert request.getfixturevalue("data_root") == tmp_path


def test_read_verified_returns_the_bytes_when_size_and_hash_match(tmp_path: Path) -> None:
    _drive(tmp_path, {"source-a/run-1/scan_001.dat": SPECTRUM})
    assert read_verified(tmp_path, _entry("source-a/run-1/scan_001.dat", SPECTRUM)) == SPECTRUM


def test_hash_mismatch_fails_the_target(tmp_path: Path) -> None:
    _drive(tmp_path, {"scan.dat": SPECTRUM})
    tampered = SPECTRUM.replace(b"0.02", b"0.03")  # same size, other content
    with pytest.raises(ExternalHashMismatchError) as error:
        read_verified(tmp_path, _entry("scan.dat", tampered))
    assert str(error.value) == (
        "data file scan.dat does not match its recorded SHA-256. Next step: restore the original "
        "file; do not change the record to the new hash."
    )


def test_size_mismatch_fails_before_hashing(tmp_path: Path) -> None:
    _drive(tmp_path, {"scan.dat": SPECTRUM})
    with pytest.raises(ExternalHashMismatchError) as error:
        read_verified(tmp_path, _entry("scan.dat", SPECTRUM + b"\n"))
    assert str(error.value) == (
        "data file scan.dat has 34 bytes, its record says 35. Next step: restore the original "
        "file; do not change the record to the new size."
    )


def test_missing_file_under_a_mounted_root_fails_not_skips(tmp_path: Path) -> None:
    with pytest.raises(ExternalDataError) as error:
        read_verified(tmp_path, _entry("gone/scan.dat", SPECTRUM))
    assert str(error.value) == (
        "data file gone/scan.dat is missing under the data root. Next step: check that the data "
        "root is the right folder and that the file is where the target or the hash catalog says."
    )
    assert not isinstance(error.value, ExternalHashMismatchError)


def test_a_directory_in_place_of_a_file_fails(tmp_path: Path) -> None:
    (tmp_path / "scan.dat").mkdir()
    with pytest.raises(ExternalDataError, match="is missing under the data root"):
        read_verified(tmp_path, _entry("scan.dat", SPECTRUM))


def test_symlink_out_of_the_root_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.dat"
    outside.write_bytes(SPECTRUM)
    (root / "scan.dat").symlink_to(outside)
    with pytest.raises(ExternalDataError) as error:
        read_verified(root, _entry("scan.dat", SPECTRUM))
    assert str(error.value) == (
        "data file scan.dat resolves outside the data root. Next step: replace the link with "
        "the file itself or remove the file from the target."
    )


def _source(source_id: str, path: str) -> ExternalSource:
    return ExternalSource(id=source_id, path=path, files=1, bytes=1)


def test_a_catalog_key_of_a_source_maps_to_the_folder_of_the_source() -> None:
    source = _source("lab2031/Alpha_Scans", "Drive/alpha-run-1")
    assert source.location("lab2031/Alpha_Scans/scan_001.csv") == "Drive/alpha-run-1/scan_001.csv"
    assert source.location("lab2031/Alpha_Scans/sub/s.csv") == "Drive/alpha-run-1/sub/s.csv"
    assert source.location("lab2031/Alpha_ScansX/scan_001.csv") is None
    assert source.location("lab2031/Alpha_Scans") is None
    assert source.location("Drive/alpha-run-1/scan_001.csv") is None
    assert source.location("lab2031/Alpha_Scans/Mädchen.csv") == "Drive/alpha-run-1/Mädchen.csv"


_KEY_SEGMENT: Final = st.text(alphabet="abcXYZ09_-.", min_size=1, max_size=6).filter(
    lambda segment: segment not in {".", ".."}
)


@given(
    source_id=st.lists(_KEY_SEGMENT, min_size=1, max_size=3).map("/".join),
    folder=st.lists(_KEY_SEGMENT, min_size=1, max_size=3).map("/".join),
    rest=st.lists(_KEY_SEGMENT, min_size=1, max_size=3).map("/".join),
    other=st.lists(_KEY_SEGMENT, min_size=1, max_size=4).map("/".join),
)
def test_a_key_maps_exactly_when_it_starts_with_the_id_and_a_slash(
    source_id: str, folder: str, rest: str, other: str
) -> None:
    source = _source(source_id, folder)
    assert source.location(f"{source_id}/{rest}") == f"{folder}/{rest}"
    expected = f"{folder}/{other.removeprefix(source_id + '/')}"
    assert source.location(other) == (expected if other.startswith(f"{source_id}/") else None)


def test_read_verified_reads_at_the_location_and_names_the_catalog_key(tmp_path: Path) -> None:
    _drive(tmp_path, {"Drive/alpha-run-1/scan.dat": SPECTRUM})
    key = "lab2031/Alpha_Scans/scan.dat"
    assert read_verified(
        tmp_path, _entry(key, SPECTRUM), location="Drive/alpha-run-1/scan.dat"
    ) == (SPECTRUM)
    with pytest.raises(ExternalDataError) as missing:
        read_verified(tmp_path, _entry(key, SPECTRUM))
    assert missing.value.problem == f"data file {key} is missing under the data root"
    tampered = SPECTRUM.replace(b"0.02", b"0.03")
    with pytest.raises(ExternalHashMismatchError) as changed:
        read_verified(tmp_path, _entry(key, tampered), location="Drive/alpha-run-1/scan.dat")
    assert changed.value.problem == f"data file {key} does not match its recorded SHA-256"
    assert str(tmp_path) not in str(changed.value)


def test_symlink_inside_the_root_is_followed(tmp_path: Path) -> None:
    _drive(tmp_path, {"real/scan.dat": SPECTRUM})
    (tmp_path / "alias.dat").symlink_to(tmp_path / "real" / "scan.dat")
    assert read_verified(tmp_path, _entry("alias.dat", SPECTRUM)) == SPECTRUM


class _ReadSpy:
    """A stand-in for the opened file: serves more bytes than the size check saw, records reads."""

    def __init__(self, content: bytes, sizes: list[int]) -> None:
        self._stream = io.BytesIO(content)
        self._sizes = sizes

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._stream.close()

    def read(self, size: int = -1) -> bytes:
        self._sizes.append(size)
        return self._stream.read(size)


def test_a_file_that_grows_after_the_size_check_is_read_bounded_and_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drive(tmp_path, {"scan.dat": SPECTRUM})
    target = (tmp_path / "scan.dat").resolve()
    sizes: list[int] = []

    def _open(self: Path, mode: str = "r") -> _ReadSpy:
        assert self == target
        assert mode == "rb"
        return _ReadSpy(SPECTRUM + b"x" * 4096, sizes)

    monkeypatch.setattr(Path, "open", _open)
    with pytest.raises(ExternalHashMismatchError) as error:
        read_verified(tmp_path, _entry("scan.dat", SPECTRUM))
    assert sizes == [len(SPECTRUM) + 1]
    assert str(error.value) == (
        "data file scan.dat does not match its recorded SHA-256. Next step: restore the original "
        "file; do not change the record to the new hash."
    )


def test_large_file_is_read_whole(tmp_path: Path) -> None:
    data = bytes(range(256)) * (5 * 4096)
    _drive(tmp_path, {"big.dat": data})
    assert read_verified(tmp_path, _entry("big.dat", data)) == data


def test_load_manifest_reads_utf8_names(tmp_path: Path) -> None:
    path = tmp_path / "sources.toml"
    text = MANIFEST.format(default="/d").replace("synthetic2026", "M\u00fcller2026")
    path.write_bytes(text.encode("utf-8"))
    assert load_manifest(path).source[0].paper == "M\u00fcller2026"


def test_read_target_reads_exactly_the_listed_files(tmp_path: Path) -> None:
    other = b"not needed"
    _drive(tmp_path, {"a/scan_1.dat": SPECTRUM, "a/scan_2.dat": SPECTRUM[::-1], "a/x.zip": other})
    target = ExternalTarget(
        id="target-0",
        files=(_entry("a/scan_1.dat", SPECTRUM), _entry("a/scan_2.dat", SPECTRUM[::-1])),
    )
    data = read_target(tmp_path, target)
    assert data == {"a/scan_1.dat": SPECTRUM, "a/scan_2.dat": SPECTRUM[::-1]}


def test_read_target_fails_on_the_first_bad_file(tmp_path: Path) -> None:
    _drive(tmp_path, {"a.dat": SPECTRUM, "b.dat": b"changed"})
    target = ExternalTarget(
        id="target-0", files=(_entry("a.dat", SPECTRUM), _entry("b.dat", b"other!!"))
    )
    with pytest.raises(ExternalHashMismatchError, match=re.escape("data file b.dat")):
        read_target(tmp_path, target)


@pytest.mark.parametrize("last", [SPECTRUM, b"changed too"], ids=["last-good", "last-bad"])
@pytest.mark.parametrize(
    ("bad", "opened"),
    [
        pytest.param(b"other!!", ["a.dat", "b.dat"], id="hash"),
        pytest.param(b"another size", ["a.dat"], id="size"),
    ],
)
def test_read_target_stops_at_its_first_bad_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad: bytes,
    opened: list[str],
    last: bytes,
) -> None:
    """The first bad file, in the target's order, is named and no later file is opened.

    ``b.dat`` is bad and ``c.dat`` follows it. A wrong size is seen before the file is opened,
    a wrong hash only after. ``c.dat`` is good or bad itself, so neither reading on nor
    reading in another order can pass.
    """
    _drive(tmp_path, {"a.dat": SPECTRUM, "b.dat": b"changed", "c.dat": last})
    target = ExternalTarget(
        id="target-0",
        files=(_entry("a.dat", SPECTRUM), _entry("b.dat", bad), _entry("c.dat", SPECTRUM)),
    )
    seen: list[str] = []
    real_open = Path.open

    def _open(self: Path, mode: str = "r") -> io.BufferedReader:
        assert mode == "rb"
        seen.append(self.name)
        return real_open(self, "rb")

    monkeypatch.setattr(Path, "open", _open)
    with pytest.raises(ExternalHashMismatchError, match=re.escape("data file b.dat")):
        read_target(tmp_path, target)
    assert seen == opened


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/abs/scan.dat", "a data path is relative to the data root"),
        ("../scan.dat", "a data path has no empty, '.' or '..' segment"),
        ("a/../../scan.dat", "a data path has no empty, '.' or '..' segment"),
        ("a//b.dat", "a data path has no empty, '.' or '..' segment"),
        ("", "a data path has no empty, '.' or '..' segment"),
        ("a/./b.dat", "a data path has no empty, '.' or '..' segment"),
        ("a\\b.dat", "a data path holds no backslash or NUL"),
        ("a\x00b.dat", "a data path holds no backslash or NUL"),
    ],
)
def test_file_path_must_be_a_plain_relative_posix_path(path: str, message: str) -> None:
    with pytest.raises(ValidationError) as error:
        _entry(path, SPECTRUM)
    assert error.value.errors()[0]["msg"] == f"Value error, {message}"


def test_file_path_is_stored_in_nfc() -> None:
    decomposed = "Fé/scan.dat"  # e + combining acute, as macOS may report it
    assert _entry(decomposed, SPECTRUM).path == "Fé/scan.dat"


@pytest.mark.parametrize("digest", ["ab" * 31, "AB" * 32, "zz" * 32])
def test_sha256_must_be_64_lowercase_hex(digest: str) -> None:
    with pytest.raises(ValidationError):
        ExternalFile(path="a.dat", bytes=1, sha256=digest)


def test_target_rejects_duplicate_and_empty_file_lists() -> None:
    entry = _entry("a.dat", SPECTRUM)
    with pytest.raises(ValidationError, match=re.escape("lists a.dat twice")):
        ExternalTarget(id="target-0", files=(entry, entry))
    with pytest.raises(ValidationError):
        ExternalTarget(id="target-0", files=())


def test_models_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ExternalFile.model_validate({"path": "a", "bytes": 1, "sha256": "ab" * 32, "mtime": 0})


def test_load_manifest_reads_sources_and_default_root(tmp_path: Path) -> None:
    path = tmp_path / "sources.toml"
    path.write_text(MANIFEST.format(default="/data/research"), encoding="utf-8")
    manifest = load_manifest(path)
    assert manifest.root_env == EXTERNAL_ROOT_ENV
    assert manifest.root_default == "/data/research"
    assert [(s.id, s.path, s.files, s.bytes) for s in manifest.source] == [
        ("source-1", "source-a/run-1", 2, 70)
    ]


def test_load_manifest_rejects_a_foreign_root_variable(tmp_path: Path) -> None:
    path = tmp_path / "sources.toml"
    path.write_text(
        MANIFEST.format(default="/d").replace(EXTERNAL_ROOT_ENV, "OTHER"), encoding="utf-8"
    )
    with pytest.raises(ExternalDataError, match="cannot be read as a data manifest"):
        load_manifest(path)


def _assert_unchained(error: BaseException, sentinel: str) -> None:
    assert error.__cause__ is None
    assert error.__suppress_context__
    assert sentinel not in str(error)
    assert sentinel not in "".join(traceback.format_exception(error))


def test_load_manifest_does_not_chain_the_validation_error(tmp_path: Path) -> None:
    sentinel = "SENTINEL_ROOT_VARIABLE_4711"
    path = tmp_path / "sources.toml"
    path.write_text(
        MANIFEST.format(default="/d").replace(EXTERNAL_ROOT_ENV, sentinel), encoding="utf-8"
    )
    with pytest.raises(ExternalDataError) as error:
        load_manifest(path)
    assert isinstance(error.value.__context__, ValidationError)
    assert sentinel in str(error.value.__context__)
    _assert_unchained(error.value, sentinel)


def test_load_manifest_wraps_broken_toml_without_quoting_it(tmp_path: Path) -> None:
    path = tmp_path / "sources.toml"
    path.write_text('schema = "unterminated', encoding="utf-8")
    with pytest.raises(ExternalDataError) as error:
        load_manifest(path)
    assert str(error.value) == (
        "sources.toml cannot be read as a data manifest. Next step: check the file against "
        "the ExternalManifest model; it is TOML with schema, schema_version, root_env, "
        "root_default and [[source]] tables."
    )


def _catalog(tmp_path: Path, records: list[dict[str, str | int]], *, gz: bool) -> Path:
    text = "".join(json.dumps(r) + "\n" for r in records)
    if gz:
        path = tmp_path / "hashes.jsonl.gz"
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path = tmp_path / "hashes.jsonl"
        path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("gz", [False, True])
def test_load_hash_catalog_reads_jsonl_and_gzip(tmp_path: Path, *, gz: bool) -> None:
    records: list[dict[str, str | int]] = [
        {"path": "a/1.dat", "bytes": 3, "sha256": "ab" * 32},
        {"path": "a/2.dat", "bytes": 4, "sha256": "cd" * 32},
    ]
    catalog = load_hash_catalog(_catalog(tmp_path, records, gz=gz))
    assert sorted(catalog) == ["a/1.dat", "a/2.dat"]
    assert catalog["a/2.dat"].sha256 == "cd" * 32


def test_load_hash_catalog_rejects_duplicates_and_bad_lines(tmp_path: Path) -> None:
    record: dict[str, str | int] = {"path": "a.dat", "bytes": 3, "sha256": "ab" * 32}
    with pytest.raises(ExternalDataError) as duplicate:
        load_hash_catalog(_catalog(tmp_path, [record, record], gz=False))
    assert str(duplicate.value) == (
        "line 2 of hashes.jsonl repeats a.dat. Next step: remove the duplicate line; every file "
        "is hashed once."
    )
    bad = tmp_path / "hashes.jsonl"
    bad.write_text('{"path": "a.dat"}\n', encoding="utf-8")
    with pytest.raises(ExternalDataError) as invalid:
        load_hash_catalog(bad)
    assert str(invalid.value) == (
        "line 1 of hashes.jsonl is not a data file record. Next step: check the line against "
        "the ExternalFile model: path, bytes and sha256."
    )
    bad.write_bytes(b"\xff\xfe not json\n")
    with pytest.raises(
        ExternalDataError, match=re.escape("line 1 of hashes.jsonl is not a data file record")
    ):
        load_hash_catalog(bad)


def test_load_hash_catalog_does_not_chain_the_validation_error(tmp_path: Path) -> None:
    sentinel = "sentinel-4711/scan.dat"
    path = tmp_path / "hashes.jsonl"
    path.write_text(json.dumps({"path": sentinel, "bytes": 1}) + "\n", encoding="utf-8")
    with pytest.raises(ExternalDataError) as error:
        load_hash_catalog(path)
    assert isinstance(error.value.__context__, ValidationError)
    assert sentinel in str(error.value.__context__)
    _assert_unchained(error.value, sentinel)


def test_load_hash_catalog_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "hashes.jsonl"
    path.write_text(
        '\n{"path": "a.dat", "bytes": 1, "sha256": "' + "ab" * 32 + '"}\n\n', encoding="utf-8"
    )
    assert list(load_hash_catalog(path)) == ["a.dat"]


@pytest.mark.parametrize(
    "data",
    [
        b"\x1f\x8b not really gzip",  # bad header: gzip.BadGzipFile (an OSError)
        b"\x1f\x8b",  # truncated header: EOFError
        # valid header, corrupt deflate stream: zlib.error (found by a fuzz test)
        b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff" + b"\x02" * 4,
    ],
)
def test_load_hash_catalog_rejects_a_corrupt_gzip(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "hashes.jsonl.gz"
    path.write_bytes(data)
    with pytest.raises(ExternalDataError) as error:
        load_hash_catalog(path)
    assert str(error.value) == (
        "hashes.jsonl.gz cannot be read as a hash catalog. Next step: restore the original catalog."
    )


def test_select_target_takes_exactly_the_named_files(tmp_path: Path) -> None:
    records: list[dict[str, str | int]] = [
        {"path": "a/1.dat", "bytes": 3, "sha256": "ab" * 32},
        {"path": "a/2.dat", "bytes": 4, "sha256": "cd" * 32},
    ]
    catalog = load_hash_catalog(_catalog(tmp_path, records, gz=False))
    target = select_target("target-1", catalog, ["a/2.dat"])
    assert target.id == "target-1"
    assert [f.path for f in target.files] == ["a/2.dat"]


def test_select_target_fails_on_a_file_the_catalog_does_not_hash(tmp_path: Path) -> None:
    catalog = load_hash_catalog(
        _catalog(tmp_path, [{"path": "a.dat", "bytes": 1, "sha256": "ab" * 32}], gz=False)
    )
    with pytest.raises(ExternalDataError) as error:
        select_target("target-1", catalog, ["a.dat", "b.dat"])
    assert str(error.value) == (
        "target target-1 needs b.dat, which the hash catalog does not list. Next step: add the "
        "size and SHA-256 of the original file to the catalog, or remove the file from the target."
    )


def test_select_target_matches_decomposed_names(tmp_path: Path) -> None:
    catalog = load_hash_catalog(
        _catalog(tmp_path, [{"path": "Fé/a.dat", "bytes": 1, "sha256": "ab" * 32}], gz=False)
    )
    assert select_target("target-1", catalog, ["Fé/a.dat"]).files[0].path == "Fé/a.dat"


def test_load_target_reads_a_toml_target(tmp_path: Path) -> None:
    path = tmp_path / "target.toml"
    path.write_text(
        'id = "target-1"\n\n[[files]]\npath = "a/1.dat"\nbytes = 3\nsha256 = "' + "ab" * 32 + '"\n',
        encoding="utf-8",
    )
    target = load_target(path)
    assert target.id == "target-1"
    assert target.files[0].bytes == 3
    path.write_text('id = "target-1"\nfiles = []\n', encoding="utf-8")
    with pytest.raises(
        ExternalDataError, match=re.escape("target.toml cannot be read as a data target")
    ):
        load_target(path)


def test_errors_are_spectrafit_errors() -> None:
    assert issubclass(ExternalHashMismatchError, SpectraFitError)
    assert issubclass(ExternalDataError, SpectraFitError)
    assert not issubclass(ExternalHashMismatchError, ExternalDataError)


_SEGMENT = st.text(
    alphabet=st.characters(categories=("L", "N"), include_characters="-_ "), min_size=1
).filter(lambda s: s not in {".", ".."})


@given(
    data=st.binary(max_size=512),
    segments=st.lists(_SEGMENT, min_size=1, max_size=3),
    place=st.integers(min_value=0, max_value=511),
    mask=st.integers(min_value=1, max_value=255),
)
def test_any_content_round_trips_and_any_flip_is_caught(
    data: bytes,
    segments: list[str],
    place: int,
    mask: int,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    root = tmp_path_factory.mktemp("drive")
    entry = _entry("/".join(segments), data)
    _drive(root, {entry.path: data})
    assert read_verified(root, entry) == data
    if data:
        at = place % len(data)
        flipped = data[:at] + bytes([data[at] ^ mask]) + data[at + 1 :]
        (root / entry.path).write_bytes(flipped)
        with pytest.raises(ExternalHashMismatchError):
            read_verified(root, entry)


def _snapshot(root: Path) -> dict[str, tuple[int, int, bytes | None]]:
    """Snapshot the tree under ``root``.

    Args:
        root (Path): The folder to walk.

    Returns:
        dict[str, tuple[int, int, bytes | None]]: Each path relative to ``root`` with its
            modification time in ns, its size and its bytes (None for a folder).
    """
    return {
        str(path.relative_to(root)): (
            path.stat().st_mtime_ns,
            path.stat().st_size,
            path.read_bytes() if path.is_file() else None,
        )
        for path in sorted(root.rglob("*"))
    }


def test_reading_a_target_writes_nothing_under_or_beside_the_root(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    files = {"a/scan_1.dat": SPECTRUM, "a/scan_2.dat": SPECTRUM[::-1]}
    _drive(drive, files)
    target = ExternalTarget(
        id="target-0", files=tuple(_entry(path, data) for path, data in files.items())
    )
    before_root = _snapshot(drive)
    before_beside = {p.name for p in tmp_path.iterdir()}
    assert read_target(drive, target) == files
    assert _snapshot(drive) == before_root
    assert {p.name for p in tmp_path.iterdir()} == before_beside


_WRITE_ATTRIBUTES: Final = frozenset(
    {
        "write_bytes",
        "write_text",
        "write",
        "writelines",
        "truncate",
        "mkdir",
        "touch",
        "unlink",
        "rmdir",
        "rename",
        "replace",
        "symlink_to",
        "hardlink_to",
        "chmod",
        "copy",
        "copy2",
        "copyfile",
        "copytree",
        "move",
        "remove",
        "makedirs",
    }
)
_SEARCH_NAMES: Final = frozenset(
    {"iterdir", "glob", "rglob", "walk", "scandir", "listdir", "fwalk"}
)
_FORBIDDEN_MODULES: Final = frozenset({"shutil", "tempfile", "glob", "fnmatch", "os", "subprocess"})
_MODULE_SOURCE: Final = Path(data_module.__file__)


def _module_tree() -> ast.Module:
    return ast.parse(_MODULE_SOURCE.read_text(encoding="utf-8"), str(_MODULE_SOURCE))


def _called_names(tree: ast.Module) -> set[str]:
    """Collect the names called in a module.

    Args:
        tree (ast.Module): The parsed module.

    Returns:
        set[str]: Every attribute or bare name that is called anywhere in it.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                names.add(func.attr)
            elif isinstance(func, ast.Name):
                names.add(func.id)
    return names


def _opens_for_writing(tree: ast.Module) -> list[int]:
    """Find ``open`` calls whose mode is not a literal read mode.

    Args:
        tree (ast.Module): The parsed module.

    Returns:
        list[int]: The lines of calls with a mode other than "r", "rb" or "rt".
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "open":
            positional = node.args[:1]
        elif isinstance(func, ast.Name) and func.id == "open":
            positional = node.args[1:2]
        else:
            continue
        keyword = [k.value for k in node.keywords if k.arg == "mode"]
        modes = [*positional, *keyword]
        if modes and not (
            isinstance(modes[0], ast.Constant) and modes[0].value in {"r", "rb", "rt"}
        ):
            lines.append(node.lineno)
    return lines


def _imported_modules(tree: ast.Module) -> set[str]:
    """Collect the top-level modules a module imports.

    Args:
        tree (ast.Module): The parsed module.

    Returns:
        set[str]: The first dotted component of every import.
    """
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module.split(".")[0])
    return modules


def test_the_scan_helpers_find_planted_writes_and_searches() -> None:
    planted = ast.parse(
        "import shutil\nfrom os import walk\n"
        "p.write_bytes(b'')\nq.rglob('*')\nopen('x', 'w')\nf = p.open('ab')\n"
        "p.open('rb')\nopen('y')\nlistdir('.')\n"
    )
    assert _called_names(planted) >= {"write_bytes", "rglob", "listdir"}
    assert _opens_for_writing(planted) == [5, 6]
    assert _imported_modules(planted) == {"shutil", "os"}


@pytest.mark.structural
def test_the_data_module_calls_no_file_write() -> None:
    tree = _module_tree()
    assert _called_names(tree) & _WRITE_ATTRIBUTES == set()
    assert _opens_for_writing(tree) == []
    assert _imported_modules(tree) & {"shutil", "tempfile"} == set()


@pytest.mark.structural
def test_the_data_module_never_lists_or_searches_a_folder() -> None:
    tree = _module_tree()
    assert _called_names(tree) & _SEARCH_NAMES == set()
    assert _imported_modules(tree) & _FORBIDDEN_MODULES == set()
