"""The committed JSON Schemas follow the models, and every bump is big enough.

`tools.check_schemas` compares `schemas/<doc_type>.schema.json` with the schema the code
generates. A model change without regenerated schema fails; a change bigger than
the declared SchemaVer bump fails in check and in `--write`, so a breaking change labelled as an
addition fails.
"""

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import Field, JsonValue

from spectrafit.project.identities import result_digest
from spectrafit.project.registry import STORED_TYPES
from spectrafit.schema import (
    Document,
    Migration,
    MigrationChain,
    MigrationStep,
    Registry,
    SchemaVer,
    canonical_json,
)
from spectrafit.schema.document import body_field, reinterprets
from spectrafit.schema.export import document_json_schema
from tools.check_schemas import (
    FIRST_FROZEN,
    MAX_BYTES,
    SchemaReport,
    _has_default,
    check_schemas,
    main,
    package_is_frozen,
)

REPO = Path(__file__).resolve().parents[1]
V1 = SchemaVer(model=1, revision=0, addition=0)


class _Toy(Document):
    """A toy document.

    Attributes:
        name (str): A name.
        count (int): A count.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    count: int


class _ToyNoteAdded(Document):
    """A toy document with an optional note, declared as an ADDITION.

    Attributes:
        name (str): A name.
        count (int): A count.
        note (str | None): An optional note.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("ADDITION")

    name: str
    count: int
    note: str | None = Field(default=None, json_schema_extra=reinterprets())


class _ToyNoteUnbumped(Document):
    """A toy document with an optional note, version not bumped.

    Attributes:
        name (str): A name.
        count (int): A count.
        note (str | None): An optional note.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    count: int
    note: str | None = None


class _ToyCountRemovedAsAddition(Document):
    """A toy document whose count was removed, wrongly declared as an ADDITION.

    Attributes:
        name (str): A name.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("ADDITION")

    name: str


class _ToyCountRemovedAsModel(Document):
    """A toy document whose count was removed, declared as a MODEL change.

    Attributes:
        name (str): A name.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str


class _ToyReworded(Document):
    """The same toy document in other words.

    Attributes:
        name (str): What it is called.
        count (int): How many there are.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    count: int


class _ToyRevisedOnly(Document):
    """A toy document with a REVISION bump and no schema change.

    Attributes:
        name (str): A name.
        count (int): A count.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("REVISION")

    name: str
    count: int


class _ToyModelOnly(Document):
    """A toy document with a MODEL bump and no schema change.

    Attributes:
        name (str): A name.
        count (int): A count.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str
    count: int


class _ToyNoteAddedAsModel(Document):
    """A toy document with an optional note, declared as a MODEL change.

    Attributes:
        name (str): A name.
        count (int): A count.
        note (str | None): An optional note.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str
    count: int
    note: str | None = None


class _ToyOlder(Document):
    """A toy document with a version older than the committed one.

    Attributes:
        name (str): A name.
        count (int): A count.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer(model=1, revision=0, addition=0)

    name: str
    count: int


class _ToyWithDefault(Document):
    """A toy document whose count has a default.

    Attributes:
        name (str): A name.
        count (int): A count, 0 when left out.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    count: int = 0


class _ToyDefaultChanged(Document):
    """The toy document with another default for count, declared as a MODEL change.

    Attributes:
        name (str): A name.
        count (int): A count, 1 when left out.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str
    count: int = 1


class _ToyThreshold(Document):
    """A toy document with a threshold that has a default.

    Attributes:
        name (str): A name.
        threshold (float): A threshold, 1.0 when left out.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1

    name: str
    threshold: float = 1.0


class _ToyThresholdRenamed(Document):
    """The threshold renamed, with another default, declared as a MODEL change.

    Attributes:
        name (str): A name.
        threshold_kev (float): A threshold in keV, 2.0 when left out.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str
    threshold_kev: float = Field(default=2.0, json_schema_extra=reinterprets())


class _ToyThresholdRemoved(Document):
    """The threshold removed, declared as a MODEL change.

    Attributes:
        name (str): A name.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str


def _count_explicit(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Write the old default into a MODEL 1 body that left count out.

    Args:
        body (dict[str, JsonValue]): A MODEL 1 body.

    Returns:
        dict[str, JsonValue]: The body with count set.
    """
    return {"count": 0, **body}


def _threshold_renamed(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Carry a MODEL 1 threshold into the renamed field, writing the old default.

    Args:
        body (dict[str, JsonValue]): A MODEL 1 body.

    Returns:
        dict[str, JsonValue]: The MODEL 2 body.
    """
    renamed = {key: value for key, value in body.items() if key != "threshold"}
    return {**renamed, "threshold_kev": body.get("threshold", 1.0)}


def _to_model_2(migrate: Migration) -> MigrationChain:
    """The chain of one step from the toy type's first version to MODEL 2.

    Args:
        migrate (Migration): Turns a MODEL 1 body into a MODEL 2 body.

    Returns:
        MigrationChain: The chain.
    """
    step = MigrationStep(source=V1, target=V1.bump("MODEL"), migrate=migrate)
    return MigrationChain(start=V1, steps=(step,))


def _registry(*models: type[Document]) -> Registry:
    """A registry of the given document types.

    Args:
        *models (type[Document]): The types to register.

    Returns:
        Registry: The registry.
    """
    registry = Registry()
    for model in models:
        registry.register(model)
    return registry


def _commit(directory: Path, model: type[Document], version: str | None = None) -> Path:
    """Write the schema of a type as the committed file, optionally with another version.

    Args:
        directory (Path): The schema directory.
        model (type[Document]): The type whose schema is written.
        version (str | None): An `x-schemaver` to write instead of the type's own.

    Returns:
        Path: The written file.
    """
    schema = document_json_schema(model)
    if version is not None:
        schema["x-schemaver"] = version
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{model.DOC_TYPE}.schema.json"
    path.write_bytes(canonical_json(schema) + b"\n")
    return path


def _main_before_the_freeze(argv: list[str], registry: Registry) -> int:
    """Run `main` as before 2.1.0b1, whatever the package version is.

    A toy type has no first frozen version, so these cases show the rules of the bump alone; the
    migrations required from 2.1.0b1 on have cases of their own, run with `--frozen`.

    Args:
        argv (list[str]): The arguments.
        registry (Registry): The toy types.

    Returns:
        int: The exit code.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("tools.check_schemas.package_is_frozen", lambda: False)
        return main(argv, registry=registry)


def _run(
    directory: Path, model: type[Document], capsys: pytest.CaptureFixture[str], *flags: str
) -> tuple[int, str]:
    """Run `main` against one type and return its exit code and output.

    Args:
        directory (Path): The schema directory.
        model (type[Document]): The single registered type.
        capsys (pytest.CaptureFixture[str]): Output capture.
        *flags (str): Extra arguments, e.g. `--write`.

    Returns:
        tuple[int, str]: Exit code and standard output plus standard error.
    """
    code = _main_before_the_freeze(["--dir", str(directory), *flags], _registry(model))
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def test_breaking_change_labelled_addition_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _commit(tmp_path, _Toy)
    before = path.read_bytes()

    code, out = _run(tmp_path, _ToyCountRemovedAsAddition, capsys)

    assert code == 1
    assert "toy: required MODEL, declared ADDITION" in out
    assert "MODEL /properties/body/properties/count: property removed" in out
    assert _run(tmp_path, _ToyCountRemovedAsAddition, capsys, "--write")[0] == 1
    assert path.read_bytes() == before


def test_bumped_change_without_regenerated_schema_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)

    code, out = _run(tmp_path, _ToyNoteAdded, capsys)

    assert code == 1
    assert "toy: schema file is out of date (ADDITION change, declared ADDITION)" in out
    assert "uv run poe schema-write" in out


def test_write_regenerates_a_correctly_bumped_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _commit(tmp_path, _Toy)

    assert _run(tmp_path, _ToyNoteAdded, capsys, "--write") == (0, "toy: written\n")
    assert path.read_bytes() == canonical_json(document_json_schema(_ToyNoteAdded)) + b"\n"
    assert _run(tmp_path, _ToyNoteAdded, capsys) == (0, "")


def test_model_change_declared_as_model_passes_after_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)

    assert _run(tmp_path, _ToyCountRemovedAsModel, capsys, "--write")[0] == 0
    assert _run(tmp_path, _ToyCountRemovedAsModel, capsys)[0] == 0


def test_changed_schema_with_unchanged_version_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)

    code, out = _run(tmp_path, _ToyNoteUnbumped, capsys)

    assert code == 1
    assert "toy: required ADDITION, declared NONE" in out


def test_unchanged_schema_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _commit(tmp_path, _Toy)

    assert _run(tmp_path, _Toy, capsys) == (0, "")


def test_docstring_only_change_is_stale_and_can_be_written_without_a_bump(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)

    code, out = _run(tmp_path, _ToyReworded, capsys)
    assert code == 1
    assert "out of date (NONE change, declared NONE)" in out
    assert _run(tmp_path, _ToyReworded, capsys, "--write")[0] == 0
    assert _run(tmp_path, _ToyReworded, capsys)[0] == 0


def test_version_bump_without_schema_change_is_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)

    assert _run(tmp_path, _ToyRevisedOnly, capsys, "--write")[0] == 0
    assert _run(tmp_path, _ToyRevisedOnly, capsys)[0] == 0


@pytest.mark.parametrize(
    ("model", "required"), [(_ToyModelOnly, "NONE"), (_ToyNoteAddedAsModel, "ADDITION")]
)
def test_a_model_bump_the_schema_does_not_need_fails_and_is_never_written(
    model: type[Document], required: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _commit(tmp_path, _Toy)
    before = path.read_bytes()

    code, out = _run(tmp_path, model, capsys)

    assert code == 1
    assert out.startswith(
        f"toy: declared MODEL, but the schema needs only {required}; a change of meaning "
        "must change the body, never MODEL alone\n"
    )
    assert _run(tmp_path, model, capsys, "--write")[0] == 1
    assert path.read_bytes() == before


def test_a_model_bump_the_schema_does_not_need_fails_against_the_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    _commit(directory, _ToyModelOnly)
    assert _run(directory, _ToyModelOnly, capsys) == (0, "")

    code, out = _run(directory, _ToyModelOnly, capsys, "--base", str(base))

    assert code == 1
    assert "toy: declared MODEL, but the schema needs only NONE" in out


DEFAULT_REFUSED = (
    "toy: an existing field lost or changed its default "
    "(/properties/body/properties/count/default); a stored body leaves defaults out, so an "
    "old and a new result would share one ResultDigest; add a new field for the new meaning, "
    "or declare MODEL with a migration\n"
)


def test_a_changed_default_gives_two_meanings_one_result_digest_and_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = _ToyWithDefault(name="a"), _ToyDefaultChanged(name="a")
    assert (old.count, new.count) == (0, 1)
    assert result_digest(old) == result_digest(new)
    path = _commit(tmp_path, _ToyWithDefault)
    before = path.read_bytes()

    assert _run(tmp_path, _ToyDefaultChanged, capsys) == (1, DEFAULT_REFUSED)
    assert _run(tmp_path, _ToyDefaultChanged, capsys, "--write") == (1, DEFAULT_REFUSED)
    assert path.read_bytes() == before


def test_a_changed_default_is_refused_against_the_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path, _ToyWithDefault)
    directory = tmp_path / "schemas"
    _commit(directory, _ToyDefaultChanged)

    code, out = _run(directory, _ToyDefaultChanged, capsys, "--base", str(base))

    assert (code, out) == (1, DEFAULT_REFUSED)


def test_a_changed_default_with_a_model_migration_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _commit(tmp_path, _ToyWithDefault)
    registry = Registry()
    registry.register(_ToyDefaultChanged, chain=_to_model_2(_count_explicit))

    code = _main_before_the_freeze(["--dir", str(tmp_path), "--write"], registry)

    assert (code, capsys.readouterr().out) == (0, "toy: written\n")
    assert path.read_bytes() == canonical_json(document_json_schema(_ToyDefaultChanged)) + b"\n"


THRESHOLD_REFUSED = (
    "toy: an existing field lost or changed its default "
    "(/properties/body/properties/threshold); a stored body leaves defaults out, so an old "
    "and a new result would share one ResultDigest; add a new field for the new meaning, or "
    "declare MODEL with a migration\n"
)


@pytest.mark.parametrize("model", [_ToyThresholdRenamed, _ToyThresholdRemoved])
def test_a_removed_or_renamed_field_with_a_default_is_refused_without_a_migration(
    model: type[Document], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if model is _ToyThresholdRenamed:
        old, new = _ToyThreshold(name="a"), _ToyThresholdRenamed(name="a")
        assert (old.threshold, new.threshold_kev) == (1.0, 2.0)
        assert result_digest(old) == result_digest(new)
    path = _commit(tmp_path, _ToyThreshold)
    before = path.read_bytes()

    assert _run(tmp_path, model, capsys) == (1, THRESHOLD_REFUSED)
    assert _run(tmp_path, model, capsys, "--write") == (1, THRESHOLD_REFUSED)
    assert path.read_bytes() == before
    base = _base(tmp_path / "against", _ToyThreshold)
    _commit(tmp_path / "against" / "schemas", model)
    assert _run(tmp_path / "against" / "schemas", model, capsys, "--base", str(base)) == (
        1,
        THRESHOLD_REFUSED,
    )


def test_a_renamed_field_with_a_default_and_a_model_migration_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _ToyThreshold)
    registry = Registry()
    registry.register(_ToyThresholdRenamed, chain=_to_model_2(_threshold_renamed))

    code = _main_before_the_freeze(["--dir", str(tmp_path), "--write"], registry)

    assert (code, capsys.readouterr().out) == (0, "toy: written\n")


def test_a_removed_field_without_a_default_needs_only_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)
    assert _run(tmp_path, _ToyCountRemovedAsModel, capsys, "--write") == (0, "toy: written\n")


def test_lowered_version_fails_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy, version="1-2-0")

    code, out = _run(tmp_path, _ToyOlder, capsys, "--write")

    assert code == 1
    assert "toy: code version 1-0-0 is older than the committed 1-2-0" in out
    assert "Traceback" not in out


def test_hand_reformatted_file_is_stale(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _commit(tmp_path, _Toy)
    path.write_bytes(path.read_bytes().rstrip(b"\n") + b"\n\n")

    assert _run(tmp_path, _Toy, capsys)[0] == 1
    assert _run(tmp_path, _Toy, capsys, "--write")[0] == 0
    assert path.read_bytes() == canonical_json(document_json_schema(_Toy)) + b"\n"


def test_missing_schema_fails_and_write_creates_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "schemas"

    code, out = _run(directory, _Toy, capsys)
    assert code == 1
    assert "toy: no committed schema" in out
    assert _run(directory, _Toy, capsys, "--write") == (0, "toy: written\n")
    assert (directory / "toy.schema.json").is_file()


def test_schema_for_no_registered_type_fails_even_with_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)
    stray = tmp_path / "retired.schema.json"
    stray.write_bytes(b"{}\n")

    code, out = _run(tmp_path, _Toy, capsys, "--write")

    assert code == 1
    assert "retired.schema.json: no registered document type" in out
    assert stray.is_file()


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        (b"not json", "not JSON"),
        (b"[]\n", "not a JSON object"),
        (b'{"type": "object"}\n', "no x-schemaver"),
        (b'{"x-schemaver": 7}\n', "no x-schemaver"),
        (b'{"x-schemaver": "1.0.0"}\n', "not a SchemaVer"),
    ],
)
def test_unreadable_committed_schema_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: bytes, detail: str
) -> None:
    (tmp_path / "toy.schema.json").write_bytes(content)

    code, out = _run(tmp_path, _Toy, capsys, "--write")

    assert code == 1
    assert out.startswith("toy: unreadable committed schema: ")
    assert detail in out
    assert (tmp_path / "toy.schema.json").read_bytes() == content


@pytest.mark.parametrize("argv", [["--bogus"], ["--dir"], ["extra"], ["--write", "--write"]])
def test_usage_error_exits_two(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv, registry=_registry(_Toy)) == 2
    assert "usage: python -m tools.check_schemas" in capsys.readouterr().err


def test_reports_are_returned_per_type_in_registry_order(tmp_path: Path) -> None:
    _commit(tmp_path, _Toy)

    reports = check_schemas(_registry(_Toy), tmp_path, write=False)

    assert reports == (SchemaReport(doc_type="toy", status="ok"),)


def test_committed_repository_schemas_match_the_models(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dir", str(REPO / "schemas")]) == 0, capsys.readouterr().out


def test_symlinked_schema_is_unreadable_and_never_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "schemas"
    directory.mkdir()
    outside = tmp_path / "outside.json"
    link = directory / "toy.schema.json"
    link.symlink_to(outside)

    code, out = _run(directory, _Toy, capsys, "--write")

    assert code == 1
    assert out == "toy: unreadable committed schema: a symbolic link; commit the file itself\n"
    assert not outside.exists()
    outside.write_bytes(b"{}\n")
    assert _run(directory, _Toy, capsys, "--write")[0] == 1
    assert outside.read_bytes() == b"{}\n"


def test_schema_that_is_not_a_regular_file_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "toy.schema.json").mkdir()

    code, out = _run(tmp_path, _Toy, capsys, "--write")

    assert code == 1
    assert out == "toy: unreadable committed schema: not a regular file\n"


def test_oversized_schema_is_unreadable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "toy.schema.json"
    path.write_bytes(b" " * (MAX_BYTES + 1))

    code, out = _run(tmp_path, _Toy, capsys, "--write")

    assert code == 1
    assert out == f"toy: unreadable committed schema: larger than {MAX_BYTES} bytes\n"
    assert path.stat().st_size == MAX_BYTES + 1


def test_schema_the_classifier_cannot_compare_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schema = document_json_schema(_Toy)
    deep: JsonValue = "toy"
    for _ in range(995):
        deep = [deep]
    properties = schema["properties"]
    assert isinstance(properties, dict)
    properties["doc_type"] = {"const": deep, "type": "string"}
    path = tmp_path / "toy.schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")

    code, out = _run(tmp_path, _Toy, capsys, "--write")

    assert code == 1
    assert out.startswith("toy: unreadable committed schema: ")
    assert "Traceback" not in out


# --- Comparison with the target branch (`--base`) -----------------------------------
#
# The committed file is no authority on its own: a branch can delete it and run `--write`, or
# write the generated bytes by hand. `--base DIR` holds the schemas of the merge base.


def _base(tmp_path: Path, model: type[Document] = _Toy) -> Path:
    """Write the schema of ``model`` as the merge base's schema folder.

    Args:
        tmp_path (Path): The test folder.
        model (type[Document]): The type as it was on the target branch.

    Returns:
        Path: The base folder.
    """
    base = tmp_path / "base"
    _commit(base, model)
    return base


def test_deleted_then_rewritten_snapshot_fails_with_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    path = _commit(directory, _Toy)
    path.unlink()
    # Without the base the gap is open: `--write` recreates the file and the check passes.
    assert _run(directory, _ToyCountRemovedAsAddition, capsys, "--write")[0] == 0
    assert _run(directory, _ToyCountRemovedAsAddition, capsys)[0] == 0

    code, out = _run(directory, _ToyCountRemovedAsAddition, capsys, "--base", str(base))

    assert code == 1
    assert "toy: required MODEL, declared ADDITION" in out
    assert "MODEL /properties/body/properties/count: property removed" in out


def test_write_refuses_a_deleted_snapshot_whose_type_is_in_the_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    directory.mkdir()

    code, out = _run(directory, _Toy, capsys, "--base", str(base), "--write")

    assert code == 1
    assert out == "toy: committed schema deleted, but the base has it; restore it from the base\n"
    assert not (directory / "toy.schema.json").exists()
    assert _run(directory, _Toy, capsys, "--base", str(base))[0] == 1


def test_hand_written_snapshot_fails_with_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    _commit(directory, _ToyCountRemovedAsAddition)
    assert _run(directory, _ToyCountRemovedAsAddition, capsys) == (0, "")

    code, out = _run(directory, _ToyCountRemovedAsAddition, capsys, "--base", str(base))

    assert code == 1
    assert "toy: required MODEL, declared ADDITION" in out


def test_write_never_rewrites_a_file_whose_bump_is_too_small_for_the_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    path = _commit(directory, _ToyNoteAdded)
    path.write_bytes(path.read_bytes() + b"\n")
    before = path.read_bytes()

    code, out = _run(directory, _ToyCountRemovedAsAddition, capsys, "--base", str(base), "--write")

    assert code == 1
    assert "toy: required MODEL, declared ADDITION" in out
    assert path.read_bytes() == before


def test_a_type_that_is_new_in_the_merge_request_passes_with_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    directory = tmp_path / "schemas"

    assert _run(directory, _Toy, capsys, "--base", str(base))[0] == 1
    assert _run(directory, _Toy, capsys, "--base", str(base), "--write") == (0, "toy: written\n")
    assert _run(directory, _Toy, capsys, "--base", str(base)) == (0, "")


def test_a_big_enough_bump_passes_with_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    assert _run(directory, _ToyCountRemovedAsModel, capsys, "--base", str(base), "--write")[0] == 0
    assert _run(directory, _ToyCountRemovedAsModel, capsys, "--base", str(base)) == (0, "")


def test_an_unchanged_model_passes_with_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base(tmp_path)
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    assert _run(directory, _Toy, capsys, "--base", str(base)) == (0, "")


def test_a_version_lower_than_the_base_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "base"
    _commit(base, _Toy, version="1-2-0")
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    code, out = _run(directory, _Toy, capsys, "--base", str(base))

    assert code == 1
    assert out == "toy: code version 1-0-0 is older than the base 1-2-0\n"


@pytest.mark.parametrize(
    ("content", "detail"),
    [(b"not json", "not JSON"), (b'{"type": "object"}\n', "no x-schemaver")],
)
def test_an_unreadable_base_schema_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: bytes, detail: str
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "toy.schema.json").write_bytes(content)
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    code, out = _run(directory, _Toy, capsys, "--base", str(base), "--write")

    assert code == 1
    assert out.startswith("toy: unreadable base schema: ")
    assert detail in out


def test_a_base_schema_that_is_a_symbolic_link_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "toy.schema.json").symlink_to(_commit(tmp_path / "elsewhere", _Toy))
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    code, out = _run(directory, _Toy, capsys, "--base", str(base))

    assert code == 1
    assert out == "toy: unreadable base schema: a symbolic link; commit the file itself\n"


def test_a_base_schema_the_classifier_cannot_compare_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schema = document_json_schema(_Toy)
    deep: JsonValue = "toy"
    for _ in range(995):
        deep = [deep]
    properties = schema["properties"]
    assert isinstance(properties, dict)
    properties["doc_type"] = {"const": deep, "type": "string"}
    base = tmp_path / "base"
    base.mkdir()
    (base / "toy.schema.json").write_text(json.dumps(schema), encoding="utf-8")
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    code, out = _run(directory, _Toy, capsys, "--base", str(base))

    assert code == 1
    assert out.startswith("toy: unreadable base schema: ")
    assert "Traceback" not in out


def test_a_base_folder_that_does_not_exist_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "schemas"
    _commit(directory, _Toy)

    code, out = _run(directory, _Toy, capsys, "--base", str(tmp_path / "gone"))

    assert code == 2
    assert "base folder" in out
    assert "is not a folder" in out


@pytest.mark.parametrize("argv", [["--base"], ["--base", "a", "--base", "b"]])
def test_base_usage_error_exits_two(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv, registry=_registry(_Toy)) == 2
    assert "usage: python -m tools.check_schemas" in capsys.readouterr().err


def test_reports_with_base_are_returned_per_type(tmp_path: Path) -> None:
    base = _base(tmp_path)
    _commit(tmp_path / "schemas", _ToyCountRemovedAsAddition)

    reports = check_schemas(
        _registry(_ToyCountRemovedAsAddition), tmp_path / "schemas", write=False, base=base
    )

    assert [(r.doc_type, r.status, r.required, r.declared) for r in reports] == [
        ("toy", "underbumped", "MODEL", "ADDITION")
    ]


_NESTED: dict[str, JsonValue] = {
    "properties": {
        "inner": {"$ref": "#/$defs/Inner", "description": "written beside the link"},
        "plain": {"type": "string"},
    },
    "$defs": {
        "Inner": {"properties": {"n": {"type": "integer", "default": 3}, "m": {"type": "string"}}},
        "Loop": {"$ref": "#/$defs/Loop"},
    },
}


@pytest.mark.parametrize(
    ("pointer", "expected"),
    [
        ("/properties/inner/properties/n", True),
        ("/properties/inner/properties/m", False),
        ("/properties/inner/properties/missing", False),
        ("/properties/plain/type/deeper", False),
        ("/properties/inner/description", False),
    ],
)
def test_a_default_is_found_through_a_ref_into_the_defs(pointer: str, *, expected: bool) -> None:
    assert _has_default(_NESTED, pointer) is expected


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"x": {"$ref": "#/$defs/Gone"}}, "$defs": {}},
        {
            "properties": {"x": {"$ref": "#/$defs/Loop"}},
            "$defs": {"Loop": {"$ref": "#/$defs/Loop"}},
        },
        {"properties": {"x": {"$ref": "#/$defs/Gone"}}},
    ],
    ids=["unresolved", "cycle", "no-defs"],
)
def test_a_ref_that_does_not_resolve_has_no_default_behind_it(
    schema: dict[str, JsonValue],
) -> None:
    assert not _has_default(schema, "/properties/x/properties/n")


def test_a_schema_the_system_cannot_stat_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "folder").write_text("a file where a folder should be", encoding="utf-8")

    code, out = _run(tmp_path / "folder", _Toy, capsys)

    assert code == 1
    assert out.startswith("toy: unreadable committed schema: cannot be read")


def test_a_schema_whose_read_fails_after_the_checks_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit(tmp_path, _Toy)

    def refuse(self: Path) -> bytes:
        message = f"denied: {self.name}"
        raise PermissionError(message)

    monkeypatch.setattr(Path, "read_bytes", refuse)

    code, out = _run(tmp_path, _Toy, capsys)

    assert code == 1
    assert out.startswith("toy: unreadable committed schema: cannot be read")


class _ToyNoteUndeclared(Document):
    """The toy document with a note that does not say what it re-reads.

    Attributes:
        name (str): A name.
        count (int): A count.
        note (str | None): An optional note.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("ADDITION")

    name: str
    count: int
    note: str | None = None


class _ToyNoteMisspelt(Document):
    """The toy document with a note that names a field it does not have.

    Attributes:
        name (str): A name.
        count (int): A count.
        note (str | None): An optional note.
    """

    DOC_TYPE: ClassVar[str] = "toy"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("REVISION")

    name: str
    count: int
    note: str | None = Field(default=None, json_schema_extra=reinterprets(body_field("cuont")))


UNDECLARED = "added without x-reinterprets; an empty list says that it re-reads no field"
MISSPELT = "x-reinterprets names no field: /properties/body/properties/cuont"


@pytest.mark.parametrize(
    ("model", "problem"), [(_ToyNoteUndeclared, UNDECLARED), (_ToyNoteMisspelt, MISSPELT)]
)
def test_an_added_field_with_a_wrong_declaration_is_refused_and_never_written(
    model: type[Document], problem: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    refused = (
        f"toy: /properties/body/properties/note: {problem}; declare what a field re-reads with "
        "`reinterprets(...)` of spectrafit.schema.document\n"
    )
    base, directory = _base(tmp_path), tmp_path / "schemas"
    path = _commit(directory, _Toy)
    before = path.read_bytes()

    assert _run(directory, model, capsys) == (1, refused)
    assert _run(directory, model, capsys, "--write") == (1, refused)
    assert path.read_bytes() == before
    _commit(directory, model)
    assert _run(directory, model, capsys, "--base", str(base)) == (1, refused)


def test_a_misspelt_declaration_is_refused_in_a_schema_that_is_up_to_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _ToyNoteMisspelt)

    code, out = _run(tmp_path, _ToyNoteMisspelt, capsys)

    assert code == 1
    assert MISSPELT in out


def _same_body(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return body


def _toy(version: str) -> type[Document]:
    """The toy document at any version, its body unchanged.

    Args:
        version (str): The SchemaVer text.

    Returns:
        type[Document]: A class of the document type ``toy``.
    """

    class _Versioned(Document):
        """A toy document.

        Attributes:
            name (str): A name.
        """

        DOC_TYPE: ClassVar[str] = "toy"
        SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse(version)

        name: str

    return _Versioned


def _chain(start: str, *steps: tuple[str, str]) -> MigrationChain:
    """A chain whose steps keep the body.

    Args:
        start (str): The version the chain starts at.
        *steps (tuple[str, str]): Source and target of every step.

    Returns:
        MigrationChain: The chain.
    """
    made = (
        MigrationStep(
            source=SchemaVer.parse(source), target=SchemaVer.parse(target), migrate=_same_body
        )
        for source, target in steps
    )
    return MigrationChain(start=SchemaVer.parse(start), steps=tuple(made))


FIRST: Mapping[str, str] = {"toy": "1-0-1"}
STEP_1, STEP_2 = ("1-0-1", "1-0-2"), ("1-0-2", "1-1-0")
MIGRATION_ROWS = [
    # (id, code version, chain, base version, what is missing; "" = accepted)
    ("no-change-since-the-freeze", "1-0-1", None, "1-0-1", ""),
    ("alpha-base-at-the-freeze", "1-0-1", None, "1-0-0", ""),
    ("new-type-without-a-base", "1-0-1", None, None, ""),
    ("no-chain", "1-0-2", None, "1-0-1", "from 1-0-1 to 1-0-2: no registered step leaves 1-0-1"),
    ("no-chain-and-no-base", "1-0-2", None, None, "no registered step leaves 1-0-1"),
    ("complete", "1-1-0", _chain("1-0-1", STEP_1, STEP_2), "1-0-1", ""),
    ("complete-from-an-alpha-start", "1-0-2", _chain("1-0-0", STEP_1), "1-0-1", ""),
    ("last-step-missing", "1-1-0", _chain("1-0-1", STEP_1), "1-0-2", "step leaves 1-0-2"),
    ("first-step-missing", "1-1-0", _chain("1-0-1", STEP_2), "1-0-2", "step leaves 1-0-1"),
    ("start-moved-past-the-freeze", "1-1-0", _chain("1-0-2", STEP_2), "1-0-2", "leaves 1-0-1"),
    (
        "step-jumps-over-the-base",
        "1-1-0",
        _chain("1-0-1", ("1-0-1", "1-1-0")),
        "1-0-2",
        "from 1-0-2 to 1-1-0: no registered step leaves 1-0-2",
    ),
]


@pytest.mark.parametrize(
    ("code", "chain", "base", "missing"),
    [row[1:] for row in MIGRATION_ROWS],
    ids=[row[0] for row in MIGRATION_ROWS],
)
def test_unmigrated_versions_are_refused_once_frozen(
    code: str,
    chain: MigrationChain | None,
    base: str | None,
    missing: str,
    tmp_path: Path,
) -> None:
    model = _toy(code)
    registry = Registry()
    registry.register(model, chain=chain)
    directory, before = tmp_path / "schemas", tmp_path / "base"
    _commit(directory, model)
    before.mkdir()
    if base is not None:
        _commit(before, _toy(base))

    (alpha,) = check_schemas(registry, directory, write=False, base=before)
    (frozen,) = check_schemas(registry, directory, write=False, base=before, first_frozen=FIRST)

    assert alpha.status == "ok"
    assert frozen.status == ("unmigrated" if missing else "ok")
    assert missing in frozen.detail


def test_an_unmigrated_addition_fails_with_the_switch_on_and_passes_with_its_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, directory = _base(tmp_path), tmp_path / "schemas"
    path = _commit(directory, _Toy)
    before = path.read_bytes()
    argv = ["--dir", str(directory), "--base", str(base), "--write", "--frozen"]
    first = {"toy": "1-0-0"}
    refused = (
        "toy: no migration leads from 1-0-0 to 1-0-1: no registered step leaves 1-0-0; from "
        "2.1.0b1 every schema change ships a migration\n"
    )

    assert main(argv, _registry(_ToyNoteAdded), first) == 1
    assert capsys.readouterr().out == refused
    assert path.read_bytes() == before

    migrated = Registry()
    migrated.register(_ToyNoteAdded, chain=_chain("1-0-0", ("1-0-0", "1-0-1")))
    assert main(argv, migrated, first) == 0
    assert capsys.readouterr().out == "toy: written\n"


@pytest.mark.parametrize(
    ("first", "detail"),
    [
        ({}, 'no first frozen version; add "toy": "1-0-0" to FIRST_FROZEN'),
        ({"toy": "1-0-1"}, "its first frozen version 1-0-1 is newer than the code version 1-0-0"),
    ],
    ids=["not-recorded", "newer-than-the-code"],
)
def test_an_unmigrated_check_needs_a_recorded_version_of_every_type(
    first: Mapping[str, str], detail: str, tmp_path: Path
) -> None:
    _commit(tmp_path, _Toy)

    (report,) = check_schemas(_registry(_Toy), tmp_path, write=False, first_frozen=first)

    assert (report.status, report.detail) == ("unmigrated", detail)


def test_a_type_that_calls_itself_not_migratable_is_still_unmigrated(tmp_path: Path) -> None:
    """Only the replay step list is exempt; a class variable cannot switch the check off."""

    class _Unmigratable(_ToyNoteAdded):
        MIGRATABLE: ClassVar[bool] = False

    class _StepList(_Unmigratable):
        DOC_TYPE: ClassVar[str] = "replay_step_list"

    for model in (_Unmigratable, _StepList):
        _commit(tmp_path, model)

    reports = check_schemas(
        _registry(_Unmigratable, _StepList),
        tmp_path,
        write=False,
        first_frozen={"toy": "1-0-0", "replay_step_list": "1-0-0"},
    )

    assert [(r.doc_type, r.status) for r in reports] == [
        ("replay_step_list", "ok"),
        ("toy", "unmigrated"),
    ]


def test_a_too_small_bump_is_named_before_the_unmigrated_version(tmp_path: Path) -> None:
    base = _base(tmp_path)
    _commit(tmp_path / "schemas", _ToyCountRemovedAsAddition)

    (report,) = check_schemas(
        _registry(_ToyCountRemovedAsAddition),
        tmp_path / "schemas",
        write=False,
        base=base,
        first_frozen={"toy": "1-0-0"},
    )

    assert report.status == "underbumped"


def test_a_changed_default_needs_every_step_from_the_earlier_version(tmp_path: Path) -> None:
    """A MODEL step alone does not reach a document one ADDITION before it."""
    _commit(tmp_path, _ToyWithDefault)
    late = SchemaVer.parse("1-0-1")
    model_step = MigrationStep(source=late, target=V1.bump("MODEL"), migrate=_count_explicit)
    first_step = MigrationStep(source=V1, target=late, migrate=_same_body)
    found = []
    for steps in ((model_step,), (first_step, model_step)):
        registry = Registry()
        registry.register(_ToyDefaultChanged, chain=MigrationChain(start=V1, steps=steps))
        found.append(check_schemas(registry, tmp_path, write=False)[0].status)

    assert found == ["default_changed", "stale"]


@pytest.mark.parametrize(
    ("version", "frozen"),
    [
        ("2.0.0a0", False),
        ("2.0.0a1", False),
        ("2.0.0a99", False),
        ("2.0.0b1", False),
        ("2.0.0", False),
        ("2.1.0a1", False),
        ("2.1.0a99", False),
        ("2.1.0b1.dev0", True),
        ("2.1.0b1", True),
        ("2.1.0rc1", True),
        ("2.1.0", True),
        ("2.2.0a1", True),
    ],
)
def test_the_package_version_switches_the_migration_check_on(
    version: str, *, frozen: bool, tmp_path: Path
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")

    assert package_is_frozen(pyproject) is frozen


def test_every_project_type_has_a_first_frozen_version_once_the_package_is_frozen() -> None:
    names = {model.DOC_TYPE for model in STORED_TYPES.types()}

    assert FIRST_FROZEN.keys() >= names if package_is_frozen() else FIRST_FROZEN == {}


# From 2.1.0b1 on no type gets a higher MODEL than the one first frozen.


def _count_dropped(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {key: value for key, value in body.items() if key != "count"}


def _model_migrated() -> Registry:
    """The toy type at MODEL 2 with the migration that drops the count.

    Returns:
        Registry: The registry.
    """
    registry = Registry()
    registry.register(_ToyCountRemovedAsModel, chain=_to_model_2(_count_dropped))
    return registry


def _model_refused(first: str, code: str) -> str:
    """The line that refuses a MODEL change of the toy type once frozen.

    Args:
        first (str): The first frozen version.
        code (str): The code version.

    Returns:
        str: The line with its newline.
    """
    return (
        f"toy: MODEL change from the first frozen version {first} to {code}; from 2.1.0b1 no "
        "type gets a new MODEL, with or without a migration: make the change an ADDITION or "
        "a REVISION, or add a new document type\n"
    )


def test_a_migrated_model_change_is_refused_once_frozen_and_accepted_before(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, directory = _base(tmp_path), tmp_path / "schemas"
    path = _commit(directory, _Toy)
    before = path.read_bytes()
    argv = ["--dir", str(directory), "--base", str(base)]
    first = {"toy": "1-0-0"}

    assert main([*argv, "--write", "--frozen"], _model_migrated(), first) == 1
    assert capsys.readouterr().out == _model_refused("1-0-0", "2-0-0")
    assert path.read_bytes() == before

    assert _main_before_the_freeze([*argv, "--write"], _model_migrated()) == 0
    assert capsys.readouterr().out == "toy: written\n"
    assert main([*argv, "--frozen"], _model_migrated(), first) == 1
    assert capsys.readouterr().out == _model_refused("1-0-0", "2-0-0")


def test_the_frozen_package_version_refuses_a_model_change_without_an_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit(tmp_path, _ToyCountRemovedAsModel)
    monkeypatch.setattr("tools.check_schemas.package_is_frozen", lambda: True)

    assert main(["--dir", str(tmp_path)], _model_migrated(), {"toy": "1-0-0"}) == 1
    assert capsys.readouterr().out == _model_refused("1-0-0", "2-0-0")


def test_the_merge_base_at_the_higher_model_does_not_allow_it(tmp_path: Path) -> None:
    """The reference is the first frozen version, not the merge base."""
    base = _base(tmp_path, _ToyCountRemovedAsModel)
    _commit(tmp_path / "schemas", _ToyCountRemovedAsModel)

    (report,) = check_schemas(
        _model_migrated(),
        tmp_path / "schemas",
        write=False,
        base=base,
        first_frozen={"toy": "1-0-0"},
    )

    assert report.status == "model_frozen"


def test_a_missing_file_of_a_new_model_is_not_written_once_frozen(tmp_path: Path) -> None:
    (report,) = check_schemas(
        _model_migrated(), tmp_path, write=True, first_frozen={"toy": "1-0-0"}
    )

    assert report.status == "model_frozen"
    assert list(tmp_path.iterdir()) == []


def _path(first: str, code: str) -> MigrationChain | None:
    """A chain of single bumps that keeps the body, from one version to a later one.

    Args:
        first (str): The version the chain starts at.
        code (str): The version it ends at.

    Returns:
        MigrationChain | None: The chain; None when both versions are one.
    """
    at, target = SchemaVer.parse(first), SchemaVer.parse(code)
    steps: list[tuple[str, str]] = []
    while at < target:
        if at.model < target.model:
            after = at.bump("MODEL")
        elif at.revision < target.revision:
            after = at.bump("REVISION")
        else:
            after = at.bump("ADDITION")
        steps.append((str(at), str(after)))
        at = after
    return _chain(first, *steps) if steps else None


@pytest.mark.parametrize(
    ("first", "code", "refused"),
    [
        ("1-0-0", "1-0-1", False),
        ("1-0-0", "1-1-0", False),
        ("1-2-3", "1-3-0", False),
        ("2-0-0", "2-0-0", False),
        ("2-0-0", "2-0-1", False),
        ("1-0-0", "2-0-0", True),
        ("1-9-9", "2-0-0", True),
        ("1-0-0", "3-0-0", True),
        ("2-0-0", "3-0-0", True),
    ],
)
def test_only_a_higher_model_than_the_first_frozen_one_is_refused(
    first: str, code: str, *, refused: bool, tmp_path: Path
) -> None:
    model = _toy(code)
    registry = Registry()
    registry.register(model, chain=_path(first, code))
    _commit(tmp_path, model)

    (report,) = check_schemas(registry, tmp_path, write=False, first_frozen={"toy": first})

    assert report.status == ("model_frozen" if refused else "ok")


VERSIONS = st.builds(
    SchemaVer,
    model=st.integers(1, 4),
    revision=st.integers(0, 3),
    addition=st.integers(0, 3),
)


@given(st.tuples(VERSIONS, VERSIONS).map(sorted))
def test_with_a_complete_path_the_model_number_alone_decides(versions: list[SchemaVer]) -> None:
    first, code = (str(version) for version in versions)
    registry = Registry()
    registry.register(_toy(code), chain=_path(first, code))
    with tempfile.TemporaryDirectory() as folder:
        _commit(Path(folder), _toy(code))
        (report,) = check_schemas(registry, Path(folder), write=False, first_frozen={"toy": first})

    assert (report.status == "model_frozen") is (versions[1].model > versions[0].model)


def test_a_changed_default_gets_no_model_advice_once_frozen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _commit(tmp_path, _ToyWithDefault)
    before = path.read_bytes()
    argv = ["--dir", str(tmp_path), "--write", "--frozen"]

    assert main(argv, _registry(_ToyDefaultChanged), {"toy": "1-0-0"}) == 1
    assert capsys.readouterr().out == (
        "toy: an existing field lost or changed its default "
        "(/properties/body/properties/count/default); a stored body leaves defaults out, so an old "
        "and a new result would share one ResultDigest; add a new field for the new meaning, "
        "or add a new document type; from 2.1.0b1 no type gets a new MODEL\n"
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("model", "first_line"),
    [
        (
            _ToyCountRemovedAsAddition,
            (
                "toy: required MODEL, declared ADDITION; from 2.1.0b1 no type gets a new MODEL: "
                "keep the change within an ADDITION or a REVISION, or add a new document type"
            ),
        ),
        (_ToyNoteUnbumped, "toy: required ADDITION, declared NONE"),
    ],
    ids=["needs-model", "needs-less"],
)
def test_a_too_small_bump_gets_no_model_invitation_once_frozen(
    model: type[Document], first_line: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(tmp_path, _Toy)

    assert main(["--dir", str(tmp_path), "--frozen"], _registry(model), {"toy": "1-0-0"}) == 1
    assert capsys.readouterr().out.splitlines()[0] == first_line

    assert _main_before_the_freeze(["--dir", str(tmp_path)], _registry(model)) == 1
    assert capsys.readouterr().out.splitlines()[0] == first_line.partition(";")[0]


class _StepListModel2(Document):
    """A step list at MODEL 2.

    Attributes:
        name (str): A name.
    """

    DOC_TYPE: ClassVar[str] = "replay_step_list"
    SCHEMA_VERSION: ClassVar[SchemaVer] = V1.bump("MODEL")

    name: str


@pytest.mark.parametrize(
    ("first", "status", "detail"),
    [
        ({"replay_step_list": "1-0-0"}, "model_frozen", "1-0-0 to 2-0-0"),
        (
            {},
            "unmigrated",
            'no first frozen version; add "replay_step_list": "2-0-0" to FIRST_FROZEN',
        ),
    ],
    ids=["recorded", "not-recorded"],
)
def test_the_type_without_migrations_gets_no_new_model_either(
    first: Mapping[str, str], status: str, detail: str, tmp_path: Path
) -> None:
    _commit(tmp_path, _StepListModel2)

    (report,) = check_schemas(_registry(_StepListModel2), tmp_path, write=False, first_frozen=first)

    assert report.status == status
    assert detail in report.detail
