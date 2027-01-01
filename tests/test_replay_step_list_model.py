"""A step list of another MODEL is refused with a typed error, never migrated.

The step list is the one document of the artefact that a later SpectraFit must read from the bytes
an earlier one exported. Its MODEL is the version of the schema as written (`schema_version` of the
envelope). Another MODEL is refused in both directions with `StepListVersionError`, and the
replay never asks the registry for a migration: a later version reaches the exported analysis by
replay, not by migration. A newer REVISION or ADDITION is still a `ReplayArtefactError`.

MODEL here is the step list's own; the MODEL of the document types it replays (RawSignal,
PreparedSignal) may bump and the replay still answers `same`.
"""

import ast
import importlib
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.errors import SchemaError, SpectraFitError
from spectrafit.project import replay_artefact
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay_artefact import (
    STEP_LIST_FILE,
    ReplayArtefactError,
    ReplaySame,
    StepListVersionError,
    export_replay_artefact,
    load_step_list,
    replay_frozen,
)
from spectrafit.project.step_list import ReplayStepList
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal
from spectrafit.schema import (
    Document,
    Migration,
    MigrationChain,
    MigrationStep,
    Registry,
    SchemaVer,
    canonical_json,
    parse_json,
)

ANOTHER_MODEL: Final = SchemaVer.parse("2-0-0")


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    """The synthetic chain with its artefact frozen by the exporter.

    Returns:
        Chain: The data; their freeze directory holds the three parts.
    """
    built = build_chain(tmp_path)
    export_replay_artefact(
        built.lineage,
        built.raw,
        manifest=built.manifest,
        catalog=built.catalog,
        data_root=built.data_root,
        reader=read_entry,
        freeze_dir=built.freeze,
    )
    return built


def _stored_as(chain: Chain, version: str) -> bytes:
    """Write the step list again with another stored ``schema_version`` and nothing else changed.

    Returns:
        bytes: The step list as written.
    """
    envelope = parse_json((chain.freeze / STEP_LIST_FILE).read_bytes())
    assert isinstance(envelope, dict)
    assert envelope["schema_version"] == str(ReplayStepList.SCHEMA_VERSION)
    envelope["schema_version"] = version
    data = canonical_json(envelope)
    (chain.freeze / STEP_LIST_FILE).write_bytes(data)
    return data


type Migrations = list[str]


def _identity(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return body


def _to_another_model(model: type[Document], migrate: Migration = _identity) -> MigrationChain:
    """The chain of one step from the type's real version to `ANOTHER_MODEL`.

    Args:
        model (type[Document]): The type, before its version is patched.
        migrate (Migration): The migration of the step.

    Returns:
        MigrationChain: The chain, as `Registry.register` takes it.
    """
    step = MigrationStep(source=model.SCHEMA_VERSION, target=ANOTHER_MODEL, migrate=migrate)
    return MigrationChain(start=model.SCHEMA_VERSION, steps=(step,))


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Migrations:
    """Replace the class's one look-up of migrations, so a call through any registry is recorded.

    The replacement always offers a migration, so a caller that asked would find one.

    Returns:
        Migrations: The document types asked for; empty if no call was made.
    """
    calls: Migrations = []

    offered = _to_another_model(ReplayStepList)

    def migration_chain(_registry: Registry, doc_type: str) -> MigrationChain:
        calls.append(doc_type)
        return offered

    monkeypatch.setattr(Registry, "migration_chain", migration_chain)
    return calls


def test_the_spy_sees_a_direct_call(spy: Migrations) -> None:
    """Control: a call through the registry is recorded, so an empty record means no call."""
    assert Registry().migration("replay_step_list", 1) is not None
    assert Registry().migration_chain("replay_step_list") is not None
    assert spy == ["replay_step_list", "replay_step_list"]


def test_a_step_list_of_another_model_is_refused_with_the_typed_error(chain: Chain) -> None:
    data = _stored_as(chain, "2-0-0")
    with pytest.raises(StepListVersionError, match=r"MODEL 2"):
        load_step_list(data)
    with pytest.raises(StepListVersionError, match=r"MODEL 2"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_step_list_is_refused_when_the_code_is_of_another_model(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other direction: the code reads MODEL 2, the artefact was frozen at MODEL 1."""
    assert isinstance(replay_frozen(chain.freeze, chain.data_root, read_entry), ReplaySame)
    monkeypatch.setattr(ReplayStepList, "SCHEMA_VERSION", ANOTHER_MODEL)
    with pytest.raises(StepListVersionError, match=r"MODEL 1"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)
    with pytest.raises(StepListVersionError, match=r"MODEL 1"):
        load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())


@pytest.mark.parametrize("version", ["1-0-5", "1-1-0", "1-9-9"])
def test_a_newer_revision_or_addition_stays_a_replay_artefact_error(
    chain: Chain, version: str
) -> None:
    assert SchemaVer.parse(version) > ReplayStepList.SCHEMA_VERSION
    data = _stored_as(chain, version)
    with pytest.raises(ReplayArtefactError) as caught:
        load_step_list(data)
    assert not isinstance(caught.value, StepListVersionError)


def test_the_registry_is_never_asked_for_a_migration(chain: Chain, spy: Migrations) -> None:
    data = _stored_as(chain, "2-0-0")
    with pytest.raises(StepListVersionError):
        load_step_list(data)
    with pytest.raises(StepListVersionError):
        replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert spy == []


def test_the_registry_is_not_asked_when_the_code_is_of_another_model(
    chain: Chain, spy: Migrations, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ReplayStepList, "SCHEMA_VERSION", ANOTHER_MODEL)
    with pytest.raises(StepListVersionError):
        replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert spy == []


def test_a_replay_of_a_readable_artefact_never_asks_for_a_migration(
    chain: Chain, spy: Migrations
) -> None:
    assert isinstance(replay_frozen(chain.freeze, chain.data_root, read_entry), ReplaySame)
    assert spy == []


def _identifiers(tree: ast.AST) -> set[str]:
    """Every name the module writes: names, attributes, imports, definitions, keywords, strings.

    Returns:
        set[str]: The identifiers and the exact string constants.
    """
    named: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            named.add(node.id)
        elif isinstance(node, ast.Attribute):
            named.add(node.attr)
        elif isinstance(node, ast.ImportFrom | ast.Import):
            named.update(alias.name.rsplit(".", 1)[-1] for alias in node.names)
            named.update(alias.asname for alias in node.names if alias.asname is not None)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            named.add(node.name)
        elif isinstance(node, ast.arg | ast.keyword) and node.arg is not None:
            named.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.add(node.value)
    return named


NEVER_MIGRATING: Final = (
    "replay_artefact",
    "step_list",
    "platform",
    "external_data",
    "hashing",
    "identities",
)
"""The modules of the replay path: none of them may ask the registry for a migration.

`replay`, `recipe` and `store` are not on the list: they read stored documents, where a
migration of another type is legitimate."""


@pytest.mark.parametrize("name", NEVER_MIGRATING)
def test_a_module_of_the_replay_path_never_names_migration(name: str) -> None:
    module = importlib.import_module(f"spectrafit.project.{name}")
    assert module.__file__ is not None
    tree = ast.parse(Path(module.__file__).read_text())
    assert not {"migration", "migration_chain", "MigrationChain", "MigrationStep"} & _identifiers(
        tree
    )


def test_the_name_scan_finds_a_migration_in_every_form() -> None:
    """Control: the scan sees a name, an attribute, an import, a definition and a string."""
    for source in (
        "migration()",
        "registry.migration('x', 1)",
        "from spectrafit.schema import migration",
        "import x as migration",
        "def migration(): ...",
        "x = 'migration'",
    ):
        assert "migration" in _identifiers(ast.parse(source)), source
    assert "migration" not in _identifiers(ast.parse("'a step list is never migrated'"))


def test_the_step_list_model_is_one() -> None:
    """Tripwire: a MODEL bump of the step list closes the replay of every frozen artefact.

    If this fails, a MODEL bump has made every artefact written at MODEL 1 unreadable, and the
    typed refusal is all a later version has to offer.
    """
    assert ReplayStepList.SCHEMA_VERSION.model == 1


def test_the_version_error_is_a_sibling_of_the_artefact_error() -> None:
    assert not issubclass(StepListVersionError, ReplayArtefactError)
    assert not issubclass(ReplayArtefactError, StepListVersionError)
    assert issubclass(StepListVersionError, SpectraFitError)
    assert StepListVersionError.__mro__[1] is SpectraFitError  # one level below
    assert ReplayArtefactError.__mro__[1] is SpectraFitError


def test_the_replay_step_list_function_is_not_public() -> None:
    assert not hasattr(replay_artefact, "replay_step_list")
    assert "replay_step_list" not in getattr(replay_artefact, "__all__", ())


def test_a_step_list_is_not_migratable_and_a_signal_is() -> None:
    assert ReplayStepList.MIGRATABLE is False
    assert Document.MIGRATABLE is True
    assert RawSignal.MIGRATABLE is True


def test_a_migration_for_the_step_list_is_refused_at_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migrations = _to_another_model(ReplayStepList)
    monkeypatch.setattr(ReplayStepList, "SCHEMA_VERSION", ANOTHER_MODEL)
    with pytest.raises(ValueError, match=r"replay_step_list is never migrated"):
        Registry().register(ReplayStepList, chain=migrations)


def test_a_migration_for_a_migratable_type_is_still_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migrations = _to_another_model(RawSignal)
    monkeypatch.setattr(RawSignal, "SCHEMA_VERSION", ANOTHER_MODEL)
    registry = Registry()
    registry.register(RawSignal, chain=migrations)
    assert registry.migration_chain("raw_signal") == migrations
    assert registry.migration("raw_signal", 1) is _identity


def test_the_registry_offers_no_migration_for_the_step_list_even_if_an_entry_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = Registry()
    registry.register(ReplayStepList)
    forced = _to_another_model(ReplayStepList)
    monkeypatch.setitem(vars(registry)["_chains"], "replay_step_list", forced)
    assert registry.migration_chain("replay_step_list") is None
    assert registry.migration("replay_step_list", 1) is None


def test_the_store_path_refuses_a_step_list_of_another_model_and_never_migrates(
    chain: Chain, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[int] = []

    def forced(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        calls.append(1)
        return body

    store = ObjectStore(root=tmp_path / "objects")
    content_id = store.put(load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes()))
    migrations = _to_another_model(ReplayStepList, forced)
    monkeypatch.setattr(ReplayStepList, "SCHEMA_VERSION", ANOTHER_MODEL)
    monkeypatch.setitem(vars(REGISTRY)["_chains"], "replay_step_list", migrations)
    with pytest.raises(SchemaError, match=r"no migration from MODEL 1"):
        store.get_any(content_id, REGISTRY)
    assert calls == []
