"""Every reader of untrusted bytes is listed with its fuzz test; a hanging reader stops the run.

The readers are found in the source, not listed by hand. A reader is a function of
`src/spectrafit` that calls a parser of outside bytes (`PARSERS`), or a public function of the
read unit that takes ``bytes``. Each one is in exactly one of two tables:

- `FUZZED`: the fuzz tests that feed it, and the name those tests call it by;
- `TRUSTED`: it reads only what this process or its own child process wrote, with the reason.

A new reader is in no table and fails the first test. Every row of `FUZZED` names a folder of kept
seeds, its tests watch the working and temporary directories (`tests.fuzz_inputs.isolated`),
and a folder no row names fails too.

The search has limits: input that FastMCP validates before a step sees it, and a reader that
decodes bytes without a parser of `PARSERS` outside the read unit, are not found.

A row is evidence only if one of its tests enters the reader: the listed tests run once, in a
process of their own with the plugin `tests.reader_probe`, with `PROBE_EXAMPLES` examples each.
`CHILD_ONLY` names the readers that run in a child process, where the plugin does not see them.

Each file under ``tests/fuzz-seeds/`` is the id of a case of
``test_seed_replays_in_poe_fuzz``, so `poe fuzz` replays it as it is; mutating a seed is not
replaying it.

A loop planted in a reader makes the command of `poe fuzz` exit non-zero
(`pytest_runtest_protocol` in `tests/conftest.py`). The cap of each reader on one input is in
`tests/test_reader_caps.py`.
"""

import ast
import contextlib
import os
import shlex
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from tests.conftest import FUZZ_LIMIT_VARIABLE
from tests.fuzz_inputs import isolated, unchanged
from tests.reader_probe import REQUEST, Request

pytestmark = [pytest.mark.structural]

REPO: Final = Path(__file__).resolve().parents[1]
SRC: Final = REPO / "src" / "spectrafit"
TESTS: Final = REPO / "tests"
PARSERS: Final = frozenset(
    {
        "parse_json",
        "read_capped",
        "read_envelope",
        "read_stored",
        "load_input",
        "model_validate_json",
        "validate_json",
        "File",
        "read_text",
    }
)
"""Calls that turn bytes or text into values; ``File`` is ``h5py.File``, ``read_text`` a decoder."""
MODULE_PARSERS: Final = frozenset(
    {"json.loads", "json.load", "tomllib.loads", "tomllib.load", "csv.reader", "csv.DictReader"}
)
"""Parsers whose bare name is too common to search for."""
OWN_OUTPUT: Final = frozenset({"model_dump_json", "dump_json", "canonical_json"})
"""A parser called directly on one of these reads text that the same expression wrote."""


class Fuzzed(BaseModel):
    """The fuzz tests of one reader.

    Attributes:
        entry (str): The name under which the test file calls the reader or its public caller.
        tests (tuple[str, ...]): ``<file under tests/>::<function>``, at least one.
        seeds (str): Its folder under ``tests/fuzz-seeds/``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    entry: str
    tests: tuple[str, ...] = Field(min_length=1)
    seeds: str


def _in_readers(entry: str, seeds: str) -> Fuzzed:
    tests = ("test_fuzz_readers.py::test_raw_bytes", "test_fuzz_readers.py::test_mutated_seed")
    return Fuzzed(entry=entry, tests=tests, seeds=seeds)


def _in_file(entry: str, seeds: str, name: str, *functions: str) -> Fuzzed:
    tests = tuple(f"{name}::{function}" for function in functions)
    return Fuzzed(entry=entry, tests=tests, seeds=seeds)


def _in_stored(entry: str, seeds: str) -> Fuzzed:
    file = "test_fuzz_stored_readers.py"
    return _in_file(entry, seeds, file, "test_raw_bytes", "test_mutated_seed")


def _in_hdf5(entry: str, seeds: str) -> Fuzzed:
    whole_profile = ("test_raw_bytes_in_one_worker", "test_mutated_seed_in_one_worker")
    through_child = ("test_raw_bytes", "test_mutated_seed")
    return _in_file(entry, seeds, "test_fuzz_read_hdf5.py", *whole_profile, *through_child)


def _in_pdf(entry: str, seeds: str) -> Fuzzed:
    whole_profile = (
        "test_changed_bytes_in_one_worker",
        "test_cut_documents_in_one_worker",
        "test_raw_bytes_in_one_worker",
    )
    through_child = ("test_changed_bytes", "test_cut_documents", "test_raw_bytes")
    return _in_file(entry, seeds, "test_fuzz_read_pdf.py", *whole_profile, *through_child)


def _in_run_directory(entry: str, seeds: str) -> Fuzzed:
    tests = ("test_fuzz_run_directory.py::test_raw_bytes", "test_fuzz_run_directory.py::test_edits")
    return Fuzzed(entry=entry, tests=tests, seeds=seeds)


def _in_operation_log(entry: str) -> Fuzzed:
    tests = ("test_fuzz_operation_log.py::test_raw_bytes", "test_fuzz_operation_log.py::test_edits")
    return Fuzzed(entry=entry, tests=tests, seeds="operation_log")


def _in_external(entry: str, seeds: str) -> Fuzzed:
    return _in_file(
        entry, seeds, "test_fuzz_external_data.py", "test_raw_bytes", "test_mutated_seed"
    )


def _in_snapshots(entry: str, seeds: str) -> Fuzzed:
    tests = ("test_fuzz_snapshots.py::test_raw_bytes", "test_fuzz_snapshots.py::test_edits")
    return Fuzzed(entry=entry, tests=tests, seeds=seeds)


_COLUMNS: Final = (
    "test_fuzz_read_columns.py",
    "test_raw_bytes",
    "test_text_tables",
    "test_mutated_seed",
)
_TIME: Final = ("test_fuzz_read_timeresolved.py", "test_raw_bytes", "test_mutated_seed")

_JSON_IDS: Final = Fuzzed(
    entry="json_ids",
    tests=(
        "test_cleanup_roots.py::test_json_ids_reads_raw_bytes_or_raises_a_value_error",
        "test_cleanup_roots.py::test_json_ids_reads_an_edited_line_or_raises_a_value_error",
    ),
    seeds="operation_log",
)

FUZZED: Final[Mapping[str, Fuzzed]] = {
    "fitting/_run_directory.py::_line_of": _in_run_directory("recorded_rows", "run_ledger"),
    "fitting/_worker.py::_manifest_of": _in_run_directory("main", "run_manifest"),
    "fitting/_worker.py::_shard_of": _in_run_directory("main", "run_shard"),
    "schema/canonical.py::parse_json": _in_readers("parse_json", "parse_json"),
    "schema/io.py::read_stored": _in_readers("read_stored", "read_stored"),
    "schema/io.py::read_envelope": _in_readers("read_stored", "read_stored"),
    "project/store.py::ObjectStore.get": _in_readers("ObjectStore", "object_store"),
    "project/store.py::ObjectStore.stored_answer": _in_readers("stored_answer", "object_store"),
    "project/store.py::_hash_of_canonical_envelope": _in_readers("ObjectStore", "object_store"),
    "project/store.py::_require_same_after_migration": _in_readers("store.put", "object_store"),
    "project/annotations.py::_read_line": _in_readers("AnnotationLog", "annotation_log"),
    "project/external_data.py::_load_toml": _in_external("load_manifest", "external_manifest"),
    "project/external_data.py::load_hash_catalog": _in_external(
        "load_hash_catalog", "external_catalog"
    ),
    "project/ledger.py::RunLedger.entries": _in_file(
        "RunLedger",
        "run_entries",
        "test_project_properties.py",
        "test_the_ledger_reads_arbitrary_bytes_or_raises_a_log_error",
        "test_the_ledger_reads_an_edited_ledger_or_raises_a_log_error",
    ),
    "project/agent_actions.py::ProposeAction.proposed": _in_operation_log("ProposeAction"),
    "project/operations.py::proposed_step": _in_operation_log("proposed_step"),
    "project/agent_actions.py::_record": _in_operation_log("stored_proposals"),
    "project/annotations.py::_recorded": _in_operation_log("qc_state"),
    "project/claim_ledger.py::_read": _in_operation_log("claim_ledger"),
    "project/collection_steps.py::_after": _in_operation_log("project_collections"),
    "project/document_index.py::_load": _in_snapshots("find_documents", "document_index"),
    "project/document_index.py::record_of": _in_snapshots("record_of", "object_store"),
    "project/metadata.py::_json_objects": _in_stored("definition_item", "definition_item"),
    "project/snapshots.py::_pins": _in_stored("_pins", "lockfile"),
    "project/snapshots.py::_require_no_local_path": _in_stored(
        "_require_no_local_path", "lockfile"
    ),
    "project/snapshots.py::check_snapshot": _in_snapshots("check_snapshot", "snapshot"),
    "project/dataset_revisions.py::_given": _in_operation_log("dataset_revisions"),
    "project/operation_log.py::_is_operation": _in_operation_log("OperationLog"),
    "project/operation_log.py::_operations_of": _in_operation_log("OperationLog"),
    "project/session_export.py::_command": _in_operation_log("session_script"),
    "project/watch.py::held_hashes": _in_operation_log("held_hashes"),
    "project/saved_actions.py::ActionStore._read": _in_readers("ActionStore", "saved_action"),
    "project/settings.py::_table_values": _in_readers("effective_settings", "settings_file"),
    "project/staleness.py::_recorded": _in_operation_log("descriptions_in"),
    "project/staleness.py::_recorded_origin": _in_operation_log("lineages"),
    "project/staleness.py::successors_in": _in_operation_log("lineages"),
    "project/session.py::_read_manifest": _in_readers("open_project", "project_manifest"),
    "project/undo.py::_undone_by": _in_file(
        "newest_in_effect",
        "operation_log",
        "test_fuzz_operation_log.py",
        "test_raw_bytes",
        "test_edits",
        "test_an_undo_line_of_any_parameters",
    ),
    "project/recipe.py::_plan_file": _in_file(
        "convert_plans",
        "plan_store",
        "test_project_properties.py",
        "test_the_conversion_reads_arbitrary_bytes_or_raises_a_lineage_error",
        "test_the_conversion_reads_an_edited_file_or_raises_a_lineage_error",
    ),
    "project/gc_roots.py::_strings": _JSON_IDS,
    "project/gc_roots.py::_texts": _JSON_IDS,
    "project/replay.py::main": _in_file(
        "main",
        "replay_request",
        "test_project_properties.py",
        "test_replay_reads_arbitrary_bytes_or_rejects_the_request",
        "test_replay_reads_an_edited_request_or_rejects_it",
    ),
    "project/replay_artefact.py::load_step_list": _in_file(
        "load_step_list",
        "step_list",
        "test_fuzz_replay_artefact.py",
        "test_raw_bytes",
        "test_mutated_seed",
    ),
    "reading/columns.py::read_columns": _in_file("read_columns", "columns", *_COLUMNS),
    "reading/detector_map.py::read_detector_map": _in_file(
        "read_detector_map", "detector_map", *_COLUMNS
    ),
    "reading/detector_spectrum.py::read_detector_spectrum": _in_file(
        "read_detector_spectrum", "detector_spectrum", *_COLUMNS
    ),
    "reading/long.py::read_long": _in_file("read_long", "long", *_COLUMNS),
    "reading/kimopack.py::read_kimopack_sia": _in_file("read_kimopack_sia", "delay_matrix", *_TIME),
    "reading/skultrafast.py::read_skultrafast": _in_file(
        "read_skultrafast", "delay_matrix", *_TIME
    ),
    "reading/timeresolved.py::read_delay_matrix": _in_file(
        "read_kimopack_sia", "delay_matrix", *_TIME
    ),
    "reading/nexus.py::_opened": _in_hdf5("open_hdf5", "nexus"),
    "reading/pdf_tables.py::read_pdf_tables": _in_pdf("read_pdf_tables", "pdf"),
    "reading/_pdf_guard.py::read_text": _in_pdf("read_pdf_tables", "pdf"),
    "reading/_pdf_text.py::read_text_layer": _in_pdf("read_pdf_tables", "pdf"),
    "reading/_pdf_text.py::read_tables": _in_pdf("read_pdf_tables", "pdf"),
    "cli/_adapter.py::_json_value": _in_stored("_json_value", "cli_json"),
    "fitting/batch.py::read_results_csv": _in_stored("read_results_csv", "results_csv"),
    "fitting/map_fit.py::_lines_of": _in_stored("read_map_fit_csv", "map_fit_csv"),
    "fitting/executors.py::_check_manifest": _in_stored("_check_manifest", "run_manifest"),
    "fitting/executors.py::_place_shard": _in_stored("_place_shard", "run_shard"),
    "fitting/executors.py::_read_result": _in_stored("_read_result", "run_result"),
    "model/templates/library.py::_read_user": _in_stored("resolve_template", "user_template"),
    "prep/union.py::load_step_toml": _in_stored("load_step_toml", "prep_step_toml"),
    "project/commit_step.py::rebuilt_step": _in_stored("rebuilt_step", "recorded_parameters"),
    "project/labels.py::labelled_signals": _in_stored("labelled_signals", "label_index"),
    "project/ledger.py::_is_run_entry": _in_file(
        "RunLedger",
        "run_entries",
        "test_project_properties.py",
        "test_the_ledger_reads_arbitrary_bytes_or_raises_a_log_error",
        "test_the_ledger_reads_an_edited_ledger_or_raises_a_log_error",
    ),
    "project/proposals.py::_ledger_ids": _in_stored("open_proposals", "recorded_parameters"),
    "project/recipe_views.py::_toml_file": _in_stored("load_recipe_file", "recipe_toml"),
    "project/recipe_views.py::load_recipe_file": _in_stored("load_recipe_file", "recipe_toml"),
    "project/replay_artefact.py::_manifest_bytes": _in_stored(
        "_manifest_bytes", "external_manifest"
    ),
    "project/store.py::ObjectStore.get_any": _in_readers("get_any", "object_store"),
    "reading/columns.py::resolve_table": _in_file("read_columns", "columns", *_COLUMNS),
    "reading/hdf5.py::open_hdf5": _in_hdf5("open_hdf5", "nexus"),
    "reading/kimopack.py::read_kimopack_hdf5": _in_hdf5("read_kimopack_hdf5", "kimopack_hdf5"),
    "report/bundle.py::_record_digest": _in_stored("_record_digest", "dist_record"),
    "report/bundle.py::verify_bundle": _in_stored("verify_bundle", "bundle_checksums"),
    "report/synthetic_steps.py::_read_record": _in_stored("_read_record", "synthetic_record"),
    "report/synthetic_steps.py::_saved_records": _in_stored(
        "_saved_records", "recorded_parameters"
    ),
    "report/verify.py::_is_own_notebook": _in_stored("_is_own_notebook", "verification_notebook"),
    "report/verify.py::_parsed": _in_stored("_parsed", "verification_plan"),
    "fitting/_run_directory.py::recorded_rows": _in_run_directory("recorded_rows", "run_ledger"),
    "fitting/_worker.py::_read": _in_run_directory("main", "run_shard"),
    "project/annotations.py::AnnotationLog._existing": _in_readers(
        "AnnotationLog", "annotation_log"
    ),
    "project/annotation_export.py::log_bytes": _in_readers("log_bytes", "annotation_log"),
    "project/gc_roots.py::_read": Fuzzed(
        entry="read_record",
        tests=(
            "test_cleanup_roots.py::test_a_record_file_of_raw_bytes_is_read_or_refused",
            "test_cleanup_roots.py::test_an_edited_record_file_is_read_or_refused",
        ),
        seeds="operation_log",
    ),
    "project/ledger.py::_whole_file": _in_operation_log("OperationLog"),
    "project/external_data.py::_catalog_lines": _in_external(
        "load_hash_catalog", "external_catalog"
    ),
    "project/replay_artefact.py::replay_frozen": _in_file(
        "replay_frozen",
        "step_list",
        "test_fuzz_replay_artefact.py",
        "test_raw_bytes",
        "test_mutated_seed",
    ),
    "project/snapshots.py::TakeSnapshot.check_written": _in_snapshots("check_written", "snapshot"),
    "project/snapshots.py::TakeSnapshot.run": _in_stored("TakeSnapshot", "lockfile"),
    "project/store.py::ObjectStore._read_verified": _in_readers("ObjectStore", "object_store"),
    "project/store.py::ObjectStore._require_readable_as": _in_readers("store.put", "object_store"),
}
"""Reader to its fuzz tests."""

_CHILD_PIPE: Final = "the pipe between the reader and its own child process"
TRUSTED: Final[Mapping[str, str]] = {
    "cli/_adapter.py::show_model": "prints the recipe file that `load_recipe_file` just accepted",
    "fitting/_core.py::kernel_jacobian": "metadata that spectrafit-core returns in process",
    "mcp/_run_worker.py::run_request": "the request that the server wrote for this process",
    "mcp/_runs.py::RunTable._settle": "the error text that the server's run process wrote",
    "mcp/_runs.py::RunTable._take_output": "the output that the server's run process wrote",
    "modules/map_export.py::map_to_nexus": "nothing: it opens a new HDF5 file in memory to write",
    "project/replay_artefact.py::_catalog_of": "the catalog bytes that the same export has made",
    "project/replay.py::replay_fresh": "the standard output of the replay this process started",
    "project/snapshots.py::_text_places": "the envelopes of the planned files, checked before",
    "reading/_child.py::serve": _CHILD_PIPE,
    "reading/_hdf5_child.py::main": _CHILD_PIPE,
    "reading/_pdf_render.py::_answer": _CHILD_PIPE,
    "reading/_pdf_render.py::_reply": _CHILD_PIPE,
    "reading/_pdf_text.py::_answer": _CHILD_PIPE,
    "reading/_pdf_text.py::_pages": _CHILD_PIPE,
    "reading/_pdf_text.py::_reply": _CHILD_PIPE,
    "reading/hdf5.py::_exchange": _CHILD_PIPE,
    "project/gc.py::_object": "the envelope that the store has just read and checked by its id",
    "schema/canonical.py::canonical_bytes": "the JSON text that its caller has just written",
    "report/write_step.py::WriteReport.check_written": "the notes the same commit has just written",
    "report/verify.py::_run_fresh": "the verification notebook that the same close has written",
    "report/verify.py::noted_lines": "the verification file that the same close has written",
    "schema/strict_json.py::strict_json": "the JSON text that the same function has just written",
}
"""Reader to the reason why its bytes are not untrusted input."""

NO_READER: Final = {
    "approval",
    "content_id",
    "load_input",
    "object_id",
    "external_catalog_gz",
    "external_target",
    "require_ascii",
    "schema_ver",
}
"""Seed folders of a text check or of a second format of a listed reader."""


def _functions(
    node: ast.AST, path: tuple[str, ...] = ()
) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Yield the outermost functions and methods of a tree with their qualified names.

    Args:
        node (ast.AST): A module or class.
        path (tuple[str, ...]): The names of the enclosing classes.

    Yields:
        tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]: A nested function belongs to the
            function around it and is not yielded on its own.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            yield ".".join((*path, child.name)), child
        elif isinstance(child, ast.ClassDef):
            yield from _functions(child, (*path, child.name))


def _called(call: ast.Call) -> str:
    """Give the last name of what a call calls, ``""`` when it has none.

    Args:
        call (ast.Call): The call.

    Returns:
        str: ``loads`` for ``json.loads(...)``.
    """
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else ""


def _parses_outside_bytes(function: ast.AST) -> bool:
    """Tell whether a function calls a parser on anything but its own output.

    Args:
        function (ast.AST): The function.

    Returns:
        bool: True for at least one such call.
    """
    for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
        if _called(call) not in PARSERS and ast.unparse(call.func) not in MODULE_PARSERS:
            continue
        first = call.args[0] if call.args else None
        if not (isinstance(first, ast.Call) and _called(first) in OWN_OUTPUT):
            return True
    return False


def _takes_file_bytes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Tell whether a function of the read unit is a public reader of a file's bytes.

    Args:
        function (ast.FunctionDef | ast.AsyncFunctionDef): The function.

    Returns:
        bool: True for a ``read_*``, ``open_*`` or ``resolve_*`` function with a ``bytes``
            parameter.
    """
    return function.name.startswith(("read_", "open_", "resolve_")) and any(
        argument.annotation is not None and ast.unparse(argument.annotation) == "bytes"
        for argument in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
    )


def readers_of(package: Path) -> frozenset[str]:
    """Find the readers of outside bytes in a package.

    Args:
        package (Path): The folder of the ``spectrafit`` package.

    Returns:
        frozenset[str]: ``<file>::<qualified name>`` of each reader.
    """
    found: set[str] = set()
    for path in package.rglob("*.py"):
        name = path.relative_to(package).as_posix()
        for qualified, function in _functions(ast.parse(path.read_text(encoding="utf-8"))):
            is_reader = name.startswith("reading/") and _takes_file_bytes(function)
            if is_reader or _parses_outside_bytes(function):
                found.add(f"{name}::{qualified}")
    return frozenset(found)


def unlisted(readers: frozenset[str]) -> frozenset[str]:
    """Name the readers that no table knows.

    Args:
        readers (frozenset[str]): The readers found in the source.

    Returns:
        frozenset[str]: Readers outside `FUZZED` and `TRUSTED`.
    """
    return readers - FUZZED.keys() - TRUSTED.keys()


def _is_fuzz_test(tree: ast.Module, function: ast.FunctionDef) -> bool:
    """Tell whether `poe fuzz` runs a test on inputs that Hypothesis makes.

    Args:
        tree (ast.Module): The test file.
        function (ast.FunctionDef): The test.

    Returns:
        bool: True with ``@given`` and the ``fuzz`` mark, on the test or in ``pytestmark``.
    """
    decorators = [ast.unparse(decorator) for decorator in function.decorator_list]
    marks = [
        ast.unparse(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "pytestmark"
    ]
    marked = {"fuzz", "pytest.mark.fuzz"} & set(decorators) or any(
        "pytest.mark.fuzz" in mark for mark in marks
    )
    return bool(marked) and any(text.startswith("given(") for text in decorators)


def fuzz_problems(reader: str, fuzzed: Fuzzed, tests: Path) -> list[str]:
    """Say why an entry of `FUZZED` is no evidence.

    Args:
        reader (str): The reader.
        fuzzed (Fuzzed): Its entry.
        tests (Path): The test folder.

    Returns:
        list[str]: One line per problem, empty when the entry holds.
    """
    problems: list[str] = []
    for node_id in fuzzed.tests:
        name, _, function = node_id.partition("::")
        text = (tests / name).read_text(encoding="utf-8")
        tree = ast.parse(text)
        found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function]
        if not found or not _is_fuzz_test(tree, found[0]):
            problems.append(f"{reader}: {node_id} is no fuzz test")
        if fuzzed.entry not in text:
            problems.append(f"{reader}: {name} never names {fuzzed.entry}")
        if "isolated" not in text:
            problems.append(f"{reader}: {name} does not watch what a reader writes")
    if not any((tests / "fuzz-seeds" / fuzzed.seeds).glob("*")):
        problems.append(f"{reader}: no seed under fuzz-seeds/{fuzzed.seeds}")
    return problems


def test_every_reader_is_in_one_table_and_every_entry_is_a_reader() -> None:
    readers = readers_of(SRC)
    assert unlisted(readers) == frozenset(), "name the fuzz test of a new reader in FUZZED"
    listed = [*FUZZED, *TRUSTED]
    assert sorted(listed) == sorted(readers), "a row is stale or stands in two tables"


_PROBE: Final = 7919
"""A number of examples no test writes by hand."""
_PROBE_PROGRAM: Final = """
import importlib, json, sys
from hypothesis import settings
import tests.conftest
settings.register_profile("probe", max_examples=int(sys.argv[1]), deadline=None)
settings.load_profile("probe")
counts = {}
for node in sys.argv[2:]:
    name, function = node.split("::")
    test = getattr(importlib.import_module("tests." + name.removesuffix(".py")), function)
    used = getattr(test, "_hypothesis_internal_use_settings", None) or settings()
    counts[node] = used.max_examples
print(json.dumps(counts))
"""

_HDF5: Final = "test_fuzz_read_hdf5.py"
_PDF: Final = "test_fuzz_read_pdf.py"
THROUGH_CHILD: Final[Mapping[str, str]] = {
    **{
        f"{_HDF5}::{name}": f"{_HDF5}::{name}_in_one_worker"
        for name in ("test_raw_bytes", "test_mutated_seed")
    },
    **{
        f"{_PDF}::{name}": f"{_PDF}::{name}_in_one_worker"
        for name in ("test_changed_bytes", "test_cut_documents", "test_raw_bytes")
    },
}
"""Test that starts a child for every example, so runs fewer, to the test that parses the same
kind of input with the whole profile in one interpreter (HDF5 and PDF)."""


PROBE_EXAMPLES: Final = 5
"""Examples per listed test in the run that watches the readers; the explicit examples of a test
come on top."""
_HDF5_WORKER: Final = "it opens the file inside the HDF5 child (`_hdf5_child`)"
_PDF_WORKER: Final = "it runs inside the PDF text child (`_pdf_text`), under the child's limits"
CHILD_ONLY: Final[Mapping[str, str]] = {
    "reading/nexus.py::_opened": _HDF5_WORKER,
    "reading/_pdf_guard.py::read_text": _PDF_WORKER,
    "reading/_pdf_text.py::read_tables": _PDF_WORKER,
}
"""Reader that no test enters in its own process, with the reason. Its tests start the child."""


NOT_PROBED: Final = frozenset(
    (
        *(f"{_PDF}::{name}" for name in ("test_changed_bytes", "test_cut_documents")),
        "test_fuzz_replay_artefact.py::test_mutated_seed",
    )
)
"""Listed tests the watching run leaves out; `test_raw_bytes` of the same file enters the same
readers. Each PDF test starts a child for every one of its 40 examples and takes 15 to 20 s.
The replay test draws its few examples from the kept seeds, so a new seed would change what it
replays in this run, and a finding would fail the ordinary run instead of `poe fuzz`."""


def entered_by(nodes: list[str], readers: tuple[str, ...], folder: Path) -> dict[str, set[str]]:
    """Run tests and record which readers each one enters.

    Args:
        nodes (list[str]): ``<path of a test file>::<function>`` each.
        readers (tuple[str, ...]): The readers to watch.
        folder (Path): Takes the answer of the run.

    Returns:
        dict[str, set[str]]: The readers entered by ``<file name>::<function>``.
    """
    request = Request(readers=readers, answer=folder / "entered.json", examples=PROBE_EXAMPLES)
    environment = {**os.environ, REQUEST: request.model_dump_json(), "PYTHONPATH": str(REPO)}
    for name in ("PYTEST_ADDOPTS", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
        environment.pop(name, None)
    command = [sys.executable, "-m", "pytest", "-q", "--no-cov", "-p", "no:cacheprovider"]
    run = subprocess.run(  # noqa: S603  # this interpreter and tests of this repository
        [*command, "-p", "tests.reader_probe", *nodes],
        cwd=REPO,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return TypeAdapter(dict[str, set[str]]).validate_json(request.answer.read_bytes())


def unreached(rows: Mapping[str, Fuzzed], entered: Mapping[str, set[str]]) -> frozenset[str]:
    """Name the readers that none of their listed tests entered.

    Args:
        rows (Mapping[str, Fuzzed]): Reader to its row.
        entered (Mapping[str, set[str]]): As `entered_by` returns.

    Returns:
        frozenset[str]: The readers no listed test entered.
    """
    return frozenset(
        reader
        for reader, row in rows.items()
        if not any(reader in entered.get(node, set()) for node in row.tests)
    )


_PLANTED: Final = """\
from hypothesis import given
from hypothesis import strategies as st
from tests.fuzz_inputs import isolated

from spectrafit.schema import parse_json


@given(st.binary(max_size=1))
def test_names_the_reader(data):
    \"\"\"log_bytes is named here, and isolated, and nothing calls it.\"\"\"


@given(st.binary(max_size=1))
def test_reaches_the_reader(data):
    try:
        isolated(parse_json)(data)
    except ValueError:
        pass
"""


def test_a_planted_row_whose_test_only_names_its_reader_is_reported(tmp_path: Path) -> None:
    (tmp_path / "test_planted.py").write_text(_PLANTED, encoding="utf-8")
    rows = {
        "project/annotation_export.py::log_bytes": Fuzzed(
            entry="log_bytes", tests=("test_planted.py::test_names_the_reader",), seeds="x"
        ),
        "schema/canonical.py::parse_json": Fuzzed(
            entry="parse_json", tests=("test_planted.py::test_reaches_the_reader",), seeds="x"
        ),
    }
    entered = entered_by([str(tmp_path / "test_planted.py")], tuple(rows), tmp_path)
    assert unreached(rows, entered) == {"project/annotation_export.py::log_bytes"}


def test_every_seed_folder_belongs_to_a_reader() -> None:
    folders = {path.name for path in (TESTS / "fuzz-seeds").iterdir()}
    assert folders - {row.seeds for row in FUZZED.values()} == NO_READER


@pytest.mark.parametrize(
    ("path", "source", "name"),
    [
        ("project/new.py", "def load(p):\n    return M.model_validate_json(p)\n", "load"),
        ("project/new.py", "import json\ndef load(p):\n    return json.loads(p)\n", "load"),
        ("cli/new.py", "class A:\n    def get(self, p):\n        tomllib.load(p)\n", "A.get"),
        ("reading/new.py", "def read_spc(raw: bytes) -> int:\n    return raw[0]\n", "read_spc"),
    ],
    ids=["pydantic", "json", "method", "binary-format"],
)
def test_a_planted_reader_is_reported_as_unlisted(
    tmp_path: Path, path: str, source: str, name: str
) -> None:
    target = tmp_path / path
    target.parent.mkdir()
    target.write_text(source, encoding="utf-8")
    assert unlisted(readers_of(tmp_path)) == {f"{path}::{name}"}


def test_a_copy_of_own_output_is_no_reader(tmp_path: Path) -> None:
    source = "def copy(m):\n    return J.validate_json(m.model_dump_json())\n"
    (tmp_path / "copy.py").write_text(source, encoding="utf-8")
    assert readers_of(tmp_path) == frozenset()


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("@fuzz\n@given(d=1)\ndef test_f(d): isolated(read_x)(d)\n", None),
        (
            "pytestmark = [pytest.mark.fuzz]\n@given(d=1)\ndef test_f(d): isolated(read_x)(d)\n",
            None,
        ),
        ("@given(d=1)\ndef test_f(d): isolated(read_x)(d)\n", "test_x.py::test_f is no fuzz test"),
        ("@fuzz\ndef test_f(): isolated(read_x)(1)\n", "test_x.py::test_f is no fuzz test"),
        ("@fuzz\n@given(d=1)\ndef test_f(d): isolated(d)\n", "test_x.py never names read_x"),
        (
            "@fuzz\n@given(d=1)\ndef test_f(d): read_x(d)\n",
            "test_x.py does not watch what a reader writes",
        ),
    ],
    ids=["holds", "module-mark", "no-mark", "no-given", "other-reader", "not-watched"],
)
def test_an_entry_that_is_no_evidence_is_reported(
    tmp_path: Path, text: str, problem: str | None
) -> None:
    (tmp_path / "test_x.py").write_text(text, encoding="utf-8")
    (tmp_path / "fuzz-seeds" / "x").mkdir(parents=True)
    (tmp_path / "fuzz-seeds" / "x" / "seed.txt").write_text("1", encoding="utf-8")
    row = Fuzzed(entry="read_x", tests=("test_x.py::test_f",), seeds="x")
    assert fuzz_problems("r", row, tmp_path) == ([] if problem is None else [f"r: {problem}"])


@pytest.mark.parametrize("place", ["work", "temp", "target"])
def test_a_reader_that_writes_a_file_fails_its_check(tmp_path: Path, place: str) -> None:
    """A stray file in the working, the temporary or the watched folder is named and fails."""
    folders = {
        "work": Path,
        "temp": lambda: Path(tempfile.gettempdir()),
        "target": lambda: tmp_path,
    }

    @isolated
    def check() -> None:
        with unchanged(tmp_path):
            (folders[place]() / "stray.txt").write_text("x", encoding="utf-8")

    with pytest.raises(AssertionError, match=r"the reader changed \[.*stray\.txt"):
        check()


def test_a_reader_that_writes_a_file_and_then_refuses_fails_its_check(tmp_path: Path) -> None:
    """A stray file is named also when the reader ends with a typed error."""

    @isolated
    def check() -> None:
        with contextlib.suppress(ValueError), unchanged(tmp_path):
            (tmp_path / "stray.txt").write_text("x", encoding="utf-8")
            raise ValueError

    with pytest.raises(AssertionError, match=r"the reader changed \['stray\.txt'\]"):
        check()


def test_a_check_may_use_a_temporary_folder_it_removes() -> None:
    @isolated
    def check() -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "input.txt").write_text("x", encoding="utf-8")

    before = tempfile.gettempdir(), Path.cwd()
    check()
    assert (tempfile.gettempdir(), Path.cwd()) == before


def test_an_empty_seed_folder_is_reported(tmp_path: Path) -> None:
    (tmp_path / "test_x.py").write_text(
        "@fuzz\n@given(d=1)\ndef test_f(d): isolated(r)(d)\n", "utf-8"
    )
    row = Fuzzed(entry="r", tests=("test_x.py::test_f",), seeds="gone")
    assert fuzz_problems("r", row, tmp_path) == ["r: no seed under fuzz-seeds/gone"]


_HANG: Final = """\
from spectrafit.project import AnnotationLog


def _hang(self: AnnotationLog) -> None:
    while True:
        pass


AnnotationLog.read = _hang
"""
"""A pytest plugin that plants an endless loop in one reader."""
FUZZ_JUNIT: Final = "reports/junit-fuzz.xml"
"""Where `poe fuzz` writes its results."""
_HUNG_TEST: Final = "tests/test_fuzz_readers.py::test_raw_bytes[annotation_log]"


def _fuzz_command(junit: Path) -> list[str]:
    """Give the command of `poe fuzz` with its default profile, run by this interpreter.

    Args:
        junit (Path): Takes the result file, so that a run of one test never replaces the
            results of a whole `poe fuzz`.

    Returns:
        list[str]: The argument vector; poe itself would start a nested ``uv run``.
    """
    with (REPO / "pyproject.toml").open("rb") as handle:
        task = tomllib.load(handle)["tool"]["poe"]["tasks"]["fuzz"]
    command = str(task["cmd"]).replace("${profile}", str(task["args"][0]["default"]))
    assert command.count(FUZZ_JUNIT) == 1
    command = command.replace(FUZZ_JUNIT, shlex.quote(str(junit)))
    return [sys.executable, "-m", *shlex.split(command)]


@pytest.fixture
def run_fuzz(tmp_path: Path) -> Callable[[str, str], subprocess.CompletedProcess[str]]:
    """Make `poe fuzz` callable on one test, with a pytest plugin and a limit.

    Args:
        tmp_path (Path): Holds the two plugins.

    Returns:
        Callable[[str, str], subprocess.CompletedProcess[str]]: Takes the plugin and the limit per
            test in seconds; gives the finished run, or raises after 120 s.
    """
    (tmp_path / "planted_plugin.py").write_text(_HANG, encoding="utf-8")
    (tmp_path / "empty_plugin.py").write_text("", encoding="utf-8")

    def run(plugin: str, limit_s: str) -> subprocess.CompletedProcess[str]:
        options = f"-p {plugin} -p no:cacheprovider {_HUNG_TEST}"
        environment = {
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "PYTEST_ADDOPTS": options,
            FUZZ_LIMIT_VARIABLE: limit_s,
        }
        for name in ("PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
            environment.pop(name, None)
        return subprocess.run(  # noqa: S603  # the task's own command, this interpreter
            _fuzz_command(tmp_path / "junit-fuzz.xml"),
            cwd=REPO,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

    return run


REPLAY_TEST: Final = "test_seed_replays_in_poe_fuzz"
"""The name of every test of `poe fuzz` that reads one kept seed as it is, one case per file."""


def replayed_seeds() -> frozenset[str]:
    """Return ``folder/file`` of every seed that a test of `poe fuzz` replays, as collected.

    Returns:
        frozenset[str]: The case ids of `REPLAY_TEST` among the tests marked `fuzz`.
    """
    files = [path for path in sorted(TESTS.glob("test_*.py")) if path != Path(__file__)]
    named = [str(path) for path in files if f"def {REPLAY_TEST}(" in path.read_text("utf-8")]
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    found = subprocess.run(  # noqa: S603  # this interpreter and files of this repository
        [*command, "-m", "fuzz", *named], cwd=REPO, capture_output=True, text=True, check=True
    )
    marker = f"::{REPLAY_TEST}["
    lines = (line for line in found.stdout.splitlines() if marker in line)
    return frozenset(line.partition(marker)[2].removesuffix("]") for line in lines)


def unreplayed(root: Path, replayed: frozenset[str]) -> list[str]:
    """Return ``folder/file`` of every seed under `root` that is not in `replayed`."""
    kept = (f"{path.parent.name}/{path.name}" for path in root.glob("*/*"))
    return sorted(set(kept) - replayed)


def test_a_seed_that_no_replay_takes_is_reported(tmp_path: Path) -> None:
    (tmp_path / "x").mkdir()
    for name in ("replayed.json", "forgotten.json"):
        (tmp_path / "x" / name).write_text("{}", encoding="utf-8")
    assert unreplayed(tmp_path, frozenset({"x/replayed.json"})) == ["x/forgotten.json"]
