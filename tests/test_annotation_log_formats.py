"""Every export format carries the annotation log, unchanged.

The formats are found in the code (`tests.export_formats`). Each one found is exported here from an
annotated project and must give the log back byte for byte, or stand in one of three tables with the
reason why it is no export of its own: `PARAMETER_CSV`, the one named exception; `PART_OF`, a step
on the way to a format that carries the log; `NO_EXPORT`, no results of a project for a reader
outside it. A format that is in none of them fails the test.

The files of ``tests/data/annotation_exports`` hold no annotation log: they are the reference for
rows a log must not change. ``results.csv`` and ``map_fit.csv`` have the present column names; the
``*_old_header.csv`` files hold the same cells under older names.
"""

import io
import json
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import ClassVar, Final, Literal, override

import arviz
import h5py
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, TypeAdapter
from tests.batch_fixtures import items, template
from tests.export_formats import SOURCE, step_forms, writers
from tests.longhand_project import MODEL, OPTIONS, Project, make_project
from tests.replay_chain import build_chain
from tests.report_fit import pinned_report
from tests.test_annotation_log_exports import T0, _back, _filled, _freeze, _note
from tests.test_experiment_report import _four
from tests.test_map_fit import _report
from tests.test_mossbauer_report import NOISE, data_of, decomposed, doublet, lorentzians
from tests.test_prep_2d_export import _full
from tests.test_project_collections import LOCK, folder_of, rev
from tests.test_recipe_doors import _fresh_project
from tests.uncertainty_strategies import example_t0

import spectrafit as sf
from spectrafit.assess import to_datatree
from spectrafit.assess.datatree import DATATREE_LAYOUT, LOG_LAYOUT
from spectrafit.errors import LogError
from spectrafit.fitting import batch, map_fit
from spectrafit.fitting.batch import (
    BatchError,
    ParameterRow,
    ResultsTable,
    parameter_rows_digest,
    read_results_csv,
    results_csv,
    run_batch,
)
from spectrafit.fitting.map_fit import (
    MapFitError,
    PixelCoordinate,
    map_fit_csv,
    read_map_fit_csv,
)
from spectrafit.modules.map_export import NOTE_GROUP, map_to_long, map_to_nexus
from spectrafit.modules.mossbauer_sites import (
    DecompositionReport,
    compare_decompositions,
    render_decompositions_markdown,
    render_sites_markdown,
)
from spectrafit.project import AnnotationLog, content_hash
from spectrafit.project.annotation_export import (
    COMMENT_PREFIX,
    MARKDOWN_PREFIX,
    MARKDOWN_SUFFIX,
    log_bytes,
    log_comments,
    with_log_comments,
    with_log_markdown,
    without_log_comments,
)
from spectrafit.project.annotations import Annotation
from spectrafit.project.recipe_views import McpCall, RecipeForm, RecipeGraph, load_recipe_toml
from spectrafit.project.session import ANNOTATIONS_FILE, STATE_FOLDER, ProjectSession
from spectrafit.report.bundle import write_bundle
from spectrafit.report.experiment import experiment_report, render_experiment_markdown
from spectrafit.report.longhand.ir import Flavour, Form
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.verify import FileForm, _is_own_notebook
from spectrafit.schema import canonical_json, parse_json
from spectrafit.steps import Effect, Step, TextView, Unit, registered_steps
from spectrafit.steps.paths import ProjectPath

OLD: Final = Path(__file__).parent / "data" / "annotation_exports"
OLD_ROWS: Final = "sha256:5e5a673c0aba892064213ac0ca2945fcbe12c79fa8620eceeb459330b9bc124e"
"""`parameter_rows_digest` of ``results.csv``."""

NOTE: Final = (
    'Müller, probe "Ångström-7": 1,5 mm\n# annotation: {}\n\r\n, ; --> <!-- ]]> ΔE\t=\u20090,2 eV #'
)
"""A note with line breaks, comment signs, commas, quotes, a comment end and non-ASCII letters."""

HEADING: Final = "# Annotation log of the project, one entry per line, the oldest first."

type Taken = Callable[[Bench], bytes]


class Bench(BaseModel):
    """An annotated project and results to export from it.

    Attributes:
        folder (Path): A folder for files.
        project (Project): The project, with a fit.
        session (ProjectSession): The same project, bound.
        table (ResultsTable): A fitted batch.
        sites (DecompositionReport): Two models of one Mössbauer spectrum.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    folder: Path
    project: Project
    session: ProjectSession
    table: ResultsTable
    sites: DecompositionReport

    @property
    def log(self) -> AnnotationLog:
        """The annotation log of the project.

        Returns:
            AnnotationLog: The log.
        """
        return self.session.annotations


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> Bench:
    """Make the project once; its log has the awkward notes, a withdrawal and `NOTE`.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the folder.

    Returns:
        Bench: The bench.
    """
    folder = tmp_path_factory.mktemp("formats")
    project = make_project(folder)
    (project.root / "uv.lock").write_text(LOCK)
    _filled(project.root / STATE_FOLDER / ANNOTATIONS_FILE).append(_note(NOTE, 90))
    data = data_of(lorentzians((-0.8, 0.1, 0.9, 2.0), 0.02, 0.3), 11, NOISE)
    first = decomposed("nested", data, doublet("a", 0.6, 2.8), doublet("b", 0.5, 0.8))
    second = decomposed("apart", data, doublet("a", -0.35, 0.9), doublet("b", 1.45, 1.1))
    return Bench(
        folder=folder,
        project=project,
        session=sf.open_project(project.root),
        table=run_batch(items(2), template()),
        sites=compare_decompositions((first, second)),
    )


def _commented(text: str) -> bytes:
    return _back(tuple(text.split("\n")))


def _marked_down(text: str) -> bytes:
    """Read the log back from the comments at the end of a Markdown text.

    Args:
        text (str): The text.

    Returns:
        bytes: The log file they came from.
    """
    entries = [line for line in text.split("\n") if line.startswith(MARKDOWN_PREFIX)]
    assert all(line.count("-->") == 1 and line.endswith(MARKDOWN_SUFFIX) for line in entries)
    bodies = [line.removeprefix(MARKDOWN_PREFIX).removesuffix(MARKDOWN_SUFFIX) for line in entries]
    return b"".join(canonical_json(parse_json(body.encode("ascii"))) + b"\n" for body in bodies)


def _joined(lines: Iterable[object]) -> bytes:
    return "".join(f"{line}\n" for line in lines).encode()


def _source() -> tuple[LonghandSource, ...]:
    path = ProjectPath.model_validate("data/fe_k.dat")
    return (LonghandSource(path=path, options=OPTIONS),)


def _of_notebook(text: str) -> bytes:
    return _commented("".join("".join(cell["source"]) + "\n" for cell in json.loads(text)["cells"]))


def _tree(bench: Bench) -> bytes:
    path = bench.folder / "tree.nc"
    to_datatree(example_t0(), annotations=bench.log).to_netcdf(path, engine="h5netcdf")
    with arviz.from_netcdf(path) as opened:  # left open, the next write of this path fails
        return _joined(opened["annotation_log"]["line"].to_numpy().tolist())


def _nexus(bench: Bench) -> bytes:
    with h5py.File(io.BytesIO(map_to_nexus(_full(1), annotations=bench.log)), "r") as file:
        note = file[NOTE_GROUP]
        assert note.attrs["NX_class"] == "NXnote"
        assert note["file_name"].asstr()[()] == ANNOTATIONS_FILE
        return bytes(note["data"][()].tolist())


def _recipe(form: RecipeForm) -> Callable[[Bench], str]:
    return lambda bench: (
        sf.recipe_export(
            target=content_hash(bench.project.prepared), to=form, project=bench.session
        ).text
    )


def _longhand(flavour: Flavour, form: Form) -> Callable[[Bench], str]:
    return lambda bench: (
        sf.export_longhand(
            target=content_hash(bench.project.fit_raw.stored),
            flavour=flavour,
            form=form,
            sources=_source(),
            model=MODEL,
            project=bench.session,
        ).text
    )


def _verification(form: FileForm) -> Callable[[Bench], str]:
    """Close the report of the fit: the written file ran in a fresh process with the log in it.

    Args:
        form (FileForm): The form.

    Returns:
        Callable[[Bench], str]: Gives the text of the written file.
    """

    def close(bench: Bench) -> str:
        target = content_hash(bench.project.fit_raw.stored)
        (written,) = sf.close_report(
            target=target,
            sources=_source(),
            model=MODEL,
            forms=(form,),
            name=f"check-{form}",
            project=bench.session,
        ).files
        return (bench.project.root / written.path).read_text(encoding="ascii")

    return close


def _snapshot(bench: Bench) -> bytes:
    target = content_hash(bench.project.prepared)
    sf.snapshot(name="noted", revisions=(target,), project=bench.session)
    return (folder_of(bench.session, "noted") / ANNOTATIONS_FILE).read_bytes()


def _artefact(bench: Bench) -> bytes:
    base = bench.folder / "chain"
    base.mkdir()
    written = _freeze(build_chain(base), bench.log).annotations
    assert written is not None
    return written.read_bytes()


def _report_folder(bench: Bench) -> bytes:
    """Write the report of a stored fit, in a copy: the fit of the bench is in no run ledger.

    Args:
        bench (Bench): The bench.

    Returns:
        bytes: The log in the report folder.
    """
    root = bench.folder / "reported"
    shutil.copytree(bench.project.root, root)
    session = sf.open_project(root)
    fit = sf.fit(source=content_hash(bench.project.raw), model=MODEL, project=session)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    sf.write_report(project=session)
    return (root / "report" / ANNOTATIONS_FILE).read_bytes()


def _bundle(bench: Bench) -> bytes:
    bundle = write_bundle(pinned_report(), bench.folder / "bundle", annotations=bench.log)
    return (bundle.directory / ANNOTATIONS_FILE).read_bytes()


CASES: Final[Mapping[str, Taken]] = {
    "assess/datatree.py::to_datatree": _tree,
    "close_report notebook": lambda b: _of_notebook(_verification("notebook")(b)),
    "close_report script": lambda b: _commented(_verification("script")(b)),
    "export_longhand api notebook": lambda b: _of_notebook(_longhand("api", "notebook")(b)),
    "export_longhand api script": lambda b: _commented(_longhand("api", "script")(b)),
    "export_longhand standalone notebook": lambda b: _of_notebook(
        _longhand("standalone", "notebook")(b)
    ),
    "export_longhand standalone script": lambda b: _commented(_longhand("standalone", "script")(b)),
    "fitting/batch.py::results_csv": lambda b: _commented(results_csv(b.table, annotations=b.log)),
    "fitting/map_fit.py::map_fit_csv": lambda b: _commented(
        map_fit_csv(_two_pixels(), annotations=b.log)
    ),
    "modules/map_export.py::map_to_long": lambda b: _commented(
        map_to_long(_full(1), annotations=b.log)
    ),
    "modules/map_export.py::map_to_nexus": _nexus,
    "modules/mossbauer_sites.py::render_decompositions_markdown": lambda b: _marked_down(
        render_decompositions_markdown(b.sites, annotations=b.log)
    ),
    "modules/mossbauer_sites.py::render_sites_markdown": lambda b: _marked_down(
        render_sites_markdown(b.sites.models[0].reading, annotations=b.log)
    ),
    "project/replay_artefact.py::export_replay_artefact": _artefact,
    "recipe_export graph": lambda b: _joined(json.loads(_recipe("graph")(b))["annotations"]),
    "recipe_export mcp": lambda b: _joined(json.loads(_recipe("mcp")(b))[-1]["annotations"]),
    "recipe_export python": lambda b: _commented(_recipe("python")(b)),
    "recipe_export toml": lambda b: _commented(_recipe("toml")(b)),
    "report/bundle.py::write_bundle": _bundle,
    "report/experiment.py::render_experiment_markdown": lambda b: _marked_down(
        render_experiment_markdown(experiment_report(_four()), annotations=b.log)
    ),
    "session_export": lambda b: _commented(sf.session_export(project=b.session).text),
    "snapshot": _snapshot,
    "write_report": _report_folder,
}
"""Each format that carries the log, and how the log is read back from an export of the bench."""

PARAMETER_CSV: Final = frozenset(
    {"project/csv_export.py::export_parameters_csv", "report/tables.py::parameters_csv"}
)

_BUNDLE: Final = "report/bundle.py::write_bundle"
PART_OF: Final[Mapping[str, str]] = {
    "project/recipe_views.py::recipe_python": "recipe_export python",
    "project/recipe_views.py::recipe_toml": "recipe_export toml",
    "project/session_export.py::session_script": "session_export",
    "report/bundle.py::bundle_contents": _BUNDLE,
    "report/longhand/emit.py::render": "export_longhand api script",
    "report/longhand/export.py::export_longhand": "export_longhand api script",
    "report/longhand/export.py::write_longhand": "export_longhand api script",
    "report/longhand/layout.py::render_program": "export_longhand api script",
    "report/renderers.py::render_html": _BUNDLE,
    "report/renderers.py::render_json": _BUNDLE,
    "report/renderers.py::render_markdown": _BUNDLE,
    "report/renderers.py::render_notebook": _BUNDLE,
    "report/tables.py::report_xlsx": _BUNDLE,
    "report/tables.py::statistics_csv": _BUNDLE,
    "report/tables.py::xlsx_workbook": _BUNDLE,
    "report/verify.py::verification_files": "close_report script",
    "show/mpl.py::render": _BUNDLE,
}
"""A writer inside the making of a format, by the format that carries the log."""

NO_EXPORT: Final[Mapping[str, str]] = {
    "assess/lenses/residual_spectrum.py::NoUnit.render": "a unit",
    "assess/lenses/residual_spectrum.py::ReciprocalUnit.render": "a unit",
    "commit": "writes the project itself",
    "model/ascii_names.py::name_table_markdown": "a table of the documentation",
    "model/ir/latex.py::render_latex": "a formula",
    "model/ir/text.py::render": "a formula",
    "model/templates/library.py::save_template": "a model without results, for the user folder",
    "modules/examples.py::example_table": "synthetic example data",
    "notebook/views.py::mime_bundle": "the display of one value in a cell",
    "project/annotation_export.py::log_bytes": "the log",
    "project/annotation_export.py::with_log_markdown": "the log",
    "project/gc_roots.py::json_ids": "a scan for ids",
    "project/hashing.py::plan_preimage": "the input of a hash",
    "project/ledger.py::append_locked": "writes the project itself",
    "project/numbers.py::render": "one number",
    "project/proposals.py::ProposeCode.data": "agent code, not a result",
    "project/paths.py::undo_created": "takes back files of a failed step",
    "project/store.py::ObjectStore.envelope": "a stored object as it is",
    "project/store.py::write_new_file": "writes bytes that a format has made",
    "read auto": "an import into the project",
    "read columns": "an import into the project",
    "read hdf5": "an import into the project",
    "read kimopack_hdf5": "an import into the project",
    "read kimopack_sia": "an import into the project",
    "read long": "an import into the project",
    "read skultrafast": "an import into the project",
    "reading/timeresolved.py::blank_corner": "part of a reader",
    "recipe_show": "a view on the screen, without the log",
    "replay": "writes the project itself",
    "report/synthetic_steps.py::record_bytes": "synthetic data kept in the project",
    "save_synthetic": "synthetic data kept in the project",
    "schema/canonical.py::canonical_bytes": "the form of a stored document",
    "schema/canonical.py::canonical_json": "the form of a stored document",
    "schema/export.py::document_json_schema": "a schema, no data",
    "schema/export.py::schema_file_bytes": "a schema, no data",
    "schema/human_files.py::require_toml_name": "a check of a file name",
    "schema/io.py::Envelope.canonical": "the form of a stored document",
    "schema/io.py::checked_toml": "part of a reader",
    "schema/io.py::dump_body": "the form of a stored document",
    "schema/io.py::dump_envelope": "the form of a stored document",
    "schema/strict_json.py::strict_json": "the answer of a command",
    "verify": "reads the project",
}

FOUND: Final = writers() | step_forms(registered_steps())
_EXCUSED: Final = PARAMETER_CSV | PART_OF.keys() | NO_EXPORT.keys()


def _without_log(found: Iterable[str], cases: Mapping[str, Taken], bench: Bench) -> list[str]:
    """Name the formats that do not give the log of the bench back unchanged.

    Args:
        found (Iterable[str]): The formats found in the code.
        cases (Mapping[str, Taken]): How each is exported and read.
        bench (Bench): The bench.

    Returns:
        list[str]: Those with no case and those whose export lacks the log or a part of it.
    """
    wanted = bench.log.path.read_bytes()
    return sorted(
        name
        for name in frozenset(found) - _EXCUSED
        if name not in cases or cases[name](bench) != wanted
    )


@pytest.mark.structural
@pytest.mark.parametrize("name", sorted(FOUND - _EXCUSED))
def test_every_export_format_in_the_code_carries_the_whole_log(name: str, bench: Bench) -> None:
    assert _without_log([name], CASES, bench) == [], f"{name} exports without the annotation log"


@pytest.mark.structural
def test_the_parameter_csv_is_the_one_exception_and_no_table_names_a_format_that_is_gone() -> None:
    assert CASES.keys() | _EXCUSED == FOUND
    assert not CASES.keys() & _EXCUSED
    assert set(PART_OF.values()) <= CASES.keys()
    assert {name.rpartition("::")[2] for name in PARAMETER_CSV} == {
        "export_parameters_csv",
        "parameters_csv",
    }


class _PlantedExport(Step):
    """An export step in a new form; it is not registered.

    Attributes:
        to (Literal['toml', 'yaml']): The form.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "planted_export"
    summary: ClassVar[str] = "Export a planted text."
    output_model: ClassVar[type[BaseModel]] = TextView
    effect: ClassVar[Effect] = "view"

    to: Literal["toml", "yaml"] = "toml"

    @override
    def run(self, fetch: object = None, *, door: object = "library") -> TextView:
        return TextView(text=self.to)


def test_a_planted_format_without_the_log_is_found(tmp_path: Path, bench: Bench) -> None:
    """A new function, a new form of a step and a format that drops an entry are each named."""
    (tmp_path / "fitting").mkdir()
    (tmp_path / "fitting" / "planted.py").write_text(
        "def results_yaml(table: ResultsTable) -> str: ...\n"
        "def results_archive(table: ResultsTable) -> bytes: ...\n"
        "def read_results_yaml(text: str) -> bytes: ...\n"
        "def _yaml(table: ResultsTable) -> str: ...\n"
        "def results_count(table: ResultsTable) -> int: ...\n"
        "def write_results_yaml(table: ResultsTable, path: Path) -> None: ...\n"
        "def results_sheet(table: ResultsTable, stream: BinaryIO) -> None: ...\n"
        "def results_page(table: ResultsTable, file_name: str): ...\n"
        "def save_results(table: ResultsTable, path: Path) -> int: ...\n"
        "async def stream_results(table: ResultsTable, path: Path) -> None: ...\n"
        "def check_results(table: ResultsTable, path: Path) -> None: ...\n"
        "def results_size(table: ResultsTable, path: Path) -> int: ...\n"
        "class Table:\n"
        "    def to_parquet(self, path: Path) -> 'Path': ...\n"
        "    def store(self, path: Path) -> None: ...\n"
    )
    planted = writers(tmp_path)
    assert planted == {
        "fitting/planted.py::results_yaml",
        "fitting/planted.py::results_archive",
        "fitting/planted.py::write_results_yaml",
        "fitting/planted.py::results_sheet",
        "fitting/planted.py::results_page",
        "fitting/planted.py::save_results",
        "fitting/planted.py::stream_results",
        "fitting/planted.py::Table.to_parquet",
        "fitting/planted.py::Table.store",
    }
    assert _without_log(planted, CASES, bench) == sorted(planted)
    forms = step_forms([_PlantedExport])
    assert forms == {"planted_export toml", "planted_export yaml"}
    assert _without_log(forms, CASES, bench) == sorted(forms)
    name = "fitting/batch.py::results_csv"
    short = {name: lambda b: CASES[name](b).partition(b"\n")[2]}
    assert _without_log([name], short, bench) == [name]
    assert SOURCE.name == "spectrafit"


def test_a_note_with_every_awkward_character_reads_back_as_it_was_written(bench: Bench) -> None:
    """`_without_log` compares bytes; here the text of the note itself is read from each kind."""
    note = _note(NOTE, 90)
    carried = (
        CASES["fitting/batch.py::results_csv"](bench),
        CASES["assess/datatree.py::to_datatree"](bench),
        CASES["modules/map_export.py::map_to_nexus"](bench),
        CASES["modules/mossbauer_sites.py::render_sites_markdown"](bench),
        CASES["recipe_export graph"](bench),
    )
    for position, data in enumerate(carried):
        path = bench.folder / f"carried-{position}.jsonl"
        path.write_bytes(data)
        last = AnnotationLog(path=path).read()[-1]
        assert last == bench.log.read()[-1]
        assert json.loads(data.splitlines()[-1])["body"]["text"] == NOTE == note.text


def _two_pixels() -> map_fit.MapFitReport:
    """Build the report that was written to ``map_fit.csv``.

    Returns:
        map_fit.MapFitReport: Two failed pixels.
    """
    place = PixelCoordinate(name="x", unit="mm", values=(0.1, 1 / 3))
    return _report((place,), scale_sigma=(0.0, 0.5))


def test_an_export_without_a_log_is_byte_for_byte_the_old_one(tmp_path: Path) -> None:
    empty = AnnotationLog(path=tmp_path / "annotations.jsonl")
    for log in (None, empty):
        text = map_fit_csv(_two_pixels(), annotations=log)
        assert text.encode() == (OLD / "map_fit.csv").read_bytes()
        assert (
            map_to_long(_full(1), annotations=log).encode() == (OLD / "map_long.csv").read_bytes()
        )
        assert map_to_nexus(_full(1), annotations=log) == (OLD / "map.nxs").read_bytes()
        tree = to_datatree(example_t0(), annotations=log)
        assert tree.attrs["datatree_layout"] == DATATREE_LAYOUT == "1"
        assert set(tree.children) == {"uncertainty", "uncertainty_diagnostics"}


def test_the_files_written_before_stay_readable() -> None:
    rows = read_results_csv((OLD / "results.csv").read_text(encoding="utf-8"))
    assert len(rows) == 7
    assert parameter_rows_digest(rows) == OLD_ROWS
    old_map = (OLD / "map_fit.csv").read_text(encoding="utf-8")
    assert read_map_fit_csv(old_map) == _two_pixels()
    calls = TypeAdapter(tuple[McpCall, ...])
    old_calls = (OLD / "recipe.mcp.json").read_bytes()
    read = calls.validate_json(old_calls)
    assert [call.annotations for call in read] == [()]
    assert calls.dump_json(read, indent=2) == old_calls
    old_graph = (OLD / "recipe.graph.json").read_text(encoding="utf-8")
    assert RecipeGraph.model_validate_json(old_graph).model_dump_json(indent=2) == old_graph


def test_a_recipe_of_a_project_without_a_note_is_byte_for_byte_the_old_one(tmp_path: Path) -> None:
    """The old files are those of one smoothed signal; the old TOML still reads as its recipe."""
    session, ids = _fresh_project(tmp_path, "project")
    target = rev(session, ids["a"], 3)
    names: dict[RecipeForm, str] = {
        "toml": "recipe.toml",
        "python": "recipe.py.txt",
        "mcp": "recipe.mcp.json",
        "graph": "recipe.graph.json",
    }
    for form, name in names.items():
        text = sf.recipe_export(target=target, to=form, project=session).text
        assert text.encode() == (OLD / name).read_bytes()
    old = load_recipe_toml((OLD / "recipe.toml").read_text(encoding="utf-8"), session.fetch)
    _filled(session.annotations.path)
    noted = sf.recipe_export(target=target, project=session).text
    assert load_recipe_toml(noted, session.fetch) == old


def test_a_tree_with_the_log_has_its_own_layout_and_the_same_numbers(bench: Bench) -> None:
    plain = to_datatree(example_t0())
    noted = to_datatree(example_t0(), annotations=bench.log)
    assert (noted.attrs["datatree_layout"], LOG_LAYOUT) == ("2", "2")
    assert set(noted.children) - set(plain.children) == {"annotation_log"}
    for name, node in plain.children.items():
        assert noted[name].to_dataset().identical(node.to_dataset())


def test_the_readers_of_the_tables_skip_the_log(bench: Bench) -> None:
    """The rows and so their digest are the same with and without the log, also with CRLF ends."""
    plain = results_csv(bench.table)
    noted = results_csv(bench.table, annotations=bench.log)
    assert noted.startswith(plain + "\n# ")
    assert read_results_csv(noted) == bench.table.parameter_rows()
    assert parameter_rows_digest(read_results_csv(noted)) == parameter_rows_digest(
        bench.table.parameter_rows()
    )
    assert read_results_csv(noted.replace("\n", "\r\n")) == bench.table.parameter_rows()
    assert read_results_csv(noted.removesuffix("\n")) == bench.table.parameter_rows()
    assert read_map_fit_csv(map_fit_csv(_two_pixels(), annotations=bench.log)) == _two_pixels()


def test_an_entry_longer_than_a_csv_cell_does_not_stop_the_reader(tmp_path: Path) -> None:
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    log.append(_note("x" * 200_000))
    text = map_fit_csv(_two_pixels(), annotations=log)
    assert _commented(text) == log.path.read_bytes()
    assert read_map_fit_csv(text) == _two_pixels()


def test_the_log_does_not_count_towards_the_length_of_a_table(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the cap the table is read with its log; one character less refuses the table alone."""
    text = results_csv(bench.table, annotations=bench.log)
    size = len(results_csv(bench.table))
    monkeypatch.setattr(batch, "MAX_RESULTS_CHARACTERS", size)
    assert read_results_csv(text) == bench.table.parameter_rows()
    monkeypatch.setattr(batch, "MAX_RESULTS_CHARACTERS", size - 1)
    with pytest.raises(BatchError, match=f"has {size} characters"):
        read_results_csv(text)
    mapped = map_fit_csv(_two_pixels(), annotations=bench.log)
    size = len(map_fit_csv(_two_pixels()))
    monkeypatch.setattr(map_fit, "MAX_RESULTS_CHARACTERS", size)
    assert read_map_fit_csv(mapped) == _two_pixels()
    monkeypatch.setattr(map_fit, "MAX_RESULTS_CHARACTERS", size - 1)
    with pytest.raises(MapFitError, match=f"has {size} characters"):
        read_map_fit_csv(mapped)


@pytest.mark.parametrize(
    "tail",
    [
        "\n",
        "\n# a comment of someone else\n",
        f"\n{HEADING}\n",
        f"\n{HEADING}\n# annotation: {{",
        f"{HEADING}\n# annotation: {{}}\n",
    ],
    ids=["empty line", "foreign comment", "no entry", "cut entry", "no empty line"],
)
def test_a_table_with_another_tail_than_a_whole_log_is_refused(tail: str) -> None:
    text = map_fit_csv(_two_pixels())
    with pytest.raises(MapFitError, match="line 4 has"):
        read_map_fit_csv(text + tail)


_CELL: Final = st.one_of(
    st.text(st.characters(exclude_categories=("Cs",), exclude_characters="\0"), min_size=1),
    st.sampled_from(
        [
            NOTE,
            f"\n\n{HEADING}\n# annotation: {{}}\n",
            f"\n\n{HEADING}\n# annotation: {{}}",
        ]
    ),
)


@settings(deadline=None)  # the first example imports the registry
@given(reasons=st.lists(_CELL, min_size=1, max_size=3), notes=st.lists(_CELL, max_size=3))
def test_any_cells_and_any_notes_come_back_from_one_table(
    reasons: list[str], notes: list[str], tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A cell that holds text like the log is never taken for it, with and without a log."""
    base = _report((PixelCoordinate(name="x", unit="mm", values=(0.0,) * len(reasons)),))
    rows = tuple(
        row.model_copy(
            update={
                "parameter": ParameterRow.model_validate(
                    {**row.parameter.model_dump(), "reason": reason}
                )
            }
        )
        for row, reason in zip(base.rows, reasons, strict=True)
    )
    report = base.model_copy(update={"rows": rows})
    log = AnnotationLog(path=tmp_path_factory.mktemp("cells") / "annotations.jsonl")
    for minute, text in enumerate(notes):
        log.append(_note(text, minute))
    plain = map_fit_csv(report)
    noted = map_fit_csv(report, annotations=log)
    assert without_log_comments(noted) == without_log_comments(plain) == plain
    assert read_map_fit_csv(noted) == read_map_fit_csv(plain)
    carried = log_comments(log)
    assert tuple(noted.removeprefix(plain).split("\n")[1:-1]) == carried


@settings(deadline=None)
@given(text=st.text(max_size=40))
def test_any_note_stays_in_one_markdown_comment(
    text: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    log = AnnotationLog(path=tmp_path_factory.mktemp("any") / "annotations.jsonl")
    assert with_log_markdown("| a |\n", log) == with_log_markdown("| a |\n", None) == "| a |\n"
    log.append(Annotation(target="sha256:" + "11" * 32, author="a", created=T0, text=text))
    written = with_log_markdown("| a |\n", log)
    assert written.startswith("| a |\n\n<!-- annotation: {")
    inner = written.removeprefix("| a |\n\n<!--").removesuffix("-->\n")
    assert re.search(r"[<>\n]", inner) is None
    assert _marked_down(written) == log.path.read_bytes()


def test_a_damaged_log_stops_every_new_export(tmp_path: Path, bench: Bench) -> None:
    log = AnnotationLog(path=tmp_path / "annotations.jsonl")
    log.path.write_bytes(bench.log.path.read_bytes()[:-1])
    exports: tuple[Callable[[], object], ...] = (
        lambda: results_csv(bench.table, annotations=log),
        lambda: map_fit_csv(_two_pixels(), annotations=log),
        lambda: map_to_long(_full(1), annotations=log),
        lambda: map_to_nexus(_full(1), annotations=log),
        lambda: to_datatree(example_t0(), annotations=log),
        lambda: render_sites_markdown(bench.sites.models[0].reading, annotations=log),
    )
    for export in exports:
        with pytest.raises(LogError, match="cut short"):
            export()


def test_a_large_log_does_not_stop_the_close(tmp_path: Path) -> None:
    """Both files verify in a fresh process and hold a log above 1 MiB, the notebook cap.

    Such a log is also longer than the operating system lets one argument of a command be.
    """
    project = make_project(tmp_path)
    log = AnnotationLog(path=project.root / STATE_FOLDER / ANNOTATIONS_FILE)
    for minute in range(3):
        log.append(_note(NOTE + "é#" * 100_000, minute))
    files = sf.close_report(
        target=content_hash(project.fit_raw.stored),
        sources=_source(),
        model=MODEL,
        forms=("script", "notebook"),
        project=sf.open_project(project.root),
    ).files
    script, notebook = (project.root / written.path for written in files)
    assert notebook.stat().st_size > 1 << 20
    assert _commented(script.read_text(encoding="ascii")) == log.path.read_bytes()
    assert _of_notebook(notebook.read_text(encoding="ascii")) == log.path.read_bytes()


@pytest.mark.parametrize("indent", [None, 1], ids=["saved again in one line", "as written"])
def test_only_the_log_may_take_a_notebook_over_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indent: int | None
) -> None:
    """The cap counts what is not an entry; plan line and first entry must begin before it."""
    path = tmp_path / "v.ipynb"
    line = 'PLAN = \'{"a": "\\\\u00e9"}\'\n'

    def found(*sources: str, wanted: str = line, padding: int = 0, room: int = 10**6) -> bool:
        cells = [
            {"cell_type": "code", "source": text.splitlines(keepends=True)} for text in sources
        ]
        text = json.dumps({"cells": cells, "nbformat": 4, "nbformat_minor": 4}, indent=indent)
        path.write_text(text + " " * padding)
        monkeypatch.setattr("spectrafit.report.verify._LOG_ROOM", room)
        return _is_own_notebook(path, wanted)

    monkeypatch.setattr("spectrafit.report.verify._NOTEBOOK_CAP", 1000)
    entry = f"{COMMENT_PREFIX}{'x' * 5000}\n"
    assert found(line, entry)
    assert found(line, f"{COMMENT_PREFIX}{{}}\n" * 1000)
    assert not found(line, entry, wanted="PLAN = 'another'\n")
    assert not found(line, entry, padding=1000)
    assert not found(line, f"# another comment {'x' * 5000}\n")
    assert not found("#" * 1000, line, entry)
    assert not found(entry, line)
    assert found(line, entry)
    size = path.stat().st_size - 1000
    assert found(line, entry, room=size)
    assert not found(line, entry, room=size - 1)


def test_a_damaged_log_stops_the_close_before_a_file_is_written(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    log = _filled(project.root / STATE_FOLDER / ANNOTATIONS_FILE)
    log.path.write_bytes(log.path.read_bytes()[:-1])
    with pytest.raises(LogError, match="cut short"):
        sf.close_report(
            target=content_hash(project.fit_raw.stored),
            sources=_source(),
            model=MODEL,
            project=sf.open_project(project.root),
        )
    assert not (project.root / "verification").exists()


def test_an_export_leaves_the_log_and_the_ids_of_the_results_alone(bench: Bench) -> None:
    """The log is only read: an export with it changes neither its bytes nor a content id."""
    before, held = log_bytes(bench.log), content_hash(bench.project.fit_raw.stored)
    plane = _full(1)
    mapped = content_hash(plane)
    map_to_nexus(plane, annotations=bench.log)
    with_log_comments("x\n", bench.log)
    _recipe("mcp")(bench)
    assert log_bytes(bench.log) == before
    assert content_hash(bench.project.fit_raw.stored) == held
    assert content_hash(plane) == mapped
    assert COMMENT_PREFIX.startswith("# ")
