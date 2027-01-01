"""What a user sees without ``--json``, in a figure or in a refusal: the answer, not only ``done``.

Every command runs on a synthetic project and its lines are compared whole, so a line that is
dropped or reworded fails here. No line holds a content id or a ULID (`shows_an_identifier`).
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, cast, get_args

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel
from tests.audit_project import AuditProject, RunSpec
from tests.longhand_project import OPTIONS, Project, make_project, run_file
from tests.report_fit import gaussian_fit, pinned_report
from tests.test_porcelain_no_hashes import shows_an_identifier

from spectrafit.assess.audit import AuditNote, ConsistencyAudit, MethodBreak, NoteKind
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._adapter import (
    _audit_lines,
    _collection_lines,
    _document_lines,
    _number_lines,
    _preparation_lines,
    _revision_lines,
    _state_lines,
    _write_script,
)
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.batch import BatchError, BatchItem, read_results_csv, results_csv, run_batch
from spectrafit.fitting.joint import fit_joint, name_in_spectrum
from spectrafit.fitting.types import JointFitResult, JointInput, JointRequest
from spectrafit.model.components import (
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    RatioTie,
    qualified,
)
from spectrafit.model.mossbauer import VelocityCalibration
from spectrafit.notebook._render import _fit_parameter_rows
from spectrafit.prep.combine import CombineReport
from spectrafit.prep.derivative import DerivativeReport
from spectrafit.prep.mask import MaskReport
from spectrafit.prep.merge import FlaggedRegion, MergeReport
from spectrafit.prep.regrid import RegridReport
from spectrafit.project.collection_steps import Collection, ProjectCollections
from spectrafit.project.dataset_revisions import DatasetRev, DatasetRevisions
from spectrafit.project.document_index import DocumentRecord, DocumentSearch
from spectrafit.project.hashing import content_hash
from spectrafit.project.session import PROJECT_ENV
from spectrafit.project.staleness import RunStates, StateOfRun
from spectrafit.project.tiers import PreparedSignal
from spectrafit.report.build import build_report
from spectrafit.report.bundle import verify_bundle, write_bundle
from spectrafit.report.longhand.export import LonghandText
from spectrafit.show.build import FigureBuildError
from spectrafit.show.builders import (
    _residual_limits,
    _under_a_curve,
    fit_figure,
    stacked_figure,
)
from spectrafit.show.draft import NEUTRAL, Target
from spectrafit.show.palette import MIN_CONTRAST, WHITE, contrast_ratio
from spectrafit.show.spec import Line, Points
from spectrafit.show.style import PlotStyle, plot_target
from spectrafit.show.validate import greyscale_clashes, validate

A: Final = "sha256:" + "a" * 64
B: Final = "sha256:" + "b" * 64
C: Final = "sha256:" + "c" * 64
NAMES: Final = {A: "'y' from a.csv"}
HEADED: Final = json.dumps(
    {
        "axis_unit": "eV",
        "value_unit": "counts",
        "table": {"delimiter": ",", "header_rows": 1},
    }
)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Project:
    """A project with a committed raw and prepared signal and a fit of each.

    Returns:
        Project: The project; the tests that commit use `changed`.
    """
    return make_project(tmp_path_factory.mktemp("shown"))


@pytest.fixture
def changed(tmp_path: Path) -> Project:
    """The same project for one test that writes to it.

    Returns:
        Project: The project.
    """
    return make_project(tmp_path)


def _unchecked(value: object) -> object:
    """Hide the kind of a value from the type checker, to pass one a function refuses.

    Args:
        value (object): The value.

    Returns:
        object: The same value.
    """
    return value


def _sf(capsys: pytest.CaptureFixture[str], root: Path, *args: str) -> list[str]:
    """Run an ``sf`` command that succeeds and return the lines after the first.

    Args:
        capsys (pytest.CaptureFixture[str]): Captures the output.
        root (Path): The project folder.
        *args (str): The command line after ``sf``.

    Returns:
        list[str]: The answer; the first line, which names the command, is left out.
    """
    code = run_cli(app, [*args, "--project", str(root)])
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    assert not shows_an_identifier(captured.out)
    first, *rest = captured.out.splitlines()
    assert first.startswith(f"{args[0]} {args[1]}: ")
    return rest


def _sources() -> str:
    return json.dumps([{"path": "data/fe_k.dat", "options": json.loads(OPTIONS.model_dump_json())}])


def _fit_target(project: Project) -> list[str]:
    model = project.fit_prepared.result.request.model.model_dump_json()
    target = content_hash(project.fit_prepared.stored)
    return ["--target", target, "--sources", _sources(), "--model", model]


def _mask(source: str, low: float, high: float) -> list[str]:
    methods = json.dumps([{"method": "ranges", "ranges": [{"lo": low, "hi": high}]}])
    return ["prepare", "mask", "--source", source, "--methods", methods, "--reason", "glitch"]


@pytest.mark.parametrize("how", ["--dry-run", "--yes"])
def test_a_mask_says_what_it_masked_and_when_its_ranges_miss_the_axis(
    changed: Project, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    source = content_hash(changed.raw)
    assert _sf(capsys, changed.root, *_mask(source, 7110.0, 7111.0), how) == [
        "masked: 5 of 161 points, 0 of them before",
        "  ranges: 5 points flagged",
    ]
    assert _sf(capsys, changed.root, *_mask(source, 9000.0, 9100.0), how) == [
        "masked: 0 of 161 points, 0 of them before",
        "  ranges: 0 points flagged",
        "the ranges flag no point; the axis of the signal goes from 7100 to 7140 eV",
    ]


@pytest.mark.parametrize("how", ["--dry-run", "--yes"])
def test_a_mask_counts_the_ranges_entries_that_miss_the_axis_when_another_hits(
    changed: Project, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    ranges = ((9000.0, 9100.0), (7110.0, 7111.0))
    methods = [{"method": "ranges", "ranges": [{"lo": low, "hi": high}]} for low, high in ranges]
    args = ["prepare", "mask", "--source", content_hash(changed.raw), "--reason", "glitch"]
    assert _sf(capsys, changed.root, *args, "--methods", json.dumps(methods), how) == [
        "masked: 5 of 161 points, 0 of them before",
        "  ranges: 0 points flagged",
        "  ranges: 5 points flagged",
        "1 of 2 ranges entries flag no point; the axis of the signal goes from 7100 to 7140 eV",
    ]


def test_a_despike_shows_the_warning_its_report_holds(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    method = '{"method": "running_median", "window_x": 4.0}'
    source = content_hash(project.raw)
    args = ("prepare", "despike", "--source", source, "--method", method, "--dry-run")
    assert _sf(capsys, project.root, *args) == [
        "flagged: 1 of 161 points by running_median",
        "masked: 1, 0 of them before",
        "warnings",
        (
            "  DESPIKE_OPTION: running_median: a running median cuts a feature narrower than half "
            "its window; it is flagged; Hampel is recommended"
        ),
    ]


def test_the_listings_of_a_project_name_what_they_found(
    changed: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """Runs, documents, revisions and collections, each with its number and its label."""
    root = changed.root
    (root / "data" / "h.csv").write_text("e,y\n1,5\n2,7\n3,6\n4,5\n", encoding="utf-8")
    read = ("read", "read", "--path", "data/h.csv", "--options", HEADED, "--yes")
    assert _sf(capsys, root, *read) == ["next: sf fit fit --source y --model …"]
    assert _sf(capsys, root, "project", "run-states") == ["runs: 1", "  1: current"]
    found = _sf(capsys, root, "project", "find-documents", "--doc-type", '"raw_signal"')
    assert found[0] == "documents: 2"
    assert sorted(line[5:] for line in found[1:]) == [
        "raw_signal",
        "raw_signal, 'y' from data/h.csv",
    ]
    assert _sf(capsys, root, "project", "find-documents", "--operation", '"regrid"') == [
        "documents: 1",
        "  1: prepared_signal by regrid, from a document not listed",
    ]
    raw_id, method = content_hash(changed.raw), '{"method": "gaussian", "sigma_points": 1.5}'
    smooth = ("prepare", "smooth", "--source", raw_id, "--method", method, "--yes")
    assert _sf(capsys, root, *smooth) == [
        "width (FWHM) of the equivalent Gaussian: 3.532 points, 0.8831 eV",
        "smoothed: 1 run of points; shorter than the kernel: 0",
    ]
    assert _sf(capsys, root, "project", "dataset-revisions", "--source", raw_id) == [
        "revisions: 2",
        "  1: read",
        "  2: smooth, from document 1",
    ]
    assert _sf(capsys, root, "project", "dataset-revisions", "--source", "y") == [
        "revisions: 1",
        "  1: read, 'y' from data/h.csv",
    ]
    assert _sf(capsys, root, "project", "list-collections") == ["collections: 0"]
    new = ("project", "new-collection", "--name", "set1", "--members", json.dumps([raw_id]))
    _sf(capsys, root, *new, "--yes")
    assert _sf(capsys, root, "project", "list-collections") == [
        "collections: 1",
        "  set1: 1 document",
    ]


def test_a_peak_search_shows_the_peaks(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ("fit", "seed-peaks", "--source", content_hash(project.raw))
    assert _sf(capsys, project.root, *args) == [
        "peaks: 1 (threshold 0.1685, noise 0.02246); start values, not results",
        "  1: center 7120.042, height 2.029, sigma 2.575",
        "patches for the model: 1",
    ]


def test_a_closed_report_names_the_files_and_hides_the_id_in_a_name(
    changed: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    close = ("report", "close-report", *_fit_target(changed))
    planned = _sf(capsys, changed.root, *close, "--dry-run")
    assert planned[0] == "files it would write"
    named = _sf(capsys, changed.root, *close, "--name", '"fe"', "--yes")
    size = (changed.root / "verification" / "fe.py").stat().st_size
    assert named == ["files written", f"  verification/fe.py ({size} bytes)"]
    assert planned[1].startswith("  verification/verify-….py (")
    assert planned[2:] == ["… is the start of an id; --json gives the whole name"]


def test_an_audit_shows_its_breaks_by_the_place_of_the_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second and third run differ in recipe and solver; the first is no committed fit."""
    audited = AuditProject(tmp_path / "audit")
    one = audited.add(RunSpec(seed=1))
    two = audited.add(RunSpec(seed=2, recipe="r2", solver="lm", beamtime="bt-2"))
    three = audited.raw_fit(3)
    root = audited.session.project.root
    args = ("assess", "audit-consistency", "--runs")
    assert _sf(capsys, root, *args, json.dumps([three, one, two])) == [
        "runs compared: 2 of 3, numbered as in --runs",
        "breaks",
        "  recipe: changes from run 2 to run 3, across beamtime",
        "  solver: changes from run 2 to run 3, across beamtime",
        "notes",
        "  not_committed: run 1: the fitted signal has no stored run of its own, left out",
    ]
    assert _sf(capsys, root, *args, json.dumps([one])) == [
        "runs compared: 1 of 1, numbered as in --runs",
        "breaks: none can be found, fewer than two runs were compared",
    ]


def _audit(count: int, *notes: AuditNote, breaks: tuple[MethodBreak, ...] = ()) -> ConsistencyAudit:
    return ConsistencyAudit(
        scope="project",
        runs=(A, B, C)[:count],
        state_digest="0" * 64,
        breaks=breaks,
        notes=notes,
    )


@pytest.mark.parametrize(
    ("compared", "last"),
    [
        (0, "breaks: none can be found, fewer than two runs were compared"),
        (1, "breaks: none can be found, fewer than two runs were compared"),
        (2, "breaks: none"),
        (3, "breaks: none"),
    ],
)
def test_an_audit_without_a_break_says_whether_it_could_find_one(compared: int, last: str) -> None:
    lines = _audit_lines(_audit(compared), (A, B, C))
    assert lines == [f"runs compared: {compared} of 3, numbered as in --runs", last]


@pytest.mark.parametrize(
    ("note", "line"),
    [
        (
            AuditNote(kind="not_recorded", break_kind="calibration", runs=(A, C)),
            "  not_recorded (calibration): runs 1, 3: no value is recorded",
        ),
        (
            AuditNote(kind="group_key_missing", grouping="sample", runs=(B,)),
            "  group_key_missing (sample): run 2: the metadata has no key",
        ),
        (
            AuditNote(kind="not_a_fit", runs=(C,)),
            "  not_a_fit: run 3: no stored fit result of one signal, left out",
        ),
    ],
)
def test_every_note_of_an_audit_is_a_sentence(note: AuditNote, line: str) -> None:
    assert _audit_lines(_audit(3, note), (A, B, C))[-2:] == ["notes", line]


def test_every_note_kind_has_a_sentence() -> None:
    for kind in NoteKind.__value__.__args__:
        assert _audit_lines(_audit(2, AuditNote(kind=kind, runs=(A,))), (A, B))[-1].count(":") == 2


def test_a_run_named_twice_has_the_place_of_its_first_name() -> None:
    found = MethodBreak(kind="solver", before=A, after=B, position=1)
    lines = _audit_lines(_audit(2, breaks=(found,)), (A, B, A))
    assert lines[1:] == ["breaks", "  solver: changes from run 1 to run 2"]


def test_a_state_says_what_changed() -> None:
    states = RunStates(
        runs=(
            StateOfRun(content_id=B, state="stale", because=(A,), superseded_by=C),
            StateOfRun(content_id=C, state="seed-drifted", because=(B, C)),
            StateOfRun(content_id=A, state="numerics-behind", because=(A, B, C)),
        )
    )
    assert _state_lines(states, NAMES) == [
        "runs: 3",
        "  1: stale, because of 1 document: 'y' from a.csv, superseded",
        "  2: seed-drifted, because of 2 documents",
        (
            "  3: 'y' from a.csv, numerics-behind, because of 3 documents: 'y' from a.csv, "
            "2 without a label"
        ),
    ]


def test_a_listing_says_what_it_could_not_read() -> None:
    search = DocumentSearch(
        documents=(DocumentRecord(content_id=B, doc_type="modelled_result", parents=(A, C)),),
        unreadable=(C,),
        index="current",
    )
    assert _document_lines(search, NAMES) == [
        "documents: 1",
        "  1: modelled_result, from 'y' from a.csv, a document not listed",
        "not readable: 1 stored object; it is unknown whether they match",
    ]
    revision = DatasetRev(content_id=A, parents=(), operation="read", plan_hash=None)
    listing = DatasetRevisions(revisions=(revision,), unread_lines=(3, 7))
    assert _revision_lines(listing, {})[-1] == "not accounted for: operations 3, 7 of the log"
    held = ProjectCollections(
        collections=(Collection(name="s", members=(A, B)),), unread_lines=(4,)
    )
    assert _collection_lines(held, NAMES) == [
        "collections: 1",
        "  s: 2 documents: 'y' from a.csv, 1 without a label",
        "not accounted for: operation 4 of the log",
    ]


class _Unknown(BaseModel):
    """A report of a type the command line does not know."""


@pytest.mark.parametrize(
    ("report", "lines"),
    [
        (
            DerivativeReport(
                stencil_points=3, value_unit="1/eV", n_segments=2, short_runs=((0, 1),)
            ),
            [
                "stencil: 3 points, values in 1/eV",
                "differentiated: 2 runs of points; shorter than the stencil: 1",
            ],
        ),
        (
            MergeReport(
                identical_grids=True,
                n_contrib_min=1,
                n_contrib_max=3,
                birge_global=2.5,
                flagged_regions=(FlaggedRegion(x_lo=7110.5, x_hi=7112.0),),
                warnings=("N_CONTRIB_VARIES", "BIRGE_HIGH"),
            ),
            [
                "scans per point: 1 to 3",
                "Birge ratio: 2.5",
                "regions with a high Birge ratio",
                "  7110.5 to 7112",
                "warnings",
                "  N_CONTRIB_VARIES",
                "  BIRGE_HIGH",
            ],
        ),
        (
            MergeReport(identical_grids=True, n_contrib_min=2, n_contrib_max=2),
            ["scans per point: 2 to 2", "Birge ratio: not available"],
        ),
        (
            CombineReport(overlap_lo=1.0, overlap_hi=2.5, n_masked=4, n_below_floor=3),
            ["overlap: 1 to 2.5 eV", "masked: 4, 3 of them only below the ratio floor"],
        ),
        (
            RegridReport(n_in=100, n_out=34, n_short_blocks=1, n_masked_out=2),
            ["points: 100 in, 34 out, 2 masked", "blocks with fewer points than the factor: 1"],
        ),
        (_Unknown(), []),
    ],
)
def test_each_report_of_a_prepare_step_has_its_counts(
    project: Project, report: BaseModel, lines: list[str]
) -> None:
    assert _preparation_lines(report, project.prepared) == lines


def test_a_calibration_shows_its_warning(project: Project) -> None:
    calibration = VelocityCalibration(
        reference=A,
        gain=1.0,
        offset=0.0,
        gain_sigma=None,
        offset_sigma=None,
        correlation=0.0,
        resolved_lines=4,
    )
    (warning,) = calibration.warnings
    assert _preparation_lines(calibration, project.prepared) == [
        "resolved lines of the standard: 4",
        "warnings",
        f"  too_few_calibration_lines: {warning.message}",
    ]


@given(
    counts=st.lists(
        st.tuples(st.sampled_from(["ranges", "polygon", "value_range"]), st.integers(0, 9)),
        min_size=1,
        max_size=5,
    )
)
def test_only_ranges_that_flag_nothing_name_the_axis(counts: list[tuple[str, int]]) -> None:
    signal = PreparedSignal(
        parents=(A,),
        axis=np.array([1.0, 2.0]),
        values=np.array([1.0, 1.0]),
        axis_unit="eV",
        value_unit="1",
        operation={"name": "mask", "digest": B},
    )
    report = MaskReport(n_total=20, n_masked=0, n_already_masked=0, by_method=tuple(counts))
    flagged = [count for name, count in counts if name == "ranges"]
    empty = flagged.count(0)
    axis = "the axis of the signal goes from 1 to 2 eV"
    expected: list[str] = []
    if empty and empty == len(flagged):
        expected = [f"the ranges flag no point; {axis}"]
    elif empty:
        expected = [f"{empty} of {len(flagged)} ranges entries flag no point; {axis}"]
    assert _preparation_lines(report, signal)[1 + len(counts) :] == expected


def test_a_read_without_a_header_line_names_the_signal_by_its_file(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = OPTIONS.model_dump_json()
    args = ("read", "read", "--path", "data/fe_k.dat", "--options", plain, "--yes")
    assert _sf(capsys, project.root, *args) == ["next: sf fit fit --source fe_k.dat --model …"]


def test_a_commit_of_a_prepared_signal_says_nothing_about_signals_without_a_label(
    changed: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    target = content_hash(changed.prepared)
    args = ["project", "commit", "--target", target, "--yes", "--project", str(changed.root)]
    code = run_cli(app, args)
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    assert captured.out == (
        "project commit: committed (CommitOutcome) as operation 1; add --json for the output\n"
    )


@pytest.mark.parametrize(
    ("text", "hint"),
    [("set1", True), ("", True), ("[1,", False), ('{"a"', False), ('"set1', False)],
)
def test_a_plain_text_where_json_is_due_is_shown_with_quotes(
    capsys: pytest.CaptureFixture[str], text: str, *, hint: bool
) -> None:
    assert (
        run_cli(app, ["project", "snapshot", "--name", "s1", "--collection", text]) == codes.USAGE
    )
    err = capsys.readouterr().err
    assert "--collection is not JSON: " in err
    assert ("a plain text is written with its quotes, such as '\"set1\"'" in err) is hint


def test_an_exported_script_goes_to_standard_output_and_runs_where_the_note_says(
    changed: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    export = ["report", "export-longhand", *_fit_target(changed), "--project", str(changed.root)]
    assert run_cli(app, [*export, "--json"]) == codes.OK
    expected = LonghandText.model_validate_json(capsys.readouterr().out)
    assert run_cli(app, export) == codes.OK
    captured = capsys.readouterr()
    assert captured.out == expected.text
    assert captured.err == "save it as longhand.py in a folder directly below the project root\n"
    below, at_root = changed.root / "scripts" / "longhand.py", changed.root / "longhand.py"
    below.parent.mkdir()
    for path in (below, at_root):
        path.write_text(captured.out, encoding="utf-8")
    done = run_file(below)
    assert done.returncode == 0, done.stderr
    assert "reproduced: the ResultDigest is " in done.stdout
    lost = run_file(at_root)
    assert lost.returncode != 0
    assert "fe_k.dat is missing" in lost.stderr


@pytest.mark.parametrize(
    ("file_name", "err"),
    [
        ("fe.py", "save it as fe.py in a folder directly below the project root\n"),
        ("fe.ipynb", "save it as fe.ipynb in a folder directly below the project root\n"),
        (
            "longhand-0123456789ab.ipynb",
            (
                "the notebook looks for its own file name: export it with --name '\"<stem>\"'\n"
                "save it as <stem>.ipynb in a folder directly below the project root\n"
            ),
        ),
    ],
)
def test_the_note_of_an_export_never_shows_an_id(
    capsys: pytest.CaptureFixture[str], file_name: str, err: str
) -> None:
    _write_script(LonghandText(text="x = 1\n", sha256=A, file_name=file_name, outside=()))
    assert capsys.readouterr() == ("x = 1\n", err)


def test_an_export_of_a_fit_without_its_model_names_the_options_to_give(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    target = content_hash(project.fit_prepared.stored)
    args = ["--target", target, "--sources", _sources(), "--project", str(project.root)]
    assert run_cli(app, ["report", "export-longhand", *args]) == codes.DATA
    assert capsys.readouterr().err == (
        "the target is a fit result, and `model` is missing. Next step: give as `model` the model "
        "you fitted with (--model @model.json on the command line), and its `settings` if they "
        "were not the default.\n"
    )


KA1: Final = GaussianPeak(
    id="ka1",
    amplitude=ParameterSpec(value=9.0),
    center=ParameterSpec(value=20.0),
    sigma=ParameterSpec(value=1.0, min=0.01),
)
KA2: Final = GaussianPeak(
    id="ka2",
    amplitude=ParameterSpec(value=5.0, vary=False),
    center=ParameterSpec(value=26.0, vary=False),
    sigma=ParameterSpec(value=1.0, vary=False),
)
GROUND: Final = ConstantBackground(id="bg", c=ParameterSpec(value=0.0, vary=False))
HEIGHT, CENTER, WIDTH = (qualified(KA1, name) for name in ("amplitude", "center", "sigma"))
TIED_HEIGHT, TIED_CENTER, TIED_WIDTH = (
    qualified(KA2, name) for name in ("amplitude", "center", "sigma")
)
HELD: Final = qualified(GROUND, "c")


def _ref(peak: GaussianPeak, parameter: str) -> ParamRef:
    return ParamRef(kind=peak.kind, id=peak.id, param=parameter)


def _tied_model() -> FitModel:
    """Two lines, the second tied to the first in centre, width and area, on a fixed constant.

    Returns:
        FitModel: The model.
    """
    return FitModel(
        components=(KA1, KA2, GROUND),
        ties=(
            OffsetTie(target=_ref(KA2, "center"), source=_ref(KA1, "center"), delta=6.0),
            RatioTie(target=_ref(KA2, "sigma"), source=_ref(KA1, "sigma"), factor=1.0),
            AreaRatioTie(target_component=KA2.id, source_component=KA1.id, factor=0.5),
        ),
    )


def _doublet(seed: int, *, sigma: bool = True) -> FitData:
    x = np.linspace(0.0, 40.0, 161)
    y = sum(h * np.exp(-0.5 * ((x - c) / 1.1) ** 2) for h, c in ((10.0, 20.2), (5.0, 26.2)))
    y = y + np.random.default_rng(seed).normal(0.0, 0.1, x.size)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.1,) * x.size if sigma else None,
        axis_unit="eV",
        value_unit="1",
    )


def _tied_fit(*, sigma: bool) -> FitResult:
    return fit_spectrum(FitRequest(model=_tied_model(), data=_doublet(3, sigma=sigma)))


def _before_dependency(text: str) -> str:
    """Return the text of a parameter of a fit up to its dependency, which must be there."""
    shown, column, _ = text.partition("; dependency: ")
    assert column, text
    return shown


def _cli_rows(fit: FitResult) -> dict[str, str]:
    lines = _number_lines(fit)
    rows = lines[lines.index("parameters") + 1 : lines.index("derived")]
    named = (line.strip().split(": ", 1) for line in rows)
    return {name: _before_dependency(text) for name, text in named}


def _report_rows(fit: FitResult) -> dict[str, str]:
    return {row.name: row.text for row in build_report(fit, title="t").parameters}


def _notebook_rows(fit: FitResult) -> dict[str, str]:
    names = {p.name for p in fit.outcome.parameters}
    rows = [row for row in _fit_parameter_rows(fit) if row.label in names]
    return {row.label: _before_dependency(row.text) for row in rows}


@pytest.mark.parametrize("rows", [_cli_rows, _report_rows, _notebook_rows])
def test_a_tied_parameter_says_what_it_follows_and_a_fixed_one_stays_fixed(
    rows: Callable[[FitResult], dict[str, str]],
) -> None:
    fit = _tied_fit(sigma=True)
    shown = rows(fit)
    assert shown[TIED_CENTER].endswith(f" eV (σ not available: tied to {CENTER})")
    assert shown[TIED_WIDTH].endswith(f" eV (σ not available: tied to {WIDTH})")
    reads = f"{HEIGHT}, {WIDTH}, {TIED_WIDTH}"
    assert shown[TIED_HEIGHT].endswith(f" (σ not available: tied to {reads})")
    assert shown[HELD] == "0 (σ not available: fixed)"
    assert fit.sigmas.of(TIED_CENTER).sigma_withheld == "tied"
    assert fit.sigmas.of(HELD).sigma_withheld == "fixed"


def test_the_robust_error_of_a_tied_parameter_says_the_same() -> None:
    fit = _tied_fit(sigma=False)
    note = f"σ not available: tied to {CENTER}"
    row = next(r for r in build_report(fit, title="t").parameters if r.name == TIED_CENTER)
    assert row.robust_text == note
    assert _notebook_rows(fit)[TIED_CENTER].endswith(f" ({note}); robust (HC0): {note}")
    assert f" ({note}); robust (HC0): {note}" in "\n".join(_number_lines(fit))


def _joint(count: int, shared: tuple[str, ...] = ()) -> JointFitResult:
    spectra = tuple(
        JointInput(signal=f"sha256:{digit * 64}", data=_doublet(seed))
        for seed, digit in enumerate("abcdef0"[:count])
    )
    return fit_joint(JointRequest(model=_tied_model(), spectra=spectra, shared=shared))


@pytest.mark.parametrize(
    ("shared", "source"), [((), name_in_spectrum(KA1, "center", 1)), ((CENTER,), CENTER)]
)
def test_a_tie_in_a_joint_fit_names_the_parameter_of_its_spectrum(
    shared: tuple[str, ...], source: str
) -> None:
    lines = _number_lines(_joint(2, shared))
    line = next(
        line for line in lines if line.startswith(f"  {name_in_spectrum(KA2, 'center', 1)}: ")
    )
    assert line.endswith(
        f" (σ not available: tied to {source}); dependency: not available (tied to {source})"
    )


@pytest.mark.parametrize("style", ["scientific", "scientific-spectrafit", "spectrafit"])
def test_the_curves_of_a_joint_fit_stand_out_from_their_points(style: PlotStyle) -> None:
    """Seven spectra use every colour; three have a cue of their own and pass in grey."""
    for count in (3, 7):
        spec = stacked_figure(_joint(count), target=plot_target(style))
        layers = spec.panels[0].layers
        points = [layer for layer in layers if isinstance(layer, Points)]
        lines = [layer for layer in layers if isinstance(layer, Line)]
        assert (len(points), len(lines)) == (count, count)
        assert layers.index(lines[0]) > layers.index(points[-1])
        for line, cloud in zip(lines, points, strict=True):
            assert contrast_ratio(line.color, cloud.color) >= MIN_CONTRAST
            assert line.offset == cloud.offset
        assert validate(spec).ok
        if count == 3:
            assert greyscale_clashes(spec) == ()


@given(st.integers(0, 0xFFFFFF))
def test_points_below_a_curve_always_contrast_with_it(number: int) -> None:
    """Any colour, dark ones above all; a colour that is seen already is left alone."""
    colour = f"#{number:06x}"
    lighter = _under_a_curve(colour)
    assert contrast_ratio(lighter, "#000000") >= MIN_CONTRAST
    if contrast_ratio(colour, "#000000") >= MIN_CONTRAST:
        assert lighter == colour


@pytest.mark.parametrize("target", [NEUTRAL, *map(plot_target, get_args(PlotStyle.__value__))])
def test_the_lightened_colours_of_every_palette_stay_visible_on_white(target: Target) -> None:
    for colour in target.palette:
        assert contrast_ratio(_under_a_curve(colour), WHITE) >= MIN_CONTRAST


def test_a_joint_fit_or_a_table_is_no_single_fit() -> None:
    with pytest.raises(FigureBuildError, match=r"not a JointFitResult.*stacked_figure"):
        fit_figure(cast("FitResult", _unchecked(_joint(2))))
    table = run_batch((BatchItem(label="a", data=_doublet(1)),), _tied_model())
    with pytest.raises(FigureBuildError, match=r"not a ResultsTable.*one row of a batch table"):
        fit_figure(cast("FitResult", _unchecked(table)))


def test_the_residual_panels_leave_room_for_their_largest_markers() -> None:
    fit = gaussian_fit()
    for spec in (fit_figure(fit), stacked_figure(_joint(2))):
        bottom = spec.panels[1]
        values = [v for layer in bottom.layers if isinstance(layer, Points) for v in layer.y]
        span = max(values) - min(values)
        assert bottom.y.lo == pytest.approx(min(values) - 0.1 * span, rel=1e-12)
        assert bottom.y.hi == pytest.approx(max(values) + 0.1 * span, rel=1e-12)


@pytest.mark.parametrize(
    ("residuals", "limits"),
    [
        ([[0.0, 0.0]], None),
        ([[1.0, 2.0]], (-0.2, 2.2)),
        ([[-2.0], [-1.0]], (-2.2, 0.2)),
        ([[-1.0, 0.5], [3.0, 0.0]], (-1.4, 3.4)),
        ([[1.7e308, -1.7e308]], None),
        ([[float("inf")]], None),
        ([[float("nan")]], None),
    ],
)
def test_the_limits_of_a_residual_panel(
    residuals: Sequence[Sequence[float]], limits: tuple[float, float] | None
) -> None:
    found = _residual_limits([np.array(values) for values in residuals])
    assert found == (None if limits is None else pytest.approx(limits))


def test_a_bundle_takes_its_folder_as_text(tmp_path: Path) -> None:
    folder = tmp_path / "new" / "bundle"
    bundle = write_bundle(pinned_report(), str(folder))
    assert bundle.directory == folder
    assert verify_bundle(folder) == ()


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_batch_names_the_argument_of_the_wrong_kind(*, dry_run: bool) -> None:
    model, item = _tied_model(), BatchItem(label="a", data=_doublet(1))
    cases = (
        ((item,), None, "the template is a NoneType, not a FitModel"),
        (["a.csv"], model, "item 0 is a str, not a BatchItem"),
        ([item, 3], model, "item 1 is a int, not a BatchItem"),
        (None, model, "the items are a NoneType, not a sequence of BatchItem"),
        ([], model, "there are no items to fit"),
    )
    for items, template, problem in cases:
        with pytest.raises(BatchError, match=problem) as caught:
            run_batch(
                cast("tuple[BatchItem, ...]", items), cast("FitModel", template), dry_run=dry_run
            )
        assert "Next step: " in str(caught.value)


def test_a_batch_still_takes_a_generator() -> None:
    items = (BatchItem(label=label, data=_doublet(1)) for label in ("a", "b"))
    plan = run_batch(cast("tuple[BatchItem, ...]", _unchecked(items)), _tied_model(), dry_run=True)
    assert [row.label for row in plan.rows] == ["a", "b"]


def test_a_table_is_read_from_text_and_a_path_says_how(tmp_path: Path) -> None:
    with pytest.raises(BatchError, match=r"not a PosixPath.*read_text\(encoding=\"utf-8\"\)"):
        read_results_csv(cast("str", _unchecked(tmp_path / "t.csv")))


@pytest.mark.parametrize(
    "damage",
    [
        lambda text: "\ufeff" + text,
        lambda text: text.replace(",", ";"),
        lambda text: text.replace("true", "TRUE"),
    ],
)
def test_a_table_a_spreadsheet_saved_again_is_refused_with_that_cause(
    damage: Callable[[str], str],
) -> None:
    text = results_csv(run_batch((BatchItem(label="a", data=_doublet(1)),), _tied_model()))
    assert read_results_csv(text)
    with pytest.raises(BatchError, match="a file that a spreadsheet program saved again may not"):
        read_results_csv(damage(text))
