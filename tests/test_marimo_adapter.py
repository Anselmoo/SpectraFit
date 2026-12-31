"""A chain of steps is a reactive marimo notebook through a thin adapter.

The fixture `tests/marimo_chain.py` is a notebook of 20 step cells (read, prepare, model, fit,
compare, export). `tests/marimo_runner.py` runs it headless in marimo's own kernel and edits
cells; which cells must run after an edit is the table `DOWNSTREAM`, written by hand from the
notebook, not derived from marimo or from our code.
"""

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from types import FunctionType
from typing import Final, override

import marimo as mo
import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from tests.marimo_runner import Edit, Edits, Run, Runs

import spectrafit
from spectrafit.assess.audit import ConsistencyAudit
from spectrafit.assess.audit_step import AuditConsistency
from spectrafit.cli import app, run_cli
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.start_check import check_starts
from spectrafit.fitting.types import FitResult, TrfSettings
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.notebook import marimo as adapter
from spectrafit.notebook import mime_bundle
from spectrafit.prep.base import ReportedPreview
from spectrafit.prep.combine import Combine, CombineReport
from spectrafit.prep.despike import Despike, DespikeReport, Hampel
from spectrafit.prep.mask import Mask, MaskReport, Ranges, XRange
from spectrafit.prep.merge import Merge, MergeReport
from spectrafit.prep.regrid import BinFactor, Regrid, RegridReport
from spectrafit.prep.smooth import MovingAverage, Smooth, SmoothReport
from spectrafit.project.commit_step import CommitCandidate, ProjectCommit
from spectrafit.project.hashing import NUMERICS_EPOCH
from spectrafit.project.operations import ReadSignals, run_view_step
from spectrafit.project.recipe_views import load_recipe_toml
from spectrafit.project.session import (
    PROJECT_ENV,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.reading.read_step import Read
from spectrafit.steps import Step, TextView
from spectrafit.steps.paths import PathPolicy, ProjectPath

REPO: Final = Path(__file__).resolve().parents[1]
CHAIN: Final = REPO / "tests" / "marimo_chain.py"
PACKAGE: Final = Path(spectrafit.__file__).resolve().parent
ADAPTER: Final = PACKAGE / "notebook" / "marimo.py"
ADAPTER_MODULE: Final = "spectrafit.notebook.marimo"

DOWNSTREAM: Final[dict[str, str]] = {
    "scan_a": "clean_a drift merged cut smoothed binned fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "scan_b": "clean_b drift merged cut smoothed binned fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "clean_a": "drift merged cut smoothed binned fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "clean_b": "drift merged cut smoothed binned fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "drift": "",
    "merged": "cut smoothed binned fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "cut": "smoothed binned fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "smoothed": "",
    "binned": "fit_binned recipe_binned",
    "one_peak": "two_peaks fit_one fit_two fit_binned "
    "kept_one kept_two compared recipe_one recipe_two recipe_binned",
    "two_peaks": "fit_two fit_binned kept_two compared recipe_two recipe_binned",
    "fit_one": "kept_one compared recipe_one",
    "fit_two": "kept_two compared recipe_two",
    "fit_binned": "recipe_binned",
    "kept_one": "compared",
    "kept_two": "compared",
    "compared": "",
    "recipe_one": "",
    "recipe_two": "",
    "recipe_binned": "",
}
"""Each step cell of the notebook and every cell below it, read off the notebook by hand."""

KINDS: Final[dict[str, str]] = {
    "scan_a": "read",
    "scan_b": "read",
    "clean_a": "despike",
    "clean_b": "despike",
    "drift": "combine",
    "merged": "merge",
    "cut": "mask",
    "smoothed": "smooth",
    "binned": "regrid",
    "one_peak": "apply_patch",
    "two_peaks": "apply_patch",
    "fit_one": "fit",
    "fit_two": "fit",
    "fit_binned": "fit",
    "kept_one": "commit",
    "kept_two": "commit",
    "compared": "audit_consistency",
    "recipe_one": "recipe_export",
    "recipe_two": "recipe_export",
    "recipe_binned": "recipe_export",
}
"""The one step each cell runs."""

EDITS: Final = (
    Edit(cell="scan_a", old="scan_a.csv", new="scan_c.csv"),
    Edit(cell="scan_b", old="scan_b.csv", new="scan_d.csv"),
    Edit(cell="clean_a", old="k=5.0", new="k=6.0"),
    Edit(cell="clean_b", old="k=5.0", new="k=6.0"),
    Edit(cell="drift", old="ratio_floor=0.1", new="ratio_floor=0.1, scale=2.0"),
    Edit(cell="merged", old='weighting="equal"', new='weighting="equal", birge_warn=3.0'),
    Edit(cell="cut", old="lo=7118.0", new="lo=7117.5"),
    Edit(cell="smoothed", old="window=5", new="window=7"),
    Edit(cell="binned", old="factor=(2,)", new="factor=(3,)"),
    Edit(cell="one_peak", old="value=4.0", new="value=4.5"),
    Edit(cell="two_peaks", old="value=2.0", new="value=2.2"),
    Edit(cell="fit_one", old="iteration_limit=200", new="iteration_limit=150"),
    Edit(cell="fit_two", old="iteration_limit=200", new="iteration_limit=150"),
    Edit(cell="fit_binned", old="iteration_limit=200", new="iteration_limit=150"),
    Edit(cell="kept_one", old="show(kept_one)", new="show(kept_one.model_copy())"),
    Edit(cell="kept_two", old="show(kept_two)", new="show(kept_two.model_copy())"),
    Edit(
        cell="compared",
        old="(kept_one.target, kept_two.target)",
        new="(kept_two.target, kept_one.target)",
    ),
    Edit(cell="recipe_one", old="project=project", new='to="python", project=project'),
    Edit(cell="recipe_two", old="project=project", new='to="mcp", project=project'),
    Edit(cell="recipe_binned", old="project=project", new='to="graph", project=project'),
)
"""One change of each of the 20 step cells."""


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def _scan(seed: int) -> str:
    """Write one scan: two Gaussians on a line with seeded noise.

    Args:
        seed (int): The seed of the noise.

    Returns:
        str: The CSV text.
    """
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2)
    y = y + 2.5 * np.exp(-0.5 * (x - 7114.0) ** 2) + 0.01 * (x - 7100.0)
    y = y + np.random.default_rng(seed).normal(0.0, 0.05, x.size)
    rows = "".join(f"{a:.3f},{b:.6f}\n" for a, b in zip(x, y, strict=True))
    return f"energy,intensity\n{rows}"


def _project(folder: Path) -> Path:
    """Make a project with the four scans and the notebook.

    Args:
        folder (Path): The folder to make.

    Returns:
        Path: The same folder.
    """
    folder.mkdir()
    for seed, name in enumerate("abcd"):
        (folder / f"scan_{name}.csv").write_text(_scan(seed), encoding="utf-8")
    (folder / "chain.py").write_bytes(CHAIN.read_bytes())
    init_project(folder)
    return folder


def _python(args: tuple[str, ...], cwd: Path, stdin: str = "") -> str:
    """Run this interpreter in another folder, with the repository on the import path.

    Args:
        args (tuple[str, ...]): The arguments.
        cwd (Path): The current folder of the process.
        stdin (str): What it reads.

    Returns:
        str: What it wrote to stdout.
    """
    env = {key: value for key, value in os.environ.items() if key != PROJECT_ENV}
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, *args],
        cwd=cwd,
        env={**env, "PYTHONPATH": str(REPO)},
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def _session(
    folder: Path,
    edits: tuple[Edit, ...] = (),
    *,
    lazy: bool = False,
    notebook: str = "chain.py",
) -> Runs:
    """Run the notebook of a project in marimo's kernel, then make the edits.

    Args:
        folder (Path): The project.
        edits (tuple[Edit, ...]): The edits.
        lazy (bool): Mark the cells below an edit instead of running them.
        notebook (str): The file of the notebook.

    Returns:
        Runs: What ran.
    """
    args = ("-m", "tests.marimo_runner", str(folder / notebook))
    asked = Edits(edits=edits, lazy=lazy).model_dump_json()
    return Runs.model_validate_json(_python(args, REPO, asked))


UNUSED_BRANCH: Final = Edit(cell="smoothed", old="window=5", new="window=9")
"""An edit of a branch no recipe takes in; no cell reads its output."""


class _KernelRun(BaseModel):
    """One session of the notebook: its first run, then `UNUSED_BRANCH`.

    Attributes:
        folder (Path): Its project.
        first (Run): What the unedited notebook ran.
        edited (Run): What the edit ran: one smoothing, the last operation the project logs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    folder: Path
    first: Run
    edited: Run


@pytest.fixture(scope="module")
def kernel_run(tmp_path_factory: pytest.TempPathFactory) -> _KernelRun:
    """Run the notebook once for the tests that only read what it made.

    Those tests share one ``xdist_group``: under ``--dist loadgroup`` one worker runs them all, so
    the notebook runs once and not once per worker.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Source of the module's temporary folder.

    Returns:
        _KernelRun: The project and the runs.
    """
    folder = _project(tmp_path_factory.mktemp("kernel") / "project")
    runs = _session(folder, (UNUSED_BRANCH,))
    (edited,) = runs.edits
    return _KernelRun(folder=folder, first=runs.first, edited=edited)


def _outside(values: dict[str, str], ran: set[str]) -> dict[str, str]:
    return {name: value for name, value in values.items() if name not in ran}


def _require_exact(edit: Edit, before: Run, after: Run) -> None:
    """Require that an edit ran its own cell and the cells below it once each, and no other.

    Args:
        edit (Edit): The edit.
        before (Run): The run before it.
        after (Run): Its run.
    """
    expected = {edit.cell, *DOWNSTREAM[edit.cell].split()}
    assert after.failed == (), edit
    assert sorted(after.cells) == sorted(expected), edit
    assert Counter(after.kinds) == Counter(KINDS[cell] for cell in expected), edit
    assert _outside(after.values, expected) == _outside(before.values, expected), edit


def _require_every_edit(edits: tuple[Edit, ...], runs: Runs) -> None:
    """Require one exact run per edit; a session that answers fewer edits or more is refused.

    Args:
        edits (tuple[Edit, ...]): The edits asked for.
        runs (Runs): The session.
    """
    assert len(runs.edits) == len(edits)
    for edit, (before, after) in zip(edits, pairwise((runs.first, *runs.edits)), strict=True):
        _require_exact(edit, before, after)


def test_one_change_reruns_exactly_the_downstream_cells(tmp_path: Path) -> None:
    """Each of the 20 cells changed in turn: it and its hand-listed descendants run, once each.

    marimo's report of the cells is checked against the steps `spectrafit` really ran, and a
    cell outside the set keeps its output byte for byte.
    """
    assert len(DOWNSTREAM) == len(KINDS) == len(EDITS) == 20
    assert {edit.cell for edit in EDITS} == set(DOWNSTREAM)
    runs = _session(_project(tmp_path / "project"), EDITS)
    assert runs.first.failed == ()
    assert sorted(runs.first.cells) == sorted((*DOWNSTREAM, "setup", "project"))
    assert Counter(runs.first.kinds) == Counter(KINDS.values())
    _require_every_edit(EDITS, runs)
    changed_scan = runs.edits[0]
    below = ("clean_a", "merged", "cut", "fit_one", "fit_two", "fit_binned", "recipe_one")
    assert all(changed_scan.values[cell] != runs.first.values[cell] for cell in below)


def test_an_edit_without_its_run_fails_the_check() -> None:
    """Planted defect: a session that answers only the first of two edits."""
    ran = Run(
        cells=("drift",), kinds=("combine",), failed=(), values={"drift": ""}, html={}, stale=()
    )
    edits = tuple(Edit(cell="drift", old=old, new="") for old in ("a", "b"))
    _require_every_edit(edits, Runs(first=ran, edits=(ran, ran)))
    with pytest.raises(AssertionError):
        _require_every_edit(edits, Runs(first=ran, edits=(ran,)))


def test_a_lazy_notebook_marks_exactly_the_cells_below_an_edit_as_stale(tmp_path: Path) -> None:
    """With ``on_cell_change = "lazy"`` marimo runs the edited cell alone and holds the rest stale.

    A view cannot mark itself: its cell did not run. The stale mark is marimo's, which
    its editor shows on the output of each cell the kernel holds as stale; a run clears it.
    """
    edits = (
        next(edit for edit in EDITS if edit.cell == "cut"),
        next(edit for edit in EDITS if edit.cell == "smoothed"),
    )
    runs = _session(_project(tmp_path / "project"), edits, lazy=True)
    below = set(DOWNSTREAM["cut"].split())
    assert runs.first.failed == ()
    assert runs.first.stale == ()
    assert runs.edits[0].cells == ("cut",)
    assert runs.edits[0].kinds == ("mask",)
    assert set(runs.edits[0].stale) == below
    assert runs.edits[1].cells == ("smoothed",)
    assert set(runs.edits[1].stale) == below - {"smoothed"}


def _cell_lines(html: str) -> int:
    return html.count('<div class="sf-view">')


@pytest.mark.xdist_group("marimo-kernel-run")
def test_each_cell_shows_the_registered_view(kernel_run: _KernelRun) -> None:
    first = kernel_run.first
    assert {cell: _cell_lines(first.html[cell]) for cell in KINDS} == dict.fromkeys(KINDS, 1)
    fit = _as_shown(FitResult.model_validate_json(first.values["fit_one"]))
    bundle = mime_bundle(fit)
    assert bundle is not None
    assert first.html["fit_one"] == bundle.html


VIEWED: Final[dict[str, type[BaseModel]]] = {
    "read": ReadSignals,
    "despike": ReportedPreview[DespikeReport],
    "combine": ReportedPreview[CombineReport],
    "merge": ReportedPreview[MergeReport],
    "mask": ReportedPreview[MaskReport],
    "smooth": ReportedPreview[SmoothReport],
    "regrid": ReportedPreview[RegridReport],
    "apply_patch": FitModel,
    "fit": FitResult,
    "commit": CommitCandidate,
    "audit_consistency": ConsistencyAudit,
    "recipe_export": TextView,
}
"""The type of the output of each kind of step, to build its view again from its JSON."""


def _as_shown[M: BaseModel](value: M) -> M:
    """Give a value as the cell that made it shows it.

    Args:
        value (M): The value, read back from the run.

    Returns:
        M: A single fit with what came of its repeats, which no JSON holds; others unchanged.
    """
    return value.with_start_check(check_starts(value)) if isinstance(value, FitResult) else value


def _require_shown_views(run: Run) -> None:
    """Require that every step cell of a run shows the view of the value it has after that run.

    Args:
        run (Run): The run.
    """
    for cell in (cell for cell in run.cells if cell in KINDS):
        value = _as_shown(VIEWED[KINDS[cell]].model_validate_json(run.values[cell]))
        bundle = mime_bundle(value)
        assert bundle is not None, cell
        assert run.html[cell] == bundle.html, f"{cell} shows another view than that of its value"


def test_after_each_edit_the_shown_view_is_the_one_of_the_new_value(tmp_path: Path) -> None:
    """Each of the 20 cells changed in turn: what each cell that ran shows is its new value."""
    runs = _session(_project(tmp_path / "project"), EDITS)
    assert len(runs.edits) == len(EDITS)
    for run in (runs.first, *runs.edits):
        assert run.failed == ()
        _require_shown_views(run)
    changed_scan = runs.edits[0]
    assert changed_scan.html["fit_one"] != runs.first.html["fit_one"]


def test_an_old_shown_view_fails_the_check() -> None:
    """Planted defect: a cell whose value changed still shows the view of the old one."""
    old, new = TextView(text="before"), TextView(text="after")
    bundle = mime_bundle(old)
    assert bundle is not None
    stale = Run(
        cells=("recipe_one",),
        kinds=("recipe_export",),
        failed=(),
        values={"recipe_one": new.model_dump_json()},
        html={"recipe_one": bundle.html},
        stale=(),
    )
    with pytest.raises(AssertionError, match="recipe_one shows another view"):
        _require_shown_views(stale)


def _bound(folder: Path) -> ProjectSession:
    return open_project(folder, policy=PathPolicy.LOCATE)


def _ledger_keys(folder: Path) -> dict[str, str]:
    """Read the SpecKeys the run ledger of a project holds, in a fresh session.

    Args:
        folder (Path): The project.

    Returns:
        dict[str, str]: The key of each stored run by the content id of its result.
    """
    runs = _bound(folder).runs.entries()
    assert {run.status for run in runs} == {"stored"}
    return {str(run.content_id): str(run.spec_key) for run in runs}


@pytest.mark.xdist_group("marimo-kernel-run")
def test_the_same_graph_runs_headless_as_a_script(tmp_path: Path, kernel_run: _KernelRun) -> None:
    """``python chain.py`` from another folder runs the 20 steps on the notebook's project."""
    script, kernel = _project(tmp_path / "script"), kernel_run.folder
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _python((str(script / "chain.py"),), elsewhere)
    first = kernel_run.first
    kept = [CommitCandidate.model_validate_json(first.values[f"kept_{n}"]) for n in NAMES]
    assert _ledger_keys(script) == {item.target: item.spec_key for item in kept}
    recorded, (*in_kernel, edit) = (
        [op.kind for op in _bound(folder).operations.entries()] for folder in (script, kernel)
    )
    assert (edit, kernel_run.edited.kinds) == ("smooth", ("smooth",))
    assert Counter(recorded) == Counter(in_kernel)
    assert recorded.count("fit") == 3


NAMES: Final = ("one", "two")
"""The fits the notebook commits."""


class _Planned(BaseModel):
    """The ``planned`` part of a CLI answer.

    Attributes:
        documents (tuple[str, ...]): The content ids the commit made.
    """

    documents: tuple[str, ...] = ()


class _Note(BaseModel):
    """A note of an audit.

    Attributes:
        runs (tuple[str, ...]): The runs it names.
    """

    runs: tuple[str, ...]


class _Answer(BaseModel):
    """The part of a CLI answer this test reads.

    Attributes:
        planned (_Planned | None): What a file commit made.
        content_id (str | None): The content id of a prepared signal.
        content_ids (tuple[str, ...]): The content ids of the signals read.
        result_id (str | None): The content id of a fit result.
        state_digest (str | None): The digest of the records an audit compared.
        notes (tuple[_Note, ...]): What an audit could not judge.
    """

    planned: _Planned | None = None
    content_id: str | None = None
    content_ids: tuple[str, ...] = ()
    result_id: str | None = None
    state_digest: str | None = None
    notes: tuple[_Note, ...] = ()

    def made(self) -> str:
        """Name what the step made.

        Returns:
            str: The content id of the last document, or the digest of an audit and the runs its
                notes name, in order.
        """
        if self.state_digest is not None:
            return " ".join((self.state_digest, *(run for note in self.notes for run in note.runs)))
        documents = self.content_ids if self.planned is None else self.planned.documents
        return self.content_id or self.result_id or documents[-1]


_FIELDS: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])


class Door(ABC):
    """One way to run the steps of the chain in a project."""

    @abstractmethod
    def run(self, step: Step) -> str:
        """Run one step.

        Args:
            step (Step): The step.

        Returns:
            str: What it made, as `_Answer.made` names it.
        """

    def store(self, step: Step) -> str:
        """Run one step and commit its output.

        Args:
            step (Step): The step.

        Returns:
            str: The content id of the output.
        """
        made = self.run(step)
        self.run(ProjectCommit(target=made))
        return made


class Library(Door):
    """Runs steps in this process with the library's own runner, without a door's parsing."""

    def __init__(self, folder: Path) -> None:
        """Bind the project.

        Args:
            folder (Path): The project.
        """
        self.session = _bound(folder)

    @override
    def run(self, step: Step) -> str:
        made = run_view_step(step, type(step).output_model, project=self.session, door="library")
        return _Answer.model_validate_json(made.model_dump_json()).made()

    @override
    def store(self, step: Step) -> str:
        made = self.run(step)
        spectrafit.commit(target=made, project=self.session)
        return made


class Cli(Door):
    """Runs library steps through the `sf` command line in one project."""

    def __init__(self, folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Remember the project and the output capture.

        Args:
            folder (Path): The project.
            capsys (pytest.CaptureFixture[str]): The capture of the test.
        """
        self.folder = folder
        self.capsys = capsys

    @override
    def run(self, step: Step) -> str:
        options: list[str] = []
        fields = _FIELDS.validate_json(step.model_dump_json(include=step.model_fields_set))
        for name, value in fields.items():
            text = value if isinstance(value, str) else json.dumps(value)
            options += [f"--{name.replace('_', '-')}", text]
        consent = [] if type(step).effect == "view" else ["--yes"]
        command = [step.unit, step.kind.replace("_", "-"), "--project", str(self.folder)]
        code = run_cli(app, [*command, *options, *consent, "--json"])
        answer = self.capsys.readouterr()
        assert code == 0, answer.err
        return _Answer.model_validate_json(answer.out).made()


def _peak(name: str, amplitude: float, center: float) -> GaussianPeak:
    return GaussianPeak(
        id=name,
        amplitude=ParameterSpec(value=amplitude),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=1.0, min=0.01),
    )


def _library_chain(door: Door) -> dict[str, str]:
    """Build every branch of the notebook's chain from the library's step models and run it.

    The two model cells have no line of their own: the fits hold their models. The commits are the
    notebook's, and one more for the binned fit, whose SpecKey only a stored run has.

    Args:
        door (Door): What runs the steps on a project.

    Returns:
        dict[str, str]: What each step made, by the name of its cell.
    """
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    hampel = Hampel(window_x=1.0, k=5.0)
    made = {
        f"scan_{name}": door.run(
            Read(path=ProjectPath.model_validate(f"scan_{name}.csv"), options=options)
        )
        for name in "ab"
    }
    for name in "ab":
        made[f"clean_{name}"] = door.run(Despike(source=made[f"scan_{name}"], method=hampel))
    clean = (made["clean_a"], made["clean_b"])
    made["drift"] = door.run(
        Combine(source=clean[0], other=clean[1], operation="difference", ratio_floor=0.1)
    )
    merged = made["merged"] = door.run(Merge(sources=clean, weighting="equal"))
    drop = Ranges(ranges=(XRange(lo=7118.0, hi=7120.0),))
    cut = made["cut"] = door.run(Mask(source=merged, methods=(drop,), reason="beam drop"))
    made["smoothed"] = door.run(
        Smooth(source=cut, method=MovingAverage(window=5), mask_policy="per_segment")
    )
    binned = made["binned"] = door.run(
        Regrid(source=cut, method="bin_mean", target=BinFactor(factor=(2,)))
    )
    line = LinearBackground(
        id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
    )
    one = FitModel(components=(line, _peak("p1", 4.0, 7109.5)))
    two = FitModel(components=(line, _peak("p1", 4.0, 7109.5), _peak("p2", 2.0, 7114.5)))
    settings = TrfSettings(iteration_limit=200)
    made["fit_one"] = door.store(Fit(source=cut, model=one, settings=settings))
    made["fit_two"] = door.store(Fit(source=cut, model=two, settings=settings))
    made["compared"] = door.run(AuditConsistency(runs=(made["fit_one"], made["fit_two"])))
    made["fit_binned"] = door.store(Fit(source=binned, model=two, settings=settings))
    return made


def _notebook_chain(run: Run) -> dict[str, str]:
    """Name what each step cell made that `_library_chain` runs too.

    Args:
        run (Run): A run of the notebook.

    Returns:
        dict[str, str]: What each step made, by the name of its cell.
    """
    others = {"one_peak", "two_peaks", "kept_one", "kept_two"}
    cells = [cell for cell in KINDS if cell not in others and not cell.startswith("recipe_")]
    return {cell: _Answer.model_validate_json(run.values[cell]).made() for cell in cells}


def _whole_numbers(value: JsonValue) -> JsonValue:
    """Write a whole float as an integer, as RFC 8785 does.

    Args:
        value (JsonValue): A JSON value.

    Returns:
        JsonValue: The same value with each whole float as an int.
    """
    if isinstance(value, dict):
        return {key: _whole_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_whole_numbers(item) for item in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _hand_key(spec: dict[str, JsonValue]) -> str:
    """Hash a spec with hashlib and the standard JSON encoder, apart from the project's own hasher.

    RFC 8785 writes ``1e-8`` where Python writes ``1e-08``.

    Args:
        spec (dict[str, JsonValue]): The elaborated spec.

    Returns:
        str: The SpecKey its definition gives.
    """
    text = json.dumps(
        _whole_numbers(spec), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    text = re.sub(r"(?<=\de-)0(?=\d)", "", text)
    preimage = f"spectrafit/spec/v1\n{NUMERICS_EPOCH}\n{text}"
    return "sha256:" + hashlib.sha256(preimage.encode()).hexdigest()


@pytest.mark.xdist_group("marimo-kernel-run")
def test_the_exported_recipe_has_the_library_spec_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kernel_run: _KernelRun
) -> None:
    """The three recipes the notebook exports have the SpecKeys the CLI stored, as strings.

    The same chain, every branch included, is run three times: by the notebook, in this process
    by the library, and by the CLI. All three make the same documents, and a planted edit of a
    branch no recipe takes in (the smoothing window) is seen.
    """
    stored, library = _project(tmp_path / "cli"), _project(tmp_path / "library")
    results = _library_chain(Cli(stored, capsys))
    assert _library_chain(Library(library)) == results
    assert _notebook_chain(kernel_run.first) == results
    changed = _notebook_chain(kernel_run.edited)
    assert {cell for cell in results if changed[cell] != results[cell]} == {"smoothed"}
    keys = _ledger_keys(stored)
    assert _ledger_keys(library) == keys
    expected = [keys[results[cell]] for cell in ("fit_one", "fit_two", "fit_binned")]
    session = _bound(stored)
    texts = [
        TextView.model_validate_json(kernel_run.first.values[f"recipe_{name}"]).text
        for name in (*NAMES, "binned")
    ]
    recipes = [load_recipe_toml(text, session.fetch) for text in texts]
    assert [recipe.spec_key() for recipe in recipes] == expected
    assert [_hand_key(recipe.spec()) for recipe in recipes] == expected
    assert len(set(expected)) == 3
    kept = [
        CommitCandidate.model_validate_json(kernel_run.first.values[f"kept_{n}"]) for n in NAMES
    ]
    assert [item.spec_key for item in kept] == expected[:2]


IMPORT_ALL: Final = f"""
import importlib, json, pkgutil, sys
import spectrafit
after_root = "marimo" in sys.modules
names = [
    info.name
    for info in pkgutil.walk_packages(spectrafit.__path__, "spectrafit.")
    if not any(part.startswith("_") for part in info.name.split("."))
]
for name in names:
    if name != {ADAPTER_MODULE!r}:
        importlib.import_module(name)
others = "marimo" in sys.modules
importlib.import_module({ADAPTER_MODULE!r})
print(json.dumps([names, after_root, others, "marimo" in sys.modules]))
"""
"""Imports the package, every public module outside the adapter, then the adapter itself."""


def _marimo_imports(source: str) -> list[tuple[int, str]]:
    """List the imports of marimo or a part of it in a module.

    Args:
        source (str): The source text.

    Returns:
        list[tuple[int, str]]: Line and imported module of each, at any depth.
    """
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.append((node.lineno, node.module or ""))
    return [(line, name) for line, name in found if name.split(".")[0] == "marimo"]


ADAPTER_IMPORTS: Final = frozenset(
    {"inspect", "typing", "spectrafit", "marimo", "pathlib", "pydantic"}
)
"""The packages the adapter may import: no ``ast``, ``graphlib``, ``asyncio`` or ``threading``.

``inspect`` gives it the file of the notebook whose cell called."""

REPEATS: Final = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.comprehension,
    ast.Lambda,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.AsyncFunctionDef,
    ast.Global,
    ast.Nonlocal,
)
"""What a walk over cells, a schedule or kept state is written with."""


HIDDEN_CALLS: Final = frozenset(
    {
        "map",
        "filter",
        "globals",
        "locals",
        "vars",
        "getattr",
        "eval",
        "exec",
        "compile",
        "__import__",
    }
)
"""Builtins that repeat a call, or reach a function without writing its name."""


def _modules_of(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    return [node.module or "."] if isinstance(node, ast.ImportFrom) else []


def _syntax_problem(node: ast.AST, functions: set[str], variables: set[str]) -> str | None:
    """Say which repetition a syntax node is, if it is one.

    Args:
        node (ast.AST): The node.
        functions (set[str]): The functions the module defines.
        variables (set[str]): The variables and parameters of the module and its functions.

    Returns:
        str | None: The loop form; the use of an own function, called or only named, or of a
            builtin that can stand for one (recursion); a call of a computed function or of one
            held in a variable; or None.
    """
    if isinstance(node, REPEATS):
        return type(node).__name__
    if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name | ast.Attribute):
        return f"call of a computed function {ast.unparse(node.func)}"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in variables:
        return f"call of the variable {node.func.id}"
    if isinstance(node, ast.Name) and node.id in functions | HIDDEN_CALLS:
        return f"use of {node.id}"
    if isinstance(node, ast.Attribute) and node.attr in functions | HIDDEN_CALLS:
        return f"use of {ast.unparse(node)}"
    return None


def _import_problem(node: ast.AST) -> str | None:
    """Say which name a node takes that a thin adapter must not: a library or a private marimo.

    Args:
        node (ast.AST): The node.

    Returns:
        str | None: The name, or None.
    """
    names = [
        name
        for name in _modules_of(node)
        if name.split(".")[0] not in ADAPTER_IMPORTS or name.startswith("marimo.")
    ]
    if isinstance(node, ast.ImportFrom) and node.module == "marimo":
        names += [alias.name for alias in node.names if alias.name not in mo.__all__]
    if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "marimo":
        names += [node.attr] if node.attr not in mo.__all__ else []
    return f"use of {names}" if names else None


def _own_runtime(source: str) -> list[str]:
    """Find what could be a scheduler, dependency tracker or cell-graph walk in the adapter.

    A walk needs a repetition (a loop, comprehension, recursion or ``map``) or a library for it,
    and the graph is reached only through marimo's private modules. A thin adapter needs none of
    these, so each one found is a problem, as is a module variable that is not ``Final``.

    Args:
        source (str): The source text of the adapter.

    Returns:
        list[str]: One ``line: reason`` per problem.
    """
    tree = ast.parse(source)
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    variables = {
        node.arg if isinstance(node, ast.arg) else node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.arg)
        or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    }
    problems = [
        f"{getattr(node, 'lineno', 0)}: {problem}"
        for node in ast.walk(tree)
        if (problem := _syntax_problem(node, functions, variables) or _import_problem(node))
        is not None
    ]
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) != "__all__":
            problems.append(f"{node.lineno}: module state {ast.unparse(node.targets[0])}")
        elif isinstance(node, ast.AnnAssign) and ast.unparse(node.annotation) != "Final":
            problems.append(f"{node.lineno}: module state {ast.unparse(node.target)}")
    return problems


PLANTS: Final = {
    "private graph": "def f(app):\n    from marimo._runtime.dataflow import DirectedGraph\n",
    "private attribute": "def f():\n    import marimo\n    return marimo._runtime\n",
    "loop over cells": "def f(cells):\n    for cell in cells:\n        cell.run()\n",
    "work list": "def f(stack):\n    while stack:\n        stack.pop()\n",
    "comprehension": "def f(graph, cell):\n    return [c for c in graph if cell in graph[c]]\n",
    "recursion": "def f(graph, cell):\n    return f(graph, graph[cell])\n",
    "recursion through globals": (
        'def walk(graph, cell):\n    return globals()["walk"](graph, graph[cell])'
        " if cell in graph else cell\n"
    ),
    "recursion through a second name": (
        "def f(graph, cell):\n    again = f\n    return again(graph, graph[cell])\n"
    ),
    "recursion of a method": (
        "class Walk:\n    def down(self, graph, cell):\n"
        "        return self.down(graph, graph[cell])\n"
    ),
    "recursion through getattr": (
        "def f(module, graph, cell):\n"
        '    again = getattr(module, "f")\n    return again(module, graph, graph[cell])\n'
    ),
    "recursion through the caller's names": (
        "def f(graph, cell):\n"
        '    return inspect.currentframe().f_globals["f"](graph, graph[cell])\n'
    ),
    "recursion through a variable from the caller's names": (
        "def f(graph, cell):\n"
        '    again = inspect.currentframe().f_globals["f"]\n    return again(graph, graph[cell])\n'
    ),
    "graphlib": "from graphlib import TopologicalSorter\n",
    "ast": "import ast\n",
    "event loop": "import asyncio\n",
    "cached state": "_DIRTY = {}\n",
    "typed state": "_DIRTY: dict[str, bool] = {}\n",
}
"""One small runtime of each sort the scan must find."""


@pytest.mark.structural
@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_the_scan_finds_a_planted_runtime(plant: str) -> None:
    source = ADAPTER.read_text(encoding="utf-8")
    assert _own_runtime(source) == []
    assert len(_own_runtime(f"{source}\n\n{PLANTS[plant]}")) >= 1


def _block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "marimo", None)


CALLS: Final[dict[str, Callable[[], object]]] = {
    "notebook_project": adapter.notebook_project,
    "show": lambda: adapter.show(TextView(text="x")),
}
"""One call of each public function of the adapter."""


@pytest.mark.structural
def test_marimo_stays_in_the_adapter_behind_its_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where marimo is imported, the typed error, and no runtime of our own.

    A fresh process imports the package and every public module; the source of every module, the
    private ones included, is read for an import of marimo; each public function of the adapter
    is called with marimo blocked; the adapter's syntax tree is scanned.
    """
    names, after_root, others, after_adapter = json.loads(_python(("-c", IMPORT_ALL), tmp_path))
    assert ADAPTER_MODULE in names
    assert "spectrafit.notebook" in names
    assert "spectrafit.mcp" in names
    assert (after_root, others, after_adapter) == (False, False, False)

    importing = {
        path for path in PACKAGE.rglob("*.py") if _marimo_imports(path.read_text(encoding="utf-8"))
    }
    assert importing == {ADAPTER}

    _block(monkeypatch)
    assert set(adapter.__all__) == {"MarimoExtraMissingError", *CALLS}
    for call in CALLS.values():
        with pytest.raises(adapter.MarimoExtraMissingError) as raised:
            call()
        error = raised.value
        assert isinstance(error, ImportError)
        assert "marimo" in error.problem
        assert error.next_step == "install the extra: pip install 'spectrafit[marimo]'"

    assert _own_runtime(ADAPTER.read_text(encoding="utf-8")) == []


def _bind_in_cell(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path | None,
    mode: str | None = "edit",
    module: str = "__main__",
) -> ProjectSession:
    """Call `notebook_project` from a function with the globals marimo gives a cell.

    Args:
        monkeypatch (pytest.MonkeyPatch): The patcher.
        folder (Path | None): The folder of the notebook; None is a notebook without a file.
        mode (str | None): The mode marimo reports.
        module (str): The ``__name__`` of the caller, ``__main__`` in a cell.

    Returns:
        ProjectSession: What the call returned.
    """
    monkeypatch.setattr(mo.AppMeta, "mode", mode)
    names = {
        "__name__": module,
        "__file__": None if folder is None else str(folder / "chain.py"),
        "adapter": adapter,
    }

    def body() -> ProjectSession:
        return adapter.notebook_project()

    bound = FunctionType(body.__code__, names)()
    assert isinstance(bound, ProjectSession)
    return bound


HOST: Final = """
import marimo

app = marimo.App()


@app.cell
def _():
    import sys

    from spectrafit.notebook.marimo import notebook_project
    from spectrafit.steps import TextView

    sys.path.insert(0, {child!r})
    from child import app as child

    return TextView, child, notebook_project


@app.cell
def _(TextView, notebook_project):
    own = TextView(text=str(notebook_project().project.root))
    return (own,)


@app.cell
def _(TextView, child):
    ran = TextView(text=str(child.run()[1]["project"].project.root))
    return (ran,)


@app.cell
async def _(TextView, child):
    embedded = TextView(text=str((await child.embed()).defs["project"].project.root))
    return (embedded,)


if __name__ == "__main__":
    app.run()
"""
"""A notebook that runs the notebook ``child.py`` of another project inside itself."""

CHILD: Final = """
import marimo

app = marimo.App()


@app.cell
def _():
    from spectrafit.notebook.marimo import notebook_project

    project = notebook_project()
    return (project,)
"""
"""A notebook of one cell that binds its project."""


def test_a_notebook_run_inside_another_binds_its_own_project(tmp_path: Path) -> None:
    """In the editor's kernel, where marimo's ``notebook_dir`` names the outer notebook."""
    outer, inner = _project(tmp_path / "outer"), _project(tmp_path / "inner")
    (inner / "child.py").write_text(CHILD, encoding="utf-8")
    (outer / "host.py").write_text(HOST.format(child=str(inner)), encoding="utf-8")
    ran = _session(outer, notebook="host.py").first
    assert ran.failed == ()
    roots = {
        name: Path(TextView.model_validate_json(value).text) for name, value in ran.values.items()
    }
    assert roots == {
        "own": outer.resolve(),
        "ran": inner.resolve(),
        "embedded": inner.resolve(),
    }


def test_a_helper_module_is_not_taken_for_the_notebook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file of an imported module says nothing about the notebook that runs."""
    folder = _project(tmp_path / "project")
    with pytest.raises(ProjectBindingError, match="not called by a cell") as raised:
        _bind_in_cell(monkeypatch, folder, module="helper")
    assert raised.value.next_step == (
        "call notebook_project() in a cell, not in app.setup or an imported module"
    )


@pytest.mark.parametrize("mode", ["edit", "run", "script"])
def test_the_project_is_the_one_of_the_notebook_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    folder = _project(tmp_path / "project")
    assert _bind_in_cell(monkeypatch, folder, mode).project.root == folder.resolve()


@pytest.mark.parametrize("mode", [None, "test"])
def test_outside_a_cell_the_current_folder_is_not_taken_for_the_notebook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    """The setup block of ``python notebook.py`` runs without a cell; marimo then names the cwd."""
    folder = _project(tmp_path / "project")
    monkeypatch.chdir(folder)
    assert mo.notebook_dir() == Path.cwd()
    with pytest.raises(ProjectBindingError, match="no marimo cell is running") as raised:
        _bind_in_cell(monkeypatch, folder, mode)
    assert raised.value.next_step == "call notebook_project() in a cell, not in app.setup"


def test_an_unsaved_notebook_has_no_project(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProjectBindingError, match="no file yet") as raised:
        _bind_in_cell(monkeypatch, None)
    assert "save the notebook" in raised.value.next_step


def test_a_notebook_outside_a_project_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ProjectBindingError, match="not a project"):
        _bind_in_cell(monkeypatch, tmp_path)


class _NoView(BaseModel):
    value: str


def test_show_gives_the_html_of_the_view_and_leaves_the_rest_to_marimo() -> None:
    result = TextView(text="a < b")
    bundle = mime_bundle(result)
    assert bundle is not None
    assert adapter.show(result).text == bundle.html
    unknown = _NoView(value="<script>")
    assert adapter.show(unknown).text == mo.as_html(unknown).text
    assert "<script>" not in adapter.show(unknown).text
