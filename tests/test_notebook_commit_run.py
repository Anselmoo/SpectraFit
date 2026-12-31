"""The notebook door returns the output of the run it commits.

A writing step called from the notebook runs once: the run that is committed is the run whose
output the user gets, so an id the user reads off the result is the id that was stored and
kept in the session, never the id of an earlier, uncommitted run.
"""

from pathlib import Path

import numpy as np
import pytest
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.prep.base import ReportedPreview
from spectrafit.prep.mask import Mask, MaskReport, Ranges, XRange
from spectrafit.project.operations import ReadSignals
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.reading.read_step import Read
from spectrafit.steps import Door, FetchDocument
from spectrafit.steps.paths import PathPolicy, ProjectPath

OPTIONS = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding ``one.csv``: an axis column and one value column.

    Returns:
        Path: The initialised project folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    rows = [f"{x:.1f},{2.0 * x:.1f}" for x in np.linspace(0.0, 10.0, 11)]
    (folder / "one.csv").write_text("x,a\n" + "\n".join(rows) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


def test_a_notebook_read_runs_once_and_returns_the_stored_ids(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[Path] = []
    original = Read.run

    def counted(
        self: Read, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReadSignals:
        runs.append(self.path.path)
        return original(self, fetch, door=door)

    monkeypatch.setattr(Read, "run", counted)
    session = sf.open_project(root)
    signals = sf.read(path=ProjectPath.model_validate("one.csv"), options=OPTIONS, project=session)
    assert len(runs) == 1
    assert all(session.store.contains(content_id) for content_id in signals.content_ids)
    assert set(signals.content_ids) <= set(session.workspace.documents)


def test_a_notebook_mask_returns_the_id_the_session_keeps(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    axis = np.arange(40.0)
    source = open_project(root, policy=PathPolicy.LOCATE).store.put(
        raw(axis, 1.0 + axis, np.ones(40))
    )
    runs: list[str] = []
    original = Mask.run

    def counted(
        self: Mask, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ReportedPreview[MaskReport]:
        runs.append(self.kind)
        return original(self, fetch, door=door)

    monkeypatch.setattr(Mask, "run", counted)
    session = sf.open_project(root)
    edge = (Ranges(ranges=(XRange(lo=35.0, hi=39.0),)),)
    masked = sf.mask(source=source, methods=edge, reason="edge", project=session)
    assert runs == ["mask"]
    assert masked.content_id in session.workspace.documents
    assert [op.kind for op in session.operations.entries()] == ["mask"]


def test_a_notebook_commit_takes_a_column_label_as_its_source(root: Path) -> None:
    session = sf.open_project(root)
    signals = sf.read(path=ProjectPath.model_validate("one.csv"), options=OPTIONS, project=session)
    assert signals.labels == ("a",)
    model = FitModel(components=(ConstantBackground(id="level", c=ParameterSpec(value=1.0)),))
    sf.fit(source="a", model=model, project=session)
    committed = session.operations.entries()[-1]
    assert committed.kind == "fit"
    assert f'"source":"{signals.content_ids[0]}"' in committed.parameters_json
