"""A user works on their own file end to end through the notebook and the CLI.

Each test is one thing a user does with a delimited text file of their own, through a real
door: the `spectrafit` facade and the `sf` application through `run_cli`. The read door
stores the file's signals in the project, and the session keeps each step's output,
so a second step in the same session can take the first one's content id as its source.
Chaining a prepared signal across separate CLI processes needs `sf.commit` and
is not tested here.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps.paths import PathPolicy, ProjectPath

READ_OPTIONS = (
    '{"table": {"delimiter": ",", "header_rows": 1}, "axis_unit": "eV", "value_unit": "a.u."}'
)
EDGE = (Ranges(ranges=(XRange(lo=95.0, hi=99.0),)),)


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project folder holding the user's file ``spectrum.csv``: two Gaussians, a header row.

    Returns:
        Path: The folder, initialised as a project.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    axis = np.linspace(7100.0, 7120.0, 201)
    values = 5.0 + 80.0 * np.exp(-0.5 * ((axis - 7106.0) / 0.6) ** 2)
    values += 50.0 * np.exp(-0.5 * ((axis - 7114.0) / 0.6) ** 2)
    lines = ["energy,intensity", *(f"{x:.4f},{y:.6f}" for x, y in zip(axis, values, strict=True))]
    (folder / "spectrum.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(app, list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _stored_raw(root: Path) -> str:
    """Put one two-peak raw signal into the store directly, so a test fixes its exact values.

    Returns:
        str: Its content id.
    """
    axis = np.arange(100.0)
    values = 5.0 + 80.0 * np.exp(-0.5 * ((axis - 30.0) / 3.0) ** 2)
    values += 50.0 * np.exp(-0.5 * ((axis - 70.0) / 3.0) ** 2)
    return open_project(root, policy=PathPolicy.LOCATE).store.put(raw(axis, values, np.ones(100)))


def test_a_user_reads_their_csv_and_seeds_its_peaks_from_the_notebook(root: Path) -> None:
    session = sf.open_project(root)
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=options, project=session
    )
    assert signals.signals[0].axis_unit == "eV"
    proposal = sf.seed_peaks(source=signals.content_ids[0], project=session)
    assert len(proposal.peaks.peaks) == 2


def test_the_signal_read_in_the_notebook_is_stored_for_a_later_session(root: Path) -> None:
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"),
        options=options,
        project=sf.open_project(root),
    )
    proposal = sf.seed_peaks(source=signals.content_ids[0], project=sf.open_project(root))
    assert len(proposal.peaks.peaks) == 2


def test_a_user_reads_their_csv_and_seeds_its_peaks_from_the_cli(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    read = ("read", "read", "--project", str(root), "--path", "spectrum.csv")
    code, out, err = _cli(capsys, *read, "--options", READ_OPTIONS, "--yes", "--json")
    assert (code, err) == (codes.OK, "")
    (source,) = json.loads(out)["planned"]["documents"]
    seed = ("fit", "seed-peaks", "--project", str(root), "--source", source, "--json")
    code, out, err = _cli(capsys, *seed)
    assert (code, err) == (codes.OK, "")
    assert len(json.loads(out)["peaks"]["peaks"]) == 2


def test_a_masked_signal_feeds_the_next_step_in_the_notebook(root: Path) -> None:
    session = sf.open_project(root)
    masked = sf.mask(source=_stored_raw(root), methods=EDGE, reason="edge", project=session)
    proposal = sf.seed_peaks(source=masked.content_id, project=session)
    assert len(proposal.peaks.peaks) == 2
