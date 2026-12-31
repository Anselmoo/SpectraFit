"""A stored fit that the present engine refuses is told apart from a fit that was never stored.

A project can hold the result
of a fit that this version refuses. The doors that fit a stored result again (the view of a
result, the report, the longhand export and the closed report) say that it is a stored result,
where its numbers are and what to do.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitError, FitRequest
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.types import EngineOutcome
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    ParameterSpec,
    ParamRef,
    RatioTie,
)
from spectrafit.project.replay import replay_recipe
from spectrafit.project.session import PROJECT_ENV, ProjectSession, init_project, open_project
from spectrafit.project.tiers import ModelledResult
from spectrafit.reading import ColumnsOptions, TableFormat
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.show.result_step import UnreproducedResultError
from spectrafit.steps.paths import PathPolicy, ProjectPath

FILE: Final = "scan.csv"
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
SOURCES: Final = (LonghandSource(path=ProjectPath.model_validate(FILE), options=OPTIONS),)
AXIS: Final = np.linspace(-5.0, 5.0, 101)


def _model(limit: float | None) -> FitModel:
    """Two lines, the width of ``b`` 1.3 times that of ``a``: it ends at 0.78.

    Returns:
        FitModel: The model with this max of the tied width.
    """
    a = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=1.8),
        center=ParameterSpec(value=-1.0),
        sigma=ParameterSpec(value=0.6),
    )
    b = GaussianPeak(
        id="b",
        amplitude=ParameterSpec(value=0.9),
        center=ParameterSpec(value=1.5),
        sigma=ParameterSpec(value=0.5, vary=False, max=limit),
    )
    tie = RatioTie(
        target=ParamRef(kind="gaussian", id="b", param="sigma"),
        source=ParamRef(kind="gaussian", id="a", param="sigma"),
        factor=1.3,
    )
    return FitModel(components=(a, b), ties=(tie,))


REFUSED: Final = _model(0.6)


def _earlier(solve: Callable[[CoreEngine, FitRequest], EngineOutcome]) -> Callable[..., object]:
    """Make the engine of an earlier version, which does not check the limit of a tied parameter.

    Returns:
        Callable[..., object]: A solve that leaves the limit of the tied width out.
    """

    def unchecked(engine: CoreEngine, request: FitRequest) -> EngineOutcome:
        return solve(engine, request.model_copy(update={"model": _model(None)}))

    return unchecked


@pytest.fixture
def stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ProjectSession, str]:
    """Store the result of a fit that the present engine refuses.

    Returns:
        tuple[ProjectSession, str]: The project, opened again, and the content id of the result.
    """
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    curve = 2.0 * np.exp(-0.5 * ((AXIS + 1.0) / 0.6) ** 2)
    curve += np.exp(-0.5 * ((AXIS - 1.5) / 0.78) ** 2)
    curve += np.random.default_rng(3).normal(0.0, 0.01, AXIS.size)
    rows = (f"{x:.6f},{y:.6f}" for x, y in zip(AXIS, curve, strict=True))
    (tmp_path / FILE).write_text("\n".join(("energy,scan", *rows)) + "\n", encoding="utf-8")
    init_project(tmp_path)
    project = open_project(tmp_path, policy=PathPolicy.LOCATE)
    (source,) = sf.read(
        path=ProjectPath.model_validate(FILE), options=OPTIONS, project=project
    ).content_ids
    with monkeypatch.context() as earlier:
        earlier.setattr(CoreEngine, "solve", _earlier(CoreEngine.solve))
        earlier.setattr("spectrafit.project.commit.replay_fresh", replay_recipe)
        fit = sf.fit(source=source, model=REFUSED, project=project)
        assert fit.result_id is not None
        sf.commit(target=fit.result_id, project=project)
    return open_project(tmp_path, policy=PathPolicy.LOCATE), fit.result_id


def _told(text: str, target: str) -> None:
    assert f"this version refuses the fit of the stored result of 'scan' from {FILE}" in text
    assert target in text
    assert "the fit ended with b.sigma at 0.78" in text
    assert "above its max of 0.6" in text
    assert "its numbers are still in the project" in text
    assert "change the limit of b.sigma" in text
    assert "then fit the signal again" in text


_DOORS: Final[dict[str, Callable[[ProjectSession, str], object]]] = {
    "newest": lambda project, _: sf.result(project=project),
    "result": lambda project, target: sf.result(target=target, project=project),
    "report": lambda project, target: sf.build_report(target=target, title="t", project=project),
    "longhand": lambda project, target: sf.export_longhand(
        target=target, sources=SOURCES, model=REFUSED, project=project
    ),
    "close": lambda project, target: sf.close_report(
        target=target, sources=SOURCES, model=REFUSED, project=project
    ),
}


@pytest.mark.parametrize("door", _DOORS)
def test_a_stored_fit_that_is_refused_now_is_told_as_a_stored_one(
    stored: tuple[ProjectSession, str], door: str
) -> None:
    project, target = stored
    with pytest.raises(UnreproducedResultError) as refused:
        _DOORS[door](project, target)
    _told(str(refused.value), target)


@pytest.mark.parametrize("named", [True, False], ids=["named", "newest"])
def test_the_command_tells_it_too(
    stored: tuple[ProjectSession, str], capsys: pytest.CaptureFixture[str], *, named: bool
) -> None:
    project, target = stored
    args = ["show", "result", "--project", str(project.project.root)]
    code = run_cli(app, [*args, *(("--target", target) if named else ())])
    shown = capsys.readouterr()
    assert code == codes.exit_code_of_class(UnreproducedResultError)
    assert shown.out == ""
    _told(shown.err, target)


def test_the_numbers_of_the_refused_result_can_be_read(stored: tuple[ProjectSession, str]) -> None:
    project, target = stored
    with pytest.raises(UnreproducedResultError) as refused:
        sf.result(project=project)
    assert "project.fetch(result_id).parameters" in refused.value.problem
    kept = project.fetch(target)
    assert isinstance(kept, ModelledResult)
    width = next(p for p in kept.parameters if p.name.endswith("sigma") and p.name.startswith("b"))
    assert width.value == pytest.approx(0.78, abs=0.01)


@pytest.mark.parametrize("door", ["longhand", "close"])
def test_a_refused_fit_with_another_model_is_no_fit_of_the_stored_result(
    stored: tuple[ProjectSession, str], door: str
) -> None:
    """These doors are given the model, so its refusal says nothing about the stored result."""
    project, target = stored
    other = _model(0.55)
    calls: dict[str, Callable[[], object]] = {
        "longhand": lambda: sf.export_longhand(
            target=target, sources=SOURCES, model=other, project=project
        ),
        "close": lambda: sf.close_report(
            target=target, sources=SOURCES, model=other, project=project
        ),
    }
    with pytest.raises(FitError, match=r"^the fit ended with b\.sigma"):
        calls[door]()


def test_a_new_fit_of_the_same_signal_is_refused_as_before(
    stored: tuple[ProjectSession, str],
) -> None:
    project, target = stored
    kept = project.fetch(target)
    assert isinstance(kept, ModelledResult)
    with pytest.raises(FitError, match=r"^the fit ended with b\.sigma"):
        sf.fit(source=kept.parents[0], model=REFUSED, project=project)


def test_a_damaged_ledger_does_not_hide_why_the_fit_is_refused(
    stored: tuple[ProjectSession, str],
) -> None:
    project, target = stored
    with project.runs.path.open("a", encoding="utf-8") as ledger:
        ledger.write("{broken\n")
    with pytest.raises(FitError, match=r"^the fit ended with b\.sigma"):
        sf.build_report(target=target, title="t", project=project)
