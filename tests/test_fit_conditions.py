"""Measurement conditions reach a stored fit result from its parents.

A user reads a CSV whose label line gives the temperature of the scan, so the stored signal
carries the condition ``temperature = 295 K``. Fitting that signal through `sf.fit` or
``sf fit fit`` and committing the result must keep the condition on the stored result: the fit
hop copies the conditions of its parent signals. With several parents only the conditions every
parent gives identically are kept, in the first parent's order; one the parents give differently
is dropped. A ``parent_conditions`` whose length differs from ``parents`` is refused.
"""

import json
from pathlib import Path
from typing import Final

import numpy as np
import pytest

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitRequest, fit_spectrum
from spectrafit.fitting.run import modelled_result
from spectrafit.fitting.types import FitData, FitError, FitResult
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.project.conditions import Condition
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import PROJECT_ENV, init_project
from spectrafit.project.tiers import ModelledResult, OperationRef
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.steps.paths import ProjectPath

TEMPERATURE: Final = Condition(name="temperature", value=295.0, unit="K")
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1),
    label_index=0,
    label_name="temperature",
    label_unit="K",
    axis_unit="eV",
    value_unit="a.u.",
)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
OPERATION: Final = OperationRef(name="fit", digest="sha256:" + "0" * 64)
PARENT_A: Final = "sha256:" + "a" * 64
PARENT_B: Final = "sha256:" + "b" * 64


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding ``scan.csv``: a label line with the temperature, then the spectrum.

    Returns:
        Path: The folder, initialised as a project.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.3 + 0.01 * (x - 7100.0)
    y = y + np.random.default_rng(3).normal(0.0, 0.05, x.size)
    lines = [
        "energy,intensity",
        "0,295.0",
        *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True)),
    ]
    (folder / "scan.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


def _stored(root: Path, target: str) -> ModelledResult:
    """Read the stored result back from the project's object store.

    Returns:
        ModelledResult: The stored result under ``target``.
    """
    session = sf.open_project(root)
    return session.store.get(ModelledResult, target, REGISTRY).document


def test_a_condition_of_the_signal_reaches_the_stored_result_through_sf_fit(root: Path) -> None:
    session = sf.open_project(root)
    signals = sf.read(path=ProjectPath.model_validate("scan.csv"), options=OPTIONS, project=session)
    (source,) = signals.content_ids
    result = sf.fit(source=source, model=MODEL, project=session)
    assert result.result is not None
    assert result.result.conditions == (TEMPERATURE,)
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    assert _stored(root, result.result_id).conditions == (TEMPERATURE,)
    scan = LonghandSource(path=ProjectPath.model_validate("scan.csv"), options=OPTIONS)
    sf.close_report(target=result.result_id, sources=(scan,), model=MODEL, project=session)


def test_a_condition_of_the_signal_reaches_the_stored_result_through_the_cli(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    read = ("read", "read", "--project", str(root), "--path", "scan.csv")
    assert (
        run_cli(app, [*read, "--options", OPTIONS.model_dump_json(), "--yes", "--json"]) == codes.OK
    )
    (source,) = json.loads(capsys.readouterr().out)["planned"]["documents"]
    fit = ("fit", "fit", "--project", str(root), "--source", source)
    assert run_cli(app, [*fit, "--model", MODEL.model_dump_json(), "--yes", "--json"]) == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    assert result.result is not None
    assert result.result.conditions == (TEMPERATURE,)
    assert result.result_id is not None
    commit = ("project", "commit", "--project", str(root), "--target", result.result_id)
    assert run_cli(app, [*commit, "--yes", "--json"]) == codes.OK
    assert json.loads(capsys.readouterr().out)["status"] == "committed"
    assert _stored(root, result.result_id).conditions == (TEMPERATURE,)


def _fit() -> FitResult:
    """A small noise-free fit, enough to build a stored result from.

    Returns:
        FitResult: A Gaussian on a line, fitted on 41 points.
    """
    x = np.linspace(-4.0, 4.0, 41)
    y = 2.0 * np.exp(-0.5 * (x / 0.7) ** 2) + 0.5
    data = FitData(x=tuple(x), y=tuple(y), sigma=(0.01,) * x.size, axis_unit="1", value_unit="1")
    peak = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.5),
        center=ParameterSpec(value=0.1),
        sigma=ParameterSpec(value=1.0, min=0.05),
    )
    line = LinearBackground(
        id="bg", slope=ParameterSpec(value=0.0, vary=False), intercept=ParameterSpec(value=0.3)
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(peak, line)), data=data))


def test_one_parent_gives_its_conditions_unchanged_and_in_order() -> None:
    potential = Condition(name="potential", value=-0.25, sigma=0.01, unit="V")
    stored = modelled_result(
        _fit(),
        parents=(PARENT_A,),
        operation=OPERATION,
        parent_conditions=((potential, TEMPERATURE),),
    )
    assert stored.conditions == (potential, TEMPERATURE)


def test_two_parents_keep_only_the_conditions_they_give_identically() -> None:
    """Keep a condition only when every parent gives it identically.

    Equal means name, value, sigma and unit; the first parent's order is kept; any difference
    drops the condition.
    """
    potential = Condition(name="potential", value=-0.25, unit="V")
    warmer = TEMPERATURE.model_copy(update={"value": 300.0})
    with_sigma = potential.model_copy(update={"sigma": 0.01})
    stored = modelled_result(
        _fit(),
        parents=(PARENT_A, PARENT_B),
        operation=OPERATION,
        parent_conditions=((TEMPERATURE, potential), (with_sigma, warmer)),
    )
    assert stored.conditions == ()
    kept = modelled_result(
        _fit(),
        parents=(PARENT_A, PARENT_B),
        operation=OPERATION,
        parent_conditions=(
            (potential, TEMPERATURE, with_sigma.model_copy(update={"name": "u"})),
            (warmer.model_copy(update={"name": "t"}), TEMPERATURE, potential),
        ),
    )
    assert kept.conditions == (potential, TEMPERATURE)


def test_parent_conditions_of_another_length_than_the_parents_are_refused() -> None:
    with pytest.raises(FitError, match="2 parents but 1 conditions"):
        modelled_result(
            _fit(),
            parents=(PARENT_A, PARENT_B),
            operation=OPERATION,
            parent_conditions=((TEMPERATURE,),),
        )
