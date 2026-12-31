"""What a Sobol multistart and a model comparison reach over 200 noise seeds.

The seeds are 0 to 199 everywhere, fixed before the first run. Both fixtures were checked on
paper first:

- Multistart. The data hold a high peak and a lower one 15 sigma away, the model has one peak. A
  start in the middle of the box lies on the lower peak, so it ends there. A scrambled Sobol set of
  32 points is a net: each of the 32 equal strips of the centre axis, 3.1 wide, holds one point, so
  whatever the seed at least one start lies within 2 sigma of the high peak. Starts from further
  away reach it too, so the test does not show how evenly the box is covered.
- Comparison. The nested pair differs by one parameter that enters linearly, so with
  ``F = (n - K1) (RSS0 / RSS1 - 1)`` the larger model wins exactly when ``F`` exceeds
  ``(n - K1) (exp(d / n) - 1)``, where ``d`` is the difference of the two AICc penalties. ``F``
  follows the F distribution with 1 and ``n - K1`` degrees of freedom, up to the curvature of the
  three peak parameters, which is small at S/N 50. The band of 200 seeds is too wide to tell the
  AICc from the plain AIC; that the form is right is shown by other tests.
"""

import itertools
import math
from typing import Final

import numpy as np
import pytest
from scipy.stats import binom, f

from spectrafit.fitting import (
    FitData,
    FitRequest,
    SobolMultistart,
    StartBox,
    fit_spectrum,
    values_of,
)
from spectrafit.fitting.design import CandidateModel, ModelSpaceDesign, declare_design, run_design
from spectrafit.fitting.doe import sobol_starts
from spectrafit.fitting.seed import apply_patches
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
)
from spectrafit.report.experiment import ExperimentRow, experiment_report, experiment_runs

SEEDS: Final = 200
PARTS: Final = 8
"""The seeds run in this many parts, which test workers can share."""

HIGH: Final = (10.0, 80.0, 2.0)
"""Amplitude, centre and sigma of the peak at the global minimum."""
LOW: Final = (5.0, 50.0, 2.0)
"""The same of the peak in the middle of the box."""
NOISE: Final = 0.2
"""Noise of the multistart data: S/N 50 at the high peak."""


def _gaussian(x: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def _data(x: np.ndarray, clean: np.ndarray, noise: float, seed: int, *, sigma: bool) -> FitData:
    y = clean + np.random.default_rng(seed).normal(0.0, noise, x.size)
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(noise,) * x.size if sigma else None,
        axis_unit="eV",
        value_unit="1",
    )


BOX: Final = (
    StartBox(component="g", parameter="amplitude", low=1.0, high=15.0),
    StartBox(component="g", parameter="center", low=0.0, high=100.0),
    StartBox(component="g", parameter="sigma", low=1.0, high=5.0),
)


PEAK: Final = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=8.0, min=0.0, max=50.0),
    center=ParameterSpec(value=50.0, min=0.0, max=100.0),
    sigma=ParameterSpec(value=3.0, min=0.5, max=20.0),
)
"""The model of the multistart; its start values are the centre of `BOX`."""


def _end(model: FitModel, data: FitData) -> tuple[float, float, bool]:
    # the recomputed chi-square, the centre and the stationarity verdict of one fit
    result = fit_spectrum(FitRequest(model=model, data=data))
    centre = values_of(result, PEAK).center.value
    assert result.stationarity.chi2 is not None
    return result.stationarity.chi2, centre, result.stationarity.passed


@pytest.mark.parametrize("part", range(PARTS))
def test_sobol_multistart_reaches_the_global_minimum_a_single_start_misses(part: int) -> None:
    """Required are at least 99 % against less than 50 % over the 200 seeds.

    Each part asks for more, all of its seeds against none, so the parts together imply both rates.
    """
    x = np.linspace(0.0, 100.0, 201)
    clean = _gaussian(x, *HIGH) + _gaussian(x, *LOW)
    template = FitModel(components=(PEAK,))
    single: list[int] = []
    missed: list[int] = []
    for seed in range(part, SEEDS, PARTS):
        data = _data(x, clean, NOISE, seed, sigma=True)
        if abs(_end(template, data)[1] - HIGH[1]) < HIGH[2]:
            single.append(seed)
        starts = sobol_starts(SobolMultistart(box=BOX, n_starts=32, seed=seed), template)
        assert len(starts) == 32
        ends = [_end(apply_patches(template, start), data) for start in starts]
        _, centre, at_rest = min(ends)
        if not at_rest or abs(centre - HIGH[1]) >= HIGH[2]:
            missed.append(seed)
    assert (single, missed) == ([], [])


TRUTH: Final = (10.0, 0.3, 1.2)
"""Amplitude, centre and sigma of model A, a Gaussian."""
N_POINTS: Final = 81


def _peak(kind: type[GaussianPeak | LorentzianPeak], *, level: bool) -> FitModel:
    peak = kind(
        id="g",
        amplitude=ParameterSpec(value=8.0, min=0.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0, min=0.05),
    )
    background = (ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),) if level else ()
    return FitModel(components=(peak, *background))


def _compare(seed: int, other: FitModel) -> tuple[ExperimentRow, ExperimentRow]:
    # model A and one alternative on one spectrum of model A at S/N 50, without sigma: AICc
    x = np.linspace(-6.0, 6.0, N_POINTS)
    data = _data(x, _gaussian(x, *TRUTH), TRUTH[0] / 50.0, seed, sigma=False)
    # the alternative comes first, so a tie would not go to model A
    pair = (
        CandidateModel(name="other", model=other),
        CandidateModel(name="a", model=_peak(GaussianPeak, level=False)),
    )
    report = run_design(
        declare_design(ModelSpaceDesign(name="pair", candidates=pair, criterion="aic")), data
    )
    second, first = experiment_report(experiment_runs(report)).rows
    # the run and the report each compute the criterion themselves
    assert [row.rank for row in report.rows] == [second.rank, first.rank]
    assert [row.aic for row in report.rows] == pytest.approx([second.aic, first.aic], rel=1e-12)
    assert (first.name, second.name) == ("a", "other")
    assert first.form == second.form == "aicc"
    return first, second


def _assert_the_difference_is_reported(first: ExperimentRow, second: ExperimentRow) -> None:
    assert first.aic is not None
    assert second.aic is not None
    best = min(first.aic, second.aic)
    assert (first.delta_aic, second.delta_aic) == (first.aic - best, second.aic - best)
    assert max(first.aic, second.aic) > best


@pytest.mark.parametrize("level", [False, True], ids=["lorentzian", "lorentzian and level"])
def test_the_true_model_ranks_first_against_a_model_that_is_not_nested(*, level: bool) -> None:
    first_places = 0
    for seed in range(SEEDS):
        first, second = _compare(seed, _peak(LorentzianPeak, level=level))
        _assert_the_difference_is_reported(first, second)
        first_places += first.rank == 1
    assert first_places >= 0.95 * SEEDS


def _penalty(count: int) -> float:
    # AICc without the likelihood term; count includes the noise variance
    return 2.0 * count + 2.0 * count * (count + 1) / (N_POINTS - count - 1)


def test_a_nested_larger_model_wins_as_often_as_the_criterion_predicts() -> None:
    free = 4
    needed = (N_POINTS - free) * math.expm1((_penalty(free + 1) - _penalty(free)) / N_POINTS)
    rate = float(f.sf(needed, 1, N_POINTS - free))
    assert 0.12 < rate < 0.16
    low, high = binom.interval(0.99, SEEDS, rate)
    wrong = 0
    for seed in range(SEEDS):
        first, second = _compare(seed, _peak(GaussianPeak, level=True))
        _assert_the_difference_is_reported(first, second)
        wrong += second.rank == 1
    assert low <= wrong <= high, (low, wrong, high)


def test_a_report_of_three_models_gives_the_difference_of_every_pair() -> None:
    x = np.linspace(-6.0, 6.0, N_POINTS)
    data = _data(x, _gaussian(x, *TRUTH), TRUTH[0] / 50.0, 0, sigma=False)
    models = {
        "lorentzian": _peak(LorentzianPeak, level=False),
        "level": _peak(GaussianPeak, level=True),
        "a": _peak(GaussianPeak, level=False),
    }
    design = ModelSpaceDesign(
        name="three",
        candidates=tuple(CandidateModel(name=name, model=model) for name, model in models.items()),
        criterion="aic",
    )
    run = run_design(declare_design(design), data)
    shown = {row.name: row.delta_aic for row in experiment_report(experiment_runs(run)).rows}
    criterion = {row.name: row.aic for row in run.rows}
    for one, other in itertools.combinations(models, 2):
        pair = (shown[one], shown[other], criterion[one], criterion[other])
        assert None not in pair
        first, second, aic_first, aic_second = (float(value or 0.0) for value in pair)
        assert first - second == pytest.approx(aic_first - aic_second, abs=1e-9)
        assert first != second
