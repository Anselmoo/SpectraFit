"""What a fit does with an axis that has errors: it takes the axis as exact, and says so.

The manual gives the measured share of intervals that hold the true value. These tests hold the
two statements a reader acts on: the error bars are too small, and the warning needs the errors
of the signal.
"""

from pathlib import Path
from typing import Final

import numpy as np
import pytest

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec, qualified
from spectrafit.project.uncertainty import Sigma

MANUAL: Final = Path(__file__).resolve().parents[1] / "docs" / "manual" / "fit.md"
SEEDS: Final = 60
NOISE: Final = 0.01
AXIS: Final = np.linspace(-4.0, 4.0, 121)
PEAK: Final = GaussianPeak(
    id="p",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=0.05),
    sigma=ParameterSpec(value=1.1, min=0.01),
)
MODEL: Final = FitModel(components=(PEAK,))
POSITION: Final = qualified(PEAK, "center")


def _fits(axis_error: float, *, given: bool) -> list[FitResult]:
    """Fit a Gaussian of width 1 whose axis values scatter.

    Returns:
        list[FitResult]: One fit per seed.
    """
    fits: list[FitResult] = []
    for seed in range(SEEDS):
        rng = np.random.default_rng([28, seed])
        true = AXIS + rng.normal(0.0, axis_error, AXIS.size)
        y = np.exp(-0.5 * true**2) + rng.normal(0.0, NOISE, AXIS.size)
        data = FitData(
            x=tuple(AXIS.tolist()),
            y=tuple(y.tolist()),
            sigma=(NOISE,) * AXIS.size if given else None,
            axis_unit="1",
            value_unit="1",
        )
        fits.append(fit_spectrum(FitRequest(model=MODEL, data=data)))
    return fits


def _held(fits: list[FitResult]) -> float:
    """Give the share of 68 % intervals that hold the true position, 0.

    Returns:
        float: The share.
    """
    held = 0
    for fit in fits:
        (center,) = [p.value for p in fit.outcome.parameters if p.name == POSITION]
        sigma = fit.sigmas.of(POSITION).sigma
        assert isinstance(sigma, Sigma)
        held += abs(center) <= sigma.value
    return held / len(fits)


def _warned(fits: list[FitResult]) -> int:
    return sum(
        "chi2_inconsistent_with_sigma" in {w.kind for w in fit.shown_warnings} for fit in fits
    )


def test_errors_of_the_axis_make_the_error_bars_too_small() -> None:
    exact, scattered = _fits(0.0, given=True), _fits(0.05, given=True)
    assert _held(exact) > 0.55
    assert _held(scattered) < 0.45
    assert _warned(exact) <= 2
    assert _warned(scattered) == SEEDS


def test_without_errors_of_the_signal_no_chi_square_can_warn() -> None:
    assert _warned(_fits(0.05, given=False)) == 0


@pytest.mark.structural
def test_the_manual_says_that_the_axis_is_taken_as_exact() -> None:
    text = " ".join(MANUAL.read_text(encoding="utf-8").split())
    assert "SpectraFit takes the values of the axis as exact." in text
    assert "the error bars of a fit are too small" in text
    assert "This works only if you give the errors of the signal." in text
