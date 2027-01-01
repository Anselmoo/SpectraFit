r"""The zero of an energy-loss axis from the elastic line, on invented spectra.

The oracle of the line fit is a plain fit for single RIXS spectra: one Gaussian, written with its
area, no background and no weights, fitted by MINPACK to the points strictly inside a half width
around the highest sample of the line. With the same window and model our centre must be the same.
Deliberate differences, each with a test: a background under the line, a zero with an uncertainty,
and a threshold in units of the noise.

Can the centre meet its interval? The bound is the Cramer-Rao variance
:math:`2 s \sigma^2 d / (\sqrt\pi A^2)` for constant noise. For height 400, width 0.12 eV, step
0.02 eV and noise 10 it gives a standard error of 1.30 meV. A free slope under the line takes a
part of that information: over a window of four widths the Fisher matrix of all five parameters
gives 1.4 meV, which is the number our sigma must meet. So the test can ask for the pull to be
standard normal. Over 200 seeds the mean pull has a standard error of 0.071 and its deviation one
of 0.050; both are asked for within four.
"""

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.optimize import leastsq
from scipy.stats import chi2 as chi2_distribution
from tests.prep_signals import SOURCE, prepared
from tests.read_fixtures import refusal

from spectrafit.fitting.run import fit_data_from_signal, fit_spectrum
from spectrafit.fitting.seed import NoiseEstimate, PeakFinding, PeakStart, find_peaks
from spectrafit.fitting.types import FitRequest, FitResult
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.modules import loss_axis
from spectrafit.modules.loss_axis import (
    ELASTIC_LINE,
    ElasticSearch,
    LineFit,
    chi2_is_excessive,
    find_elastic_line,
    fit_line,
    line_candidates,
    loss_spectrum,
)
from spectrafit.project import RawSignal, content_hash
from spectrafit.project.conditions import Condition
from spectrafit.project.metadata import COUNTS_DECLARATION, Metadata

type Vector = npt.NDArray[np.float64]

ENERGY: Vector = np.linspace(292.0, 302.0, 501)
INCIDENT = 300.0
SEEDS = 200
PLAIN = FitModel(
    components=(
        GaussianPeak(
            id="line",
            amplitude=ParameterSpec(value=400.0),
            center=ParameterSpec(value=INCIDENT),
            sigma=ParameterSpec(value=0.12, min=0.01),
        ),
    )
)


def line(center: float, height: float, width: float = 0.12) -> Vector:
    """Give a Gaussian on the test axis.

    Returns:
        Vector: The values.
    """
    return height * np.exp(-0.5 * ((ENERGY - center) / width) ** 2)


def spectrum(
    values: Vector,
    sigma: Vector | None = None,
    *,
    incident: float | None = INCIDENT,
    unit: str = "eV",
) -> RawSignal:
    """Build a spectrum over emitted energy.

    Returns:
        RawSignal: The spectrum, with its incident energy unless that is None.
    """
    known = (
        () if incident is None else (Condition(name="incident_energy", value=incident, unit="eV"),)
    )
    return RawSignal(
        axis=ENERGY,
        values=values,
        sigma=sigma,
        axis_unit=unit,
        value_unit="counts",
        source=SOURCE,
        conditions=known,
    )


def counted(mean: Vector, seed: int = 1, *, incident: float | None = INCIDENT) -> RawSignal:
    """Draw counts with the sigma a counts declaration gives.

    Returns:
        RawSignal: The spectrum.
    """
    values = np.random.default_rng(seed).poisson(mean).astype(np.float64)
    return spectrum(values, np.sqrt(np.maximum(values, 1.0)), incident=incident)


def kinds(fit: LineFit) -> set[str]:
    """Name the warnings of a line.

    Returns:
        set[str]: Their kinds.
    """
    return {warning.kind for warning in fit.warnings}


def plain_center(x: Vector, y: Vector, half: float) -> tuple[float, float]:
    """Fit one Gaussian to the elastic line, without background and weights.

    Returns:
        tuple[float, float]: The highest sample, where the window sits, and the fitted centre.
    """
    top = int(np.argmax(y))
    near = np.abs(x - x[top]) < half

    def misfit(p: Vector) -> Vector:
        curve = (
            p[2] / (math.sqrt(2.0 * math.pi) * p[0]) * np.exp(-0.5 * ((x[near] - p[1]) / p[0]) ** 2)
        )
        return y[near] - curve

    best, _ = leastsq(misfit, [0.15, x[top], y[top]], xtol=1e-14, ftol=1e-14)
    return float(x[top]), float(best[1])


@pytest.mark.parametrize("seed", range(5))
def test_the_centre_is_that_of_the_plain_fit(seed: int) -> None:
    """Same window, no background, no weights: the same least-squares problem."""
    noise = np.random.default_rng(seed).normal(0.0, 5.0, ENERGY.size)
    values = line(299.93, 700.0) + line(297.0, 300.0, 0.3) + noise
    top, expected = plain_center(ENERGY, values, 0.75)
    start = PeakStart(index=0, center=top, height=700.0, prominence=1.0, sigma=0.15)
    fit = fit_line(spectrum(values), start, (top - 0.75, top + 0.75), "none")
    assert fit.center == pytest.approx(expected, abs=1e-7)
    assert "no_sigma" in kinds(fit)


def test_a_slope_under_the_line_moves_the_centre_only_without_a_background() -> None:
    """Deliberate difference: the plain fit has no background."""
    values = line(300.0, 400.0) + 60.0 * (ENERGY - 292.0)
    _, plain = plain_center(ENERGY, values, 0.75)
    ours = find_elastic_line(spectrum(values, np.full(ENERGY.size, 5.0)))
    assert abs(plain - 300.0) > 0.01
    assert ours.center == pytest.approx(300.0, abs=1e-7)


def _information_bound(lower: float, upper: float, noise: float) -> float:
    """Give the Cramer-Rao bound of the centre from the Fisher matrix at the truth.

    Returns:
        float: For height 400, centre 300 and width 0.12 on a linear background in the window.
    """
    x = ENERGY[(lower < ENERGY) & (upper > ENERGY)] - 300.0
    shape = np.exp(-0.5 * (x / 0.12) ** 2)
    slopes = (
        400.0 * shape * x / 0.12**2,
        shape,
        400.0 * shape * x**2 / 0.12**3,
        x,
        np.ones(x.size),
    )
    jacobian = np.column_stack(slopes) / noise
    return math.sqrt(float(np.linalg.inv(jacobian.T @ jacobian)[0, 0]))


def test_the_uncertainty_of_the_zero_is_honest_and_at_the_bound() -> None:
    """Pulls are standard normal and the sigma is that of the Cramer-Rao bound."""
    pulls, sigmas = [], []
    rng = np.random.default_rng(20261222)
    for _ in range(SEEDS):
        values = line(300.0, 400.0) + 50.0 + rng.normal(0.0, 10.0, ENERGY.size)
        fit = find_elastic_line(spectrum(values, np.full(ENERGY.size, 10.0)))
        assert fit.center_sigma is not None
        pulls.append((fit.center - 300.0) / fit.center_sigma)
        sigmas.append(fit.center_sigma)
    least = math.sqrt(2.0 * 0.12 * 10.0**2 * 0.02 / (math.sqrt(math.pi) * 400.0**2))
    bound = _information_bound(fit.lower, fit.upper, noise=10.0)
    assert least < bound < 1.15 * least
    assert float(np.median(sigmas)) == pytest.approx(bound, rel=0.02)
    assert abs(float(np.mean(pulls))) < 4.0 / math.sqrt(SEEDS)
    assert abs(float(np.std(pulls, ddof=1)) - 1.0) < 4.0 / math.sqrt(2.0 * SEEDS)


def test_a_loss_is_positive_and_the_zero_carries_its_sigma() -> None:
    """The feature 3 eV below the elastic line comes out at +3 eV; nothing is resampled."""
    signal = counted(line(299.9, 500.0) + line(296.9, 2000.0, 0.3) + 20.0)
    made = loss_spectrum(signal, find_elastic_line(signal))
    loss = made.signal.axis
    assert (np.diff(loss) > 0.0).all()
    assert loss[np.argmax(made.signal.values)] == pytest.approx(3.0, abs=0.1)
    assert np.array_equal(made.signal.values, signal.values[::-1])
    assert np.array_equal(loss, made.zero.center - ENERGY[::-1])
    stored = {condition.name: condition for condition in made.signal.conditions}
    assert stored[ELASTIC_LINE].value == made.zero.center
    assert stored[ELASTIC_LINE].sigma == made.zero.center_sigma
    assert stored[ELASTIC_LINE].unit == "eV"
    assert "incident_energy" in stored
    assert made.signal.parents == (content_hash(signal),)
    assert made.signal.operation.name == "loss_axis"
    assert kinds(made.zero) == set()


def test_points_keep_their_mask_and_contributions_in_the_new_order() -> None:
    """What belongs to a point goes with it; a masked spike is not taken for the elastic line."""
    values = line(300.0, 500.0) + 20.0
    values[480] = 1e6
    signal = prepared(
        ENERGY,
        values,
        sigma=np.sqrt(values),
        masked=(3, 480),
        n_contrib=tuple(range(2, 503)),
        birge=np.arange(501) + 1.0,
    )
    made = loss_spectrum(signal, find_elastic_line(signal)).signal
    assert made.masked == (20, 497)
    assert made.n_contrib == tuple(range(502, 1, -1))
    assert made.birge is not None
    assert made.birge.tolist() == list(range(501, 0, -1))
    assert made.sigma is not None
    assert np.array_equal(made.sigma, np.sqrt(values)[::-1])


def test_a_falling_axis_gives_the_same_loss() -> None:
    """A detector whose energy falls with the pixel changes nothing."""
    rising = counted(line(300.0, 500.0) + 20.0)
    assert rising.sigma is not None
    falling = RawSignal(
        axis=ENERGY[::-1],
        values=rising.values[::-1],
        sigma=rising.sigma[::-1],
        axis_unit="eV",
        value_unit="counts",
        source=SOURCE,
        conditions=rising.conditions,
        metadata=Metadata(items=(COUNTS_DECLARATION,)),
    )
    one, two = (loss_spectrum(s, find_elastic_line(s)).signal for s in (rising, falling))
    assert np.array_equal(one.axis, two.axis)
    assert np.array_equal(one.values, two.values)
    assert two.metadata.items == (COUNTS_DECLARATION,)


def test_the_elastic_line_is_the_highest_energy_not_the_highest_peak() -> None:
    """A weak elastic line beside a loss feature ten times as strong."""
    signal = counted(line(300.0, 200.0) + line(298.5, 2000.0, 0.2) + 20.0)
    assert find_elastic_line(signal).center == pytest.approx(300.0, abs=0.03)


def test_without_an_incident_energy_the_choice_is_marked() -> None:
    """The rule alone cannot tell a missing elastic line."""
    mean = line(300.0, 500.0) + 20.0
    assert "elastic_line_assumed" in kinds(find_elastic_line(counted(mean, incident=None)))
    stated = find_elastic_line(counted(mean, incident=None), ElasticSearch(expected=300.0))
    assert "elastic_line_assumed" not in kinds(stated)


def test_a_missing_elastic_line_is_not_replaced_by_another() -> None:
    """The peak 3 eV away is out of reach of the incident energy."""
    signal = counted(line(297.0, 2000.0, 0.3) + 20.0)
    problem, _ = refusal(lambda: find_elastic_line(signal))
    assert "within 2 of 300" in problem
    wide = find_elastic_line(signal, ElasticSearch(max_offset=3.5))
    assert wide.center == pytest.approx(297.0, abs=0.05)
    assert "off_incident_energy" in kinds(wide)


def test_an_elastic_line_on_the_flank_of_a_strong_line_is_found() -> None:
    """A dip of a few hundred counts between them is enough; the ripples of the flank are not."""
    signal = counted(line(300.0, 800.0) + line(299.3, 2500.0, 0.24) + 20.0)
    assert find_elastic_line(signal).center == pytest.approx(300.0, abs=0.03)


def test_noise_and_a_flat_spectrum_have_no_elastic_line() -> None:
    """Also the ripples on a strong broad line do not count as one."""
    assert "no peak" in refusal(lambda: find_elastic_line(counted(np.full(501, 50.0))))[0]
    flat = spectrum(np.full(501, 7.0), np.ones(501))
    assert "no peak" in refusal(lambda: find_elastic_line(flat))[0]
    broad = counted(line(296.0, 40000.0, 1.0) + 5.0, incident=None)
    assert find_elastic_line(broad).center == pytest.approx(296.0, abs=0.05)


def test_a_neighbour_cuts_the_window() -> None:
    """The window ends halfway to the next peak and says so."""
    signal = counted(line(300.0, 800.0) + line(299.2, 800.0) + 20.0)
    fit = find_elastic_line(signal, ElasticSearch(half_window=1.5))
    assert fit.lower == pytest.approx(299.6, abs=0.03)
    assert fit.upper == pytest.approx(301.5, abs=0.03)
    assert "neighbour_in_window" in kinds(fit)


def test_a_hidden_neighbour_gives_a_poor_fit_and_a_larger_sigma() -> None:
    """A shoulder without a dip: the sigma grows by the root of the reduced chi-squared."""
    signal = counted(line(300.0, 20000.0) + line(299.75, 8000.0) + 20.0)
    clean = find_elastic_line(counted(line(300.0, 20000.0) + 20.0))
    fit = find_elastic_line(signal)
    assert "poor_fit" in kinds(fit)
    assert "poor_fit" not in kinds(clean)
    assert fit.reduced_chi2 is not None
    assert fit.center_sigma is not None
    assert clean.center_sigma is not None
    assert fit.center_sigma > 0.5 * math.sqrt(fit.reduced_chi2) * clean.center_sigma


def test_a_line_narrower_than_its_points_is_marked() -> None:
    """Gaussian width 0.4 steps against 6 steps."""
    signal = spectrum(line(300.0, 900.0, 0.008) + 20.0, np.full(501, 5.0))
    assert "undersampled" in kinds(find_elastic_line(signal, ElasticSearch(half_window=0.2)))


@pytest.mark.parametrize(("background", "needed"), [("linear", 6), ("constant", 5), ("none", 4)])
def test_a_window_needs_one_point_more_than_the_model_has_parameters(
    background: str, needed: int
) -> None:
    """At the number the fit runs, one below it is refused; the ends do not belong to it."""
    signal = spectrum(line(300.0, 900.0, 0.03) + 20.0, np.full(501, 5.0))
    start = PeakStart(index=400, center=300.0, height=900.0, prominence=900.0, sigma=0.03)
    kind = ElasticSearch.model_validate({"background": background}).background
    first = 400 - needed // 2
    low = float(ENERGY[first]) - 0.01
    fit = fit_line(signal, start, (low, low + 0.02 * needed), kind)
    assert fit.points == needed
    problem, _ = refusal(lambda: fit_line(signal, start, (low, low + 0.02 * (needed - 1)), kind))
    assert f"holds {needed - 1} points" in problem
    assert f"needs {needed}" in problem


def test_the_ends_of_a_window_are_not_fitted() -> None:
    """Both ends on a sample: 21 samples from end to end, 19 fitted."""
    signal = spectrum(line(300.0, 900.0, 0.06) + 20.0, np.full(501, 5.0))
    start = PeakStart(index=400, center=300.0, height=900.0, prominence=900.0, sigma=0.06)
    fit = fit_line(signal, start, (float(ENERGY[390]), float(ENERGY[410])))
    assert fit.points == 19


def test_ripples_on_top_of_a_strong_band_are_no_peaks() -> None:
    """Counts scatter by 200 on the band and by 2 beside it, where the noise level is read."""
    band = 20000.0 * (np.tanh((ENERGY - 294.0) / 0.1) - np.tanh((ENERGY - 297.0) / 0.1))
    signal = counted(band + 5.0)
    sigma = signal.sigma
    assert sigma is not None
    everywhere = NoiseEstimate(sigma=float(np.median(sigma)), n_used=501)
    assert len(find_peaks(ENERGY, signal.values, noise=everywhere).peaks) > 5
    (only,) = line_candidates(signal, PeakFinding())
    assert 294.0 < only.center < 297.0


def test_a_window_without_a_line_is_refused() -> None:
    """Noise alone gives no zero."""
    start = PeakStart(index=100, center=295.0, height=30.0, prominence=30.0, sigma=0.1)
    signal = counted(np.full(501, 50.0))
    assert "no line" in refusal(lambda: fit_line(signal, start, (294.5, 295.5)))[0]


def test_an_endpoint_that_is_not_stationary_gives_no_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """The success flag of the engine is never enough alone."""
    signal = counted(20.0 + line(INCIDENT, 400.0))
    assert find_elastic_line(signal).center == pytest.approx(INCIDENT, abs=0.02)

    def stopped_early(request: FitRequest) -> FitResult:
        fit = fit_spectrum(request)
        check = fit.stationarity
        moved = check.model_copy(update={"passed": False, "predicted_decrease": 1e3 * check.tau})
        return fit.model_copy(update={"stationarity": moved})

    monkeypatch.setattr(loss_axis, "fit_spectrum", stopped_early)
    assert stopped_early(FitRequest(model=PLAIN, data=fit_data_from_signal(signal))).outcome.success
    assert "no line" in refusal(lambda: find_elastic_line(signal))[0]


def test_refusals_of_the_loss_axis() -> None:
    """Wrong unit, the zero of another spectrum, and a loss axis made twice."""
    signal = counted(line(300.0, 500.0) + 20.0)
    zero = find_elastic_line(signal)
    pixels = spectrum(signal.values, signal.sigma, unit="pixel")
    assert "pixel" in refusal(lambda: find_elastic_line(pixels))[0]
    assert "pixel" in refusal(lambda: loss_spectrum(pixels, zero))[0]
    other = counted(line(300.0, 500.0) + 20.0, seed=2)
    assert "not in this spectrum" in refusal(lambda: loss_spectrum(other, zero))[0]
    done = loss_spectrum(signal, zero).signal
    assert "already" in refusal(lambda: find_elastic_line(done))[0]
    masked = prepared(ENERGY, signal.values, masked=tuple(range(500)))
    assert "two unmasked points" in refusal(lambda: find_elastic_line(masked))[0]


def test_a_line_fit_keeps_its_centre_in_its_window() -> None:
    """A hand-written zero outside its window is refused."""
    fit = find_elastic_line(counted(line(300.0, 500.0) + 20.0))
    with pytest.raises(ValidationError, match="inside its window"):
        LineFit.model_validate({**fit.model_dump(), "center": fit.upper})


@pytest.mark.parametrize("dof", [1, 2, 5, 30, 1000])
def test_the_limit_of_a_large_chi_squared(dof: int) -> None:
    """Against the exact distribution: refused at one in 5000, accepted at one in 100."""
    assert not chi2_is_excessive(float(chi2_distribution.isf(0.01, dof)), dof)
    assert chi2_is_excessive(float(chi2_distribution.isf(0.0002, dof)), dof)


@given(shift=st.floats(min_value=-50.0, max_value=50.0), scale=st.floats(0.1, 1000.0))
def test_the_zero_moves_with_the_axis_and_not_with_the_counts(shift: float, scale: float) -> None:
    """Shifting the energies shifts the centre; scaling values and sigma leaves it."""
    values = line(299.8, 500.0) + 20.0 + 3.0 * np.sin(7.0 * np.arange(501.0))
    base = spectrum(values, np.full(501, 3.0), incident=None)
    moved = RawSignal(
        axis=ENERGY + shift,
        values=values * scale,
        sigma=np.full(501, 3.0 * scale),
        axis_unit="eV",
        value_unit="counts",
        source=SOURCE,
    )
    one, two = find_elastic_line(base), find_elastic_line(moved)
    assert two.center - shift == pytest.approx(one.center, abs=1e-6)
    assert two.center_sigma == pytest.approx(one.center_sigma, rel=1e-4)


def test_the_settings_of_the_peak_search_are_used() -> None:
    signal = counted(line(300.0, 500.0) + line(296.0, 2000.0) + 20.0)
    assert len(line_candidates(signal, PeakFinding())) == 2
    (strongest,) = line_candidates(signal, PeakFinding(max_peaks=1))
    assert strongest.center == pytest.approx(296.0, abs=0.05)
