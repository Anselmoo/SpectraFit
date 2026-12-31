"""Numeric cross-check lens: model-free chord-baseline area, height and FWHM.

The numbers are checked against the analytic Gaussian (area ``h * sigma * sqrt(2 pi)``, FWHM
``2 sqrt(2 ln 2) sigma``) on the synthetic Gaussian-on-linear generator, the area sigma against
the spread over seeded noise draws, and the lens text and the overlap flag directly. The
comparison with the fit reads the area and its sigma from it (`FitResult.derived`), which has them
from spectrafit-core.
"""

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spectrafit.assess.lenses.cross_check import (
    DEFAULT_CROSS_CHECK_SETTINGS,
    CrossCheckError,
    CrossCheckRow,
    CrossCheckSettings,
    FittedQuantity,
    NumericCrossCheck,
    chord_peak,
    fitted_quantities,
    numeric_cross_check,
)
from spectrafit.fitting import FitData, FitRequest, TrfSettings, fit_spectrum
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import (
    ArctanStep,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
)
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.scenarios import PeakSuite, peak_suite
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSignal, SyntheticSpec

GAUSS_FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))
AREA_RTOL = 0.005
DRAWS = 1000
COVERAGE_MIN = 0.95


def _gaussian(cid: str, height: float, centre: float, sigma: float) -> GaussianPeak:
    return GaussianPeak(
        id=cid,
        amplitude=ParameterSpec(value=height, min=0.0),
        center=ParameterSpec(value=centre),
        sigma=ParameterSpec(value=sigma, min=1e-3),
    )


def _gaussian_on_line(  # noqa: PLR0913  # one keyword per generator knob
    *,
    height: float = 100.0,
    centre: float = 20.0,
    sigma: float = 2.0,
    slope: float = 0.5,
    intercept: float = 10.0,
    noise: float = 1.0,
    seed: int = 0,
    phase: float = 0.0,
) -> SyntheticSignal:
    """Generate one Gaussian on a linear baseline at 10 points per FWHM.

    Returns:
        SyntheticSignal: Noisy values, their sigma and the clean curve.
    """
    step = GAUSS_FWHM * sigma / 10.0
    lo = phase * step
    n = math.floor((2.0 * centre - lo) / step) + 1
    model = FitModel(
        components=(
            _gaussian("p1", height, centre, sigma),
            LinearBackground(
                id="bg", slope=ParameterSpec(value=slope), intercept=ParameterSpec(value=intercept)
            ),
        )
    )
    spec = SyntheticSpec(
        axis=AxisGrid(lo=lo, hi=lo + (n - 1) * step, n=n, unit="eV"),
        model=model,
        noise=GaussianNoise(sigma=noise),
        seed=seed,
        value_unit="a.u.",
    )
    return generate(spec)


def _fit(signal: SyntheticSignal, *, clean: bool = False) -> FitResult:
    y = signal.clean if clean else signal.values
    sigma = None if clean else signal.sigma
    data = FitData(x=signal.axis, y=y, sigma=sigma, axis_unit="1", value_unit="1")
    return fit_spectrum(FitRequest(model=signal.spec.model, data=data))


def _rows(lens: NumericCrossCheck, component: str) -> dict[str, CrossCheckRow]:
    return {row.quantity: row for row in lens.rows if row.component == component}


@settings(max_examples=30, deadline=None)
@given(
    slope=st.floats(min_value=-5.0, max_value=5.0),
    phase=st.floats(min_value=0.0, max_value=0.999),
    sigma=st.floats(min_value=0.5, max_value=4.0),
)
def test_chord_area_equals_the_analytic_area_at_10_points_per_fwhm(
    slope: float, phase: float, sigma: float
) -> None:
    signal = _gaussian_on_line(slope=slope, phase=phase, sigma=sigma, centre=12.0 * sigma)
    lens = numeric_cross_check(_fit(signal, clean=True))
    area = _rows(lens, "p1")["area"]
    assert area.numeric == pytest.approx(100.0 * sigma * math.sqrt(2.0 * math.pi), rel=AREA_RTOL)


def test_chord_peak_area_is_the_trapezoid_minus_the_chord() -> None:
    x = np.cumsum(np.r_[0.0, np.random.default_rng(0).uniform(0.05, 0.15, 200)])
    y = 3.0 + 0.2 * x + 50.0 * np.exp(-0.5 * ((x - x.mean()) / 1.0) ** 2)
    peak = chord_peak(x, y, None)
    chord = y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])
    assert peak.area == pytest.approx(float(np.trapezoid(y - chord, x)), rel=1e-12)
    assert peak.area_sigma is None


def test_area_sigma_is_the_linear_propagation_of_the_data_sigma() -> None:
    signal = _gaussian_on_line()
    x = np.asarray(signal.axis)
    clean = np.asarray(signal.clean)
    sigma = np.full(x.size, 2.0)
    rng = np.random.default_rng(11)
    areas = [chord_peak(x, clean + rng.normal(0.0, 2.0, x.size), sigma).area for _ in range(4000)]
    predicted = chord_peak(x, clean, sigma).area_sigma
    assert predicted is not None
    assert float(np.std(areas, ddof=1)) == pytest.approx(predicted, rel=0.05)


def _horizontal_level_fwhm(x: np.ndarray, y: np.ndarray, centre: int) -> float | None:
    """Measure a width at the level halfway between the peak value and the left knot.

    Returns:
        float | None: Distance of the two crossings of that horizontal level; None when the
            level is not crossed on both sides.
    """
    level = 0.5 * (y[centre] + y[0])
    lower = np.flatnonzero(y[:centre] < level)
    upper = np.flatnonzero(y[centre:] < level)
    if lower.size == 0 or upper.size == 0:
        return None
    left = int(lower[-1])
    right = centre + int(upper[0])
    xl = x[left] + (level - y[left]) * (x[left + 1] - x[left]) / (y[left + 1] - y[left])
    xr = x[right - 1] + (level - y[right - 1]) * (x[right] - x[right - 1]) / (
        y[right] - y[right - 1]
    )
    return float(xr - xl)


@pytest.mark.parametrize("slope", [0.0, 2.0, 8.0])
def test_fwhm_is_measured_at_half_height_above_the_chord(slope: float) -> None:
    signal = _gaussian_on_line(slope=slope, sigma=1.5, centre=18.0)
    lens = numeric_cross_check(_fit(signal, clean=True))
    rows = _rows(lens, "p1")
    assert rows["fwhm"].numeric == pytest.approx(GAUSS_FWHM * 1.5, rel=0.002)
    assert rows["height"].numeric == pytest.approx(100.0, rel=0.002)


@pytest.mark.parametrize("slope", [1.0, 8.0])
def test_a_horizontal_level_through_one_knot_misses_on_a_steep_baseline(slope: float) -> None:
    signal = _gaussian_on_line(slope=slope, sigma=1.5, centre=18.0)
    peak = numeric_cross_check(_fit(signal, clean=True)).peaks[0]
    assert peak.window is not None
    window = slice(peak.window.lo_index, peak.window.hi_index + 1)
    x, y = np.asarray(signal.axis)[window], np.asarray(signal.clean)[window]
    chord = y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])
    truth = GAUSS_FWHM * 1.5
    horizontal = _horizontal_level_fwhm(x, y, int(np.argmax(y - chord)))
    assert horizontal is None or abs(horizontal / truth - 1.0) > 0.01
    assert peak.measured is not None
    assert peak.measured.fwhm == pytest.approx(truth, rel=0.002)


@settings(max_examples=50, deadline=None)
@given(
    width=st.floats(min_value=0.3, max_value=30.0),
    centre=st.floats(min_value=2.0, max_value=8.0),
    slope=st.floats(min_value=-20.0, max_value=20.0),
)
def test_the_half_height_is_always_crossed_inside_the_window(
    width: float, centre: float, slope: float
) -> None:
    x = np.linspace(0.0, 10.0, 101)
    y = 5.0 + slope * x + 10.0 * np.exp(-0.5 * ((x - centre) / width) ** 2)
    peak = chord_peak(x, y, None)
    assert 0.0 < peak.fwhm <= 10.0
    assert peak.height > 0.0


def test_overlapping_chord_windows_are_flagged_not_compared() -> None:
    signal = peak_suite(PeakSuite(n_peaks=2, snr=100.0, min_separation_fwhm=0.8), seed=2)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    lens = numeric_cross_check(fit_spectrum(FitRequest(model=signal.spec.model, data=data)))
    assert len(lens.rows) == 6
    assert all(r.status == "not_applicable" and r.reason == "OVERLAP" for r in lens.rows)
    assert lens.applicable_fraction == 0.0


def test_isolated_peaks_have_disjoint_windows() -> None:
    signal = peak_suite(PeakSuite(n_peaks=3, snr=50.0, min_separation_fwhm=6.0), seed=0)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    lens = numeric_cross_check(fit_spectrum(FitRequest(model=signal.spec.model, data=data)))
    assert [p.component for p in lens.peaks] == ["p1", "p2", "p3"]
    windows = [(p.window.x_lo, p.window.x_hi) for p in lens.peaks if p.window is not None]
    assert len(windows) == 3
    assert all(a[1] < b[0] for a, b in itertools.pairwise(windows))
    assert all(r.reason != "OVERLAP" for r in lens.rows)
    assert lens.applicable_fraction == 1.0


def test_fitted_and_numeric_areas_agree_within_2_sigma_in_95_percent_of_draws() -> None:
    r"""The rate over 1000 seeded draws of three isolated peaks, with the areas the fit derived.

    The criterion can be met: were the two areas independent, the rate would be
    :math:`P(|z| \le 2) = 0.9545`. They share the data and the fit is the efficient estimate, so
    the variance of the difference is :math:`\sigma_n^2 - \sigma_f^2`, not their sum, and the rate
    can only be higher. The chord leaves out about 0.2 % of the area, against a chord sigma of
    about 5 %. The binomial standard error of the rate is 0.4 %; measured 0.9637.
    """
    hits = 0
    total = 0
    for seed in range(DRAWS):
        signal = peak_suite(PeakSuite(n_peaks=3, snr=50.0, min_separation_fwhm=6.0), seed=seed)
        data = FitData(
            x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
        )
        lens = numeric_cross_check(fit_spectrum(FitRequest(model=signal.spec.model, data=data)))
        for row in lens.rows:
            if row.quantity == "area" and row.z is not None:
                total += 1
                hits += abs(row.z) <= DEFAULT_CROSS_CHECK_SETTINGS.z_threshold
    assert total == 3 * DRAWS
    assert hits / total >= COVERAGE_MIN


def test_the_lens_reads_the_fitted_quantities_from_the_fit() -> None:
    """Value and sigma of each row are those of `FitResult.derived`, never formed again."""
    result = _fit(_gaussian_on_line(noise=1.0, seed=4))
    rows = _rows(numeric_cross_check(result), "p1")
    assert {d.quantity for d in result.derived} == set(rows)
    for derived in result.derived:
        assert isinstance(derived.sigma, Sigma)
        row = rows[derived.quantity]
        assert (row.fitted, row.fitted_sigma) == (derived.value, derived.sigma.value)
    assert rows["area"].status == "consistent"
    assert rows["area"].z is not None
    assert (rows["height"].reason, rows["fwhm"].reason) == ("NO_SIGMA", "NO_SIGMA")


def test_a_wrong_model_of_the_line_shape_is_inconsistent() -> None:
    """A Lorentzian fitted to a Gaussian carries tails the data lack, and the area row says so."""
    signal = _gaussian_on_line(noise=0.5, seed=3)
    shape = LorentzianPeak(
        id="p1",
        amplitude=ParameterSpec(value=100.0, min=0.0),
        center=ParameterSpec(value=20.0),
        sigma=ParameterSpec(value=2.0, min=1e-3),
    )
    line = tuple(c for c in signal.spec.model.components if c.id != "p1")
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    fraction = CrossCheckSettings(version="wide-1", window_fraction=0.05, z_threshold=2.0)
    result = fit_spectrum(FitRequest(model=FitModel(components=(*line, shape)), data=data))
    row = _rows(numeric_cross_check(result, settings=fraction), "p1")["area"]
    assert row.status == "inconsistent"
    assert row.z is not None
    assert row.z > 2.0


def test_a_fitted_quantity_without_a_sigma_keeps_its_value() -> None:
    """A fit stopped on its way derives values without sigma: shown, not compared."""
    signal = _gaussian_on_line(noise=1.0, seed=4)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    far = signal.spec.model.model_copy(
        update={
            "components": tuple(
                _gaussian("p1", 20.0, 25.0, 6.0) if c.id == "p1" else c
                for c in signal.spec.model.components
            )
        }
    )
    stopped = fit_spectrum(
        FitRequest(model=far, data=data, settings=TrfSettings(iteration_limit=1))
    )
    assert not stopped.stationarity.passed
    given_values = fitted_quantities(stopped)
    assert [q.quantity for q in given_values] == ["height", "area", "fwhm"]
    assert {q.sigma for q in given_values} == {None}
    for row in numeric_cross_check(stopped).rows:
        assert row.fitted is not None
        assert row.z is None
        assert row.status in {"not_compared", "not_applicable"}


def test_a_quantity_the_engine_did_not_derive_is_left_out() -> None:
    """A derived value of None has nothing to compare: ``NO_FITTED_VALUE``."""
    result = _fit(_gaussian_on_line(noise=1.0, seed=4))
    bare = result.model_copy(
        update={
            "derived": tuple(
                d.model_copy(update={"value": None, "sigma": NoSigma(reason="not_estimated")})
                if d.quantity == "area"
                else d
                for d in result.derived
            )
        }
    )
    assert [q.quantity for q in fitted_quantities(bare)] == ["height", "fwhm"]


def test_a_given_fitted_area_is_compared_by_its_combined_sigma() -> None:
    signal = _gaussian_on_line(noise=1.0, seed=4)
    result = _fit(signal)
    numeric = _rows(numeric_cross_check(result), "p1")["area"]
    assert numeric.numeric is not None
    assert numeric.numeric_sigma is not None
    near = FittedQuantity(component="p1", quantity="area", value=numeric.numeric, sigma=1.0)
    far = FittedQuantity(
        component="p1",
        quantity="area",
        value=numeric.numeric + 50.0 * numeric.numeric_sigma,
        sigma=1.0,
    )
    consistent = _rows(numeric_cross_check(result, fitted=(near,)), "p1")["area"]
    assert consistent.status == "consistent"
    assert consistent.z == pytest.approx(0.0, abs=1e-12)
    inconsistent = _rows(numeric_cross_check(result, fitted=(far,)), "p1")["area"]
    assert inconsistent.status == "inconsistent"
    combined = math.hypot(1.0, numeric.numeric_sigma)
    assert inconsistent.z == pytest.approx(50.0 * numeric.numeric_sigma / combined, rel=1e-12)


def test_without_a_fitted_value_the_row_is_not_compared() -> None:
    lens = numeric_cross_check(_fit(_gaussian_on_line(seed=5)), fitted=())
    for row in _rows(lens, "p1").values():
        assert row.status == "not_compared"
        assert row.reason == "NO_FITTED_VALUE"
        assert row.fitted is None
        assert row.z is None


def test_a_fitted_value_without_sigma_is_not_compared() -> None:
    result = _fit(_gaussian_on_line(seed=6))
    given_value = FittedQuantity(component="p1", quantity="height", value=100.0, sigma=None)
    row = _rows(numeric_cross_check(result, fitted=(given_value,)), "p1")["height"]
    assert row.status == "not_compared"
    assert row.reason == "NO_SIGMA"
    assert row.fitted == 100.0


def _assert_text(text: str) -> None:
    assert "chord" in text
    assert "fitted value is primary" in text


@settings(max_examples=25, deadline=None)
@given(
    offset=st.floats(min_value=-100.0, max_value=100.0),
    sigma=st.one_of(st.none(), st.floats(min_value=0.01, max_value=10.0)),
    quantity=st.sampled_from(["area", "height", "fwhm"]),
    separation=st.sampled_from([0.8, 6.0]),
)
def test_every_lens_and_row_text_names_the_chord_and_the_fitted_value_as_primary(
    offset: float, sigma: float | None, quantity: str, separation: float
) -> None:
    signal = peak_suite(PeakSuite(n_peaks=2, snr=80.0, min_separation_fwhm=separation), seed=1)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=signal.spec.model, data=data))
    given_value = FittedQuantity.model_validate(
        {"component": "p1", "quantity": quantity, "value": 300.0 + offset, "sigma": sigma}
    )
    lens = numeric_cross_check(result, fitted=(given_value,))
    _assert_text(lens.text())
    for row in lens.rows:
        _assert_text(row.text())
    assert lens.label == "model-free, chord baseline, check only"


def test_applicable_fraction_counts_peaks_the_lens_can_check() -> None:
    fwhm = GAUSS_FWHM * 2.0
    model = FitModel(
        components=(
            _gaussian("p1", 100.0, 6.0 * fwhm, 2.0),
            _gaussian("p2", 100.0, 6.8 * fwhm, 2.0),
            _gaussian("p3", 100.0, 14.0 * fwhm, 2.0),
        )
    )
    n = 18 * 10 + 1
    spec = SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=18.0 * fwhm, n=n, unit="eV"),
        model=model,
        noise=GaussianNoise(sigma=1.0),
        seed=3,
        value_unit="a.u.",
    )
    lens = numeric_cross_check(_fit(generate(spec)))
    assert lens.applicable_fraction == pytest.approx(1.0 / 3.0)
    assert {r.component for r in lens.rows if r.reason == "OVERLAP"} == {"p1", "p2"}
    assert "1 of 3 peaks" in lens.text()


def test_a_model_without_peaks_has_no_applicable_fraction() -> None:
    x = tuple(float(v) for v in np.arange(50) * 0.1)
    data = FitData(
        x=x, y=tuple(1.0 + 0.1 * v for v in x), sigma=(0.1,) * 50, axis_unit="1", value_unit="1"
    )
    model = FitModel(
        components=(
            LinearBackground(
                id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=1.0)
            ),
        )
    )
    lens = numeric_cross_check(fit_spectrum(FitRequest(model=model, data=data)))
    assert lens.rows == ()
    assert lens.applicable_fraction is None


def test_a_window_cut_by_the_axis_end_is_not_applicable() -> None:
    signal = _gaussian_on_line(centre=4.0, sigma=2.0)
    lens = numeric_cross_check(_fit(signal))
    assert all(r.reason == "WINDOW_TRUNCATED" for r in lens.rows)
    assert lens.applicable_fraction == 0.0


def test_a_step_is_not_a_peak_and_is_left_out() -> None:
    signal = _gaussian_on_line(seed=7)
    step = ArctanStep(
        id="edge",
        amplitude=ParameterSpec(value=5.0),
        center=ParameterSpec(value=30.0),
        sigma=ParameterSpec(value=1.0),
    )
    model = FitModel(components=(*signal.spec.model.components, step))
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    lens = numeric_cross_check(fit_spectrum(FitRequest(model=model, data=data)))
    assert {r.component for r in lens.rows} == {"p1"}


def test_the_lens_never_changes_the_stored_result() -> None:
    result = _fit(_gaussian_on_line(seed=8))
    before = result.model_dump_json()
    first = numeric_cross_check(result)
    assert numeric_cross_check(result) == first
    assert result.model_dump_json() == before
    assert first.settings == DEFAULT_CROSS_CHECK_SETTINGS


def test_the_half_width_is_read_between_the_last_two_points_of_a_window() -> None:
    """Only the end points lie below half height: 6 is crossed at 0.6 and 3.4."""
    peak = chord_peak([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 10.0, 12.0, 10.0, 0.0], None)
    assert peak.height == pytest.approx(12.0, rel=1e-12)
    assert peak.fwhm == pytest.approx(2.8, rel=1e-12)


def test_a_window_below_its_chord_is_refused_as_no_peak() -> None:
    with pytest.raises(CrossCheckError, match="no point of the window lies above the chord"):
        chord_peak([0.0, 1.0, 2.0, 3.0], [5.0, 1.0, 1.0, 5.0], None)


def test_a_masked_point_does_not_count_in_the_cross_check() -> None:
    signal = _gaussian_on_line()
    spike = int(np.argmin(np.abs(np.asarray(signal.axis) - 20.0))) + 1
    values = np.asarray(signal.values).copy()
    fits: list[FitResult] = []
    for height in (0.0, 1000.0):
        values[spike] += height
        data = FitData(
            x=signal.axis,
            y=tuple(values.tolist()),
            sigma=signal.sigma,
            masked=(spike,),
            axis_unit="1",
            value_unit="1",
        )
        fits.append(fit_spectrum(FitRequest(model=signal.spec.model, data=data)))
    without, with_spike = (_rows(numeric_cross_check(fit), "p1") for fit in fits)
    assert with_spike == without
    assert with_spike["height"].numeric == pytest.approx(100.0, abs=5.0)
