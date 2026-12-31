"""Residual diagnostics of a stored fit: Q-Q, normality, autocorrelation, flags.

The statistics are checked against scipy (Jarque-Bera, the chi-squared tail, the normal
quantiles) and against an independent loop for the Ljung-Box sum; the flag rates against seeded
fits of the scenarios G1 to G3 (false alarms) and G7 (AR(1) noise, detection).
"""

import functools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy import stats

from spectrafit.assess.lenses import residual_vector
from spectrafit.assess.lenses.residuals import (
    DEFAULT_THRESHOLDS,
    QQ_PAIRS,
    DiagnosticThresholds,
    ResidualDiagnostics,
    jarque_bera,
    residual_diagnostics,
)
from spectrafit.fitting import FitData, FitRequest, TrfSettings, fit_spectrum
from spectrafit.fitting.autocorrelation import chi2_tail, lag_count, ljung_box
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.synthetic.scenarios import ScenarioName, scenario

REPLICATES = 200
FALSE_ALARM_MAX = 0.03
DETECTION_MIN = 0.90


@functools.cache
def _scenario_fit(name: ScenarioName, replicate: int, *, weighted: bool = True) -> FitResult:
    """Fit one seeded replicate of a scenario, started at the truth.

    Returns:
        FitResult: The fit, with the true sigma when weighted.
    """
    signal = scenario(name, replicate=replicate)
    data = FitData(
        x=signal.axis,
        y=signal.values,
        sigma=signal.sigma if weighted else None,
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=signal.spec.model, data=data))


def test_jarque_bera_equals_scipys() -> None:
    values = np.random.default_rng(7).standard_t(df=5, size=300)
    ours = jarque_bera(values)
    theirs = stats.jarque_bera(values)
    assert ours.statistic == pytest.approx(float(theirs.statistic), rel=1e-10)
    assert ours.p_value == pytest.approx(float(theirs.pvalue), rel=1e-9, abs=1e-15)
    assert ours.skewness == pytest.approx(float(stats.skew(values)), rel=1e-10)
    assert ours.excess_kurtosis == pytest.approx(float(stats.kurtosis(values)), rel=1e-10)


@given(
    st.floats(min_value=0.0, max_value=400.0, allow_nan=False),
    st.integers(min_value=1, max_value=60),
)
def test_chi2_tail_equals_scipys(statistic: float, dof: int) -> None:
    expected = float(stats.chi2.sf(statistic, dof))
    assert chi2_tail(statistic, dof) == pytest.approx(expected, rel=1e-9, abs=1e-300)


def _ljung_box_loop(values: list[float], lags: int) -> tuple[float, float]:
    """Sum the Ljung-Box statistic term by term in plain Python.

    Returns:
        tuple[float, float]: The statistic and the lag-1 autocorrelation.
    """
    n = len(values)
    mean = sum(values) / n
    e = [v - mean for v in values]
    c0 = sum(v * v for v in e)
    r = [sum(e[t] * e[t + k] for t in range(n - k)) / c0 for k in range(1, lags + 1)]
    q = n * (n + 2) * sum(r[k - 1] ** 2 / (n - k) for k in range(1, lags + 1))
    return float(q), float(r[0])


def test_ljung_box_equals_a_term_by_term_sum_and_scipys_tail() -> None:
    rng = np.random.default_rng(11)
    noise = rng.normal(size=250)
    values = noise + 0.3 * np.roll(noise, 1)
    result = ljung_box(values, 10)
    q, r1 = _ljung_box_loop([float(v) for v in values], 10)
    assert result.statistic == pytest.approx(q, rel=1e-10)
    assert result.lag1 == pytest.approx(r1, rel=1e-10)
    assert result.p_value == pytest.approx(float(stats.chi2.sf(q, 10)), rel=1e-9)


def test_the_lag_count_is_a_fifth_of_the_points_capped_at_the_threshold() -> None:
    assert [lag_count(n) for n in (3, 9, 10, 49, 50, 401)] == [1, 1, 2, 9, 10, 10]
    assert lag_count(401, 4) == 4


def test_qq_pairs_are_normal_quantiles_against_sorted_residuals() -> None:
    result = _scenario_fit("G1", 0)
    section = residual_diagnostics(result)
    n = section.n_points
    assert n == 401
    assert len(section.qq) == QQ_PAIRS
    first, last = section.qq[0], section.qq[-1]
    assert first.theoretical == pytest.approx(float(stats.norm.ppf(0.5 / n)), rel=1e-9)
    assert last.theoretical == pytest.approx(float(stats.norm.ppf((n - 0.5) / n)), rel=1e-9)
    samples = [pair.sample for pair in section.qq]
    assert samples == sorted(samples)
    theory = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    ordered = np.sort(residual_vector(result).array())
    expected = float(np.max(np.abs(ordered - theory)))
    assert section.qq_max_deviation == pytest.approx(expected, rel=1e-9)
    assert samples[0] == ordered[0]
    assert samples[-1] == ordered[-1]


def test_a_fit_that_did_not_converge_still_gets_the_section() -> None:
    signal = scenario("G1", replicate=3)
    start = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=10.0, min=0.0),
                center=ParameterSpec(value=30.0),
                sigma=ParameterSpec(value=8.0, min=0.1),
            ),
        )
    )
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    request = FitRequest(model=start, data=data, settings=TrfSettings(iteration_limit=1))
    result = fit_spectrum(request)
    assert not result.outcome.success
    section = residual_diagnostics(result)
    assert section.status == "computed"
    assert section.normality is not None
    assert section.autocorrelation is not None
    assert section.qq


def test_a_fit_whose_residuals_cannot_be_formed_gets_a_reasoned_section() -> None:
    result = _scenario_fit("G1", 0)
    data = result.request.data
    sparse = data.model_copy(update={"masked": tuple(range(2, len(data.x)))})
    request = result.request.model_copy(update={"data": sparse})
    section = residual_diagnostics(result.model_copy(update={"request": request}))
    assert section.status == "not_available"
    assert section.reason == "too_few_points"
    assert section.normality is None
    assert section.qq == ()


@pytest.mark.parametrize("name", ["G1", "G2", "G3"])
def test_false_alarm_rate_per_flag_is_at_most_three_percent(name: ScenarioName) -> None:
    sections = [residual_diagnostics(_scenario_fit(name, r)) for r in range(REPLICATES)]
    assert all(section.status == "computed" for section in sections)
    for flag in ("NON_NORMAL", "AUTOCORRELATED", "UNWEIGHTED"):
        alarms = sum(flag in section.flags for section in sections)
        assert alarms <= FALSE_ALARM_MAX * REPLICATES, (name, flag, alarms)


def test_ar1_noise_at_rho_one_half_is_detected_in_ninety_percent() -> None:
    sections = [residual_diagnostics(_scenario_fit("G7", r)) for r in range(REPLICATES)]
    detected = sum("AUTOCORRELATED" in section.flags for section in sections)
    assert detected >= DETECTION_MIN * REPLICATES
    lag1 = np.mean([s.autocorrelation.lag1 for s in sections if s.autocorrelation is not None])
    assert 0.4 < lag1 < 0.6


def test_a_new_threshold_version_re_evaluates_the_stored_run_without_rewriting_it() -> None:
    result = _scenario_fit("G7", 0)
    stored = result.model_dump_json()
    current = residual_diagnostics(result)
    p = current.autocorrelation.p_value if current.autocorrelation is not None else 1.0
    strict = DiagnosticThresholds(
        version="residual-diagnostics-test", normality_alpha=0.005, autocorrelation_alpha=p / 2
    )
    again = residual_diagnostics(result, thresholds=strict)
    assert "AUTOCORRELATED" in current.flags
    assert "AUTOCORRELATED" not in again.flags
    assert current.thresholds.version == DEFAULT_THRESHOLDS.version
    assert again.thresholds.version == "residual-diagnostics-test"
    assert again.autocorrelation == current.autocorrelation
    assert result.model_dump_json() == stored


def test_an_unweighted_fit_is_normalised_by_rms_and_flagged() -> None:
    section = residual_diagnostics(_scenario_fit("G1", 0, weighted=False))
    assert section.normalised == "by_rms"
    assert section.flags[0] == "UNWEIGHTED"
    weighted = residual_diagnostics(_scenario_fit("G1", 0))
    assert weighted.normalised == "sigma"
    assert "UNWEIGHTED" not in weighted.flags


def test_flags_that_do_not_follow_from_the_numbers_are_refused() -> None:
    section = residual_diagnostics(_scenario_fit("G7", 0))
    forged = section.model_dump() | {"flags": ()}
    with pytest.raises(ValidationError, match="do not follow"):
        ResidualDiagnostics.model_validate(forged)


def test_a_section_round_trips_through_json() -> None:
    section = residual_diagnostics(_scenario_fit("G3", 1))
    assert ResidualDiagnostics.model_validate_json(section.model_dump_json()) == section
