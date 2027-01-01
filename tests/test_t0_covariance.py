"""The T0 covariance on every fit (never NaN).

Covered here: every `FitResult` carries a T0 covariance or a typed reason for its absence; scaled or
absolute is explicit in the result. The oracle is a linear model, whose finite-difference Jacobian
is exact: T0 must equal ``s^2 (X^T X)^-1`` and the closed-form HC0 sandwich that the test forms
independently (only the implementation is barred from forming ``J^T J``). A scaled covariance at a
zero residual is refused (`zero_residual`), as the profile refuses it (`zero_sigma`); absolute
scaling keeps its covariance.
"""

import json
import math
from collections.abc import Callable, Mapping

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError
from tests.uncertainty_fixtures import core_evaluate, result_at, uncertainty_at

from spectrafit.assess import profile_likelihood
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import TAU_DEFAULT, linearise
from spectrafit.fitting.stationarity import check_stationarity, held_names, stationarity_from
from spectrafit.fitting.t0 import (
    CHI2_Z_LIMIT,
    CONDITION_LIMIT,
    METHOD_ID,
    RCOND,
    t0_from,
    t0_uncertainty,
)
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    component_by_id,
    parameter_names,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import (
    Covariance,
    CovarianceScaling,
    NoCovariance,
    NoSigma,
    NoSigmaReason,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
)

X = np.linspace(0.0, 10.0, 41)

# Tolerances set from the measured deviation (about 75x it), not chosen to pass; each fails on
# a sigma bias of 0.1 %, which the 1e-2 they replace let through.
UNIT_INVARIANCE_REL = 1e-8
"""y against 1e-6 y with sigma scaled: measured max relative deviation 1.35e-10."""
WIDE_BOX_REL = 1e-7
"""A box far from an amplitude of 500 against the free fit: measured 1.31e-9 (6 seeds)."""
GENEROUS_BOX_REL = 1e-5
"""An interior amplitude in [0, 1e6] against the free fit: measured 1.36e-7 (24 cases)."""
_BG = LinearBackground(id="bg", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0))
SLOPE, INTERCEPT = qualified(_BG, "slope"), qualified(_BG, "intercept")


def _line_model(*, slope_vary: bool = True) -> FitModel:
    return FitModel(
        components=(
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=1.0, vary=slope_vary),
                intercept=ParameterSpec(value=0.0),
            ),
        )
    )


def _line_evaluate(x: np.ndarray) -> Callable[[Mapping[str, float]], Vector]:
    def evaluate(values: Mapping[str, float]) -> Vector:
        return values[SLOPE] * x + values[INTERCEPT]

    return evaluate


def _noisy_line(
    *, seed: int = 3, sigma: float | None = 0.5, true_sd: float = 0.5
) -> tuple[FitModel, FitData, dict[str, float]]:
    """Return a line model, noisy data and the least-squares endpoint."""
    rng = np.random.default_rng(seed)
    y = 2.0 * X + 1.0 + rng.normal(0.0, true_sd, X.size)
    design = np.column_stack([X, np.ones_like(X)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    data = FitData(
        x=tuple(X),
        y=tuple(y),
        sigma=None if sigma is None else tuple(np.full(X.size, sigma)),
        axis_unit="1",
        value_unit="1",
    )
    return _line_model(), data, {SLOPE: float(slope), INTERCEPT: float(intercept)}


def _t0_line(
    data: FitData, values: Mapping[str, float], scaling: CovarianceScaling | None = None
) -> UncertaintyResult:
    model = _line_model()
    return t0_uncertainty(
        _line_evaluate(np.asarray(data.x)),
        model,
        data,
        values,
        scaling=scaling,
    )


def _twin_model(*, centre2: float = 50.0) -> FitModel:
    def gaussian(cid: str, centre: float) -> GaussianPeak:
        return GaussianPeak(
            id=cid,
            amplitude=ParameterSpec(value=50.0, min=0.0),
            center=ParameterSpec(value=centre),
            sigma=ParameterSpec(value=4.0, min=0.1),
        )

    return FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0)),
            gaussian("g1", 50.0),
            gaussian("g2", centre2),
        )
    )


def _twin_fixture(*, seed: int = 1) -> tuple[FitModel, FitData, dict[str, float]]:
    model = _twin_model()
    axis = np.linspace(0.0, 100.0, 401)
    truth = {name: spec.value for name, spec in parameter_specs(model)}
    clean = core_evaluate(
        model, FitData(x=tuple(axis), y=tuple(axis), axis_unit="1", value_unit="1"), truth
    )
    rng = np.random.default_rng(seed)
    y = clean + rng.normal(0.0, 1.0, axis.size)
    return (
        model,
        FitData(
            x=tuple(axis),
            y=tuple(y),
            sigma=tuple(np.ones_like(axis)),
            axis_unit="1",
            value_unit="1",
        ),
        truth,
    )


def _sigma_of(result: UncertaintyResult) -> dict[str, float | NoSigmaReason]:
    out: dict[str, float | NoSigmaReason] = {}
    for parameter in result.parameters:
        sigma = parameter.sigma
        out[parameter.name] = sigma.value if isinstance(sigma, Sigma) else sigma.reason
    return out


def _t0(result: UncertaintyResult) -> T0Diagnostics:
    assert isinstance(result.diagnostics, T0Diagnostics)
    return result.diagnostics


def _matrix(cov: Covariance) -> np.ndarray:
    return np.array([[0.0 if v is None else v for v in row] for row in cov.matrix])


def _n(model: FitModel, component_id: str, parameter: str) -> str:
    return qualified(component_by_id(model, component_id), parameter)


def _single(model: FitModel) -> str:
    """Return the one parameter name of a one-parameter model."""
    (name,) = parameter_names(model)
    return name


def test_every_fit_result_carries_t0_or_a_typed_reason() -> None:
    model, data, _ = _twin_fixture()
    request = FitRequest(model=model, data=data)
    result = fit_spectrum(request)
    assert result.uncertainty.method == "t0_covariance"
    names = tuple(p.name for p in result.outcome.parameters)
    assert tuple(p.name for p in result.uncertainty.parameters) == names
    assert isinstance(result.uncertainty.covariance, (Covariance, NoCovariance))
    for parameter in result.uncertainty.parameters:
        assert isinstance(parameter.sigma, (Sigma, NoSigma))
    # a result with no uncertainty cannot be built at all
    with pytest.raises(ValidationError, match="uncertainty"):
        FitResult.model_validate(result.model_dump(exclude={"uncertainty"}))


def test_a_real_fit_has_a_covariance_close_to_the_engines() -> None:
    model, data, values = _noisy_line()
    result = fit_spectrum(FitRequest(model=model, data=data))
    assert isinstance(result.uncertainty.covariance, Covariance)
    assert result.uncertainty.verdict.status == "unflagged"
    assert result.uncertainty.verdict.passed == ("chi2_consistent_with_sigma",)
    sigma = _sigma_of(result.uncertainty)
    for parameter in result.outcome.parameters:
        assert parameter.engine_sigma is not None
        # the engine's stderr is absolute with sigma, as T0's default rule is
        assert sigma[parameter.name] == pytest.approx(parameter.engine_sigma, rel=1e-4)
    assert values  # the least-squares endpoint exists


def test_scaling_is_explicit_in_the_result() -> None:
    _, data, values = _noisy_line(sigma=0.5)
    default = _t0(_t0_line(data, values))
    assert (default.scaling, default.scaling_rule) == (
        "absolute",
        "absolute_with_sigma_scaled_without",
    )
    scaled = _t0(_t0_line(data, values, "scaled"))
    assert (scaled.scaling, scaled.scaling_rule) == ("scaled", "explicit")
    absolute = _t0(_t0_line(data, values, "absolute"))
    assert (absolute.scaling, absolute.scaling_rule) == ("absolute", "explicit")

    _, bare, bare_values = _noisy_line(sigma=None)
    without = _t0(_t0_line(bare, bare_values))
    assert (without.scaling, without.scaling_rule) == (
        "scaled",
        "absolute_with_sigma_scaled_without",
    )

    methods = {
        p.sigma.method
        for r in (_t0_line(data, values), _t0_line(data, values, "scaled"))
        for p in r.parameters
        if isinstance(p.sigma, Sigma)
    }
    assert methods == {"t0_covariance_absolute", "t0_covariance_scaled"}


def test_the_constants_are_the_measured_ones() -> None:
    assert (METHOD_ID, RCOND, CONDITION_LIMIT, CHI2_Z_LIMIT) == (
        "t0-svd-covariance",
        1e-8,
        1e3,
        3.2905,
    )


def _oracle(data: FitData, values: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (``(X^T W X)^-1``, HC0 sandwich, ``s^2``) of the weighted linear model."""
    x = np.asarray(data.x)
    sigma = np.ones_like(x) if data.sigma is None else np.asarray(data.sigma)
    design = np.column_stack([x, np.ones_like(x)]) / sigma[:, None]
    residual = (np.asarray(data.y) - (values[SLOPE] * x + values[INTERCEPT])) / sigma
    bread = np.linalg.inv(design.T @ design)
    meat = design.T @ np.diag(residual**2) @ design
    s2 = float(residual @ residual) / (x.size - 2)
    return bread, bread @ meat @ bread, s2


@pytest.mark.parametrize("sigma", [0.5, None])
def test_t0_equals_the_closed_form_of_a_linear_model(sigma: float | None) -> None:
    _, data, values = _noisy_line(sigma=sigma)
    bread, sandwich, s2 = _oracle(data, values)
    result = _t0_line(data, values)
    assert isinstance(result.covariance, Covariance)
    expected = bread if sigma is not None else s2 * bread
    assert result.covariance.names == (SLOPE, INTERCEPT)
    np.testing.assert_allclose(_matrix(result.covariance), expected, rtol=1e-6)
    diagnostics = _t0(result)
    assert isinstance(diagnostics.sandwich, Covariance)
    np.testing.assert_allclose(_matrix(diagnostics.sandwich), sandwich, rtol=1e-6)
    assert diagnostics.s2 == pytest.approx(s2, rel=1e-9)
    assert diagnostics.dof == X.size - 2
    assert diagnostics.rank == 2


def test_scaled_multiplies_the_absolute_covariance_by_s2() -> None:
    _, data, values = _noisy_line(sigma=0.5)
    bread, _, s2 = _oracle(data, values)
    result = _t0_line(data, values, "scaled")
    assert isinstance(result.covariance, Covariance)
    np.testing.assert_allclose(_matrix(result.covariance), s2 * bread, rtol=1e-6)


def test_hc0_never_sets_sigma() -> None:
    # heteroscedastic noise under a constant claimed sigma: the sandwich differs from the model
    rng = np.random.default_rng(5)
    y = 2.0 * X + 1.0 + rng.normal(0.0, 1.0, X.size) * (0.1 + X)
    data = FitData(
        x=tuple(X), y=tuple(y), sigma=tuple(np.full(X.size, 1.0)), axis_unit="1", value_unit="1"
    )
    design = np.column_stack([X, np.ones_like(X)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    values = {SLOPE: float(slope), INTERCEPT: float(intercept)}
    result = _t0_line(data, values)
    assert isinstance(result.covariance, Covariance)
    diagnostics = _t0(result)
    assert isinstance(diagnostics.sandwich, Covariance)
    sigma = _sigma_of(result)
    model_sd = np.sqrt(np.diag(_matrix(result.covariance)))
    robust_sd = np.sqrt(np.diag(_matrix(diagnostics.sandwich)))
    assert [sigma[SLOPE], sigma[INTERCEPT]] == pytest.approx(model_sd, rel=1e-12)
    assert not np.allclose(model_sd, robust_sd, rtol=0.05)  # the sandwich really is different
    assert diagnostics.sandwich_kind == "hc0"


def test_absolute_without_sigma_is_no_covariance_not_an_error() -> None:
    _, data, values = _noisy_line(sigma=None)
    result = _t0_line(data, values, "absolute")
    assert result.covariance == NoCovariance(reason="absolute_without_sigma")
    assert set(_sigma_of(result).values()) == {"no_covariance"}
    assert result.verdict.status == "not_defensible"
    assert "no_covariance" in result.verdict.reasons
    assert _t0(result).scaling == "absolute"


def test_active_bound_and_excluded_parameters_get_no_sigma_and_leave_the_covariance() -> None:
    # an absent peak (amplitude 0 at its lower bound) and a width pressed on its lower bound
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=3.0)),
            GaussianPeak(
                id="absent",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=5.0),
                sigma=ParameterSpec(value=1.0, min=0.1),
            ),
            GaussianPeak(
                id="narrow",
                amplitude=ParameterSpec(value=2.0, min=0.0),
                center=ParameterSpec(value=2.0),
                sigma=ParameterSpec(value=1.0, min=0.5),
            ),
        )
    )
    axis = np.linspace(0.0, 10.0, 81)
    data = FitData(
        x=tuple(axis),
        y=tuple(np.full(axis.size, 3.0)),
        sigma=tuple(np.full(axis.size, 0.1)),
        axis_unit="1",
        value_unit="1",
    )
    bg_c = _n(model, "bg", "c")
    absent = {p: _n(model, "absent", p) for p in ("amplitude", "center", "sigma")}
    narrow = {p: _n(model, "narrow", p) for p in ("amplitude", "center", "sigma")}
    values = {
        bg_c: 3.0,
        absent["amplitude"]: 0.0,
        absent["center"]: 5.0,
        absent["sigma"]: 1.0,
        narrow["amplitude"]: 0.4,
        narrow["center"]: 2.0,
        narrow["sigma"]: 0.5,
    }
    result = uncertainty_at(model, data, values)
    reasons = _sigma_of(result)
    assert reasons[absent["amplitude"]] == "at_bound"
    assert reasons[absent["center"]] == "excluded"
    assert reasons[absent["sigma"]] == "excluded"
    assert reasons[narrow["sigma"]] == "at_bound"
    assert isinstance(result.covariance, Covariance)
    assert result.covariance.names == (bg_c, narrow["amplitude"], narrow["center"])
    diagnostics = _t0(result)
    assert set(diagnostics.at_bound) == {absent["amplitude"], narrow["sigma"]}
    assert set(diagnostics.excluded) == {absent["center"], absent["sigma"]}
    assert "parameter_at_bound" in result.verdict.reasons
    assert result.verdict.status == "warning"


def test_rank_deficient_jacobian_gives_no_covariance_and_rank_deficient_verdict() -> None:
    model, data, truth = _twin_fixture()
    """Two equal Gaussians: every peak parameter is unidentified, the background is not.

    T0 withholds per parameter: the six peak parameters share the null space,
    the background's share is rounding, so it alone keeps a sigma.
    """
    result = uncertainty_at(model, data, truth)
    assert result.covariance == NoCovariance(reason="rank_deficient")
    sigmas = _sigma_of(result)
    background = sigmas.pop(_n(model, "bg", "c"))
    assert isinstance(background, float)
    assert background > 0.0
    assert set(sigmas.values()) == {"rank_deficient"}
    assert "rank_deficient" in result.verdict.reasons
    assert result.verdict.status == "not_defensible"
    diagnostics = _t0(result)
    assert diagnostics.rank < 7
    assert diagnostics.condition_number is None
    assert isinstance(diagnostics.sandwich, NoCovariance)


def test_a_zero_column_is_rank_deficient() -> None:
    model = _line_model()
    data = FitData(
        x=(0.0, 0.0, 0.0, 0.0),
        y=(1.0, 1.0, 1.0, 1.0),
        sigma=(1.0,) * 4,
        axis_unit="1",
        value_unit="1",
    )
    result = t0_uncertainty(_line_evaluate(np.zeros(4)), model, data, {SLOPE: 0.0, INTERCEPT: 1.0})
    assert result.covariance == NoCovariance(reason="rank_deficient")


def test_a_nearly_singular_pair_is_ill_conditioned_not_rank_deficient() -> None:
    model = _twin_model()
    _, data, truth = _twin_fixture()
    values = {**truth, _n(model, "g2", "center"): 53.0}
    result = uncertainty_at(model, data, values)
    diagnostics = _t0(result)
    assert isinstance(result.covariance, Covariance)
    assert diagnostics.condition_number is not None
    assert diagnostics.condition_number > CONDITION_LIMIT
    assert "ill_conditioned" in result.verdict.reasons
    assert "rank_deficient" not in result.verdict.reasons


def test_a_failed_stationarity_check_is_named_in_the_verdict() -> None:
    model, data, values = _noisy_line()
    lin = linearise(
        _line_evaluate(X), model, data, {SLOPE: values[SLOPE] + 0.5, INTERCEPT: values[INTERCEPT]}
    )
    check = stationarity_from(lin)
    assert not check.passed
    assert "non_stationary_endpoint" in t0_from(lin, stationarity=check).verdict.reasons
    unchecked = t0_from(lin).verdict.reasons
    assert "non_stationary_endpoint" not in unchecked
    assert "stationarity_not_checked" in unchecked


def test_the_library_door_checks_the_endpoint_it_is_given() -> None:
    """``t0_uncertainty`` at a point 2 sigma off the optimum names it."""
    model, data, values = _noisy_line()
    optimum = t0_uncertainty(_line_evaluate(X), model, data, values)
    assert optimum.verdict.reasons == ()
    assert optimum.verdict.status == "unflagged"
    sigma = _sigma_of(optimum)[INTERCEPT]
    assert isinstance(sigma, float)
    off = {**values, INTERCEPT: values[INTERCEPT] + 2.0 * sigma}
    result = t0_uncertainty(_line_evaluate(X), model, data, off)
    assert "non_stationary_endpoint" in result.verdict.reasons
    assert result.verdict.status == "warning"


def test_an_endpoint_that_cannot_be_checked_is_named_not_passed() -> None:
    """Without sigma and with ``dof <= 0`` the check cannot run; the verdict says so."""
    model = _line_model()
    data = FitData(x=(0.0, 1.0), y=(1.0, 3.5), axis_unit="1", value_unit="1")
    result = t0_uncertainty(
        _line_evaluate(np.array([0.0, 1.0])), model, data, {SLOPE: 2.0, INTERCEPT: 1.0}
    )
    assert "stationarity_not_checked" in result.verdict.reasons
    assert result.verdict.status != "unflagged"


def _noise_line(
    sigma_claimed: float, *, scaling: CovarianceScaling | None = None
) -> UncertaintyResult:
    x = np.linspace(0.0, 10.0, 300)
    rng = np.random.default_rng(11)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 1.0, x.size)
    data = FitData(
        x=tuple(x),
        y=tuple(y),
        sigma=tuple(np.full(x.size, sigma_claimed)),
        axis_unit="1",
        value_unit="1",
    )
    design = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    return _t0_line(data, {SLOPE: float(slope), INTERCEPT: float(intercept)}, scaling)


def test_chi2_inconsistent_fires_on_sigma_scaled_by_three_and_not_on_true_sigma() -> None:
    true = _noise_line(1.0)
    assert abs(_t0(true).chi2_z or math.inf) < CHI2_Z_LIMIT
    assert "chi2_inconsistent_with_sigma" not in true.verdict.reasons
    for claimed in (3.0, 1.0 / 3.0):
        wrong = _noise_line(claimed)
        assert abs(_t0(wrong).chi2_z or 0.0) > CHI2_Z_LIMIT
        assert "chi2_inconsistent_with_sigma" in wrong.verdict.reasons
        assert wrong.verdict.status == "warning"
    # scaled covariance does not take sigma as truth, so it makes no such claim
    scaled = _noise_line(3.0, scaling="scaled")
    assert _t0(scaled).chi2_z is None
    assert "chi2_inconsistent_with_sigma" not in scaled.verdict.reasons


def test_chi2_z_is_the_wilson_hilferty_statistic() -> None:
    result = _noise_line(1.0)
    diagnostics = _t0(result)
    nu = diagnostics.dof
    a = 2.0 / (9.0 * nu)
    assert diagnostics.chi2 is not None
    expected = ((diagnostics.chi2 / nu) ** (1.0 / 3.0) - (1.0 - a)) / math.sqrt(a)
    assert diagnostics.chi2_z == pytest.approx(expected, rel=1e-12)


def test_non_finite_model_gives_model_not_finite() -> None:
    model = FitModel(
        components=(
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=1.0),
                intercept=ParameterSpec(value=0.0, vary=False),
            ),
        )
    )
    data = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(0.0, 1.0, 2.0, 3.0),
        sigma=(1.0,) * 4,
        axis_unit="1",
        value_unit="1",
    )

    def bad(values: Mapping[str, float]) -> Vector:
        return np.full(4, np.nan) * values[SLOPE]

    result = t0_uncertainty(bad, model, data, {SLOPE: 1.0, INTERCEPT: 0.0})
    assert result.covariance == NoCovariance(reason="model_not_finite")
    assert _sigma_of(result) == {SLOPE: "model_not_finite", INTERCEPT: "fixed"}
    assert result.verdict.status == "not_defensible"
    assert _t0(result).chi2 is None
    assert _t0(result).s2 is None


def test_an_overflowing_residual_gives_model_not_finite_not_an_error() -> None:
    model = _line_model()
    data = FitData(
        x=tuple(X),
        y=tuple(np.full(X.size, 1e200)),
        sigma=tuple(np.full(X.size, 1e-3)),
        axis_unit="1",
        value_unit="1",
    )
    result = t0_uncertainty(_line_evaluate(X), model, data, {SLOPE: 1.0, INTERCEPT: 0.0})
    assert result.covariance == NoCovariance(reason="model_not_finite")


def test_missing_parameter_names_are_a_caller_error() -> None:
    model, data, _ = _noisy_line()
    with pytest.raises(ValueError, match="missing"):
        t0_uncertainty(_line_evaluate(X), model, data, {SLOPE: 1.0})


def test_no_dof_with_sigma_keeps_absolute_and_s2_none() -> None:
    data = FitData(x=(0.0, 1.0), y=(1.0, 3.0), sigma=(0.5, 0.5), axis_unit="1", value_unit="1")
    result = t0_uncertainty(
        _line_evaluate(np.array([0.0, 1.0])), _line_model(), data, {SLOPE: 2.0, INTERCEPT: 1.0}
    )
    diagnostics = _t0(result)
    assert (diagnostics.scaling, diagnostics.dof, diagnostics.s2, diagnostics.chi2_z) == (
        "absolute",
        0,
        None,
        None,
    )
    assert isinstance(result.covariance, Covariance)
    assert all(isinstance(v, float) for v in _sigma_of(result).values())


def test_no_dof_without_sigma_has_no_covariance() -> None:
    data = FitData(x=(0.0, 1.0), y=(1.0, 3.5), axis_unit="1", value_unit="1")
    result = t0_uncertainty(
        _line_evaluate(np.array([0.0, 1.0])), _line_model(), data, {SLOPE: 2.0, INTERCEPT: 1.0}
    )
    assert result.covariance == NoCovariance(reason="no_dof")
    assert set(_sigma_of(result).values()) == {"no_dof"}
    assert _t0(result).s2 is None


def test_an_exact_fit_without_sigma_has_zero_sigma_not_a_zero_sigma_value() -> None:
    data = FitData(x=tuple(X), y=tuple(2.0 * X + 1.0), axis_unit="1", value_unit="1")
    result = _t0_line(data, {SLOPE: 2.0, INTERCEPT: 1.0})
    assert set(_sigma_of(result).values()) == {"zero_sigma"}
    assert "no_covariance" in result.verdict.reasons
    assert result.covariance == NoCovariance(reason="zero_residual")
    assert _t0(result).chi2 == 0.0
    assert _t0(result).s2 == 0.0


def test_a_zero_residual_is_not_reported_as_no_dof() -> None:
    # dof = 39 here: "no_dof" would be false; every variance is zero, which is its own reason
    data = FitData(x=tuple(X), y=tuple(2.0 * X + 1.0), axis_unit="1", value_unit="1")
    result = _t0_line(data, {SLOPE: 2.0, INTERCEPT: 1.0}, "scaled")
    assert _t0(result).dof > 0
    assert result.covariance == NoCovariance(reason="zero_residual")
    assert _t0(result).sandwich == NoCovariance(reason="zero_residual")


def test_every_free_parameter_at_a_bound_has_no_covariance() -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0, min=1.0)),))
    data = FitData(
        x=(0.0, 1.0, 2.0), y=(0.5, 0.5, 0.5), sigma=(1.0,) * 3, axis_unit="1", value_unit="1"
    )
    name = _single(model)
    result = t0_uncertainty(lambda v: np.full(3, v[name]), model, data, {name: 1.0})
    assert result.covariance == NoCovariance(reason="all_at_bound")
    assert _sigma_of(result) == {name: "at_bound"}


def test_a_model_with_no_free_parameter_has_no_covariance() -> None:
    model = FitModel(
        components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0, vary=False)),)
    )
    data = FitData(
        x=(0.0, 1.0, 2.0), y=(0.5, 0.5, 0.5), sigma=(1.0,) * 3, axis_unit="1", value_unit="1"
    )
    name = _single(model)
    result = t0_uncertainty(lambda v: np.full(3, v[name]), model, data, {name: 1.0})
    assert result.covariance == NoCovariance(reason="no_free_parameters")
    assert _sigma_of(result) == {name: "fixed"}


def test_masked_points_leave_the_covariance_and_the_dof() -> None:
    _, data, values = _noisy_line(sigma=0.5)
    masked = (3, 17)
    y = list(data.y)
    sigma = list(data.sigma or ())
    for i in masked:
        y[i], sigma[i] = math.nan, math.nan
    holed = FitData(
        x=data.x, y=tuple(y), sigma=tuple(sigma), masked=masked, axis_unit="1", value_unit="1"
    )
    keep = [i for i in range(X.size) if i not in masked]
    kept = FitData(
        x=tuple(X[keep]),
        y=tuple(np.asarray(data.y)[keep]),
        sigma=(0.5,) * len(keep),
        axis_unit="1",
        value_unit="1",
    )
    a, b = _t0_line(holed, values), _t0_line(kept, values)
    assert isinstance(a.covariance, Covariance)
    assert isinstance(b.covariance, Covariance)
    np.testing.assert_allclose(_matrix(a.covariance), _matrix(b.covariance), rtol=1e-9)
    assert _t0(a).dof == _t0(b).dof == len(keep) - 2


def test_linearise_reproduces_the_stationarity_check() -> None:
    for model, data, values in (
        _noisy_line(sigma=0.5),
        _noisy_line(sigma=None),
    ):
        shifted = {**values, SLOPE: values[SLOPE] + 0.3}
        evaluate = _line_evaluate(np.asarray(data.x))
        direct = check_stationarity(evaluate, model, data, shifted)
        via = stationarity_from(linearise(evaluate, model, data, shifted))
        assert via == direct
    twin, twin_data, truth = _twin_fixture()
    lin = linearise(lambda v: core_evaluate(twin, twin_data, v), twin, twin_data, truth)
    assert stationarity_from(lin) == check_stationarity(
        lambda v: core_evaluate(twin, twin_data, v), twin, twin_data, truth
    )
    assert lin.jacobian_array().shape == (len(twin_data.x), len(lin.plan))
    assert lin.weighted
    assert lin.dof == 401 - 7


def test_the_linearisation_zeroes_masked_rows() -> None:
    _, data, values = _noisy_line(sigma=0.5)
    y = list(data.y)
    sigma = list(data.sigma or ())
    y[4], sigma[4] = math.nan, math.nan
    holed = FitData(
        x=data.x, y=tuple(y), sigma=tuple(sigma), masked=(4,), axis_unit="1", value_unit="1"
    )
    lin = linearise(_line_evaluate(X), _line_model(), holed, values)
    assert not any(lin.jacobian[4])
    assert lin.residual[4] == 0.0
    assert lin.dof == X.size - 1 - 2


def _gaussian_line_model(specs: list[ParameterSpec]) -> FitModel:
    a, c, s, slope, intercept = specs
    return FitModel(
        components=(
            GaussianPeak(id="g", amplitude=a, center=c, sigma=s),
            LinearBackground(id="bg", slope=slope, intercept=intercept),
        )
    )


_PEAK = GaussianPeak(
    id="g",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=1.0),
    sigma=ParameterSpec(value=1.0),
)
AMPLITUDE, CENTER, WIDTH = (qualified(_PEAK, p) for p in ("amplitude", "center", "sigma"))


def _gaussian_line(values: Mapping[str, float], x: np.ndarray) -> Vector:
    with np.errstate(all="ignore"):
        z = (x - values[CENTER]) / values[WIDTH]
        return values[AMPLITUDE] * np.exp(-0.5 * z * z) + values[SLOPE] * x + values[INTERCEPT]


_FINITE = st.floats(min_value=-5.0, max_value=5.0, allow_nan=False)


class _Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    model: FitModel
    data: FitData
    values: dict[str, float]
    scaling: CovarianceScaling | None


@st.composite
def _spec_and_value(draw: st.DrawFn) -> tuple[ParameterSpec, float]:
    # a parameter spec and an endpoint value: free, fixed, bounded or exactly at a bound
    start = draw(_FINITE)
    lower = draw(st.one_of(st.none(), st.floats(min_value=-6.0, max_value=float(start))))
    upper = draw(st.one_of(st.none(), st.floats(min_value=float(start) + 0.5, max_value=7.0)))
    vary = draw(st.booleans())
    spec = ParameterSpec(value=start, min=lower, max=upper, vary=vary)
    where = draw(st.sampled_from(["start", "lower", "upper", "free"]))
    value = {"start": start, "lower": lower, "upper": upper, "free": draw(_FINITE)}[where]
    return spec, start if value is None else float(value)


@st.composite
def _cases(draw: st.DrawFn) -> _Case:
    drawn = [draw(_spec_and_value()) for _ in range(5)]
    model = _gaussian_line_model([spec for spec, _ in drawn])
    names = (AMPLITUDE, CENTER, WIDTH, SLOPE, INTERCEPT)
    values = {name: value for name, (_, value) in zip(names, drawn, strict=True)}
    n = draw(st.integers(min_value=2, max_value=12))
    x = np.linspace(0.0, 10.0, n)
    exact = draw(st.booleans())  # noise-free data reach rss == 0 on purpose
    clean = _gaussian_line(values, x)
    y = (
        clean
        if exact and np.all(np.isfinite(clean))
        else np.array([draw(st.floats(min_value=-1e3, max_value=1e3)) for _ in range(n)])
    )
    masked = tuple(sorted(draw(st.sets(st.integers(min_value=0, max_value=n - 1), max_size=n))))
    with_sigma = draw(st.booleans())
    sigma = np.array([draw(st.floats(min_value=1e-3, max_value=1e3)) for _ in range(n)])
    y = np.where(np.isin(np.arange(n), masked), np.nan, y)
    data = FitData(
        x=tuple(x),
        y=tuple(y),
        sigma=tuple(np.where(np.isin(np.arange(n), masked), np.nan, sigma)) if with_sigma else None,
        masked=masked,
        axis_unit="1",
        value_unit="1",
    )
    return _Case(
        model=model,
        data=data,
        values=values,
        scaling=draw(st.sampled_from([None, "absolute", "scaled"])),
    )


def _run(case: _Case) -> UncertaintyResult:
    x = np.asarray(case.data.x)
    return t0_uncertainty(
        lambda v: _gaussian_line(v, x),
        case.model,
        case.data,
        case.values,
        scaling=case.scaling,
    )


def _no_constants(token: str) -> float:
    message = f"non-finite number in the stored form: {token}"
    raise AssertionError(message)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_cases())
def test_t0_never_raises_and_never_emits_nan(case: _Case) -> None:
    result = _run(case)
    assert result.method == "t0_covariance"
    assert tuple(p.name for p in result.parameters) == tuple(
        n for n, _ in parameter_specs(case.model)
    )
    # the stored form holds no NaN or infinity anywhere
    json.loads(result.model_dump_json(), parse_constant=_no_constants)
    stored = result.model_dump(mode="python")
    assert "nan" not in json.dumps(stored, default=str).lower().replace("no_sigma", "")
    for parameter in result.parameters:
        assert math.isfinite(parameter.estimate)


def _good_result() -> FitResult:
    model, data, values = _noisy_line()
    return result_at(FitRequest(model=model, data=data), values)


def test_fit_result_refuses_uncertainty_of_other_parameters() -> None:
    good = _good_result()
    other_model = FitModel(components=(ConstantBackground(id="other", c=ParameterSpec(value=1.0)),))
    foreign = uncertainty_at(other_model, good.request.data, {_single(other_model): 1.0})
    with pytest.raises(ValidationError, match="uncertainty"):
        FitResult(
            request=good.request,
            outcome=good.outcome,
            stationarity=good.stationarity,
            warnings=good.warnings,
            uncertainty=foreign,
            sigmas=good.sigmas,
        )
    reversed_parameters = tuple(reversed(good.uncertainty.parameters))
    swapped = good.uncertainty.model_copy(update={"parameters": reversed_parameters})
    with pytest.raises(ValidationError, match="order"):
        FitResult.model_validate({**good.model_dump(), "uncertainty": swapped.model_dump()})


class _Outer(BaseModel):
    """A model that holds a fit result, as a result nested in another model is."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tag: str
    result: FitResult


type _Args = tuple[FitModel, FitData, dict[str, float], CovarianceScaling | None]


def _degenerate_cases() -> dict[str, _Args]:
    # one input per T0 branch: the reasons a parameter or a covariance can lack its value
    twin, twin_data, truth = _twin_fixture()
    line_model, line_data, line_values = _noisy_line(sigma=None)
    noisy_model, noisy_data, noisy_values = _noisy_line()
    line = {SLOPE: 2.0, INTERCEPT: 1.0}
    exact = FitData(x=tuple(X), y=tuple(2.0 * X + 1.0), axis_unit="1", value_unit="1")
    bound_model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=3.0)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=5.0),
                sigma=ParameterSpec(value=1.0, min=0.1),
            ),
        )
    )
    axis = np.linspace(0.0, 10.0, 21)
    flat = FitData(
        x=tuple(axis),
        y=tuple(np.full(axis.size, 3.0)),
        sigma=tuple(np.full(axis.size, 0.1)),
        axis_unit="1",
        value_unit="1",
    )
    dipped = FitData(
        x=flat.x,
        y=tuple(3.0 - 0.5 * np.exp(-0.5 * (axis - 5.0) ** 2)),
        sigma=flat.sigma,
        axis_unit="1",
        value_unit="1",
    )
    bound_values = dict(zip(parameter_names(bound_model), (3.0, 0.0, 5.0, 1.0), strict=True))
    y = list(noisy_data.y)
    sigma = list(noisy_data.sigma or ())
    y[2], sigma[2] = math.nan, math.nan
    holed = FitData(
        x=noisy_data.x, y=tuple(y), sigma=tuple(sigma), masked=(2,), axis_unit="1", value_unit="1"
    )
    return {
        "sigma": (noisy_model, noisy_data, noisy_values, None),
        "scaled": (noisy_model, noisy_data, noisy_values, "scaled"),
        "no_sigma_scaled": (line_model, line_data, line_values, None),
        "masked_nan": (noisy_model, holed, noisy_values, None),
        "fixed": (_line_model(slope_vary=False), noisy_data, line, None),
        "at_bound_excluded": (bound_model, dipped, bound_values, None),
        "no_dof": (
            _line_model(),
            FitData(x=(0.0, 1.0), y=(1.0, 3.0), axis_unit="1", value_unit="1"),
            line,
            None,
        ),
        "rank_deficient": (twin, twin_data, truth, None),
        "no_covariance": (line_model, line_data, line_values, "absolute"),
        "zero_sigma": (_line_model(), exact, line, None),
        "model_not_finite": (
            bound_model,
            flat,
            {**bound_values, _n(bound_model, "g", "sigma"): 0.0},
            None,
        ),
    }


def test_every_t0_result_of_every_degenerate_input_is_typed() -> None:
    for model, data, values, scaling in _degenerate_cases().values():
        result = uncertainty_at(model, data, values, scaling=scaling)
        assert result.method == "t0_covariance"
        assert result.verdict.status in {"defensible", "unflagged", "warning", "not_defensible"}


def test_every_no_sigma_reason_t0_can_produce_is_reached() -> None:
    reached: set[str] = set()
    for model, data, values, scaling in _degenerate_cases().values():
        result = uncertainty_at(model, data, values, scaling=scaling)
        reached.update(p.sigma.reason for p in result.parameters if isinstance(p.sigma, NoSigma))
    assert reached == {
        "fixed",
        "at_bound",
        "excluded",
        "no_dof",
        "rank_deficient",
        "no_covariance",
        "zero_sigma",
        "model_not_finite",
    }


def _round_trip(result: FitResult) -> None:
    outer = _Outer(tag="relay", result=result)
    text = outer.model_dump_json()
    back = _Outer.model_validate_json(text)
    assert back.model_dump_json() == text
    assert back.result.uncertainty == result.uncertainty
    assert back.result.outcome.covariance == result.outcome.covariance
    assert back.result.request.data.masked == result.request.data.masked
    for before, after in zip(result.request.data.y, back.result.request.data.y, strict=True):
        assert (math.isnan(before) and math.isnan(after)) or before == after


@pytest.mark.parametrize("name", sorted(_degenerate_cases()))
def test_fit_result_round_trips_through_json_in_an_outer_model(name: str) -> None:
    model, data, values, scaling = _degenerate_cases()[name]
    result = result_at(FitRequest(model=model, data=data), values, scaling=scaling)
    assert result.outcome.covariance is None
    _round_trip(result)
    if name == "masked_nan":
        assert math.isnan(result.request.data.y[2])


def test_a_masked_nan_is_the_only_null_the_data_accept() -> None:
    result = _good_result()
    dumped = json.loads(result.request.data.model_dump_json())
    dumped["y"][5] = None  # an unmasked point
    with pytest.raises(ValidationError, match="valid number"):
        FitData.model_validate_json(json.dumps(dumped))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_cases())
def test_fit_result_round_trips_through_json_unchanged(case: _Case) -> None:
    _round_trip(
        result_at(
            FitRequest(model=case.model, data=case.data),
            case.values,
            scaling=case.scaling,
        )
    )


EXACT_AXIS = np.linspace(0.0, 20.0, 81)


def _exact_model(*, start: float = 1.05) -> FitModel:
    """Return a constant plus a Gaussian whose start is ``start`` times the truth.

    Args:
        start (float): Factor on the true parameters.

    Returns:
        FitModel: The model.
    """
    return FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=2.0 * start)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=30.0 * start, min=0.0),
                center=ParameterSpec(value=10.0 * start),
                sigma=ParameterSpec(value=1.5 * start, min=0.1),
            ),
        )
    )


def _exact_data(*, with_sigma: bool) -> FitData:
    """Return noise-free data of the Gaussian at its truth.

    Args:
        with_sigma (bool): Give sigma 1 at every point.

    Returns:
        FitData: The data.
    """
    y = 2.0 + 30.0 * np.exp(-0.5 * ((EXACT_AXIS - 10.0) / 1.5) ** 2)
    sigma = tuple(np.ones_like(EXACT_AXIS)) if with_sigma else None
    return FitData(x=tuple(EXACT_AXIS), y=tuple(y), sigma=sigma, axis_unit="1", value_unit="1")


def _exact_fit(*, with_sigma: bool) -> FitResult:
    """Fit the exact Gaussian data from a start near truth.

    Args:
        with_sigma (bool): Give sigma 1 (absolute scaling) or none (scaled).

    Returns:
        FitResult: The fit.
    """
    request = FitRequest(model=_exact_model(), data=_exact_data(with_sigma=with_sigma))
    return fit_spectrum(request)


def test_an_exact_scaled_fit_has_no_sigma_and_says_zero_residual() -> None:
    fit = _exact_fit(with_sigma=False)
    result = fit.uncertainty
    assert _t0(result).scaling == "scaled"
    assert {p.sigma for p in result.parameters} == {NoSigma(reason="zero_sigma")}
    assert result.covariance == NoCovariance(reason="zero_residual")
    assert _t0(result).sandwich == NoCovariance(reason="zero_residual")
    assert "no_covariance" in result.verdict.reasons


def test_both_tiers_refuse_an_exact_fit() -> None:
    fit = _exact_fit(with_sigma=False)
    t1 = profile_likelihood(fit)
    assert {p.sigma for p in t1.parameters} == {NoSigma(reason="zero_sigma")}
    assert {p.sigma for p in fit.uncertainty.parameters} == {NoSigma(reason="zero_sigma")}


def test_absolute_scaling_keeps_its_covariance_at_a_zero_residual() -> None:
    fit = _exact_fit(with_sigma=True)
    result = fit.uncertainty
    assert _t0(result).scaling == "absolute"
    assert isinstance(result.covariance, Covariance)
    assert all(isinstance(p.sigma, Sigma) for p in result.parameters)
    assert len(result.parameters) == len(parameter_names(_exact_model()))


def test_a_denormal_scale_is_a_typed_result_not_an_error() -> None:
    x = np.linspace(0.0, 1.0, 5)
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),))
    (name,) = parameter_names(model)
    scale = 1e-160
    y = scale * (1.0 + 0.1 * np.array([0.3, -0.5, 0.2, 0.9, -0.4]))
    data = FitData(x=tuple(x), y=tuple(y), axis_unit="1", value_unit="1")
    result = t0_uncertainty(
        lambda v: np.full(x.size, scale * v[name]), model, data, {name: float(np.mean(y) / scale)}
    )
    assert isinstance(result.covariance, NoCovariance)
    assert {p.sigma for p in result.parameters} == {NoSigma(reason="model_not_finite")}


def _boxed_gaussian(
    upper: float | None, *, amplitude: float = 50.0, amplitude_min: float = 0.0
) -> FitModel:
    """Return a constant plus a Gaussian starting 4 % above (2, ``amplitude``, 10, 1.5).

    Args:
        upper (float | None): Upper bound of the amplitude; None for no upper bound.
        amplitude (float): True amplitude; the start is 1.04 times it.
        amplitude_min (float): Lower bound of the amplitude.

    Returns:
        FitModel: The model.
    """
    return FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=2.1)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(
                    value=max(1.04 * amplitude, amplitude_min), min=amplitude_min, max=upper
                ),
                center=ParameterSpec(value=10.2),
                sigma=ParameterSpec(value=1.55, min=0.1),
            ),
        )
    )


def _noisy_gaussian(seed: int, *, amplitude: float = 50.0, weighted: bool = True) -> FitData:
    """Return noisy data of the Gaussian of `_boxed_gaussian` at ``amplitude``.

    Args:
        seed (int): Seed of the unit Gaussian noise.
        amplitude (float): True amplitude.
        weighted (bool): Give sigma 1 at every point.

    Returns:
        FitData: The data.
    """
    x = np.linspace(0.0, 20.0, 81)
    y = 2.0 + amplitude * np.exp(-0.5 * ((x - 10.0) / 1.5) ** 2)
    y = y + np.random.default_rng(seed).normal(0.0, 1.0, x.size)
    return FitData(
        x=tuple(x),
        y=tuple(y),
        sigma=tuple(np.ones_like(x)) if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("seed", range(12))
def test_an_interior_amplitude_in_a_generous_box_is_not_held(seed: int, *, weighted: bool) -> None:
    data = _noisy_gaussian(seed, weighted=weighted)
    boxed = fit_spectrum(FitRequest(model=_boxed_gaussian(1e6), data=data)).uncertainty
    free = fit_spectrum(FitRequest(model=_boxed_gaussian(None), data=data)).uncertainty
    amplitude = qualified(component_by_id(_boxed_gaussian(1e6), "g"), "amplitude")
    assert _t0(boxed).at_bound == ()
    assert "parameter_at_bound" not in boxed.verdict.reasons
    assert isinstance(_sigma_of(boxed)[amplitude], float)
    assert isinstance(_sigma_of(free)[amplitude], float)
    assert all(p.conditional_on == () for p in boxed.parameters)


@pytest.mark.parametrize("seed", range(6))
def test_a_wide_box_leaves_the_sigmas_alone_where_the_amplitude_is_beyond_the_tolerance(
    seed: int,
) -> None:
    data = _noisy_gaussian(seed, amplitude=500.0)
    model = _boxed_gaussian(1e6, amplitude=500.0)
    boxed = fit_spectrum(FitRequest(model=model, data=data)).uncertainty
    free = fit_spectrum(
        FitRequest(model=_boxed_gaussian(None, amplitude=500.0), data=data)
    ).uncertainty
    assert _t0(boxed).at_bound == ()
    for name, value in _sigma_of(free).items():
        other = _sigma_of(boxed)[name]
        assert isinstance(value, float), name  # two equal NoSigma reasons must not pass
        assert isinstance(other, float), name
        assert other == pytest.approx(value, rel=WIDE_BOX_REL), name


def test_a_held_amplitude_has_no_sigma_and_the_others_are_conditional_on_it() -> None:
    model = _boxed_gaussian(None, amplitude=1.0, amplitude_min=3.0)
    request = FitRequest(model=model, data=_noisy_gaussian(0, amplitude=1.0))
    result = fit_spectrum(request).uncertainty
    amplitude = qualified(component_by_id(model, "g"), "amplitude")
    assert _t0(result).at_bound == (amplitude,)
    assert _sigma_of(result)[amplitude] == "at_bound"
    assert "parameter_at_bound" in result.verdict.reasons
    others = [p for p in result.parameters if p.name != amplitude]
    assert len(others) == 3
    assert all(isinstance(p.sigma, Sigma) for p in others)
    assert all(p.conditional_on == (amplitude,) for p in others)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("seed", range(12))
def test_an_interior_amplitude_in_a_generous_box_keeps_its_shape_and_its_sigmas(
    seed: int, *, weighted: bool
) -> None:
    """The amplitude absence test does not scale with the box.

    An amplitude of 50 in ``[0, 1e6]`` lies within 1e-4 of the box (100) and is active, but it
    is not absent: its shape keeps its columns and every sigma agrees with the unbounded fit.
    """
    data = _noisy_gaussian(seed, weighted=weighted)
    boxed = fit_spectrum(FitRequest(model=_boxed_gaussian(1e6), data=data)).uncertainty
    free = fit_spectrum(FitRequest(model=_boxed_gaussian(None), data=data)).uncertainty
    assert _t0(boxed).excluded == ()
    for name, value in _sigma_of(free).items():
        other = _sigma_of(boxed)[name]
        assert isinstance(value, float), name  # two equal NoSigma reasons must not pass
        assert isinstance(other, float), name
        assert other == pytest.approx(value, rel=GENEROUS_BOX_REL), name


def _absent_case(single_column_decrease: float) -> tuple[FitModel, FitData, dict[str, float]]:
    """Return a background and an absent peak whose data favour the peak by a set decrease.

    The endpoint has the peak at amplitude 0 (its lower bound) and the background at the data's
    level; the data add ``delta`` times the peak's amplitude column, with ``delta`` chosen so
    that freeing the amplitude alone would lower chi-squared by ``single_column_decrease``. The
    gradient points into the box.
    """
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=3.0)),
            GaussianPeak(
                id="absent",
                amplitude=ParameterSpec(value=1.0, min=0.0, max=1e3),
                center=ParameterSpec(value=5.0),
                sigma=ParameterSpec(value=1.0, min=0.1),
            ),
        )
    )
    axis = np.linspace(0.0, 10.0, 81)
    sigma = np.full(axis.size, 0.1)
    flat = FitData(
        x=tuple(axis),
        y=tuple(np.full(axis.size, 3.0)),
        sigma=tuple(sigma),
        axis_unit="1",
        value_unit="1",
    )
    amplitude = _n(model, "absent", "amplitude")
    values = {
        _n(model, "bg", "c"): 3.0,
        amplitude: 0.0,
        _n(model, "absent", "center"): 5.0,
        _n(model, "absent", "sigma"): 1.0,
    }
    column = core_evaluate(model, flat, {**values, amplitude: 1.0}) - 3.0
    delta = math.sqrt(single_column_decrease) / float(np.linalg.norm(column / sigma))
    data = FitData(
        x=flat.x, y=tuple(3.0 + delta * column), sigma=flat.sigma, axis_unit="1", value_unit="1"
    )
    return model, data, values


def _scaled_peak_fit(scale: float) -> FitResult:
    """Fit a background and a clear Gaussian peak, data, sigma and start values times ``scale``.

    The peak is about 430 standard errors high at any scale; the amplitude bound is one-sided
    at 0, so core's tolerance is ``1e-4 · max(|start|, 1)``.

    Args:
        scale (float): The factor of the data, sigma and the linear start values.

    Returns:
        FitResult: The fit.
    """
    axis = np.linspace(0.0, 100.0, 201)
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=10.0 * scale)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=100.0 * scale, min=0.0),
                center=ParameterSpec(value=50.0),
                sigma=ParameterSpec(value=4.0, min=0.1),
            ),
        )
    )
    truth = {
        _n(model, "bg", "c"): 10.0,
        _n(model, "g", "amplitude"): 100.0,
        _n(model, "g", "center"): 50.0,
        _n(model, "g", "sigma"): 4.0,
    }
    clean = FitData(x=tuple(axis), y=tuple(np.zeros(axis.size)), axis_unit="1", value_unit="1")
    noise = np.random.default_rng(11).normal(0.0, 1.0, axis.size)
    y = scale * (core_evaluate(model, clean, truth) + noise)
    data = FitData(
        x=tuple(axis),
        y=tuple(y),
        sigma=tuple(np.full(axis.size, scale)),
        axis_unit="1",
        value_unit="1",
    )
    return fit_spectrum(FitRequest(model=model, data=data))


def test_absence_does_not_depend_on_the_units_of_the_data() -> None:
    """Data y and 1e-6 · y, sigma scaled, give the same sigmas relative to the values.

    The old floor ``1e-4 · max(|A_start|, 1)`` was a number in data units: at 1e-6 the 430-sigma
    peak was declared absent, its sigmas lost and the background sigma 11 % low.
    """
    big, small = _scaled_peak_fit(1.0), _scaled_peak_fit(1e-6)
    for fit in (big, small):
        assert "parameter_at_bound" not in fit.uncertainty.verdict.reasons
    values_big = {p.name: p.value for p in big.outcome.parameters}
    values_small = {p.name: p.value for p in small.outcome.parameters}
    sigma_big, sigma_small = _sigma_of(big.uncertainty), _sigma_of(small.uncertainty)
    assert sigma_big.keys() == sigma_small.keys()
    for name, value in sigma_big.items():
        other = sigma_small[name]
        assert isinstance(value, float), name
        assert isinstance(other, float), name
        relative_big = value / abs(values_big[name])
        relative_small = other / abs(values_small[name])
        assert relative_small == pytest.approx(relative_big, rel=UNIT_INVARIANCE_REL), name
    assert big.uncertainty.verdict.status == small.uncertainty.verdict.status


def _start_model(start: float) -> FitModel:
    return FitModel(
        components=(
            ConstantBackground(id="bg", c=ParameterSpec(value=3.0)),
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=start, min=0.0, max=1e6),
                center=ParameterSpec(value=5.0),
                sigma=ParameterSpec(value=1.0, min=0.1),
            ),
        )
    )


def test_absence_does_not_depend_on_the_start_value() -> None:
    """The same endpoint with amplitude start 1 and 1e4 gives the same result.

    The box ``[0, 1e6]`` makes the amplitude 0.5 active by the box-scaled rule of core, which
    reads no start value. The old absence floor ``1e-4 · max(|A_start|, 1)`` declared the peak
    absent at start 1e4 and present at start 1.
    """
    axis = np.linspace(0.0, 10.0, 81)
    model = _start_model(1.0)
    clean = FitData(x=tuple(axis), y=tuple(np.zeros(axis.size)), axis_unit="1", value_unit="1")
    truth = {
        _n(model, "bg", "c"): 3.0,
        _n(model, "g", "amplitude"): 0.5,
        _n(model, "g", "center"): 5.0,
        _n(model, "g", "sigma"): 1.0,
    }
    noise = np.random.default_rng(5).normal(0.0, 0.01, axis.size)
    y = core_evaluate(model, clean, truth) + noise
    data = FitData(
        x=tuple(axis),
        y=tuple(y),
        sigma=tuple(np.full(axis.size, 0.01)),
        axis_unit="1",
        value_unit="1",
    )
    fit = fit_spectrum(FitRequest(model=model, data=data))
    endpoint = {p.name: p.value for p in fit.outcome.parameters}
    results = []
    for start in (1.0, 1e4):
        started = _start_model(start)
        lin = linearise(lambda v, m=started: core_evaluate(m, data, v), started, data, endpoint)
        assert lin.absent == ()
        assert lin.excluded == ()
        results.append(
            t0_uncertainty(lambda v, m=started: core_evaluate(m, data, v), started, data, endpoint)
        )
    first, second = results
    assert _sigma_of(first) == _sigma_of(second)
    assert first.verdict == second.verdict
    assert all(isinstance(value, float) for value in _sigma_of(first).values())


def test_the_amplitude_of_an_absent_peak_is_held() -> None:
    """An absent amplitude whose freeing gains less than tau is held.

    Its gradient points into the box, so the sign rule of (8) alone would keep its column; with
    its shape excluded that column is the one an absent peak leaves behind.
    """
    model, data, values = _absent_case(0.1 * TAU_DEFAULT)
    amplitude = _n(model, "absent", "amplitude")
    lin = linearise(lambda v: core_evaluate(model, data, v), model, data, values)
    assert lin.absent == (amplitude,)
    assert held_names(lin) == (amplitude,)
    assert stationarity_from(lin).held == (amplitude,)
    result = t0_from(lin)
    assert _t0(result).at_bound == (amplitude,)
    assert _sigma_of(result)[amplitude] == "at_bound"
    assert "parameter_at_bound" in result.verdict.reasons
    background = next(p for p in result.parameters if p.name == _n(model, "bg", "c"))
    assert background.conditional_on == (amplitude,)


def test_an_absent_amplitude_that_would_gain_more_than_tau_is_not_held() -> None:
    """A peak at 0 that the data want back is not held, and the check fails."""
    model, data, values = _absent_case(10.0 * TAU_DEFAULT)
    amplitude = _n(model, "absent", "amplitude")
    lin = linearise(lambda v: core_evaluate(model, data, v), model, data, values)
    assert lin.absent == (amplitude,)
    assert held_names(lin) == ()
    check = stationarity_from(lin)
    assert not check.passed
    assert isinstance(_sigma_of(t0_from(lin))[amplitude], float)


def _degenerate_case(index: int) -> FitRequest:
    """Return the fit request of one synthetic case, a degenerate one at every other index.

    The cases cycle over a well-conditioned Gaussian, a peak whose amplitude ends at its bound of
    zero (no peak in the data), twin peaks on one line (a near-singular covariance) and three
    points for three free parameters with sigma (zero degrees of freedom).

    Args:
        index (int): The case number; it also seeds the noise.

    Returns:
        FitRequest: Model and data.
    """
    rng = np.random.default_rng(index)
    kind = index % 4
    x = np.array([-1.0, 0.0, 1.0]) if kind == 3 else np.linspace(-5.0, 5.0, 101)
    truth = 0.0 if kind == 1 else 2.0
    y = truth * np.exp(-0.5 * (x / 0.7) ** 2)
    if kind != 3:
        y = y + rng.normal(0.0, 0.02, x.size)
    peaks = [
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.0, min=0.0),
            center=ParameterSpec(value=0.1),
            sigma=ParameterSpec(value=0.9, min=0.05),
        )
    ]
    if kind == 2:
        peaks.append(
            GaussianPeak(
                id="h",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=-0.1),
                sigma=ParameterSpec(value=0.9, min=0.05),
            )
        )
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.02,) * x.size,
        axis_unit="eV",
        value_unit="counts",
    )
    return FitRequest(model=FitModel(components=tuple(peaks)), data=data)


def _bare_numbers(result: FitResult) -> list[str]:
    """Name every parameter and derived number of a fit that lacks evidence.

    Args:
        result (FitResult): The fit.

    Returns:
        list[str]: The names whose value is NaN, or whose sigma is neither a positive finite
            `Sigma` nor a `NoSigma` with a reason.
    """
    bare = [p.name for p in result.uncertainty.parameters if not math.isfinite(p.estimate)]
    for quantity in result.derived:
        if quantity.value is not None and not math.isfinite(quantity.value):
            bare.append(quantity.name)
        if isinstance(quantity.sigma, Sigma) and not (
            math.isfinite(quantity.sigma.value) and quantity.sigma.value > 0
        ):
            bare.append(quantity.name)
    return bare


def _evidence_over(count: int) -> tuple[int, set[str]]:
    """Fit ``count`` cases of `_degenerate_case` and collect the numbers without evidence.

    Args:
        count (int): Number of fits.

    Returns:
        tuple[int, set[str]]: The number of derived values seen, and the reasons of their
            `NoSigma`.
    """
    seen = 0
    reasons: set[str] = set()
    for index in range(count):
        result = fit_spectrum(_degenerate_case(index))
        assert _bare_numbers(result) == [], index
        seen += len(result.derived)
        reasons |= {d.sigma.reason for d in result.derived if isinstance(d.sigma, NoSigma)}
    return seen, reasons


def test_no_parameter_or_derived_number_is_nan_or_without_sigma_over_1000_fits() -> None:
    """1000 synthetic fits, a quarter of each degenerate kind.

    0 values are NaN, every sigma is a positive finite `Sigma` or a typed `NoSigma`, and the
    degenerate kinds give at least one `NoSigma` among the derived values (about 3 s).
    """
    seen, reasons = _evidence_over(1000)

    assert seen >= 3000
    assert reasons
