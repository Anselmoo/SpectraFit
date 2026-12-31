"""OSS-oracle tests of the T0 covariance.

T0 (``spectrafit.fitting.t0``) is checked against oracles that share no code with it:

1. Models whose finite-difference Jacobian is exact (linear in θ, or quadratic in each single
   parameter, where a central difference is exact). The oracle is numpy written from the
   statsmodels WLS formulas (statsmodels is not a dependency; the formulas are those of the
   statsmodels docs for ``WLS`` and ``RegressionResults.cov_HC0`` / ``get_robustcov_results``,
   statsmodels 0.14, BSD-3-Clause). With ``W = diag(1/sigma^2)``, raw residual ``e`` and the
   whitened forms ``X_w = W^(1/2) X``, ``e_w = W^(1/2) e``:

   - absolute (fixed scale 1, ``cov_type="fixed scale"``): ``inv(X^T W X)``;
   - scaled (the WLS default, ``scale = RSS_w / dof``): ``(RSS_w / dof) inv(X^T W X)``;
   - HC0: ``inv(X^T W X) X^T W diag(e^2) W X inv(X^T W X)``, which is
     ``inv(X_w^T X_w) X_w^T diag(e_w^2) X_w inv(X_w^T X_w)`` (statsmodels takes HC0 on the
     whitened design and residual). Note: ``X^T W diag(e_w^2) W X`` with the *weighted* residual
     would be wrong by a factor ``1/sigma_i^2`` per row; the raw residual goes in that form.

   Tolerance class "exact FD": relative <= 1e-8 on every sigma; on matrix entries ``|dC_ij| <= 1e-8
   sqrt(C_ii C_jj)`` (a relative tolerance is meaningless on an entry that is 0 in exact
   arithmetic). Never a bit match. The oracle may call ``inv``; the code under test does not form
   ``J^T J``: in ``src/spectrafit/fitting/t0.py`` ``_decompose`` takes ``np.linalg.svd`` of the
   unit-norm column-scaled ``J_w``, and ``_assemble`` builds ``cov = (D V S^-1)(D V S^-1)^T`` and
   the sandwich from ``B = D V S^-1 U^T``; no product of ``J_w`` with its transpose appears.

2. A Gaussian plus a constant against ``scipy.optimize.curve_fit`` (scipy 1.18.1, BSD-3-Clause)
   with ``method="trf"``, ``jac="3-point"``, ``absolute_sigma`` True and False, and T0 taken at
   curve_fit's ``popt`` by `t0_uncertainty`. Tolerance class "FD vs FD Jacobian": relative
   <= 1e-4 on sigma, absolute <= 1e-4 on correlations (`corr` on the stored covariance).

3. The scaling rule of spectrafit-core 0.1.3 (``postfit.rs``, ``compute_covariance_and_condition``:
   ``(J_w^T J_w)^-1`` with sigma, times ``chi2 / dof`` without): T0 against
   ``EngineOutcome.covariance`` of the same fit, with and without sigma. Core differentiates
   analytically for an untied graph, T0 by finite differences; same tolerance class as 2.

Measured on macOS 27.2.1 (arm64), Python 3.13.12, numpy 2.5.4, scipy 1.18.1, spectrafit-core 0.1.3
(worst ratio over every parameter and entry of a case):

- exact FD (bound 1e-8): sigma rel <= 2.5e-11, covariance entries <= 5.0e-11, HC0 entries
  <= 7.2e-11; closed form: sigma(slope) rel 4.1e-12, sigma(intercept) rel 9.3e-13, the
  off-diagonal entry 3.7e-12 of ``sd_slope * sd_intercept``.
- curve_fit (bound 1e-4): sigma rel <= 5.8e-11, correlation abs <= 7.2e-12.
- core 0.1.3 (bound 1e-4): sigma rel <= 4.0e-11, correlation abs <= 2.3e-11.

The tests discriminate the scaling: ``s2 = RSS / dof`` is 0.72-0.74 with sigma and 0.17 (exact
FD) or 0.0055 (Gaussian) without, so absolute and scaled differ by far more than the bounds.

Seeds: numpy PCG64 ``default_rng`` seeds 20261121 (exact FD), 7 (Gaussian). Every endpoint used
from a fit is also checked stationary by the SpectraFit 2 check (``FitResult.stationarity``, tau
1e-3), never by the engine's success flag alone.
"""

import math
from collections.abc import Callable, Mapping

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import BaseModel, ConfigDict
from scipy.optimize import curve_fit
from tests.uncertainty_fixtures import core_evaluate

from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.t0 import t0_uncertainty
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    QuadraticBackground,
    component_by_id,
    free_parameter_names,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import (
    Covariance,
    CovarianceScaling,
    Sigma,
    T0Diagnostics,
    UncertaintyResult,
    corr,
)

type Matrix = npt.NDArray[np.float64]

EXACT_REL = 1e-8
"""Tolerance class "exact FD": the finite-difference Jacobian is exact up to rounding."""

FD_SIGMA_REL = 1e-4
"""Tolerance class "FD vs FD Jacobian": relative, on sigma."""

FD_CORR_ABS = 1e-4
"""Tolerance class "FD vs FD Jacobian": absolute, on a correlation."""

SEED_EXACT = 20261121
SEED_GAUSSIAN = 7

X_EXACT = np.linspace(0.5, 9.5, 37)
"""Asymmetric abscissa: the parameters are correlated, so off-diagonal entries are tested."""

SIGMA_EXACT = 0.15 + 0.35 * (1.0 + np.sin(1.3 * X_EXACT))
"""Uneven sigma, between 0.15 and 0.85."""

X_GAUSS = np.linspace(-6.0, 6.0, 121)
SIGMA_GAUSS = 0.05 + 0.04 * (1.0 + np.cos(0.7 * X_GAUSS))
GAUSS_TRUTH = (5.0, 0.3, 1.2, 1.0)
"""Amplitude, centre, width and the constant of the Gaussian case."""


class _Oracle(BaseModel):
    """The statsmodels-formula covariances of a weighted linear(ised) model.

    Attributes:
        absolute (Matrix): ``inv(X^T W X)``.
        scaled (Matrix): ``(RSS_w / dof) inv(X^T W X)``.
        hc0 (Matrix): ``inv(X^T W X) X^T W diag(e^2) W X inv(X^T W X)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    absolute: Matrix
    scaled: Matrix
    hc0: Matrix


def _oracle(design: Matrix, residual: Vector, sigma: Vector | None) -> _Oracle:
    """Return the WLS covariances of a design matrix, by explicit inverse (oracle only).

    Args:
        design (Matrix): ``X``, the model Jacobian at the endpoint, one column per free parameter.
        residual (Vector): The raw residual ``y - f`` at the endpoint.
        sigma (Vector | None): Per-point sigma; None for ``W = I``.

    Returns:
        _Oracle: The three matrices.
    """
    w = np.ones(design.shape[0]) if sigma is None else 1.0 / sigma**2
    bread = np.linalg.inv(design.T @ (w[:, None] * design))
    meat = design.T @ ((w**2 * residual**2)[:, None] * design)
    rss_w = float(np.sum(w * residual**2))
    dof = design.shape[0] - design.shape[1]
    return _Oracle(absolute=bread, scaled=bread * (rss_w / dof), hc0=bread @ meat @ bread)


def _matrix(cov: Covariance) -> Matrix:
    return np.array([[math.nan if v is None else v for v in row] for row in cov.matrix])


def _sigmas(result: UncertaintyResult) -> dict[str, float]:
    return {p.name: p.sigma.value for p in result.parameters if isinstance(p.sigma, Sigma)}


def _diagnostics(result: UncertaintyResult) -> T0Diagnostics:
    assert isinstance(result.diagnostics, T0Diagnostics)
    return result.diagnostics


def _covariance(result: UncertaintyResult) -> Covariance:
    assert isinstance(result.covariance, Covariance)
    return result.covariance


def _entry_ratio(actual: Matrix, expected: Matrix) -> float:
    """Return ``max |dC_ij| / sqrt(C_ii C_jj)`` with the oracle's diagonal."""
    scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
    return float(np.max(np.abs(actual - expected) / scale))


def _sigma_ratio(actual: Mapping[str, float], expected: Mapping[str, float]) -> float:
    assert set(actual) == set(expected)
    return max(abs(actual[n] - expected[n]) / expected[n] for n in expected)


def _corr_gap(cov: Covariance, expected: Matrix) -> float:
    """Return the largest absolute gap of `corr` on ``cov`` to the oracle's correlation."""
    sd = np.sqrt(np.diag(expected))
    gaps = [
        abs(corr(cov, a, b) - expected[i, j] / (sd[i] * sd[j]))
        for i, a in enumerate(cov.names)
        for j, b in enumerate(cov.names)
    ]
    return max(gaps)


def _endpoint(result: FitResult) -> dict[str, float]:
    return {p.name: p.value for p in result.outcome.parameters}


def _fit(model: FitModel, data: FitData) -> FitResult:
    """Return a core fit whose endpoint passed the stationarity check, not only core's flag."""
    result = fit_spectrum(FitRequest(model=model, data=data))
    check = result.stationarity
    assert check.passed, (check.gn_rel, check.tau)
    assert result.outcome.success
    return result


class _Case(BaseModel):
    """A model whose central-difference Jacobian is exact, and its analytic Jacobian.

    Attributes:
        model (FitModel): The model; start values are the truth.
        jacobian (Callable[[Vector, Mapping[str, float]], dict[str, Vector]]): Analytic model
            Jacobian at an endpoint, by qualified name of every free parameter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: FitModel
    jacobian: Callable[[Vector, Mapping[str, float]], dict[str, Vector]]


def _line_case() -> _Case:
    """Return the line ``slope * x + intercept``, linear in θ."""
    bg = LinearBackground(
        id="bg", slope=ParameterSpec(value=0.8), intercept=ParameterSpec(value=2.0)
    )
    slope, intercept = qualified(bg, "slope"), qualified(bg, "intercept")

    def jacobian(x: Vector, _: Mapping[str, float]) -> dict[str, Vector]:
        return {slope: x, intercept: np.ones_like(x)}

    return _Case(model=FitModel(components=(bg,)), jacobian=jacobian)


CENTRE0 = 4.0
"""The fixed centre of the polynomial case's quadratic."""


def _polynomial_case() -> _Case:
    """Return ``c + slope * x + a (x - 4)^2``: a constant, a line, a quadratic; linear in θ."""
    const = ConstantBackground(id="c0", c=ParameterSpec(value=1.5))
    line = LinearBackground(
        id="ln", slope=ParameterSpec(value=0.4), intercept=ParameterSpec(value=0.0, vary=False)
    )
    quad = QuadraticBackground(
        id="qd",
        amplitude=ParameterSpec(value=0.12),
        center=ParameterSpec(value=CENTRE0, vary=False),
        offset=ParameterSpec(value=0.0, vary=False),
    )
    c, slope, a = qualified(const, "c"), qualified(line, "slope"), qualified(quad, "amplitude")

    def jacobian(x: Vector, _: Mapping[str, float]) -> dict[str, Vector]:
        return {c: np.ones_like(x), slope: x, a: (x - CENTRE0) ** 2}

    return _Case(model=FitModel(components=(const, line, quad)), jacobian=jacobian)


def _vertex_case() -> _Case:
    """Return ``a (x - c)^2 + k``, quadratic in the free centre: central differences are exact."""
    quad = QuadraticBackground(
        id="qd",
        amplitude=ParameterSpec(value=0.15),
        center=ParameterSpec(value=5.2),
        offset=ParameterSpec(value=0.0, vary=False),
    )
    const = ConstantBackground(id="c0", c=ParameterSpec(value=1.0))
    a, centre, k = qualified(quad, "amplitude"), qualified(quad, "center"), qualified(const, "c")

    def jacobian(x: Vector, v: Mapping[str, float]) -> dict[str, Vector]:
        return {a: (x - v[centre]) ** 2, centre: -2.0 * v[a] * (x - v[centre]), k: np.ones_like(x)}

    return _Case(model=FitModel(components=(quad, const)), jacobian=jacobian)


CASES: Mapping[str, Callable[[], _Case]] = {
    "line": _line_case,
    "polynomial": _polynomial_case,
    "vertex": _vertex_case,
}


def _data(model: FitModel, *, weighted: bool) -> FitData:
    truth = _start_values(model)
    grid = FitData(x=tuple(X_EXACT), y=tuple(X_EXACT), axis_unit="1", value_unit="1")
    clean = core_evaluate(model, grid, truth)
    rng = np.random.default_rng(SEED_EXACT)
    y = clean + rng.normal(0.0, 1.0, X_EXACT.size) * SIGMA_EXACT
    return FitData(
        x=tuple(X_EXACT),
        y=tuple(y),
        sigma=tuple(SIGMA_EXACT) if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _start_values(model: FitModel) -> dict[str, float]:
    return {name: spec.value for name, spec in parameter_specs(model)}


class _Comparison(BaseModel):
    """Worst ratios of one T0 result against the oracle.

    Attributes:
        sigma (float): Largest relative sigma difference.
        covariance (float): Largest normalised covariance entry difference.
        sandwich (float): Largest normalised HC0 entry difference.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sigma: float
    covariance: float
    sandwich: float


def _compare(result: UncertaintyResult, expected: Matrix, hc0: Matrix) -> _Comparison:
    cov = _covariance(result)
    sandwich = _diagnostics(result).sandwich
    assert isinstance(sandwich, Covariance)
    assert sandwich.names == cov.names
    want = {n: float(math.sqrt(expected[i, i])) for i, n in enumerate(cov.names)}
    return _Comparison(
        sigma=_sigma_ratio(_sigmas(result), want),
        covariance=_entry_ratio(_matrix(cov), expected),
        sandwich=_entry_ratio(_matrix(sandwich), hc0),
    )


def _exact_comparisons(case_id: str, *, weighted: bool) -> dict[str, _Comparison]:
    """Return the comparisons of one exact-FD case: the fit's own T0 and the other scaling."""
    case = CASES[case_id]()
    data = _data(case.model, weighted=weighted)
    result = _fit(case.model, data)
    values = _endpoint(result)
    names = _covariance(result.uncertainty).names
    assert names == free_parameter_names(case.model)
    x = np.asarray(data.x)
    columns = case.jacobian(x, values)
    design = np.column_stack([columns[n] for n in names])
    residual = np.asarray(data.y) - core_evaluate(case.model, data, values)
    sigma = None if data.sigma is None else np.asarray(data.sigma)
    oracle = _oracle(design, residual, sigma)
    out: dict[str, _Comparison] = {}
    s2 = _diagnostics(result.uncertainty).s2
    assert s2 is not None
    assert abs(s2 - 1.0) > 0.1  # absolute and scaled differ: the comparison discriminates
    if weighted:
        assert _diagnostics(result.uncertainty).scaling == "absolute"
        out["absolute"] = _compare(result.uncertainty, oracle.absolute, oracle.hc0)
        scaled = t0_uncertainty(
            lambda v: core_evaluate(case.model, data, v), case.model, data, values, scaling="scaled"
        )
        out["scaled"] = _compare(scaled, oracle.scaled, oracle.hc0)
    else:
        assert _diagnostics(result.uncertainty).scaling == "scaled"
        out["scaled"] = _compare(result.uncertainty, oracle.scaled, oracle.hc0)
    assert result.uncertainty.verdict.status == "unflagged", result.uncertainty.verdict
    return out


@pytest.mark.parametrize("weighted", [True, False], ids=["sigma", "no_sigma"])
@pytest.mark.parametrize("case_id", sorted(CASES))
def test_t0_equals_the_wls_formulas_where_fd_is_exact(case_id: str, *, weighted: bool) -> None:
    """Exact-FD class: covariance, every Sigma and the HC0 sandwich at relative <= 1e-8."""
    for scaling, found in _exact_comparisons(case_id, weighted=weighted).items():
        assert found.sigma <= EXACT_REL, (scaling, found)
        assert found.covariance <= EXACT_REL, (scaling, found)
        assert found.sandwich <= EXACT_REL, (scaling, found)


def test_slope_variance_has_the_closed_form_for_symmetric_x() -> None:
    """``var(slope) = sigma^2 / sum(x^2)``, ``var(intercept) = sigma^2 / n``, no correlation.

    Symmetric x and constant sigma, absolute scaling; exact-FD class (rel <= 1e-8 on sigma, the
    off-diagonal entry <= 1e-8 of ``sd_slope * sd_intercept``).
    """
    x = np.linspace(-5.0, 5.0, 41)
    s = 0.3
    case = _line_case()
    truth = _start_values(case.model)
    clean = core_evaluate(
        case.model, FitData(x=tuple(x), y=tuple(x), axis_unit="1", value_unit="1"), truth
    )
    y = clean + np.random.default_rng(SEED_EXACT).normal(0.0, s, x.size)
    data = FitData(
        x=tuple(x), y=tuple(y), sigma=tuple(np.full(x.size, s)), axis_unit="1", value_unit="1"
    )
    result = _fit(case.model, data)
    bg = component_by_id(case.model, "bg")
    slope, intercept = qualified(bg, "slope"), qualified(bg, "intercept")
    sd_slope, sd_intercept = s / math.sqrt(float(np.sum(x**2))), s / math.sqrt(x.size)
    sigmas = _sigmas(result.uncertainty)
    assert sigmas[slope] == pytest.approx(sd_slope, rel=EXACT_REL, abs=0.0)
    assert sigmas[intercept] == pytest.approx(sd_intercept, rel=EXACT_REL, abs=0.0)
    cov = _covariance(result.uncertainty)
    off = cov.matrix[cov.names.index(slope)][cov.names.index(intercept)]
    assert off is not None
    assert abs(off) <= EXACT_REL * sd_slope * sd_intercept


def _gaussian_model() -> FitModel:
    amplitude, centre, width, constant = GAUSS_TRUTH
    return FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=amplitude),
                center=ParameterSpec(value=centre),
                sigma=ParameterSpec(value=width),
            ),
            ConstantBackground(id="bg", c=ParameterSpec(value=constant)),
        )
    )


def _gaussian_names(model: FitModel) -> tuple[str, str, str, str]:
    g, bg = component_by_id(model, "g"), component_by_id(model, "bg")
    return (
        qualified(g, "amplitude"),
        qualified(g, "center"),
        qualified(g, "sigma"),
        qualified(bg, "c"),
    )


def _gaussian_data(*, weighted: bool) -> FitData:
    model = _gaussian_model()
    truth = _start_values(model)
    clean = core_evaluate(
        model, FitData(x=tuple(X_GAUSS), y=tuple(X_GAUSS), axis_unit="1", value_unit="1"), truth
    )
    y = clean + np.random.default_rng(SEED_GAUSSIAN).normal(0.0, 1.0, X_GAUSS.size) * SIGMA_GAUSS
    return FitData(
        x=tuple(X_GAUSS),
        y=tuple(y),
        sigma=tuple(SIGMA_GAUSS) if weighted else None,
        axis_unit="1",
        value_unit="1",
    )


def _scipy_gaussian(x: Vector, amplitude: float, centre: float, width: float, k: float) -> Vector:
    return amplitude * np.exp(-0.5 * ((x - centre) / width) ** 2) + k


class _FdGap(BaseModel):
    """Worst gaps of a T0 result against another FD (or analytic) covariance.

    Attributes:
        sigma (float): Largest relative sigma difference.
        correlation (float): Largest absolute correlation difference.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sigma: float
    correlation: float


def _fd_gap(result: UncertaintyResult, names: tuple[str, ...], expected: Matrix) -> _FdGap:
    cov = _covariance(result)
    order = [names.index(n) for n in cov.names]
    reordered = expected[np.ix_(order, order)]
    want = {n: float(math.sqrt(reordered[i, i])) for i, n in enumerate(cov.names)}
    return _FdGap(sigma=_sigma_ratio(_sigmas(result), want), correlation=_corr_gap(cov, reordered))


def _curve_fit_gap(
    *, weighted: bool, absolute_sigma: bool, scaling: CovarianceScaling | None
) -> _FdGap:
    """Return the gaps of T0 at curve_fit's popt to curve_fit's pcov."""
    model, data = _gaussian_model(), _gaussian_data(weighted=weighted)
    names = _gaussian_names(model)
    popt, pcov = curve_fit(
        _scipy_gaussian,
        X_GAUSS,
        np.asarray(data.y),
        p0=GAUSS_TRUTH,
        sigma=None if data.sigma is None else np.asarray(data.sigma),
        absolute_sigma=absolute_sigma,
        method="trf",
        jac="3-point",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    values = dict(zip(names, (float(v) for v in popt), strict=True))
    result = t0_uncertainty(
        lambda v: core_evaluate(model, data, v), model, data, values, scaling=scaling
    )
    expected_scaling = "absolute" if absolute_sigma else "scaled"
    assert _diagnostics(result).scaling == expected_scaling
    return _fd_gap(result, names, np.asarray(pcov, dtype=np.float64))


CURVE_FIT_CASES: Mapping[str, tuple[bool, bool, CovarianceScaling | None]] = {
    "sigma_absolute": (True, True, None),
    "sigma_scaled": (True, False, "scaled"),
    "no_sigma": (False, False, None),
}
"""(weighted, curve_fit absolute_sigma, T0 scaling) per case; None is T0's default rule."""


@pytest.mark.parametrize("case_id", sorted(CURVE_FIT_CASES))
def test_t0_agrees_with_curve_fit_on_a_gaussian(case_id: str) -> None:
    """FD vs FD class: rel <= 1e-4 on sigma, abs <= 1e-4 on correlations (curve_fit trf 3-point)."""
    weighted, absolute_sigma, scaling = CURVE_FIT_CASES[case_id]
    gap = _curve_fit_gap(weighted=weighted, absolute_sigma=absolute_sigma, scaling=scaling)
    assert gap.sigma <= FD_SIGMA_REL, gap
    assert gap.correlation <= FD_CORR_ABS, gap


def _core_gap(*, weighted: bool) -> _FdGap:
    model, data = _gaussian_model(), _gaussian_data(weighted=weighted)
    result = _fit(model, data)
    engine = result.outcome.covariance
    assert engine is not None
    expected_scaling = "absolute" if weighted else "scaled"
    assert _diagnostics(result.uncertainty).scaling == expected_scaling
    assert result.uncertainty.verdict.status == "unflagged", result.uncertainty.verdict
    return _fd_gap(result.uncertainty, engine.names, _matrix(engine))


@pytest.mark.parametrize("weighted", [True, False], ids=["sigma", "no_sigma"])
def test_t0_scaling_rule_matches_spectrafit_core(*, weighted: bool) -> None:
    """Absolute with sigma, scaled without, as core 0.1.3: FD vs FD class against its covariance."""
    gap = _core_gap(weighted=weighted)
    assert gap.sigma <= FD_SIGMA_REL, gap
    assert gap.correlation <= FD_CORR_ABS, gap
