"""Height, area and FWHM of the fitted peaks with sigma or a typed reason.

Oracles, all independent of spectrafit-core and of `spectrafit.fitting.derived`:
the curve of each kernel is written here from its documented formula with numpy and
`scipy.special.voigt_profile`; the height is its numeric maximum (`scipy.optimize`), the area its
integral over the real line (`scipy.integrate.quad`) and the FWHM the distance between the two
half-maximum roots (`scipy.optimize.brentq`). The sigma is the delta method formed here: central
finite differences of those oracle quantities against the T0 covariance of the same fit.
A Monte Carlo run checks that the sigma covers: the share of fits whose truth lies within one
sigma of the estimate.
"""

import json
import math
from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pytest
import spectrafit_core
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import voigt_profile
from spectrafit_core.result import StderrReason

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.fitting._core import (
    CoreEngine,
    derived_entries,
    derived_reason,
    to_graph,
    unmasked_measurement,
)
from spectrafit.fitting.derived import (
    DERIVED_QUANTITIES,
    derived_quantities,
    derived_text,
    noise_factor,
)
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.run import CONFIRM_RTOL, CONFIRM_SHIFT
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import (
    ActiveBound,
    DerivedKind,
    DerivedQuantity,
    EngineDerived,
    EngineInfo,
    EngineOutcome,
    FitError,
    MissingSigma,
)
from spectrafit.model.components import (
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
    ParamRef,
    PseudoVoigtPeak,
    RatioTie,
    TrueVoigtPeak,
    component_parameters,
    qualified,
)
from spectrafit.project.uncertainty import Covariance, NoSigma, NoSigmaReason, Sigma, T0Diagnostics
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_json, render_markdown

type Curve = Callable[[float], float]
type Params = Mapping[str, float]

_X = np.linspace(-6.0, 6.0, 241)
_NOISE = 0.01


def _spec(value: float, low: float | None = None, high: float | None = None) -> ParameterSpec:
    """Return a varied parameter with optional bounds.

    Args:
        value (float): Start value.
        low (float | None): Lower bound.
        high (float | None): Upper bound.

    Returns:
        ParameterSpec: The spec.
    """
    return ParameterSpec(value=value, min=low, max=high)


def _kernel(kind: str, p: Params) -> Curve:
    """Write the documented curve of one kernel (the oracle; never spectrafit-core).

    Args:
        kind (str): Component kind.
        p (Params): Its parameters by unqualified name.

    Returns:
        Curve: The curve as a function of x.
    """
    a, c, s = p["amplitude"], p["center"], p["sigma"]
    if kind == "gaussian":
        return lambda x: a * math.exp(-0.5 * ((x - c) / s) ** 2)
    if kind == "lorentzian":
        return lambda x: a / (1.0 + ((x - c) / s) ** 2)
    if kind == "pseudo_voigt":
        f = p["fraction"]
        return lambda x: (
            a * (f / (1.0 + ((x - c) / s) ** 2) + (1.0 - f) * math.exp(-0.5 * ((x - c) / s) ** 2))
        )
    g = p["gamma"]
    peak = float(voigt_profile(0.0, s, g))
    return lambda x: a * float(voigt_profile(x - c, s, g)) / peak


def _oracle(kind: str, p: Params, quantity: DerivedKind) -> float:
    """Compute one quantity of a kernel numerically from its curve.

    Args:
        kind (str): Component kind.
        p (Params): Its parameters by unqualified name.
        quantity (DerivedKind): Which quantity.

    Returns:
        float: Numeric maximum, integral over the real line, or width at half maximum.
    """
    curve = _kernel(kind, p)
    c = p["center"]
    scale = abs(p["sigma"]) + abs(p.get("gamma", 0.0))
    found = minimize_scalar(
        lambda x: -curve(x),
        bounds=(c - scale, c + scale),
        method="bounded",
        options={"xatol": 1e-12},
    )
    height = -float(found.fun)
    if quantity == "height":
        return height
    if quantity == "area":
        left = quad(curve, -math.inf, c, epsabs=0.0, epsrel=1e-12, limit=400)[0]
        right = quad(curve, c, math.inf, epsabs=0.0, epsrel=1e-12, limit=400)[0]
        return float(left + right)
    top = float(found.x)
    half = height / 2.0
    reach = 100.0 * scale
    upper = brentq(lambda x: curve(x) - half, top, top + reach, xtol=1e-14, rtol=1e-14)
    lower = brentq(lambda x: curve(x) - half, top - reach, top, xtol=1e-14, rtol=1e-14)
    return float(upper - lower)


def _peak(kind: str) -> ComponentModel:
    """Return a start model of one kernel; the truth is `_TRUTH`.

    Args:
        kind (str): Component kind.

    Returns:
        ComponentModel: The component, id ``p``.
    """
    common = {
        "id": "p",
        "amplitude": _spec(1.0),
        "center": _spec(0.1),
        "sigma": _spec(0.6, 0.05),
    }
    if kind == "gaussian":
        return GaussianPeak.model_validate(common)
    if kind == "lorentzian":
        return LorentzianPeak.model_validate(common)
    if kind == "pseudo_voigt":
        return PseudoVoigtPeak.model_validate({**common, "fraction": _spec(0.5, 0.0, 1.0)})
    return TrueVoigtPeak.model_validate({**common, "gamma": _spec(0.3, 0.0)})


_TRUTH: Mapping[str, Params] = {
    "gaussian": {"amplitude": 2.0, "center": 0.2, "sigma": 0.7},
    "lorentzian": {"amplitude": 1.5, "center": -0.1, "sigma": 0.5},
    "pseudo_voigt": {"amplitude": 1.8, "center": 0.0, "sigma": 0.6, "fraction": 0.4},
    "true_voigt": {"amplitude": 1.2, "center": 0.3, "sigma": 0.4, "gamma": 0.35},
}
"""The true parameters of each synthetic spectrum."""

_KINDS = tuple(_TRUTH)

_G_AMPLITUDE = qualified(
    GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
    ),
    "amplitude",
)
_ABSENT_AMPLITUDE = qualified(
    GaussianPeak(
        id="absent",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
    ),
    "amplitude",
)

_ABSENT_CENTER = qualified(
    GaussianPeak(
        id="absent",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
    ),
    "center",
)
_ABSENT_SIGMA = qualified(
    GaussianPeak(
        id="absent",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
    ),
    "sigma",
)
_G_CENTER = qualified(
    GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
    ),
    "center",
)
_G_SIGMA = qualified(
    GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=0.0),
        sigma=ParameterSpec(value=1.0),
    ),
    "sigma",
)
_BG_C = qualified(ConstantBackground(id="bg", c=ParameterSpec(value=0.0)), "c")
_P_SIGMA = qualified(_peak("gaussian"), "sigma")
_P_AMPLITUDE = qualified(_peak("gaussian"), "amplitude")


def _spectrum(kind: str, seed: int, truth: Params | None = None) -> FitData:
    """Return one synthetic spectrum of a kernel with Gaussian noise and its sigma.

    Args:
        kind (str): Component kind.
        seed (int): Noise seed.
        truth (Params | None): The true parameters; None for `_TRUTH`.

    Returns:
        FitData: The spectrum, axis ``eV``, values ``counts``.
    """
    curve = _kernel(kind, _TRUTH[kind] if truth is None else truth)
    rng = np.random.default_rng(seed)
    clean = np.array([curve(float(x)) for x in _X])
    y = clean + rng.normal(0.0, _NOISE, _X.size)
    return FitData(
        x=tuple(_X.tolist()),
        y=tuple(y.tolist()),
        sigma=(_NOISE,) * _X.size,
        axis_unit="eV",
        value_unit="counts",
    )


def _fit(kind: str, seed: int = 0) -> FitResult:
    """Fit one kernel to its synthetic spectrum.

    Args:
        kind (str): Component kind.
        seed (int): Noise seed.

    Returns:
        FitResult: The fit.
    """
    model = FitModel(components=(_peak(kind),))
    return fit_spectrum(FitRequest(model=model, data=_spectrum(kind, seed)))


def _fitted(result: FitResult) -> dict[str, float]:
    """Return the fitted parameters of component ``p`` by unqualified name.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, float]: Value by unqualified name.
    """
    return {p.name.split(".", 1)[1]: p.value for p in result.outcome.parameters}


def _by_name(result: FitResult) -> dict[str, DerivedQuantity]:
    """Index the derived quantities of a fit by qualified name.

    Args:
        result (FitResult): The fit.

    Returns:
        dict[str, DerivedQuantity]: Quantity by ``<component>.<quantity>``.
    """
    return {d.name: d for d in result.derived}


def _delta_sigma(kind: str, p: Params, quantity: DerivedKind, cov: Covariance) -> float:
    r"""Form the delta-method sigma of an oracle quantity with central differences.

    Args:
        kind (str): Component kind.
        p (Params): Fitted parameters by unqualified name.
        quantity (DerivedKind): Which quantity.
        cov (Covariance): The covariance, names qualified with component ``p``.

    Returns:
        float: :math:`\sqrt{g^T C g}`.
    """
    names = [n.split(".", 1)[1] for n in cov.names]
    grad = np.zeros(len(names))
    for i, name in enumerate(names):
        step = 1e-5 * max(abs(p[name]), 1e-2)
        up = {**p, name: p[name] + step}
        down = {**p, name: p[name] - step}
        grad[i] = (_oracle(kind, up, quantity) - _oracle(kind, down, quantity)) / (2 * step)
    matrix = np.array(cov.matrix, dtype=np.float64)
    assert np.isfinite(matrix).all()
    return math.sqrt(float(grad @ matrix @ grad))


@pytest.mark.parametrize("kind", _KINDS)
def test_the_values_equal_the_numeric_oracle_of_each_kernel(kind: str) -> None:
    """Height by maximum, area by quadrature and FWHM by root agree to 1e-8 relative."""
    result = _fit(kind)
    fitted = _fitted(result)
    derived = _by_name(result)

    assert [d.quantity for d in result.derived] == list(DERIVED_QUANTITIES)
    for quantity in DERIVED_QUANTITIES:
        value = derived[f"p.{quantity}"].value
        assert value is not None
        assert value == pytest.approx(_oracle(kind, fitted, quantity), rel=1e-8)


@pytest.mark.parametrize("kind", _KINDS)
def test_the_sigma_equals_the_delta_method_on_the_t0_covariance(kind: str) -> None:
    """The sigma is the delta method of the oracle quantity over T0's covariance to 1e-5."""
    result = _fit(kind)
    fitted = _fitted(result)
    cov = result.uncertainty.covariance
    assert isinstance(cov, Covariance)

    for quantity in DERIVED_QUANTITIES:
        entry = _by_name(result)[f"p.{quantity}"]
        assert isinstance(entry.sigma, Sigma)
        assert entry.sigma.method == "engine_covariance"
        expected = _delta_sigma(kind, fitted, quantity, cov)
        assert entry.sigma.value == pytest.approx(expected, rel=1e-5)


def test_the_units_follow_from_the_data() -> None:
    """Height in the value unit, FWHM in the axis unit, area in their product."""
    units = {d.quantity: d.unit for d in _fit("gaussian").derived}

    assert units == {"height": "counts", "area": "counts*eV", "fwhm": "eV"}


def test_a_model_without_a_derived_kernel_has_no_derived_quantities() -> None:
    """A background alone derives nothing, and its JSON has no ``derived`` key."""
    model = FitModel(components=(ConstantBackground(id="bg", c=_spec(0.0)),))
    data = _spectrum("gaussian", 1)
    result = fit_spectrum(FitRequest(model=model, data=data))

    assert result.derived == ()
    assert "derived" not in result.model_dump(mode="json")


def test_the_derived_quantities_round_trip_through_json() -> None:
    """A result read back from its JSON has the same derived quantities."""
    result = _fit("pseudo_voigt")

    again = FitResult.model_validate_json(result.model_dump_json())

    assert again.derived == result.derived
    assert again.outcome.derived == result.outcome.derived


def _doublet() -> FitResult:
    """Fit two Gaussians whose second amplitude is tied to half the first.

    Returns:
        FitResult: The fit.
    """
    rng = np.random.default_rng(3)
    y = np.exp(-0.5 * ((_X - 1) / 0.5) ** 2) + 0.5 * np.exp(-0.5 * ((_X + 1) / 0.5) ** 2)
    y = y + rng.normal(0.0, _NOISE, _X.size)
    a = GaussianPeak(id="a", amplitude=_spec(0.9), center=_spec(0.9), sigma=_spec(0.6, 0.05))
    b = GaussianPeak(
        id="b",
        amplitude=ParameterSpec(value=0.45, vary=False),
        center=_spec(-0.9),
        sigma=_spec(0.6, 0.05),
    )
    tie = RatioTie(
        target=ParamRef(kind="gaussian", id="b", param="amplitude"),
        source=ParamRef(kind="gaussian", id="a", param="amplitude"),
        factor=0.5,
    )
    model = FitModel(components=(a, b), ties=(tie,))
    data = FitData(
        x=tuple(_X.tolist()),
        y=tuple(y.tolist()),
        sigma=(_NOISE,) * _X.size,
        axis_unit="eV",
        value_unit="counts",
    )
    return fit_spectrum(FitRequest(model=model, data=data))


def test_a_quantity_of_a_tied_parameter_names_the_tie_not_a_silent_gap() -> None:
    """A tied amplitude gives height and area ``tied_dependency``; the FWHM keeps its sigma.

    The engine gives a tied parameter no standard error even on a successful fit; the derived
    quantities that depend on it carry the reason, and the width, which does not, keeps its sigma.
    """
    derived = _by_name(_doublet())

    assert derived["b.height"].sigma == NoSigma(reason="tied_dependency")
    assert derived["b.area"].sigma == NoSigma(reason="tied_dependency")
    assert isinstance(derived["b.fwhm"].sigma, Sigma)
    major, minor = derived["a.height"].value, derived["b.height"].value
    assert major is not None
    assert minor == pytest.approx(0.5 * major, rel=1e-12)
    assert all(isinstance(derived[f"a.{q}"].sigma, Sigma) for q in DERIVED_QUANTITIES)


def _bounded() -> FitResult:
    """Fit a Gaussian whose width ends on its lower bound.

    Returns:
        FitResult: The fit.
    """
    rng = np.random.default_rng(3)
    y = np.exp(-0.5 * (_X / 0.5) ** 2) + rng.normal(0.0, _NOISE, _X.size)
    peak = GaussianPeak(id="g", amplitude=_spec(0.9), center=_spec(0.1), sigma=_spec(0.8, 0.6))
    data = FitData(
        x=tuple(_X.tolist()),
        y=tuple(y.tolist()),
        sigma=(_NOISE,) * _X.size,
        axis_unit="eV",
        value_unit="counts",
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(peak,)), data=data))


def test_a_width_at_its_bound_withholds_area_and_fwhm_and_marks_the_height_conditional() -> None:
    """The width on its bound: area and FWHM say ``at_bound``; the height's sigma is conditional."""
    result = _bounded()
    derived = _by_name(result)

    assert derived["g.area"].sigma == NoSigma(reason="at_bound")
    assert derived["g.fwhm"].sigma == NoSigma(reason="at_bound")
    assert isinstance(derived["g.height"].sigma, Sigma)
    width = qualified(result.request.model.components[0], "sigma")
    assert derived["g.height"].conditional_on == (width,)
    assert derived["g.area"].conditional_on == ()


def test_a_fraction_near_its_fold_withholds_the_width_sigma() -> None:
    """A pseudo-Voigt fit to a pure Gaussian puts the fraction near 0: ``near_fold``.

    The delta method does not hold at the edge of the fraction's range, so the area and FWHM,
    which depend on it, carry the engine's reason; the height does not depend on it.
    """
    truth = {"amplitude": 1.0, "center": 0.0, "sigma": 0.5, "fraction": 0.03}
    data = _spectrum("pseudo_voigt", 3, truth)
    result = fit_spectrum(
        FitRequest(model=FitModel(components=(_peak("pseudo_voigt"),)), data=data)
    )
    derived = _by_name(result)

    assert derived["p.area"].sigma == NoSigma(reason="near_fold")
    assert derived["p.fwhm"].sigma == NoSigma(reason="near_fold")
    assert isinstance(derived["p.height"].sigma, Sigma)


def test_a_t0_no_sigma_of_a_dependency_overrides_the_engine_sigma() -> None:
    """Fail closed: T0 calls the width rank-deficient, so area and FWHM take that reason.

    The engine's derived standard error is not used when SpectraFit 2's own covariance gives the
    parameter it depends on no sigma; the height, which does not depend on the width, keeps its.
    """
    result = _fit("gaussian")
    parameters = tuple(
        p.model_copy(update={"sigma": NoSigma(reason="rank_deficient"), "conditional_on": ()})
        if p.name == _P_SIGMA
        else p
        for p in result.uncertainty.parameters
    )
    uncertainty = result.uncertainty.model_copy(update={"parameters": parameters})

    derived = {
        d.name: d
        for d in derived_quantities(
            result.request.model,
            result.outcome,
            uncertainty,
            sigmas=parameter_sigmas(result.outcome, uncertainty),
            axis_unit="eV",
            value_unit="1",
        )
    }

    assert derived["p.area"].sigma == NoSigma(reason="rank_deficient")
    assert derived["p.fwhm"].sigma == NoSigma(reason="rank_deficient")
    amplitude = result.outcome.parameters[0].engine_sigma
    assert amplitude is not None
    assert isinstance(derived["p.height"].sigma, Sigma)
    assert derived["p.height"].sigma.value == pytest.approx(amplitude, rel=1e-12)


def test_a_withheld_engine_stderr_of_a_dependency_withholds_the_quantity() -> None:
    """A parameter whose engine standard error was withheld gives its reason to the quantity."""
    result = _fit("gaussian")
    outcome = result.outcome
    parameters = tuple(
        p.model_copy(update={"engine_sigma": None}) if p.name == _P_AMPLITUDE else p
        for p in outcome.parameters
    )
    withheld = outcome.model_copy(
        update={
            "parameters": parameters,
            "missing_sigma": (MissingSigma(name=_P_AMPLITUDE, reason="not_estimated"),),
        }
    )

    derived = {
        d.name: d
        for d in derived_quantities(
            result.request.model,
            withheld,
            result.uncertainty,
            sigmas=parameter_sigmas(withheld, result.uncertainty),
            axis_unit="eV",
            value_unit="1",
        )
    }

    assert derived["p.height"].sigma == NoSigma(reason="not_estimated")
    assert derived["p.area"].sigma == NoSigma(reason="not_estimated")
    assert isinstance(derived["p.fwhm"].sigma, Sigma)


def test_an_engine_that_derives_nothing_gives_no_value_and_a_reason_never_nan() -> None:
    """A covered kernel without an engine entry: the value is None and sigma ``not_estimated``."""
    result = _fit("lorentzian")
    bare = result.outcome.model_copy(update={"derived": ()})

    derived = derived_quantities(
        result.request.model,
        bare,
        result.uncertainty,
        sigmas=result.sigmas,
        axis_unit="eV",
        value_unit="1",
    )

    assert [(d.value, d.sigma) for d in derived] == [(None, NoSigma(reason="not_estimated"))] * 3


def test_a_dependency_t0_does_not_name_is_not_estimated() -> None:
    """A dependency the uncertainty does not list cannot pass its engine sigma through."""
    result = _fit("gaussian")
    named = tuple(p for p in result.uncertainty.parameters if p.name != _P_SIGMA)
    covariance = Covariance(
        names=(_P_AMPLITUDE, qualified(_peak("gaussian"), "center")),
        matrix=((1e-4, 0.0), (0.0, 1e-4)),
    )
    partial = result.uncertainty.model_copy(update={"parameters": named, "covariance": covariance})

    derived = {
        d.name: d
        for d in derived_quantities(
            result.request.model,
            result.outcome,
            partial,
            sigmas=parameter_sigmas(result.outcome, partial),
            axis_unit="eV",
            value_unit="1",
        )
    }

    assert derived["p.fwhm"].sigma == NoSigma(reason="not_estimated")
    assert isinstance(derived["p.height"].sigma, Sigma)


_CORE_REASONS: Mapping[StderrReason, NoSigmaReason] = {
    "fit_failed": "fit_failed",
    "no_covariance": "no_covariance",
    "tied_dependency": "tied_dependency",
    "at_bound": "at_bound",
    "near_fold": "near_fold",
    "no_free_dependency": "fixed",
    "non_finite_variance": "not_estimated",
}
"""Each reason of spectrafit-core and the `NoSigma` reason it becomes."""


@pytest.mark.parametrize(("core", "expected"), sorted(_CORE_REASONS.items()))
def test_every_core_reason_maps_to_a_no_sigma_reason(
    core: StderrReason, expected: NoSigmaReason
) -> None:
    """The seven reasons of core's derived quantities each have one named `NoSigma` reason."""
    assert derived_reason(core) == expected


def test_a_zero_engine_stderr_is_a_zero_sigma_reason_and_an_unknown_key_is_refused() -> None:
    """Core's zero standard error is ``zero_sigma``; a key that names no quantity fails loudly."""
    model = FitModel(components=(_peak("gaussian"),))
    core = spectrafit_core.fit(
        to_graph(model),
        unmasked_measurement(_spectrum("gaussian", 0)),
        spectrafit_core.FitOptions(),
    )
    height = core.derived["p.height"]
    zero = core.model_copy(
        update={"derived": {"p.height": height.model_copy(update={"stderr": 0.0})}}
    )
    unknown = core.model_copy(update={"derived": {"p.mass": height}})

    assert derived_entries(zero) == (
        EngineDerived(component="p", quantity="height", value=height.value, reason="zero_sigma"),
    )
    with pytest.raises(FitError, match=r"unknown key 'p\.mass'"):
        derived_entries(unknown)


def test_an_engine_entry_needs_exactly_one_of_stderr_and_reason() -> None:
    """Both or neither of a standard error and a reason is refused."""
    with pytest.raises(ValueError, match="exactly one"):
        EngineDerived(component="p", quantity="area", value=1.0)
    with pytest.raises(ValueError, match="exactly one"):
        EngineDerived(
            component="p", quantity="area", value=1.0, engine_sigma=0.1, reason="at_bound"
        )


def test_a_derived_quantity_without_a_value_has_no_sigma_and_marks_are_checked() -> None:
    """No value with a Sigma, a conditional NoSigma and unsorted marks are each refused."""
    sigma = Sigma(value=0.1, method="engine_covariance")
    with pytest.raises(ValueError, match="no value"):
        DerivedQuantity(component="p", quantity="area", value=None, sigma=sigma, unit="1")
    with pytest.raises(ValueError, match="conditional on nothing"):
        DerivedQuantity(
            component="p",
            quantity="area",
            value=1.0,
            sigma=NoSigma(reason="at_bound"),
            unit="1",
            conditional_on=(_P_SIGMA,),
        )
    with pytest.raises(ValueError, match="sort them"):
        DerivedQuantity(
            component="p",
            quantity="area",
            value=1.0,
            sigma=sigma,
            unit="1",
            conditional_on=(_P_SIGMA, _P_AMPLITUDE),
        )


def test_a_result_refuses_repeated_or_foreign_derived_quantities() -> None:
    """A derived quantity given twice, or of a component the model lacks, is refused."""
    result = _fit("gaussian")
    first = result.derived[0]

    with pytest.raises(ValueError, match="more than once"):
        FitResult.model_validate(
            {**result.model_dump(), "derived": (first.model_dump(), first.model_dump())}
        )
    stranger = first.model_copy(update={"component": "zz"})
    with pytest.raises(ValueError, match="lacks"):
        FitResult.model_validate({**result.model_dump(), "derived": (stranger.model_dump(),)})


def test_an_outcome_refuses_a_repeated_engine_entry() -> None:
    """An engine that derives one quantity of a component twice is refused."""
    outcome = _fit("gaussian").outcome
    entry = outcome.derived[0]

    with pytest.raises(ValueError, match="more than once"):
        type(outcome).model_validate({**outcome.model_dump(), "derived": [entry, entry]})


_AMPLITUDES = st.sampled_from((0.0, 0.002, 0.05, 1.0, 3.0))
_WIDTHS = st.sampled_from((0.05, 0.3, 1.0, 2.5))


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    kind=st.sampled_from(_KINDS),
    amplitude=_AMPLITUDES,
    width=_WIDTHS,
    bound=st.booleans(),
    seed=st.integers(0, 2**16),
)
def test_no_derived_value_is_nan_or_a_bare_float_on_any_fit(
    *, kind: str, amplitude: float, width: float, bound: bool, seed: int
) -> None:
    """Degenerate fits included (no peak, a peak at its bound): every value has evidence.

    Each derived value is finite or None, and each sigma is a `Sigma` or a `NoSigma` with a
    reason (a small sample; the run of 1000 fits is marked `nightly`).
    """
    truth = {**_TRUTH[kind], "amplitude": amplitude, "sigma": width}
    data = _spectrum(kind, seed, truth)
    peak = _peak(kind)
    if bound:
        peak = peak.model_copy(update={"amplitude": _spec(1.0, 0.0)})
    result = fit_spectrum(FitRequest(model=FitModel(components=(peak,)), data=data))

    assert len(result.derived) == len(DERIVED_QUANTITIES)
    for entry in result.derived:
        assert entry.value is None or math.isfinite(entry.value)
        assert isinstance(entry.sigma, Sigma | NoSigma)
        if isinstance(entry.sigma, Sigma):
            assert math.isfinite(entry.sigma.value)
            assert entry.sigma.value > 0


_GATE_BANDS: Mapping[float, tuple[float, float]] = {1.0: (0.64, 0.73), 1.959964: (0.93, 0.97)}
"""The gate's coverage bands, keyed by the half width of the interval in sigmas (68 % and 95 %)."""


def _coverage(n: int, kind: str) -> dict[tuple[DerivedKind, float], float]:
    """Return the share of fits whose true quantity lies within k sigma of the estimate.

    Args:
        n (int): Number of noise seeds.
        kind (str): Component kind.

    Returns:
        dict[tuple[DerivedKind, float], float]: Share per quantity and half width k (the keys of
            `_GATE_BANDS`) over the fits that gave a sigma.
    """
    truth = {q: _oracle(kind, _TRUTH[kind], q) for q in DERIVED_QUANTITIES}
    hits = {(q, k): 0 for q in DERIVED_QUANTITIES for k in _GATE_BANDS}
    counted: dict[DerivedKind, int] = dict.fromkeys(DERIVED_QUANTITIES, 0)
    for seed in range(n):
        for entry in _fit(kind, seed).derived:
            if isinstance(entry.sigma, Sigma) and entry.value is not None:
                counted[entry.quantity] += 1
                error = abs(entry.value - truth[entry.quantity])
                for k in _GATE_BANDS:
                    hits[entry.quantity, k] += error <= k * entry.sigma.value
    return {(q, k): hits[q, k] / counted[q] for q, k in hits}


def _outside(shares: Mapping[tuple[DerivedKind, float], float]) -> dict[str, float]:
    """Return the shares outside their coverage band.

    Args:
        shares (Mapping[tuple[DerivedKind, float], float]): From `_coverage`.

    Returns:
        dict[str, float]: ``"<quantity> at <k> sigma"`` to the share, for each one outside.
    """
    return {
        f"{q} at {k} sigma": share
        for (q, k), share in shares.items()
        if not _GATE_BANDS[k][0] <= share <= _GATE_BANDS[k][1]
    }


@pytest.mark.parametrize("kind", _KINDS)
def test_the_sigma_covers_within_the_gate_bands_at_n_2000(kind: str) -> None:
    """Over 2000 seeds the 68 % and 95 % coverage of each quantity is in its band.

    The intervals are the estimate plus or minus 1 and 1.959964 sigma (absolute scaling, the
    normal quantile); the bands are [0.64, 0.73] and [0.93, 0.97]. About 10 s per kernel.
    """
    assert _outside(_coverage(2000, kind)) == {}


def test_every_component_parameter_of_a_covered_kernel_is_differenced() -> None:
    """The oracle sigma above differences every varied parameter of each kernel."""
    for kind in _KINDS:
        names = {name for name, _ in component_parameters(_peak(kind))}
        assert names == set(_TRUTH[kind]), kind
        assert {qualified(_peak(kind), n) for n in names} == {f"p.{n}" for n in names}


def test_a_fixed_width_leaves_area_and_height_their_sigma_and_the_fwhm_none() -> None:
    """A fixed parameter is no dependency: area and height keep sigma, the FWHM is ``fixed``.

    The FWHM depends only on the fixed width, so the engine says no parameter it depends on is
    free (``no_free_dependency``, named ``fixed``); the area's sigma is that of the amplitude
    times the fixed width factor, conditional on the fixed value as every sigma is.
    """
    peak = _peak("gaussian").model_copy(update={"sigma": ParameterSpec(value=0.7, vary=False)})
    data = _spectrum("gaussian", 5)
    result = fit_spectrum(FitRequest(model=FitModel(components=(peak,)), data=data))
    derived = _by_name(result)
    amplitude = result.outcome.parameters[0].engine_sigma
    assert amplitude is not None

    assert derived["p.fwhm"].sigma == NoSigma(reason="fixed")
    assert isinstance(derived["p.area"].sigma, Sigma)
    assert derived["p.area"].sigma.value == pytest.approx(
        amplitude * 0.7 * math.sqrt(2 * math.pi), rel=1e-9
    )


class _Absent(BaseModel):
    """Where the absent peak starts, and what the data around it look like.

    Attributes:
        amplitude (float): Start of its amplitude, bounds [0, 1e3].
        width (float): Start of its width, lower bound 0.1.
        dip (float): Depth of a Gaussian dip of width 1 at its centre in the data, which
            presses its amplitude onto 0; 0 for none.
        given_sigma (float): The sigma given with weighted data; 1 matches the noise, a
            smaller one understates it and scales chi-squared up.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amplitude: float = 1.0
    width: float = 1.0
    dip: float = 0.0
    given_sigma: float = 1.0


_PLAIN = _Absent()
"""The absent peak at amplitude 1 and width 1, no dip, sigma 1."""


def _healthy_beside_absent(
    seed: int,
    *,
    centre: float = 14.0,
    weighted: bool = True,
    iterations: int = 200,
    absent: _Absent = _PLAIN,
) -> FitResult:
    """Fit a clear Gaussian at 6 beside a second Gaussian the data do not hold.

    The data are a Gaussian of height 50 and width 1.5 at 6 on a background of 2 with unit
    noise, less the dip of ``absent`` at ``centre``. The tolerance is stated as 1e-8: the ends the
    tests describe (a success away from the minimum, a stop at the iteration limit whose
    confirming solve moves by the measured amount) were measured there, and the tighter default
    tolerance does not stop at them.

    Args:
        seed (int): Noise seed.
        centre (float): Start of the absent peak's centre; 6.5 overlaps the healthy peak.
        weighted (bool): Give ``absent.given_sigma`` at every point; without it the covariance
            is scaled.
        iterations (int): The solver's iteration limit.
        absent (_Absent): The absent peak's start and the data around it.

    Returns:
        FitResult: The fit; T0 may hold the absent amplitude where the engine does not.
    """
    x = np.linspace(0.0, 20.0, 161)
    rng = np.random.default_rng(seed)
    y = 2.0 + 50.0 * np.exp(-0.5 * ((x - 6.0) / 1.5) ** 2) + rng.normal(0.0, 1.0, x.size)
    if absent.dip:
        y = y - absent.dip * np.exp(-0.5 * (x - centre) ** 2)
    model = FitModel(
        components=(
            ConstantBackground(id="bg", c=_spec(2.1)),
            GaussianPeak(
                id="g", amplitude=_spec(45.0, 0.0), center=_spec(6.2), sigma=_spec(1.6, 0.1)
            ),
            GaussianPeak(
                id="absent",
                amplitude=_spec(absent.amplitude, 0.0, 1e3),
                center=_spec(centre),
                sigma=_spec(absent.width, 0.1),
            ),
        )
    )
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(absent.given_sigma,) * x.size if weighted else None,
        axis_unit="1",
        value_unit="1",
    )
    settings = TrfSettings(iteration_limit=iterations, convergence_tolerance=1e-8)
    return fit_spectrum(FitRequest(model=model, data=data, settings=settings))


_ON_WIDTH_BOUND = _Absent(amplitude=0.5, width=0.1)
"""The overlapping absent peak at amplitude 0.5, its width started on its lower bound."""


@pytest.mark.parametrize(
    ("centre", "weighted", "absent"),
    [
        pytest.param(14.0, True, _PLAIN, id="14.0-True"),
        pytest.param(6.5, True, _ON_WIDTH_BOUND, id="6.5-True"),
        pytest.param(6.5, False, _ON_WIDTH_BOUND, id="6.5-False"),
    ],
)
def test_a_sigma_is_conditional_on_what_the_engine_held_and_equals_the_t0_delta_method(
    *, centre: float, weighted: bool, absent: _Absent
) -> None:
    """Beside an absent peak, the healthy peak's sigma matches T0 and names the engine's bounds.

    Over 50 seeds T0 and the engine sometimes hold different parameters of the absent peak; every
    sigma given is still the delta method on T0's covariance to 1e-5 (the finite-difference error),
    weighted or scaled, apart or overlapping, and its `conditional_on` lists what the engine held,
    the parameters its covariance fixed. The overlapping peak starts at amplitude 0.5 with its width
    on its lower bound 0.1: seed 38 then ends with the engine holding amplitude and width, T0 the
    amplitude alone (seed 44 with the engine holding the width, T0 amplitude and width, its sigma
    withheld as ``fit_failed``), stable under a relative jitter of 1e-15 to 1e-13 of the data. A
    quantity the gate withholds (an overlapping fit that drives the healthy width towards its fold)
    is skipped; at least 90 sigmas are compared. Fits core called failed are included: a sigma there
    carries the `ConfirmingSolve` marker, and only there; it holds to `CONFIRM_RTOL`, the others to
    1e-5. A failed fit keeps an engine error only where core itself sees a stationary point, so the
    overlapping case adds seeds 3, 45 and 48 stopped after 3 iterations (measured 2.1e-5, 1.0e-4 and
    6.6e-6 weighted).
    """
    differ = compared = confirmed = 0
    stopped = [(seed, 3) for seed in (3, 45, 48)] if absent is _ON_WIDTH_BOUND else []
    for seed, iterations in [*((seed, 200) for seed in range(50)), *stopped]:
        result = _healthy_beside_absent(
            seed, centre=centre, weighted=weighted, iterations=iterations, absent=absent
        )
        cov = result.uncertainty.covariance
        if not isinstance(cov, Covariance):
            continue
        engine_held = tuple(sorted(b.name for b in result.outcome.at_bound))
        diagnostics = result.uncertainty.diagnostics
        t0_held = tuple(sorted(getattr(diagnostics, "at_bound", ())))
        differ += t0_held != engine_held
        fitted = {
            p.name.split(".", 1)[1]: p.value
            for p in result.outcome.parameters
            if p.name.startswith("g.")
        }
        names = tuple(n for n in cov.names if n.startswith("g."))
        rows = [cov.names.index(n) for n in names]
        sub = Covariance(
            names=names, matrix=tuple(tuple(cov.matrix[i][j] for j in rows) for i in rows)
        )
        for quantity in DERIVED_QUANTITIES:
            entry = _by_name(result)[f"g.{quantity}"]
            if not isinstance(entry.sigma, Sigma):
                continue
            compared += 1
            confirmed += entry.confirmed_by is not None
            assert (entry.confirmed_by is None) == result.outcome.success, (seed, quantity)
            if entry.confirmed_by is not None:
                assert entry.confirmed_by.max_shift <= CONFIRM_SHIFT
                assert entry.confirmed_by.max_sigma_deviation <= CONFIRM_RTOL
            assert entry.conditional_on == engine_held
            expected = _delta_sigma("gaussian", fitted, quantity, sub)
            tolerance = 1e-5 if entry.confirmed_by is None else CONFIRM_RTOL
            assert entry.sigma.value == pytest.approx(expected, rel=tolerance), (seed, quantity)
    assert differ >= 1
    assert compared >= 90
    if (centre, weighted) == (6.5, True):
        assert confirmed >= 1


def _held_amplitude(*, weighted: bool) -> FitResult:
    """Fit seed 2 with the absent peak at 16 started on its bound and pressed onto 0 by a dip.

    Core cuts bound-crossing steps, so an absent peak overlapping the signal ends inside its bounds;
    started at amplitude 0 over a dip of depth 20 at 16, the engine holds its amplitude alone in 300
    of 300 seeds, unweighted, under a relative jitter of 1e-15 to 1e-13 of the data too.

    Args:
        weighted (bool): Give sigma 1 at every point; without it the covariance is scaled.

    Returns:
        FitResult: The fit.
    """
    pressed = _Absent(amplitude=0.0, dip=20.0)
    return _healthy_beside_absent(2, centre=16.0, weighted=weighted, absent=pressed)


def test_unweighted_the_engine_scale_is_put_on_t0s_degrees_of_freedom() -> None:
    """An absent peak beside a healthy one, unweighted, its amplitude held at 0.

    spectrafit-core scales its covariance by RSS / (n - held - rank): the absent peak's centre
    and width are null directions and use no degree of freedom, so it divides by 156 where T0
    divides by n - k = 154. The raw engine sigma of the height is sqrt(154/156) of the T0
    amplitude sigma; the reported one equals it to 1e-9 relative.
    """
    result = _held_amplitude(weighted=False)
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert (diagnostics.scaling, diagnostics.dof, result.outcome.covariance_dof) == (
        "scaled",
        154,
        156,
    )
    assert [b.name for b in result.outcome.at_bound] == [_ABSENT_AMPLITUDE]
    amplitude = next(p for p in result.uncertainty.parameters if p.name == _G_AMPLITUDE)
    assert isinstance(amplitude.sigma, Sigma)
    raw = result.outcome.derived_entry("g", "height")
    assert raw is not None
    assert raw.engine_sigma is not None
    assert (raw.engine_sigma / amplitude.sigma.value) ** 2 == pytest.approx(154 / 156, rel=1e-8)
    height = _by_name(result)["g.height"]
    assert isinstance(height.sigma, Sigma)
    assert height.sigma.value == pytest.approx(amplitude.sigma.value, rel=1e-9)


def test_an_engine_without_covariance_dof_gives_no_unweighted_sigma() -> None:
    """Without the engine's degrees of freedom the scales cannot be matched: ``not_estimated``."""
    result = _held_amplitude(weighted=False)
    bare = result.outcome.model_copy(update={"covariance_dof": None})
    derived = derived_quantities(
        result.request.model,
        bare,
        result.uncertainty,
        sigmas=parameter_sigmas(bare, result.uncertainty),
        axis_unit="1",
        value_unit="1",
    )
    assert {d.sigma for d in derived if d.component == "g"} == {NoSigma(reason="not_estimated")}
    assert noise_factor(bare, result.uncertainty) is None
    weighted = _held_amplitude(weighted=True)
    assert (
        noise_factor(
            weighted.outcome.model_copy(update={"covariance_dof": None}), weighted.uncertainty
        )
        == 1.0
    )


def _healthy_oracle_covariance(result: FitResult) -> Covariance:
    r"""Form the weighted covariance of the healthy parameters with NumPy, apart from the library.

    The absent peak of seed 6 at 14 moves out of the data (its column is below 1e-71), so the
    covariance is that of the four healthy columns alone, :math:`(J^\mathsf{T} J)^{-1}` under
    sigma 1: the constant, and the Gaussian's amplitude, centre and width at their fitted values.

    Args:
        result (FitResult): The weighted fit of `_healthy_beside_absent`.

    Returns:
        Covariance: Over ``bg.c``, ``g.amplitude``, ``g.center`` and ``g.sigma``.
    """
    x = np.asarray(result.request.data.x)
    fitted = {p.name: p.value for p in result.outcome.parameters}
    a, m, s = fitted[_G_AMPLITUDE], fitted[_G_CENTER], fitted[_G_SIGMA]
    g = np.exp(-0.5 * ((x - m) / s) ** 2)
    jacobian = np.column_stack(
        [np.ones_like(x), g, a * g * (x - m) / s**2, a * g * (x - m) ** 2 / s**3]
    )
    matrix = np.linalg.inv(jacobian.T @ jacobian)
    return Covariance(
        names=(_BG_C, _G_AMPLITUDE, _G_CENTER, _G_SIGMA),
        matrix=tuple(tuple(float(v) for v in row) for row in matrix),
    )


def test_an_engine_that_holds_other_parameters_than_t0_never_shows_its_sigma_unchanged() -> None:
    """Seed 6, absent peak at 14, weighted: the engine and T0 hold different parameters.

    T0 holds the absent amplitude at its bound and excludes the absent centre and width (rank
    4); the engine holds nothing and keeps the absent columns, of about 1e-72 (condition 2e73),
    so its standard errors of the healthy parameters carry that numerically null direction:
    bg.c 0.1029157 against 0.1013129 of the NumPy oracle (+1.58 %), the amplitude +1.08e-3,
    the width +2.8e-3 (the centre, decoupled from the null direction, agrees). T0's own sigmas
    equal the oracle. No door may show the engine's number: no scale factor matches
    the two (`noise_factor` None), so every parameter row (sigma policy and report) shows T0's
    sigma, equal to the oracle, labelled ``t0_covariance_absolute`` and conditional on T0's
    held amplitude, and every derived quantity of the healthy peak is ``not_estimated``.
    """
    result = _healthy_beside_absent(6, centre=14.0, weighted=True)
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert (diagnostics.scaling, diagnostics.at_bound, diagnostics.rank) == (
        "absolute",
        (_ABSENT_AMPLITUDE,),
        4,
    )
    assert result.outcome.at_bound == ()
    oracle = _healthy_oracle_covariance(result)
    t0 = {p.name: p.sigma for p in result.uncertainty.parameters}
    engine = {p.name: p.engine_sigma for p in result.outcome.parameters}
    rows = {row.name: row for row in build_report(result, title="t").parameters}
    variances = np.diag(np.array(oracle.matrix, dtype=np.float64))
    for name, variance in zip(oracle.names, variances, strict=True):
        expected = math.sqrt(float(variance))
        own = t0[name]
        assert isinstance(own, Sigma), name
        assert own.value == pytest.approx(expected, rel=1e-8), name
        if name != _G_CENTER:
            assert engine[name] != pytest.approx(expected, rel=1e-4), name
        decided = result.sigmas.of(name)
        assert decided.sigma == Sigma(value=own.value, method="t0_covariance_absolute"), name
        assert decided.conditional_on == (_ABSENT_AMPLITUDE,), name
        row = rows[name]
        assert row.sigma == pytest.approx(expected, rel=1e-8), name
        assert (row.sigma_method, row.sigma_withheld) == ("t0_covariance_absolute", None), name
        assert row.conditional_on == (_ABSENT_AMPLITUDE,), name
    assert result.sigmas.factor is None
    assert {_by_name(result)[f"g.{q}"].sigma for q in DERIVED_QUANTITIES} == {
        NoSigma(reason="not_estimated")
    }


@pytest.mark.parametrize(
    ("weighted", "engine_holds", "t0_holds", "expected"),
    [
        (True, False, False, 1.0),
        (True, True, True, 1.0),
        (True, True, False, None),
        (True, False, True, None),
        (False, False, False, 1.0),
        (False, True, True, 1.0),
        (False, True, False, None),
        (False, False, True, None),
    ],
)
def test_the_scales_match_only_where_the_engine_and_t0_hold_the_same_parameters(
    *, weighted: bool, engine_holds: bool, t0_holds: bool, expected: float | None
) -> None:
    """Decision table of `noise_factor` over the scaling and the two held sets.

    Seed 3 at 6.5, where neither holds a parameter (n = 161, k = 7, engine rank 7); the held
    absent amplitude is added to either side by a copy. Held by both, the engine's degrees of
    freedom stay 154 (one held, rank 6), so every matching row gives 1. Seed 2 itself ends where
    core sees no stationary point and gives no covariance to match.

    | scaling  | engine holds | T0 holds | factor |
    |----------|--------------|----------|--------|
    | absolute | no           | no       | 1      |
    | absolute | yes          | yes      | 1      |
    | absolute | yes          | no       | None   |
    | absolute | no           | yes      | None   |
    | scaled   | no           | no       | 1      |
    | scaled   | yes          | yes      | 1      |
    | scaled   | yes          | no       | None   |
    | scaled   | no           | yes      | None   |
    """
    result = _healthy_beside_absent(3, centre=6.5, weighted=weighted)
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert (diagnostics.at_bound, result.outcome.at_bound) == ((), ())
    assert (diagnostics.dof, result.outcome.covariance_dof) == (154, 154)
    outcome = result.outcome
    if engine_holds:
        bound = ActiveBound(name=_ABSENT_AMPLITUDE, side="lower")
        outcome = outcome.model_copy(update={"at_bound": (bound,)})
    if t0_holds:
        diagnostics = diagnostics.model_copy(update={"at_bound": (_ABSENT_AMPLITUDE,)})
    uncertainty = result.uncertainty.model_copy(update={"diagnostics": diagnostics})
    assert noise_factor(outcome, uncertainty) == expected


def test_a_successful_engine_at_a_non_stationary_endpoint_gives_non_stationary() -> None:
    """The stationarity check decides, not the engine's flag.

    Seed 0 of the absent-peak fixture at 6.5, weighted with a sigma 1000 times below the
    noise: core's gate is relative (Gauss-Newton decrease over RSS at most 1e-6, measured
    5.8e-8), so it reports success, while the SpectraFit 2 check reads the predicted decrease
    in chi-squared, here 8.1 against tau 1e-3, and fails. Every derived quantity keeps its
    value and gets ``non_stationary``. The endpoint does not depend on the sigma's scale; 17
    of seeds 0 to 19 end this way, each stable under a relative jitter of 1e-15 to 1e-13.
    """
    result = _healthy_beside_absent(0, centre=6.5, absent=_Absent(given_sigma=1e-3))
    assert result.outcome.success
    assert not result.stationarity.passed
    assert {d.sigma for d in result.derived} == {NoSigma(reason="non_stationary")}
    assert all(d.value is not None for d in result.derived)


@pytest.mark.parametrize(
    ("iterations", "seed", "confirmed"), [(4, 34, True), (4, 19, True), (8, 14, False)]
)
def test_a_stationary_endpoint_the_engine_calls_failed_is_confirmed_by_one_more_solve(
    *, iterations: int, seed: int, confirmed: bool
) -> None:
    """The engine stopped at its iteration limit at a point that passes the check.

    Core reports no success, yet gives the derived standard errors. The adapter withholds them as
    ``fit_failed``, so none is shown or serialized without a mark; one more solve from the endpoint
    gives them where its standard errors reproduce T0's to `CONFIRM_RTOL` (seeds 34 and 19: the
    height sigma then equals the T0 amplitude sigma to 1e-3; measured 1.4e-6 and 1.1e-5). Where they
    do not (seed 14: the confirming solve succeeds and moves by 0.0018 standard errors, but its
    amplitude standard error is 1.1 % from T0's), ``fit_failed`` stands, so no sigma in the result
    disagrees with another. Each end is core's ``max_iterations`` and stable under a relative jitter
    of 1e-15 to 1e-13 of the data.
    """
    result = _healthy_beside_absent(seed, centre=6.5, iterations=iterations)
    assert not result.outcome.success
    assert result.stationarity.passed
    height = _by_name(result)["g.height"]
    amplitude = next(p for p in result.uncertainty.parameters if p.name == _G_AMPLITUDE)
    assert isinstance(amplitude.sigma, Sigma)
    if confirmed:
        assert isinstance(height.sigma, Sigma)
        assert height.sigma.value == pytest.approx(amplitude.sigma.value, rel=CONFIRM_RTOL)
        assert height.value == result.outcome.parameters[1].value
        assert height.confirmed_by is not None
        assert height.confirmed_by.max_shift <= CONFIRM_SHIFT
        assert height.confirmed_by.max_sigma_deviation <= CONFIRM_RTOL
        assert derived_text(height).endswith("(\u03c3 from a confirming solve)")
        assert height.value is not None
        assert result.outcome.derived_entry("g", "height") == EngineDerived(
            component="g", quantity="height", value=height.value, reason="fit_failed"
        )
    else:
        assert height.sigma == NoSigma(reason="fit_failed")
        assert height.confirmed_by is None
    # nor does the serialized outcome carry a number that no confirming solve gave
    assert {entry.engine_sigma for entry in result.outcome.derived} == {None}


@pytest.mark.parametrize(
    ("stderr", "reason"),
    [
        (0.0, "zero_sigma"),
        (5e-324, "zero_sigma"),
        (-1.0, "zero_sigma"),
        (math.nan, "not_estimated"),
    ],
)
def test_a_core_stderr_that_is_no_positive_normal_number_is_a_reason(
    stderr: float, reason: NoSigmaReason
) -> None:
    """A zero, subnormal, negative or NaN standard error from core is a reason, never a Sigma."""
    model = FitModel(components=(_peak("gaussian"),))
    core = spectrafit_core.fit(
        to_graph(model),
        unmasked_measurement(_spectrum("gaussian", 0)),
        spectrafit_core.FitOptions(),
    )
    height = core.derived["p.height"]
    odd = core.model_copy(
        update={"derived": {"p.height": height.model_copy(update={"stderr": stderr})}}
    )
    assert derived_entries(odd) == (
        EngineDerived(component="p", quantity="height", value=height.value, reason=reason),
    )


class _SecondSolve:
    """The core engine, its second solve altered by mode.

    Modes: ``raises``, ``unsuccessful``, ``other_dof``, ``moved`` (every parameter one
    standard error away), ``zero_stderr`` (a varied parameter with standard error 0),
    ``other_held`` and ``same_held`` (both solves hold one parameter on a bound: the absent
    centre, then its width in the second solve; or the absent width in both).
    """

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls = 0
        self.core = CoreEngine()

    @property
    def info(self) -> EngineInfo:
        return self.core.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        return self.core.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        self.calls += 1
        outcome = self.core.solve(request)
        if self.mode in {"other_held", "same_held"}:
            later = self.mode == "same_held" or self.calls > 1
            name = _ABSENT_SIGMA if later else _ABSENT_CENTER
            outcome = outcome.model_copy(
                update={"at_bound": (ActiveBound(name=name, side="lower"),)}
            )
        if self.calls == 1 or self.mode == "same_held":
            return outcome
        if self.mode == "zero_stderr":
            zero = tuple(
                p.model_copy(update={"engine_sigma": 0.0}) if p.name == _G_AMPLITUDE else p
                for p in outcome.parameters
            )
            return outcome.model_copy(update={"parameters": zero})
        if self.mode == "other_held":
            return outcome
        if self.mode == "raises":
            problem = "the second solve failed"
            raise FitError(problem, "nothing")
        if self.mode == "unsuccessful":
            return outcome.model_copy(update={"success": False})
        if self.mode == "other_dof":
            return outcome.model_copy(update={"covariance_dof": (outcome.covariance_dof or 0) + 1})
        moved = tuple(
            p.model_copy(update={"value": p.value + (p.engine_sigma or 0.0)})
            for p in outcome.parameters
        )
        return outcome.model_copy(update={"parameters": moved})


_DROP_ONE_REFITS: Final = 2
"""The drop-one refits after the confirming solve: one per peak with a free centre."""


@pytest.mark.parametrize(
    "mode", ["raises", "unsuccessful", "other_dof", "moved", "zero_stderr", "other_held"]
)
def test_a_confirming_solve_that_does_not_reproduce_the_endpoint_leaves_fit_failed(
    mode: str,
) -> None:
    """Each way the confirming solve can fall short keeps core's ``fit_failed``, never a guess.

    ``zero_stderr``: a zero standard error cannot measure the shift, so the solve is rejected,
    not divided by. ``other_held``: the second solve holds another parameter on a bound (same
    count, same covariance dof), so its sigma would be conditional on something else. The
    base is seed 34 at 4 iterations, which the unaltered confirming solve confirms (the
    ``same_held`` control below and the confirmed case above).
    """
    base = _healthy_beside_absent(34, centre=6.5, iterations=4)
    engine = _SecondSolve(mode)
    result = fit_spectrum(base.request, engine=engine)

    assert engine.calls == 2 + _DROP_ONE_REFITS
    assert result.stationarity.passed
    height = _by_name(result)["g.height"]
    assert height.sigma == NoSigma(reason="fit_failed")
    assert height.confirmed_by is None


def test_a_confirming_solve_that_holds_the_same_parameter_by_name_is_accepted() -> None:
    """The control of ``other_held``: the same held name in both solves confirms the sigma.

    The engine's sigma is put on T0's scale only where both hold the same parameters,
    so the control needs T0 to hold that name too. Seed 48 of the overlapping fixture with
    the absent width started on its bound, stopped after 3 iterations, ends failed but stationary
    with the engine and T0 both holding the absent width; both solves hold it here.
    """
    base = _healthy_beside_absent(48, centre=6.5, iterations=3, absent=_ON_WIDTH_BOUND)
    diagnostics = base.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.at_bound == (_ABSENT_SIGMA,)
    engine = _SecondSolve("same_held")
    result = fit_spectrum(base.request, engine=engine)

    assert engine.calls == 2 + _DROP_ONE_REFITS
    height = _by_name(result)["g.height"]
    assert isinstance(height.sigma, Sigma)
    assert height.confirmed_by is not None
    assert height.conditional_on == (_ABSENT_SIGMA,)


def test_a_t0_scaling_chosen_explicitly_cannot_be_matched_and_gives_no_sigma() -> None:
    """An explicit T0 scaling or one without degrees of freedom leaves the factor undefined."""
    result = _held_amplitude(weighted=False)
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    explicit = result.uncertainty.model_copy(
        update={"diagnostics": diagnostics.model_copy(update={"scaling_rule": "explicit"})}
    )
    starved = result.uncertainty.model_copy(
        update={"diagnostics": diagnostics.model_copy(update={"dof": 0})}
    )
    assert noise_factor(result.outcome, explicit) is None
    assert noise_factor(result.outcome, starved) is None
    assert noise_factor(result.outcome, result.uncertainty) == pytest.approx(
        math.sqrt(156 / 154), rel=1e-15
    )


def test_the_confirmation_marker_reaches_every_rendering_and_needs_a_sigma() -> None:
    """Seed 34 overlapping, 4 iterations: the report rows, Markdown and JSON name the solve.

    The deviation is the one measured there, 1.3668e-6, stable to five digits under a
    relative jitter of 1e-15 to 1e-13 of the data. A marker on a quantity or an engine entry
    without a sigma is refused.
    """
    result = _healthy_beside_absent(34, centre=6.5, iterations=4)
    report = build_report(result, title="confirmed")
    rows = {row.name: row for row in report.derived}
    marker = rows["g.height"].confirmed_by
    assert marker is not None
    assert marker.max_sigma_deviation == pytest.approx(1.3668e-6, rel=0.01)
    assert "σ from a confirming solve" in render_markdown(report)
    loaded = json.loads(render_json(report))
    entry = next(d for d in loaded["derived"] if d["name"] == "g.height")
    assert entry["confirmed_by"]["kind"] == "confirmation_solve"
    assert (
        "confirmed_by"
        not in json.loads(render_json(build_report(_fit("gaussian"), title="t")))["derived"][0]
    )
    with pytest.raises(ValueError, match="no solve confirmed"):
        _by_name(result)["g.height"].model_copy(
            update={"sigma": NoSigma(reason="at_bound")}
        ).model_validate(
            {
                **_by_name(result)["g.height"].model_dump(),
                "sigma": {"kind": "no_sigma", "reason": "at_bound"},
            }
        )
    with pytest.raises(ValueError, match="confirmed but has no standard error"):
        EngineDerived(
            component="g", quantity="height", value=1.0, reason="fit_failed", confirmed_by=marker
        )
