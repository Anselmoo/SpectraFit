"""The ratio of two fitted areas and its error.

Oracles, independent of the engine and of `spectrafit.fitting.area_ratio`: the curves and the areas
of the four peaks are written here in closed form (`scipy.special.voigt_profile` for the Voigt).
The expected error is the delta method on a covariance formed here, from finite differences of
those curves at the end of the fit, with finite differences of the closed-form ratio through ties
that are written out here once more. Draws of the parameters and simulated fits check the same
number without any derivative.
"""

import math
from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from scipy.special import voigt_profile
from scipy.stats import t as student_t

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    TrfSettings,
    default_engine,
    derived_quantities,
    fit_spectrum,
)
from spectrafit.fitting.area_ratio import (
    AGREEMENT_RTOL,
    DENOMINATOR_WARNING,
    _agrees,
    _badly_known,
    _behind,
    _Linear,
    _linear,
    _near_fold,
    _ratio_sigma,
)
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import (
    AreaRatio,
    ConfirmingSolve,
    EngineOutcome,
    EstimateShiftWarning,
    NoRatioSigma,
    ShownWarning,
)
from spectrafit.model.components import (
    AnyTie,
    AreaRatioTie,
    ComponentKindError,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearTerm,
    LinearTie,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
    PseudoVoigtPeak,
    RatioTie,
    TrueVoigtPeak,
    UnknownComponentError,
    apply_ties,
    parameter_specs,
)
from spectrafit.project.uncertainty import Covariance, NoSigma, Sigma, T0Diagnostics


def _name(component: str, parameter: str) -> str:
    return f"{component}.{parameter}"


_A_SIGMA: Final = _name("a", "sigma")
_A_AMPLITUDE: Final = _name("a", "amplitude")
_A_CENTER: Final = _name("a", "center")
_B_SIGMA: Final = _name("b", "sigma")
_B_AMPLITUDE: Final = _name("b", "amplitude")
_C_AMPLITUDE: Final = _name("c", "amplitude")

type Values = Mapping[str, float]
type Resolve = Callable[[dict[str, float]], dict[str, float]]
type Peak = GaussianPeak | LorentzianPeak | PseudoVoigtPeak | TrueVoigtPeak

_X: Final = np.linspace(-8.0, 8.0, 241)
_NOISE: Final = 0.02
_BANDS: Final = {1.0: (0.64, 0.73), 1.959964: (0.93, 0.97)}
"""The coverage bands of the intervals of 68 % and 95 %, by their half width in errors."""

_KINDS: Final[Mapping[str, type[Peak]]] = {
    "gaussian": GaussianPeak,
    "lorentzian": LorentzianPeak,
    "pseudo_voigt": PseudoVoigtPeak,
    "true_voigt": TrueVoigtPeak,
}
_SHAPE: Final[Mapping[str, Values]] = {
    "gaussian": {"sigma": 0.8},
    "lorentzian": {"sigma": 0.6},
    "pseudo_voigt": {"sigma": 0.7, "fraction": 0.45},
    "true_voigt": {"sigma": 0.6, "gamma": 0.5},
}


def _peak(
    kind: str, name: str, amplitude: float, centre: float, *tied: str, **shape: float
) -> Peak:
    """Build a peak that starts at its true values.

    Args:
        kind (str): Component kind.
        name (str): Its id.
        amplitude (float): Height.
        centre (float): Centre.
        *tied (str): Parameters that are not varied.
        **shape (float): Shape parameters that differ from `_SHAPE`.

    Returns:
        Peak: The peak.
    """
    cells = {"amplitude": amplitude, "center": centre, **_SHAPE[kind], **shape}
    return _KINDS[kind].model_validate(
        {
            "id": name,
            **{
                cell: ParameterSpec(
                    value=value,
                    vary=cell not in tied,
                    min=0.01 if cell in {"sigma", "gamma"} and cell not in tied else None,
                )
                for cell, value in cells.items()
            },
        }
    )


def _curve(kind: str, p: Values, x: Vector) -> Vector:
    """Write the curve of a peak from its documented formula.

    Args:
        kind (str): Component kind.
        p (Values): Its parameters by short name.
        x (Vector): The points.

    Returns:
        Vector: The curve.
    """
    u = (x - p["center"]) / p["sigma"]
    if kind == "gaussian":
        shape = np.exp(-0.5 * u**2)
    elif kind == "lorentzian":
        shape = 1.0 / (1.0 + u**2)
    elif kind == "pseudo_voigt":
        shape = p["fraction"] / (1.0 + u**2) + (1.0 - p["fraction"]) * np.exp(-0.5 * u**2)
    else:
        top = voigt_profile(0.0, p["sigma"], p["gamma"])
        shape = voigt_profile(x - p["center"], p["sigma"], p["gamma"]) / top
    return p["amplitude"] * shape


def _closed_area(kind: str, p: Values) -> float:
    """Write the area of a peak in closed form.

    Args:
        kind (str): Component kind.
        p (Values): Its parameters by short name.

    Returns:
        float: The integral over the real line.
    """
    if kind == "true_voigt":
        return p["amplitude"] / float(voigt_profile(0.0, p["sigma"], p["gamma"]))
    share = {"gaussian": 0.0, "lorentzian": 1.0}.get(kind, p.get("fraction", 0.0))
    return p["amplitude"] * p["sigma"] * (share * math.pi + (1.0 - share) * math.sqrt(2 * math.pi))


def _own(values: Values, name: str) -> dict[str, float]:
    return {k.split(".")[1]: v for k, v in values.items() if k.split(".")[0] == name}


def _closed_ratio(model: FitModel, values: Values, first: str, second: str) -> float:
    kinds = {component.id: component.kind for component in model.components}
    a, b = (_closed_area(kinds[n], _own(values, n)) for n in (first, second))
    return a / b


def _as_given(values: dict[str, float]) -> dict[str, float]:
    return values


class _Case(BaseModel):
    """A pair of peaks ``b`` and ``a``, in this order, so that names and columns are reversed.

    Attributes:
        model (FitModel): The model at its true values.
        resolve (Resolve): Its ties, written out by hand.
        weighted (bool): Whether the data carry their errors.
        noise (float): The noise.
    """

    model_config = ConfigDict(frozen=True)

    model: FitModel
    resolve: Resolve = _as_given
    weighted: bool = True
    noise: float = _NOISE

    def data(self, seed: int, x: Vector = _X) -> FitData:
        """Draw a spectrum.

        Args:
            seed (int): Noise seed.
            x (Vector): The axis.

        Returns:
            FitData: The spectrum.
        """
        values = self.resolve({name: spec.value for name, spec in parameter_specs(self.model)})
        y = self.total(values, x) + np.random.default_rng(seed).normal(0.0, self.noise, x.size)
        return FitData(
            x=tuple(x.tolist()),
            y=tuple(y.tolist()),
            sigma=(self.noise,) * x.size if self.weighted else None,
            axis_unit="eV",
            value_unit="a.u.",
        )

    def total(self, values: Values, x: Vector) -> Vector:
        """Sum the curves of the model.

        Args:
            values (Values): Every parameter.
            x (Vector): The axis.

        Returns:
            Vector: The curve.
        """
        curve = np.zeros_like(x)
        for component in self.model.components:
            own = _own(values, component.id)
            curve += own["c"] if component.kind == "constant" else _curve(component.kind, own, x)
        return curve

    def fit(self, seed: int = 1, x: Vector = _X) -> FitResult:
        """Fit one drawn spectrum.

        Args:
            seed (int): Noise seed.
            x (Vector): The axis.

        Returns:
            FitResult: The fit.
        """
        return fit_spectrum(FitRequest(model=self.model, data=self.data(seed, x)))


def _slopes(function: Callable[[dict[str, float]], Vector], at: Values, free: list[str]) -> Vector:
    """Differentiate by central differences.

    Args:
        function (Callable[[dict[str, float]], Vector]): The function of all parameters.
        at (Values): Where.
        free (list[str]): By which parameters.

    Returns:
        Vector: One column per parameter.
    """
    columns = []
    for name in free:
        step = 1e-5 * max(abs(at[name]), 0.1)
        up, down = ({**at, name: at[name] + h} for h in (step, -step))
        columns.append((function(up) - function(down)) / (2.0 * step))
    return np.stack(columns, axis=-1)


def _expected(case: _Case, result: FitResult, first: str, second: str) -> tuple[float, float]:
    """Propagate the error of the ratio without the engine.

    Args:
        case (_Case): The case, with its curve and its ties.
        result (FitResult): Its fit, for the end point and the data only.
        first (str): Numerator.
        second (str): Denominator.

    Returns:
        tuple[float, float]: The ratio and its error.
    """
    at = {p.name: p.value for p in result.outcome.parameters}
    free = [name for name, spec in parameter_specs(case.model) if spec.vary]
    x, y = np.array(result.request.data.x), np.array(result.request.data.y)
    jacobian = _slopes(lambda v: case.total(case.resolve(v), x), at, free)
    residual = y - case.total(at, x)
    variance = case.noise**2 if case.weighted else float(residual @ residual) / (x.size - len(free))
    covariance = np.linalg.inv(jacobian.T @ jacobian) * variance

    def ratio(values: dict[str, float]) -> Vector:
        return np.array(_closed_ratio(case.model, case.resolve(values), first, second))

    slope = _slopes(ratio, at, free)
    return float(ratio(at)), math.sqrt(float(slope @ covariance @ slope))


def _free(kind: str, *, height: float = 1.0, centre: float = 1.6) -> FitModel:
    return FitModel(components=(_peak(kind, "b", 2.0, -centre), _peak(kind, "a", height, centre)))


def _tied(*ties: AnyTie, tied: tuple[str, ...] = ("sigma",), kind: str = "gaussian") -> FitModel:
    model = FitModel(
        components=(_peak(kind, "b", 2.0, -1.2), _peak(kind, "a", 1.0, 1.2, *tied)), ties=ties
    )
    given = {name: spec.value for name, spec in parameter_specs(model)}
    start = apply_ties(model, given)
    components = tuple(
        component.model_copy(
            update={
                cell: getattr(component, cell).model_copy(
                    update={"value": start[f"{component.id}.{cell}"]}
                )
                for cell in _own(start, component.id)
            }
        )
        for component in model.components
    )
    return model.model_copy(update={"components": components})


_B: Final = _peak("gaussian", "b", 2.0, -1.2)
_A: Final = _peak("gaussian", "a", 1.0, 1.2, "sigma")
_BV: Final = _peak("true_voigt", "b", 2.0, -1.2)
_AV: Final = _peak("true_voigt", "a", 1.0, 1.2, "sigma")
_SAME_WIDTH: Final = RatioTie(target=_A.ref.sigma, source=_B.ref.sigma, factor=1.0)

_ON_BACKGROUND: Final = FitModel(
    components=(
        _peak("gaussian", "b", 1.0, -5.0, "sigma", "center", sigma=4.0),
        _peak("gaussian", "a", 1.0, 5.0, "sigma", "center", sigma=4.0),
        ConstantBackground(id="bg", c=ParameterSpec(value=0.5)),
    )
)
"""Two wide peaks whose sum is nearly flat on a free background: both rise when it falls."""

_CASES: Final[Mapping[str, _Case]] = {
    **{kind: _Case(model=_free(kind)) for kind in _KINDS},
    "mixed kinds": _Case(
        model=FitModel(
            components=(_peak("true_voigt", "b", 2.0, -1.6), _peak("pseudo_voigt", "a", 1.0, 1.6))
        )
    ),
    "estimated noise": _Case(model=_free("lorentzian"), weighted=False),
    "equal errors": _Case(model=_free("gaussian", height=2.0)),
    "weak denominator": _Case(model=_free("gaussian", height=0.2)),
    "overlapping": _Case(model=_free("gaussian", centre=0.6)),
    "shared width": _Case(model=_tied(_SAME_WIDTH), resolve=lambda v: {**v, _A_SIGMA: v[_B_SIGMA]}),
    "tied width": _Case(
        model=_tied(RatioTie(target=_A.ref.sigma, source=_B.ref.sigma, factor=1.4)),
        resolve=lambda v: {**v, _A_SIGMA: 1.4 * v[_B_SIGMA]},
        weighted=False,
    ),
    "offset width": _Case(
        model=_tied(OffsetTie(target=_A.ref.sigma, source=_B.ref.sigma, delta=0.3)),
        resolve=lambda v: {**v, _A_SIGMA: v[_B_SIGMA] + 0.3},
    ),
    "tied Voigt width": _Case(
        model=_tied(
            RatioTie(target=_AV.ref.sigma, source=_BV.ref.sigma, factor=1.2), kind="true_voigt"
        ),
        resolve=lambda v: {**v, _A_SIGMA: 1.2 * v[_B_SIGMA]},
    ),
    "tied height": _Case(
        model=_tied(
            RatioTie(target=_A.ref.amplitude, source=_B.ref.amplitude, factor=0.5),
            tied=("amplitude",),
        ),
        resolve=lambda v: {**v, _A_AMPLITUDE: 0.5 * v[_B_AMPLITUDE]},
    ),
    "background": _Case(model=_ON_BACKGROUND),
}


@pytest.fixture(scope="module")
def fits() -> dict[str, FitResult]:
    """Fit every case once.

    Returns:
        dict[str, FitResult]: The fits by name.
    """
    return {name: case.fit() for name, case in _CASES.items()}


def _given(ratio: AreaRatio) -> tuple[float, float]:
    assert isinstance(ratio.sigma, Sigma), ratio
    assert ratio.value is not None
    return ratio.value, ratio.sigma.value


@pytest.mark.parametrize("name", _CASES)
@pytest.mark.parametrize("pair", [("b", "a"), ("a", "b")], ids="/".join)
def test_the_ratio_and_its_error_are_those_of_an_independent_propagation(
    fits: dict[str, FitResult], name: str, pair: tuple[str, str]
) -> None:
    """Value to 1e-10 and error to 1e-5, which the differences of the oracle allow."""
    value, error = _given(fits[name].area_ratio(*pair))
    expected = _expected(_CASES[name], fits[name], *pair)
    assert value == pytest.approx(expected[0], rel=1e-10)
    assert error == pytest.approx(expected[1], rel=1e-5)


_BADLY: Final = "denominator_badly_known"
_SHIFTED: Final = "shifted_areas"


def _kinds(ratio: AreaRatio) -> list[str]:
    return [warning.kind for warning in ratio.warnings]


_SHRUNK: Final = 100.0


def _area_correlation(result: FitResult) -> float:
    """Return the correlation of the two areas, from draws of the parameters.

    Args:
        result (FitResult): A fit of two free Gaussians.

    Returns:
        float: The correlation.
    """
    areas = {name: _drawn(result)[name] for name in ("a", "b")}
    return float(np.corrcoef(areas["a"], areas["b"])[0, 1])


def _drawn(result: FitResult, draws: int = 200_000) -> dict[str, Vector]:
    """Draw parameters from the covariance of a fit of Gaussians and give the areas.

    The draws are `_SHRUNK` times closer to the end point, so that no curvature enters.

    Args:
        result (FitResult): The fit.
        draws (int): How many.

    Returns:
        dict[str, Vector]: The areas of each peak, but for a constant factor.
    """
    covariance = result.outcome.covariance
    assert covariance is not None
    values = {p.name: p.value for p in result.outcome.parameters}
    matrix = np.array(covariance.matrix, dtype=np.float64)
    centre = [values[name] for name in covariance.names]
    rng = np.random.default_rng(5)
    sample = rng.multivariate_normal(centre, matrix, size=draws, method="eigh")
    sample = np.array(centre) + (sample - np.array(centre)) / _SHRUNK
    column = dict(zip(covariance.names, sample.T, strict=True))
    every: dict[str, Vector] = {
        name: np.asarray(column.get(name, np.full(draws, value)), dtype=np.float64)
        for name, value in values.items()
    }
    return {n: every[f"{n}.amplitude"] * every[f"{n}.sigma"] for n in ("a", "b")}


@pytest.mark.parametrize(
    ("name", "least", "most"),
    [("overlapping", -1.0, -0.9), ("background", 0.9, 1.0), ("gaussian", -0.3, 0.3)],
)
def test_the_error_is_the_spread_of_drawn_parameters_under_any_correlation(
    fits: dict[str, FitResult], name: str, least: float, most: float
) -> None:
    """200000 draws give a spread to 0.16 %; the bound of 0.8 % is five times that."""
    assert least <= _area_correlation(fits[name]) <= most
    areas = _drawn(fits[name])
    _, error = _given(fits[name].area_ratio("b", "a"))
    assert error == pytest.approx(_SHRUNK * float(np.std(areas["b"] / areas["a"])), rel=0.008)


def test_a_shared_width_cancels_in_the_ratio(fits: dict[str, FitResult]) -> None:
    """The ratio of the areas is then the ratio of the heights, and so is its error."""
    result = fits["shared width"]
    covariance = result.outcome.covariance
    assert covariance is not None
    b, a = (
        next(p.value for p in result.outcome.parameters if p.name == f"{n}.amplitude") for n in "ba"
    )
    var_b, var_a, both = (
        covariance.entry(f"{i}.amplitude", f"{j}.amplitude") for i, j in ("bb", "aa", "ba")
    )
    assert var_b is not None
    assert var_a is not None
    assert both is not None
    expected = math.sqrt(var_b / a**2 + b**2 * var_a / a**4 - 2.0 * b * both / a**3)
    assert _given(result.area_ratio("b", "a")) == pytest.approx((b / a, expected), rel=1e-9)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize(("width", "area"), [(1.0, 0.5), (1.1, 0.3), (0.7, 1.7)])
def test_ties_that_fix_the_ratio_leave_no_error_and_no_zero(
    width: float, area: float, *, weighted: bool
) -> None:
    """Height and width follow the other peak: the ratio is a number of the model.

    The gradient of the ratio is then only rounding for odd factors, and still no error.
    """
    ties = (
        RatioTie(target=_A.ref.sigma, source=_B.ref.sigma, factor=width),
        AreaRatioTie(target_component="a", source_component="b", factor=area),
    )
    result = _Case(
        model=_tied(*ties, tied=("sigma", "amplitude")),
        resolve=lambda v: {
            **v,
            _A_SIGMA: width * v[_B_SIGMA],
            _A_AMPLITUDE: area / width * v[_B_AMPLITUDE],
        },
        weighted=weighted,
    ).fit()
    ratio = result.area_ratio("a", "b")
    assert ratio.value == pytest.approx(area, rel=1e-12)
    assert ratio.sigma == NoRatioSigma(reason="no_first_order_change")


def test_a_peak_over_itself_is_one_without_an_error(fits: dict[str, FitResult]) -> None:
    ratio = fits["gaussian"].area_ratio("a", "a")
    assert (ratio.value, ratio.sigma) == (1.0, NoRatioSigma(reason="no_first_order_change"))


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    height=st.floats(0.5, 4.0),
    centre=st.floats(0.7, 3.0),
    kinds=st.tuples(st.sampled_from(sorted(_KINDS)), st.sampled_from(sorted(_KINDS))),
    seed=st.integers(0, 1000),
)
def test_turning_the_ratio_around_keeps_its_relative_error(
    height: float, centre: float, kinds: tuple[str, str], seed: int
) -> None:
    """The delta method gives A/B and B/A one relative error."""
    model = FitModel(
        components=(_peak(kinds[0], "b", 2.0, -centre), _peak(kinds[1], "a", height, centre))
    )
    result = _Case(model=model).fit(seed)
    one, other = result.area_ratio("b", "a"), result.area_ratio("a", "b")
    if isinstance(one.sigma, Sigma) and isinstance(other.sigma, Sigma):
        (r, s), (q, t) = _given(one), _given(other)
        assert r * q == pytest.approx(1.0, rel=1e-12)
        assert s / r == pytest.approx(t / q, rel=1e-7)
    else:
        own = {"unbounded_interval"}
        reasons = {x.sigma.reason for x in (one, other) if not isinstance(x.sigma, Sigma)}
        assert len(reasons) == 1 or reasons & own


def _with_outcome(result: FitResult, **changes: object) -> FitResult:
    return result.model_copy(update={"outcome": result.outcome.model_copy(update=changes)})


def _with_factor(result: FitResult, factor: float | None) -> FitResult:
    return result.model_copy(update={"sigmas": result.sigmas.model_copy(update={"factor": factor})})


def test_the_factor_of_the_noise_is_applied_once(fits: dict[str, FitResult]) -> None:
    """Twice the factor is twice the error; it does not touch the comparison with raw numbers."""
    result = fits["estimated noise"]
    diagnostics = result.uncertainty.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert (diagnostics.scaling, result.sigmas.factor) == ("scaled", pytest.approx(1.0))
    _, error = _given(result.area_ratio("b", "a"))
    _, scaled = _given(_with_factor(result, 1.5).area_ratio("b", "a"))
    assert scaled == pytest.approx(1.5 * error, rel=1e-12)


def _beside_an_absent_peak(*, dip: float = 3.0) -> FitResult:
    """Fit two clear peaks and a third the data press onto its bound at zero, without errors.

    Args:
        dip (float): Depth of a dip where the third peak stands.

    Returns:
        FitResult: The third height is on its bound, and its shape has no column.
    """
    third = GaussianPeak(
        id="c",
        amplitude=ParameterSpec(value=0.0, min=0.0),
        center=ParameterSpec(value=6.0),
        sigma=ParameterSpec(value=0.5, min=0.1),
    )
    pair = _free("gaussian")
    data = _Case(model=pair, weighted=False).data(3)
    y = np.array(data.y) - dip * np.exp(-0.5 * ((_X - 6.0) / 0.5) ** 2)
    model = FitModel(components=(*pair.components, third))
    given = data.model_copy(update={"y": tuple(y.tolist())})
    return fit_spectrum(FitRequest(model=model, data=given))


def test_with_an_absent_peak_the_error_is_on_the_scale_of_the_shown_errors() -> None:
    """The engine divides by more degrees of freedom there; the factor is not 1 and counts once.

    The covariance of the fit itself, on n - k, gives the same error by draws.
    """
    result = _beside_an_absent_peak()
    factor = result.sigmas.factor
    assert factor is not None
    assert factor > 1.001
    ratio = result.area_ratio("b", "a")
    value, error = _given(ratio)
    assert ratio.conditional_on == (_C_AMPLITUDE,)
    own = result.uncertainty.covariance
    assert isinstance(own, Covariance)
    at = {p.name: p.value for p in result.outcome.parameters}
    relative = {
        name: sign / at[name]
        for sign, peak in ((1.0, "b"), (-1.0, "a"))
        for name in (f"{peak}.amplitude", f"{peak}.sigma")
    }
    variance = sum(
        u * v * (own.entry(i, j) or 0.0) for i, u in relative.items() for j, v in relative.items()
    )
    assert error == pytest.approx(value * math.sqrt(variance), rel=1e-5)


def test_an_absent_denominator_withholds_the_error_with_its_reason() -> None:
    ratio = _beside_an_absent_peak().area_ratio("b", "c")
    assert ratio.value is None
    assert ratio.sigma == NoRatioSigma(reason="zero_denominator")


def test_a_peak_as_low_as_the_noise_warns_or_gives_no_error() -> None:
    """A second peak no higher than the noise: often no error, else a warning from 20 % on."""
    model = FitModel(
        components=(_peak("gaussian", "b", 2.0, -2.0), _peak("gaussian", "a", 0.02, 3.0))
    )
    seen = set()
    for seed in range(12):
        result = _Case(model=model).fit(seed)
        ratio = result.area_ratio("b", "a")
        if isinstance(ratio.sigma, Sigma):
            area = next(d for d in result.derived if d.name == "a.area")
            assert area.value is not None
            assert isinstance(area.sigma, Sigma)
            badly = area.sigma.value >= DENOMINATOR_WARNING * abs(area.value)
            assert (_BADLY in _kinds(ratio)) == badly
        else:
            seen.add(ratio.sigma.reason)
    assert seen


def test_a_zero_denominator_has_no_value_and_a_zero_numerator_has_one() -> None:
    flat = _peak("gaussian", "a", 0.0, 1.6, "amplitude", "center", "sigma")
    result = _Case(model=FitModel(components=(_peak("gaussian", "b", 2.0, -1.6), flat))).fit()
    below, above = result.area_ratio("b", "a"), result.area_ratio("a", "b")
    assert (below.value, below.sigma) == (None, NoRatioSigma(reason="zero_denominator"))
    assert (above.value, above.sigma) == (0.0, NoSigma(reason="fixed"))


def test_a_parameter_on_its_bound_withholds_the_error() -> None:
    """The width of the first peak wants to be larger than its bound lets it."""
    pair = _free("gaussian")
    narrow = _peak("gaussian", "b", 2.0, -1.6).model_copy(
        update={"sigma": ParameterSpec(value=0.5, min=0.1, max=0.6)}
    )
    model = pair.model_copy(update={"components": (narrow, pair.components[1])})
    result = fit_spectrum(FitRequest(model=model, data=_Case(model=pair).data(1)))
    assert [bound.name for bound in result.outcome.at_bound] == [_B_SIGMA]
    for ends in (("b", "a"), ("a", "b")):
        assert result.area_ratio(*ends).sigma == NoSigma(reason="at_bound")


def test_a_fit_that_is_not_at_rest_gives_a_ratio_without_an_error() -> None:
    model = FitModel(
        components=(
            _peak("gaussian", "b", 1.0, -2.4, sigma=1.5),
            _peak("gaussian", "a", 2.0, 2.4, sigma=1.5),
        )
    )
    data = _Case(model=_free("gaussian")).data(1)
    stopped = TrfSettings(iteration_limit=1)
    result = fit_spectrum(FitRequest(model=model, data=data, settings=stopped))
    assert not result.stationarity.passed
    ratio = result.area_ratio("b", "a")
    assert ratio.value is not None
    assert ratio.sigma == NoSigma(reason="non_stationary")


def test_the_endpoint_check_alone_withholds_the_error(fits: dict[str, FitResult]) -> None:
    result = fits["gaussian"]
    failed = result.stationarity.model_copy(update={"passed": False})
    ratio = result.model_copy(update={"stationarity": failed}).area_ratio("b", "a")
    assert ratio.sigma == NoSigma(reason="non_stationary")


@pytest.mark.parametrize("peak", ["a", "b"])
def test_an_area_error_from_a_confirming_solve_withholds_the_error(
    fits: dict[str, FitResult], peak: str
) -> None:
    marker = ConfirmingSolve(max_shift=0.01, max_sigma_deviation=1e-6)
    result = fits["gaussian"]
    derived = tuple(
        d.model_copy(update={"confirmed_by": marker}) if d.name == f"{peak}.area" else d
        for d in result.derived
    )
    ratio = result.model_copy(update={"derived": derived}).area_ratio("b", "a")
    assert ratio.value is not None
    assert ratio.sigma == NoRatioSigma(reason="confirming_solve")


@pytest.mark.parametrize("peak", ["a", "b"])
def test_an_area_without_an_error_withholds_the_one_of_the_ratio(
    fits: dict[str, FitResult], peak: str
) -> None:
    """Though every parameter behind it has one."""
    result, missing = fits["gaussian"], NoSigma(reason="zero_sigma")
    derived = tuple(
        d.model_copy(update={"sigma": missing}) if d.name == f"{peak}.area" else d
        for d in result.derived
    )
    ratio = result.model_copy(update={"derived": derived}).area_ratio("b", "a")
    assert ratio.sigma == missing


def test_the_factor_of_the_noise_counts_for_the_limit_of_the_warning(
    fits: dict[str, FitResult],
) -> None:
    result = fits["gaussian"]
    area = next(d for d in result.derived if d.name == "a.area")
    assert area.value is not None
    assert isinstance(area.sigma, Sigma)
    reach = DENOMINATOR_WARNING * area.value / area.sigma.value
    assert _with_factor(result, 0.99 * reach).area_ratio("b", "a").warnings == ()
    assert _kinds(_with_factor(result, 1.01 * reach).area_ratio("b", "a")) == [_BADLY]


def test_a_missing_factor_or_covariance_withholds_the_error(fits: dict[str, FitResult]) -> None:
    result = fits["gaussian"]
    assert _with_factor(result, None).area_ratio("b", "a").sigma == NoSigma(reason="not_estimated")
    bare = _with_outcome(result, covariance=None).area_ratio("b", "a")
    assert bare.sigma == NoSigma(reason="no_covariance")


@pytest.mark.parametrize(
    ("pair", "withheld"),
    [
        ((_A_SIGMA, _B_SIGMA), True),
        ((_A_AMPLITUDE, _A_AMPLITUDE), True),
        ((_A_CENTER, _B_SIGMA), False),
    ],
)
def test_a_gap_in_the_needed_part_of_the_covariance_withholds_the_error(
    fits: dict[str, FitResult], pair: tuple[str, str], *, withheld: bool
) -> None:
    result = fits["gaussian"]
    covariance = result.outcome.covariance
    assert covariance is not None
    holes = {pair, pair[::-1]}
    matrix = tuple(
        tuple(None if (i, j) in holes else covariance.entry(i, j) for j in covariance.names)
        for i in covariance.names
    )
    gap = covariance.model_copy(update={"matrix": matrix})
    ratio = _with_outcome(result, covariance=gap).area_ratio("b", "a")
    assert isinstance(ratio.sigma, NoSigma) == withheld


@pytest.mark.parametrize("own", [True, False], ids=["the fit's own", "the shown one"])
def test_a_parameter_without_an_error_withholds_the_one_of_the_ratio(
    fits: dict[str, FitResult], *, own: bool
) -> None:
    """Also behind a tie, where the engine says of the area only that it is tied."""
    result = fits["shared width"]
    missing = NoSigma(reason="rank_deficient")
    part = result.uncertainty if own else result.sigmas
    entries = tuple(
        entry.model_copy(update={"sigma": missing}) if entry.name == _B_SIGMA else entry
        for entry in part.parameters
    )
    changed = part.model_copy(update={"parameters": entries})
    broken = result.model_copy(update={"uncertainty" if own else "sigmas": changed})
    assert broken.area_ratio("a", "b").sigma == missing


@pytest.mark.parametrize("field", ["value", "engine_sigma"])
@pytest.mark.parametrize("peak", ["a", "b"])
def test_a_rebuilt_number_that_is_not_the_one_of_the_engine_withholds_the_error(
    fits: dict[str, FitResult], field: str, peak: str
) -> None:
    """A tenth of the bound of 1e-9 passes, ten times the bound does not."""
    result = fits["true_voigt"]
    for change, passes in ((1e-10, True), (1e-8, False)):
        derived = tuple(
            d.model_copy(update={field: getattr(d, field) * (1.0 + change)})
            if (d.component, d.quantity) == (peak, "area")
            else d
            for d in result.outcome.derived
        )
        ratio = _with_outcome(result, derived=derived).area_ratio("b", "a")
        if passes:
            assert isinstance(ratio.sigma, Sigma)
        else:
            assert ratio.sigma == NoRatioSigma(reason="engine_disagreement")


def test_the_rebuilt_numbers_agree_at_the_bound_and_not_beyond() -> None:
    assert _agrees(1.0 + AGREEMENT_RTOL / 2, 1.0)
    assert not _agrees(1.0 + 2 * AGREEMENT_RTOL, 1.0)
    assert _agrees(0.0, 0.0)
    assert not _agrees(math.nan, 1.0)


def _parted(outcome: EngineOutcome, component: str, value: float) -> EngineOutcome:
    parameters = tuple(
        p.model_copy(update={"value": value}) if p.name == component else p
        for p in outcome.parameters
    )
    return outcome.model_copy(update={"parameters": parameters})


def test_a_tied_peak_is_compared_with_the_engine_too(fits: dict[str, FitResult]) -> None:
    """The engine gives it no error, so its area is what a wrong tied value shows in."""
    result = fits["tied width"]
    width = next(p.value for p in result.outcome.parameters if p.name == _A_SIGMA)
    wrong = _parted(result.outcome, _A_SIGMA, width * (1 + 1e-6))
    ratio = result.model_copy(update={"outcome": wrong}).area_ratio("b", "a")
    assert ratio.sigma == NoRatioSigma(reason="engine_disagreement")


def test_a_fraction_at_its_edge_is_found_behind_a_tied_width() -> None:
    """The engine names the tie of such a peak and not the fraction, where the method fails."""
    b = _peak("pseudo_voigt", "b", 2.0, -1.6)
    a = _peak("pseudo_voigt", "a", 1.0, 1.6, "sigma", fraction=0.01)
    tie = RatioTie(target=a.ref.sigma, source=b.ref.sigma, factor=1.0)
    result = _Case(
        model=FitModel(components=(b, a), ties=(tie,)),
        resolve=lambda v: {**v, _A_SIGMA: v[_B_SIGMA]},
    ).fit()
    area = next(d for d in result.derived if d.name == "a.area")
    assert area.sigma == NoSigma(reason="tied_dependency")
    assert result.area_ratio("b", "a").sigma == NoSigma(reason="near_fold")


@pytest.mark.parametrize(("errors", "near"), [(2.501, False), (2.499, True)])
def test_the_margin_counts_in_errors_of_the_width(errors: float, *, near: bool) -> None:
    model = _tied(_SAME_WIDTH)
    values = {name: spec.value for name, spec in parameter_specs(model)}
    behind = _behind(model, values)
    spread = [values[_B_SIGMA] / errors if name == _B_SIGMA else 1e-6 for name in behind.free]
    covariance = np.diag(np.array(spread) ** 2)
    assert _near_fold(model, values, behind, covariance, (model.components[1],)) == near


@pytest.mark.parametrize(
    ("relative", "warned"),
    [
        (math.nextafter(DENOMINATOR_WARNING, 0.0), False),
        (DENOMINATOR_WARNING, True),
        (math.nextafter(DENOMINATOR_WARNING, 1.0), True),
        (0.0, False),
    ],
    ids=["just-below", "at-the-limit", "just-above", "zero"],
)
def test_the_warning_starts_at_its_limit(relative: float, *, warned: bool) -> None:
    warning = _badly_known(_peak("gaussian", "a", 1.0, 0.0), relative)
    assert (warning is not None) == warned
    if warning is not None:
        assert "20 %" in warning.message


@pytest.mark.parametrize("area", [1.0, -1.0])
def test_the_error_stops_where_the_interval_has_no_end(area: float) -> None:
    """At quantile times error equal to the area the interval of the ratio is unbounded."""
    quantile = 2.0
    for error, given_ in ((math.nextafter(0.5, 0.0), True), (0.5, False), (0.6, False)):
        linear = _Linear(
            first=np.array([1.0, 0.0]),
            second=np.array([0.0, 1.0]),
            covariance=np.diag([0.01, error**2]),
            factor=1.0,
            error=error,
            quantile=quantile,
        )
        found = _ratio_sigma(linear, 1.0, area)
        if given_:
            assert isinstance(found, Sigma)
        else:
            assert found == NoRatioSigma(reason="unbounded_interval")


@pytest.mark.parametrize("weighted", [True, False])
def test_few_points_without_errors_move_the_limit(*, weighted: bool) -> None:
    """Six parameters and nine points: Student's t with three degrees of freedom is 3.18."""
    x = np.array([-3.0, -2.2, -1.6, -1.0, 0.0, 1.0, 1.6, 2.2, 3.0])
    case = _Case(model=_free("gaussian"), weighted=weighted)
    result = case.fit(1, x)
    peak = result.request.model.components[0]
    linear = _linear(result, (peak, peak))
    assert isinstance(linear, _Linear)
    expected = 1.959963984540054 if weighted else float(student_t.ppf(0.975, 3))
    assert linear.quantile == pytest.approx(expected, rel=1e-9)


def test_a_badly_known_denominator_warns_and_then_loses_the_error() -> None:
    """More noise on a weak peak of known shape: a warning, then no error, and always the value."""
    weak = _peak("gaussian", "a", 0.2, 1.6, "center", "sigma")
    model = FitModel(components=(_peak("gaussian", "b", 2.0, -1.6), weak))
    seen: list[tuple[str, bool]] = []
    for noise in (0.02, 0.3, 0.6):
        ratio = _Case(model=model, noise=noise).fit(4).area_ratio("b", "a")
        assert ratio.value is not None
        reason = "given" if isinstance(ratio.sigma, Sigma) else ratio.sigma.reason
        seen.append((reason, _kinds(ratio) == [_BADLY]))
    assert seen == [("given", False), ("given", True), ("unbounded_interval", True)]


@pytest.mark.parametrize("height", [0.2, -0.2])
def test_the_warning_of_a_badly_known_area_names_that_peak(height: float) -> None:
    """Also for a dip, whose area is negative."""
    weak = _peak("gaussian", "a", height, 1.6, "center", "sigma")
    model = FitModel(components=(_peak("gaussian", "b", 2.0, -1.6), weak))
    ratio = _Case(model=model, noise=0.3).fit(4).area_ratio("b", "a")
    assert ratio.value is not None
    assert ratio.value * height > 0.0
    assert _kinds(ratio) == [_BADLY]
    assert "the area of a is" in ratio.warnings[0].message


@pytest.mark.parametrize(
    ("ends", "kinds"), [(("b", "a"), [_BADLY, _SHIFTED]), (("a", "b"), [_SHIFTED])]
)
def test_overlapping_peaks_warn_that_the_error_can_be_too_small(
    fits: dict[str, FitResult], ends: tuple[str, str], kinds: list[str]
) -> None:
    """The weaker peak is known to 20 % at best, so below the line it brings both warnings."""
    ratio = fits["overlapping"].area_ratio(*ends)
    _given(ratio)
    assert _kinds(ratio) == kinds
    message = ratio.warnings[-1].message
    assert message.startswith("the error bar of this ratio can be much too small")
    assert f"of {_B_AMPLITUDE}, {_A_AMPLITUDE}. In" in message
    assert "profile intervals" in message


def test_the_ratio_of_two_isolated_peaks_is_silent_beside_an_overlapping_pair() -> None:
    model = FitModel(
        components=(
            _peak("gaussian", "b", 2.0, -6.0),
            _peak("gaussian", "a", 1.0, -2.0),
            _peak("gaussian", "c", 2.0, 3.0),
            _peak("gaussian", "d", 1.0, 4.0),
        )
    )
    result = _Case(model=model).fit()
    assert any(isinstance(warning, EstimateShiftWarning) for warning in result.warnings)
    assert result.area_ratio("b", "a").warnings == ()
    for ends in (("c", "d"), ("a", "c"), ("d", "b")):
        assert _SHIFTED in _kinds(result.area_ratio(*ends))


def _with_shifted(result: FitResult, *names: str) -> FitResult:
    shift = EstimateShiftWarning(parameters=names, shift=0.3, message="m")
    return result.model_copy(update={"warnings": (shift,)})


def test_a_shifted_width_is_followed_over_its_tie() -> None:
    """The width of ``a`` is the one of ``c``, which is behind neither ``b`` nor ``d``."""
    a, c = _peak("gaussian", "a", 1.0, -2.0, "sigma"), _peak("gaussian", "c", 1.0, 2.0)
    tie = RatioTie(target=a.ref.sigma, source=c.ref.sigma, factor=1.0)
    outer = (_peak("gaussian", "b", 2.0, -6.0), _peak("gaussian", "d", 2.0, 6.0))
    plain = _Case(model=FitModel(components=(*outer, a, c), ties=(tie,))).fit()
    assert plain.area_ratio("a", "b").warnings == ()
    result = _with_shifted(plain, _name("c", "sigma"))
    for ends in (("a", "b"), ("b", "a")):
        assert _kinds(result.area_ratio(*ends)) == [_SHIFTED]
    assert result.area_ratio("b", "d").warnings == ()


def test_a_shifted_centre_alone_gives_no_warning(fits: dict[str, FitResult]) -> None:
    result = fits["gaussian"]
    centres = (_name("b", "center"), _A_CENTER)
    assert _with_shifted(result, *centres).area_ratio("b", "a").warnings == ()
    both = _with_shifted(result, *centres, _A_SIGMA).area_ratio("b", "a")
    assert _kinds(both) == [_SHIFTED]
    assert _A_CENTER not in both.warnings[0].message


def test_both_warnings_stand_together_and_the_shift_needs_an_error(
    fits: dict[str, FitResult],
) -> None:
    result = fits["overlapping"]
    area = next(d for d in result.derived if d.name == "a.area")
    assert area.value is not None
    assert isinstance(area.sigma, Sigma)
    unit = area.value / area.sigma.value
    assert _kinds(_with_factor(result, 0.3 * unit).area_ratio("b", "a")) == [_BADLY, _SHIFTED]
    unbounded = _with_factor(result, 0.6 * unit).area_ratio("b", "a")
    assert unbounded.sigma == NoRatioSigma(reason="unbounded_interval")
    assert _kinds(unbounded) == [_BADLY]


def test_an_unknown_peak_or_one_without_an_area_is_refused(fits: dict[str, FitResult]) -> None:
    with pytest.raises(UnknownComponentError, match="no component 'p1'"):
        fits["gaussian"].area_ratio("p1", "a")
    with pytest.raises(ComponentKindError, match="has no area"):
        fits["background"].area_ratio("a", "bg")


def test_a_ratio_cannot_contradict_itself() -> None:
    sigma = Sigma(value=0.1, method="engine_covariance")
    ends = {"numerator": "a", "denominator": "b"}
    with pytest.raises(ValueError, match="cannot have a sigma"):
        AreaRatio.model_validate({**ends, "value": None, "sigma": sigma})
    for marks, error in ((("a.x",), NoSigma(reason="fixed")), (("b.x", "a.x"), sigma)):
        with pytest.raises(ValueError, match="conditional on"):
            AreaRatio.model_validate(
                {**ends, "value": 1.0, "sigma": error, "conditional_on": marks}
            )
    shown = tuple(ShownWarning(kind=kind, message="m") for kind in (_BADLY, _SHIFTED))
    for error in (sigma, NoSigma(reason="tied"), NoRatioSigma(reason="confirming_solve")):
        ratio = AreaRatio(numerator="a", denominator="b", value=1.0, sigma=error, warnings=shown)
        assert AreaRatio.model_validate_json(ratio.model_dump_json()) == ratio


def test_an_orphan_linear_tie_is_followed_to_every_parameter_it_reads() -> None:
    """A height that is the mean of two others moves with both."""
    b, c = _peak("gaussian", "b", 2.0, -3.0), _peak("gaussian", "c", 1.0, 0.0)
    a = _peak("gaussian", "a", 1.5, 3.0, "amplitude")
    terms = tuple(LinearTerm(source=p.ref.amplitude, factor=0.5) for p in (b, c))
    case = _Case(
        model=FitModel(
            components=(b, c, a), ties=(LinearTie(target=a.ref.amplitude, terms=terms),)
        ),
        resolve=lambda v: {**v, _A_AMPLITUDE: 0.5 * v[_B_AMPLITUDE] + 0.5 * v[_C_AMPLITUDE]},
    )
    result = case.fit()
    assert _given(result.area_ratio("a", "b")) == pytest.approx(
        _expected(case, result, "a", "b"), rel=1e-5
    )


_DRAWS: Final = 2500
"""Fits of the simulation.

The band of 95 % ends 0.02 from the nominal share and the one of 68 % 0.043. The standard error of a
share p over n fits is sqrt(p (1 - p) / n), so a right method stays inside by 4.5 errors, a chance
below 1e-5, from n = (4.5 * 0.218 / 0.02)^2 = 2405 and (4.5 * 0.465 / 0.043)^2 = 2369 on."""


def test_the_intervals_of_the_ratio_hold_the_truth_as_often_as_they_say() -> None:
    """2500 simulated fits of two overlapping peaks, solved by the engine and judged as a fit is.

    Only the engine solves each draw; the reasons of the fit's own covariance are those of the first
    fit, whose numbers do not enter with a given noise.
    """
    case = _Case(model=_free("gaussian", centre=1.0))
    model, base = case.model, case.fit(0)
    truth = _closed_ratio(model, {n: s.value for n, s in parameter_specs(model)}, "b", "a")
    engine = default_engine()
    hits = dict.fromkeys(_BANDS, 0)
    for seed in range(_DRAWS):
        outcome = engine.solve(FitRequest(model=model, data=case.data(seed)))
        sigmas = parameter_sigmas(outcome, base.uncertainty)
        derived = derived_quantities(
            model, outcome, base.uncertainty, sigmas=sigmas, axis_unit="1", value_unit="1"
        )
        drawn = base.model_copy(update={"outcome": outcome, "sigmas": sigmas, "derived": derived})
        value, error = _given(drawn.area_ratio("b", "a"))
        for width in _BANDS:
            hits[width] += abs(value - truth) <= width * error
    for width, (low, high) in _BANDS.items():
        assert low <= hits[width] / _DRAWS <= high


@pytest.mark.parametrize("ratio", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("correlation", [-0.9, 0.0, 0.9])
def test_the_symmetric_interval_holds_up_to_the_limit_of_the_warning(
    ratio: float, correlation: float
) -> None:
    """A million draws of two normal areas whose second one has an error of 20 %, the first 10 %."""
    rng = np.random.default_rng(8)
    u, v = rng.standard_normal((2, 1_000_000))
    first = ratio * (1.0 + 0.1 * u)
    second = 1.0 + DENOMINATOR_WARNING * (correlation * u + math.sqrt(1 - correlation**2) * v)
    found = first / second
    s1, s2 = 0.1 * ratio, DENOMINATOR_WARNING
    error = np.sqrt(s1**2 + found**2 * s2**2 - 2.0 * found * correlation * s1 * s2) / np.abs(second)
    for width, (low, high) in _BANDS.items():
        assert low <= np.mean(np.abs(found - ratio) <= width * error) <= high
